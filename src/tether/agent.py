from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, assert_never, cast

from pydantic import ValidationError

from . import telemetry
from ._handlers import Handler, ModelHandler, RequestApprovalHandler, ToolHandler
from .config import AgentConfig
from .errors import AgentError, AppendConflict, RepositoryError, RunBusy, RunError
from .event_repo import EventRepository, FileEventRepository, RunRecord
from .events import (
    Action,
    ActionType,
    ApprovalDenied,
    ApprovalGranted,
    ApprovalRequestFinished,
    ApprovalRequestStarted,
    CallModelAction,
    Event,
    Failure,
    ModelCallFinished,
    ModelCallStarted,
    ModelRequest,
    Sent,
    context_hash,
    OutcomeResolved,
    ToolCallNotRun,
    RunCancelled,
    WaitExpired,
    RequestApprovalAction,
    RunStarted,
    RunToolAction,
    ToolCallFinished,
    ToolCallStarted,
)
from .logs import get_logger
from .model import Model
from .state import (
    ApprovalPending,
    AwaitingApproval,
    AwaitingInput,
    AwaitingResolution,
    BudgetExceeded,
    Done,
    Failed,
    InputNeeded,
    Cancelled,
    ModelCallPending,
    Refused,
    State,
    Terminal,
    Final,
    ToolCallPending,
)
from .tool_registry import ToolCall, ToolRegistry, ToolResult, ToolResults
from .types import (
    AUTO,
    AgentOutcome,
    AgentResponse,
    AssistantTurn,
    Budget,
    Context,
    Message,
    Named,
    PendingToolCall,
    api_error_info,
    Role,
    StopReason,
    ToolCallPendingReason,
    WaitKind,
    Waiting,
    Usage,
)
from .utils import hash

logger = get_logger(__name__)


def format_duration(seconds: float) -> str:
    """A limit as people say it: 90 → "1m 30s", 7200 → "2h"."""
    remaining = int(seconds)
    parts: list[str] = []
    for unit, size in (("d", 86400), ("h", 3600), ("m", 60), ("s", 1)):
        count, remaining = divmod(remaining, size)
        if count:
            parts.append(f"{count}{unit}")
    return " ".join(parts) or "0s"


def waiting_response(raw: str, kind: WaitKind, call: ToolCall, id: str) -> AgentResponse:
    return AgentResponse(
        raw,
        AgentOutcome.WAITING,
        id=id,
        waiting=Waiting(kind=kind, tool_call_id=call.id, tool_name=call.name),
    )


@dataclass
class RunContext:
    context: Context  # have to work on id gen
    usage: Usage
    calls: int
    pending_tool_calls: list[PendingToolCall]
    status: StopReason | None = None
    result_txt: str | None = None
    state: State | None = None
    # A failed model call's details (the "api_error" in its result).
    error_info: dict[str, object] | None = None
    # Set once a person cancels; it decides the state before anything else.
    cancelled: RunCancelled | None = None
    # An interrupted call nobody resolved in time: the run fails on it.
    unresolved: WaitExpired | None = None


class Agent:
    def __init__(
        self,
        model: Model[Any],
        registry: ToolRegistry,
        config: AgentConfig | None = None,
        *,
        name: str | None = None,
        repo: EventRepository | None = None,
    ) -> None:
        """`name` identifies the agent in an AgentApp and is recorded in
        RunStarted, so a run can be resumed by the agent that started it.
        `repo` is where run logs go; an AgentApp sets its shared one."""
        self.name = name
        self.model = model
        self.registry = registry
        self.config = config or AgentConfig()
        if self.config.terminal_tool:
            # With an input tool the model asks mid-run, so the terminal tool
            # stops offering `needs_input` (one way to ask in each setup).
            registry.register_terminal_tool(
                self.config.terminal_tool,
                allow_needs_input=self.config.input_tool is None,
            )
        if self.config.input_tool:
            registry.register_input_tool(self.config.input_tool)
        # TODO fix the any with checking maybe a typed register func in driver
        actions: dict[type[Action], Handler[Any]] = {
            CallModelAction: ModelHandler(),
            RunToolAction: ToolHandler(),
            RequestApprovalAction: RequestApprovalHandler(),
        }
        self.event_repo: EventRepository = repo or FileEventRepository()
        self.driver = Driver(actions, self.event_repo)

    def use_repository(self, repo: EventRepository) -> None:
        self.event_repo = repo
        self.driver.event_repo = repo

    def resume(self, id: str) -> Terminal:
        """Continue a run from its log; only one process at a time (lease)."""
        with self.event_repo.lease(id) as leased:
            if not leased:
                raise RunBusy(id)
            return self._resume(id)

    def _resume(self, id: str) -> Terminal:
        run = self.event_repo.get_run_record(id)
        config_hash = hash(self.config.as_dict)
        registry_hash = hash(self.registry.fingerprint())
        if isinstance(run.log[0], RunStarted):
            run_started: RunStarted = run.log[0]
            if (
                run_started.config_hash != config_hash
                or run_started.registry_hash != registry_hash
            ):
                raise AgentError("Incompatible run log with current agent")
        else:
            raise AgentError("Invalid or Corrupt log")
        return self._traced_iter(run, resumed=True)

    def _traced_iter(self, run: RunRecord, resumed: bool) -> Terminal:
        with telemetry.run_span(run.id, resumed) as span:
            state = self.iter(run)
            telemetry.record_run_end(span, state, run.log)
        if isinstance(state, Final):
            self._file(run.id)
        return state

    def _file(self, run_id: str) -> None:
        """Move a finished run to done/, however it was run (execute,
        resume, the worker), so later scans read only runs still open."""
        try:
            self.event_repo.move_to_done(run_id)
        except (RepositoryError, FileNotFoundError):
            # Already filed: resuming a finished run, or another process won.
            logger.debug("run already filed", extra={"agent_run_id": run_id})

    def _create_start_record(self, goal: str, system_prompt: str) -> RunRecord:
        # TODO store hashes of registry and config
        run = self.event_repo.create_run_record(
            RunStarted(
                goal=goal,
                system_prompt=system_prompt,
                config_hash=hash(self.config.as_dict),
                registry_hash=hash(self.registry.fingerprint()),
                agent_name=self.name,
            )
        )
        return run

    def get_agent_response(self, state: Terminal, id: str) -> AgentResponse:
        match state:
            case Done(raw=r):
                return AgentResponse(r, AgentOutcome.COMPLETED, id=id)
            case Failed(reason=reason, error_info=info):
                return AgentResponse(
                    reason, AgentOutcome.FAILED, error_info=info, id=id
                )
            case Refused(reason=reason):
                return AgentResponse(reason, AgentOutcome.REFUSED, id=id)
            case BudgetExceeded(reason=r, kind=k):
                outcome: AgentOutcome = AgentOutcome.TOKEN_BUDGET_EXCEEDED
                if k == "TURNS":
                    outcome = AgentOutcome.TURN_BUDGET_EXCEEDED
                return AgentResponse(r, outcome, id=id)
            case AwaitingApproval(tool_call=tool_call):
                return waiting_response("", "approval", tool_call, id)
            case AwaitingResolution(tool_call=tool_call):
                return waiting_response("", "resolution", tool_call, id)
            case AwaitingInput(tool_call=tool_call):
                # The question is the response text.
                arguments: object = tool_call.arguments
                question = (
                    str(cast(dict[str, object], arguments).get("question", ""))
                    if isinstance(arguments, dict)
                    else ""
                )
                return waiting_response(question, "input", tool_call, id)
            case InputNeeded(question=question):
                return AgentResponse(question, AgentOutcome.INPUT_NEEDED, id=id)
            case Cancelled(by=by, reason=reason):
                return AgentResponse(
                    reason or "",
                    AgentOutcome.CANCELLED,
                    error_info={"cancelled_by": by},
                    id=id,
                )

    def execute(
        self,
        goal: str | None = None,
        system_prompt: str = "",
    ) -> AgentResponse:
        # Positional or keyword, as on main: callers pass execute(goal, prompt).
        if not goal:
            return AgentResponse("No goal to pursue", AgentOutcome.FAILED)
        run = self._create_start_record(goal, system_prompt)
        response = self._traced_iter(run, resumed=False)
        return self.get_agent_response(response, run.id)

    def _next_model_call(self, run_ctx: RunContext) -> ModelCallPending | BudgetExceeded:
        """The next step is a model call, unless a budget is spent. On the last
        turn force the terminal tool and carry its notice as data; step adds
        the notice to the request, so derive changes nothing."""
        exceeded = self._budget_exceeded(run_ctx.usage, run_ctx.calls)
        if exceeded:
            return exceeded
        terminal = self.config.terminal_tool
        if terminal and self.config.max_turns - run_ctx.calls == 1:
            return ModelCallPending(run_ctx.context, Named(terminal.name), terminal.notice)
        return ModelCallPending(run_ctx.context, AUTO)

    def _budget_exceeded(self, usage: Usage, turns: int) -> BudgetExceeded | None:
        """Checked only before a model call: tool calls (the terminal tool
        included) and approvals always go ahead, so a last answer can finish."""
        budget = Budget(
            input_token_budget=self.config.input_token_budget,
            output_token_budget=self.config.output_token_budget,
        )
        input, output = budget.is_exhausted(usage)
        if input:
            return BudgetExceeded(
                reason=f"Input Token Budget - {budget.input_token_budget} Exhausted ",
                kind="INPUT_TOKENS",
            )
        if output:
            return BudgetExceeded(
                reason=f"Output Token Budget - {budget.output_token_budget} Exhausted ",
                kind="OUTPUT_TOKENS",
            )
        if budget.remaining_output_tokens(usage) < self.config.min_viable_call:
            return BudgetExceeded(
                reason=f"Remaining output tokens - {budget.remaining_output_tokens(usage)} not enough for a viable turn - need at least {self.config.min_viable_call}",
                kind="MINIMUM_VIABLE_TOKENS",
            )
        if turns >= self.config.max_turns:
            return BudgetExceeded(
                reason=f"Number of turns in the loop - {self.config.max_turns} exhausted",
                kind="TURNS",
            )
        return None

    def update_budget(self, usage: Usage, turn_usage: dict[str, int]) -> None:
        if "input_tokens" in turn_usage and "output_tokens" in turn_usage:
            usage.input_token_used += turn_usage["input_tokens"]
            usage.output_token_used += turn_usage["output_tokens"]

    def messages_sent(self, run: RunRecord, index: int) -> list[Sent]:
        """The messages the model call logged at `run.log[index]` was sent,
        rebuilt by deriving the log before it (context is derived, so it is
        not copied into the log), and checked against the call's hash."""
        started = run.log[index]
        if not isinstance(started, ModelCallStarted):
            raise AgentError(f"Line {index} of run {run.id} is not a model call")
        if started.messages is not None:
            return started.messages  # an older log that copied them
        state = self.derive(RunRecord(run.id, run.log[:index])).state
        if not isinstance(state, ModelCallPending):
            raise AgentError(f"The log before line {index} does not lead to a model call")
        messages: list[Sent] = list(state.context.messages)
        if state.notice:
            messages.append(self.to_message(state.notice))
        if context_hash(messages) != started.context_hash:
            raise AgentError(f"Rebuilt context for line {index} does not match what was sent")
        return messages

    def to_message(self, goal: str, role: Role = "user") -> Message:
        return Message(goal, "text", role)

    def add_tool_result(self, ctx: Context, result: ToolResult) -> None:
        # Results of one model turn share one ToolResults entry.
        if isinstance(ctx.messages[-1], ToolResults):
            ctx.messages[-1].results.append(result)
        else:
            ctx.add_item(ToolResults(results=[result]))

    def restored_terminal_result(self, result: ToolResult) -> ToolResult:
        """A terminal result read back from the log is a plain dict; validate
        it into the terminal envelope again, so a resumed run derives what the
        live run did. The resume hash check guarantees the same envelope."""
        terminal = self.registry.terminal_tool
        raw: object = result.raw
        if result.is_error or terminal is None or not isinstance(raw, dict):
            return result
        try:
            envelope = terminal.model.model_validate(raw)
        except ValidationError as error:
            raise AgentError(
                f"Terminal result {result.id} in the log does not match the terminal tool"
            ) from error
        return ToolResult(result.id, result.name, envelope, result.is_error)

    def denied_result(
        self, tool_call: ToolCall, approvers: list[str], comment: str | None
    ) -> ToolResult:
        message = (
            f"Approval denied by {', '.join(approvers)}" if approvers else "Approval denied"
        )
        if comment:
            message += f": {comment}"
        return ToolResult(tool_call.id, tool_call.name, message, is_error=True)

    def expired_result(self, tool_call: ToolCall, kind: str, limit_seconds: float) -> ToolResult:
        what = "approval" if kind == "approval" else "answer"
        message = (
            f"No {what} within {format_duration(limit_seconds)}: "
            f"the {'approval request' if kind == 'approval' else 'question'} expired"
        )
        return ToolResult(tool_call.id, tool_call.name, message, is_error=True)

    def update_finished_tool_call(
        self,
        pending_tool_calls: list[PendingToolCall],
        result: ToolResult,
        is_terminal: bool | None,
    ):
        for call in pending_tool_calls:
            if call.id == result.id:
                call.status = ToolCallPendingReason.finished
                if is_terminal:
                    call.is_terminal = is_terminal
                call.result = result

    def update_tool_call_status(
        self,
        tool_call: ToolCall,
        pending_tool_calls: list[PendingToolCall],
        status: ToolCallPendingReason,
    ):
        for call in pending_tool_calls:
            if call.id == tool_call.id:
                call.status = status

    def accumulate_log(self, run_log: RunRecord) -> RunContext:
        ctx = Context()
        calls = 0
        usage = Usage()
        pending_tool_calls: list[PendingToolCall] = []
        status = None
        result_txt = ""
        error_info: dict[str, object] | None = None
        cancelled: RunCancelled | None = None
        unresolved: WaitExpired | None = None
        for event in run_log.log:
            match event:
                case RunStarted(goal=g, system_prompt=system_prompt):
                    parts = [system_prompt.strip()]
                    if self.config.input_tool:
                        parts.append(self.config.input_tool.instruction)
                    if self.config.terminal_tool:
                        parts.append(self.config.terminal_tool.instruction)
                    full_system_prompt = "\n".join(part for part in parts if part)
                    if full_system_prompt:
                        ctx.add_item(
                            self.to_message(
                                full_system_prompt,
                                "system",
                            )
                        )
                    ctx.add_item(self.to_message(g))
                case ModelCallFinished(response=resp):
                    error_info = api_error_info(resp)
                    if error_info is None:
                        # A failed call produced no assistant turn.
                        ctx.add_item(AssistantTurn(resp.output))
                    calls += 1
                    self.update_budget(usage, resp.usage)
                    result_txt = resp.text or resp.stop_detail
                    pending_tool_calls = []
                    for call in resp.tool_calls:
                        pending_tool_calls.append(
                            PendingToolCall(
                                id=call.id,
                                status=ToolCallPendingReason.new,
                                tool_call=call,
                            )
                        )
                    status = resp.status
                case ToolCallFinished(result=res, is_terminal=is_terminal):
                    if is_terminal:
                        res = self.restored_terminal_result(res)
                    self.add_tool_result(ctx, res)
                    self.update_finished_tool_call(pending_tool_calls, res, is_terminal)
                case ApprovalRequestStarted(tool_call=tool_call):
                    self.update_tool_call_status(
                        tool_call,
                        pending_tool_calls,
                        ToolCallPendingReason.approval_request_started,
                    )
                case ApprovalRequestFinished(tool_call=tool_call):
                    self.update_tool_call_status(
                        tool_call,
                        pending_tool_calls,
                        ToolCallPendingReason.approval_requested,
                    )
                case ModelCallStarted():
                    status = None
                case ToolCallStarted(tool_call=tool_call):
                    self.update_tool_call_status(
                        tool_call, pending_tool_calls, ToolCallPendingReason.started
                    )
                case ApprovalGranted(tool_call=tool_call):
                    self.update_tool_call_status(
                        tool_call,
                        pending_tool_calls,
                        ToolCallPendingReason.approval_granted,
                    )
                    for pending in pending_tool_calls:
                        if pending.id == tool_call.id:
                            pending.approved = True
                case ApprovalDenied(tool_call=tool_call, approvers=approvers, comment=comment):
                    # The denial is the fact; the model is told through an
                    # error result for the call, and the run carries on.
                    denied = self.denied_result(tool_call, approvers, comment)
                    self.add_tool_result(ctx, denied)
                    self.update_finished_tool_call(pending_tool_calls, denied, None)
                case OutcomeResolved(tool_result=tool_result):
                    # A person supplied the result of an external tool call.
                    if tool_result:
                        self.add_tool_result(ctx, tool_result)
                        self.update_finished_tool_call(
                            pending_tool_calls, tool_result, None
                        )
                case ToolCallNotRun(tool_call=tool_call):
                    # A person stated the interrupted call did not act: it is
                    # new again, and an approval it had still holds.
                    self.update_tool_call_status(
                        tool_call, pending_tool_calls, ToolCallPendingReason.new
                    )

                case WaitExpired(tool_call=tool_call, waited_for="resolution") as lapse:
                    unresolved = unresolved or lapse
                case WaitExpired(tool_call=tool_call, waited_for=kind, limit_seconds=limit):
                    # Like a denial: the model is told, and the run carries on.
                    expired = self.expired_result(tool_call, kind, limit)
                    self.add_tool_result(ctx, expired)
                    self.update_finished_tool_call(pending_tool_calls, expired, None)
                case RunCancelled() as cancel:
                    # The first request counts; later ones change nothing.
                    cancelled = cancelled or cancel
                case Failure():
                    # Legacy event from older logs; nothing writes it now.
                    pass

                case _ as unknown:
                    assert_never(unknown)
        return RunContext(
            ctx,
            usage,
            calls,
            pending_tool_calls,
            status,
            result_txt,
            error_info=error_info,
            cancelled=cancelled,
            unresolved=unresolved,
        )

    def derive(self, run: RunRecord) -> RunContext:
        with telemetry.derive_timer(len(run.log)):
            run_ctx = self.accumulate_log(run)
            run_ctx.state = self._derive(run_ctx)
        return run_ctx

    def _derive(self, run_ctx: RunContext) -> State:
        if run_ctx.cancelled:
            # Before anything else: whatever the run was doing or waiting on.
            return Cancelled(run_ctx.cancelled.by, run_ctx.cancelled.reason)
        if run_ctx.unresolved:
            call = run_ctx.unresolved.tool_call
            return Failed(
                f"tool call {call.name} was interrupted and not resolved within "
                f"{format_duration(run_ctx.unresolved.limit_seconds)}",
                {"tool_call_id": call.id, "waited_for": "resolution"},
            )
        if not run_ctx.status:
            return self._next_model_call(run_ctx)
        if len(run_ctx.pending_tool_calls) > 0:
            pending_tool_calls = run_ctx.pending_tool_calls
            terminal = self.config.terminal_tool
            if (
                terminal
                and len(pending_tool_calls) > 1
                and any(p.tool_call.name == terminal.name for p in pending_tool_calls)
            ):
                # Decided before any of the calls runs.
                names = ", ".join(p.tool_call.name for p in pending_tool_calls)
                return Failed(
                    f"{terminal.name} was called alongside other tools ({names}); "
                    "the run stops without running them"
                )
            for index, tool_call in enumerate(pending_tool_calls):
                match tool_call.status:
                    case ToolCallPendingReason.new | ToolCallPendingReason.started:
                        name = tool_call.tool_call.name
                        if self.registry.is_external(name):
                            return AwaitingInput(tool_call.tool_call)
                        if self.registry.is_approval_required(name) and not tool_call.approved:
                            return ApprovalPending(tool_call.tool_call)
                        if tool_call.status == ToolCallPendingReason.new:
                            return ToolCallPending([tool_call.tool_call])
                        # Started and never finished: the process stopped mid-call.
                        if self.registry.is_tool_idempotent(name):
                            return ToolCallPending([tool_call.tool_call])
                        # It may or may not have run: a person supplies its
                        # result (OutcomeResolved) rather than running it twice.
                        return AwaitingResolution(tool_call.tool_call)
                    case ToolCallPendingReason.approval_request_started:
                        return ApprovalPending(tool_call.tool_call)
                    case ToolCallPendingReason.approval_requested:
                        return AwaitingApproval(tool_call.tool_call)
                    case ToolCallPendingReason.approval_granted:
                        return ToolCallPending([tool_call.tool_call])
                    case ToolCallPendingReason.finished:
                        if tool_call.is_terminal:
                            if tool_call.result and not tool_call.result.is_error:
                                answer = tool_call.result.model
                                if answer:
                                    if answer.outcome == "completed":
                                        return Done(raw=answer.payload)
                                    if answer.outcome == "needs_input":
                                        return InputNeeded(answer.reason or "")
                                    return Failed(answer.reason or "")

                        if index == len(pending_tool_calls) - 1:
                            return self._next_model_call(run_ctx)
                        continue

                    case _ as unknown:
                        assert_never(unknown)
        else:
            match run_ctx.status:
                case StopReason.DONE:
                    terminal = self.config.terminal_tool
                    if terminal:
                        # With a terminal tool, a run completes only through it
                        # (a typed answer); a text reply did not do that.
                        return Failed(
                            f"replied with text instead of calling `{terminal.name}`",
                            {"text": run_ctx.result_txt},
                        )
                    return Done(raw=run_ctx.result_txt)
                case StopReason.ERROR:
                    return Failed(run_ctx.result_txt or "Unknown Error", run_ctx.error_info)
                case StopReason.EMPTY:
                    return Failed("Empty Response")
                case StopReason.REFUSAL:
                    return Refused(run_ctx.result_txt or "")
                case StopReason.FILTERED | StopReason.TRUNCATED:
                    return Failed(run_ctx.result_txt or "Unknown Error")
                case StopReason.TOOL_CALLS:
                    return Failed("Empty Tool Calls from Model")
                case _ as unknown:
                    assert_never(unknown)
        return Failed("Unknown Error - could not derive state")

    def step(self, state: State) -> list[Action]:
        match state:
            case ModelCallPending(context=cxt, tool_choice=tool_choice, notice=notice):
                if notice:
                    # derive decided the last turn; the notice goes into this
                    # request only (a copy), never into the derived context.
                    cxt = Context([*cxt.messages, self.to_message(notice)])
                request = ModelRequest(
                    context=cxt,
                    tools=self.registry.get_tools(),
                    max_tokens=self.config.max_output_tokens_per_call,
                    tool_choice=tool_choice,
                    notice=notice,
                )
                action = CallModelAction(
                    type=ActionType.CallModel, request=request, model=self.model
                )
                return [action]
            case ToolCallPending(calls=calls):
                return [
                    RunToolAction(
                        tool_call=c,
                        registry=self.registry,
                        terminal_tool=self.config.terminal_tool,
                    )
                    for c in calls
                ]
            case ApprovalPending(tool_call=tool_call):
                return [
                    RequestApprovalAction(tool_call=tool_call, registry=self.registry)
                ]

            case (
                Done()
                | Failed()
                | Refused()
                | BudgetExceeded()
                | InputNeeded()
                | Cancelled()
                | AwaitingApproval()
                | AwaitingInput()
                | AwaitingResolution() as terminal
            ):
                raise RunError(
                    "Invalid state to derive actions", action=terminal, error_info={}
                )
            case _ as unknown:
                assert_never(unknown)

    def iter(self, run: RunRecord) -> Terminal:
        # derive decides everything (budgets included); step maps, the
        # driver executes.
        while True:
            state = self.derive(run).state
            logger.debug("derived %s", type(state).__name__)
            if isinstance(state, Terminal):
                # Finished events are appended unconditionally, so a fact
                # another process added mid-step (a cancel) may be missing
                # from this copy: end only on the log as it now stands.
                fresh = self.event_repo.get_run_record(run.id)
                if len(fresh.log) == len(run.log):
                    return state
                run.log[:], run.entries[:] = fresh.log, fresh.entries
                logger.info("run changed during the last step; derived again")
                continue
            assert state is not None
            for action in self.step(state):
                try:
                    self.driver.execute(action, run=run)
                except AppendConflict:
                    # Someone appended since this run was read: reload and
                    # derive again (in place, so callers see the fresh log).
                    fresh = self.event_repo.get_run_record(run.id)
                    run.log[:], run.entries[:] = fresh.log, fresh.entries
                    logger.info("run changed while running; derived again")
                    break
                except RunError as error:
                    return Failed(str(error), error_info=error.error_info)


class Driver:
    handlers: Mapping[type[Action], Handler[Action]]

    def __init__(
        self, handlers: Mapping[type[Action], Handler[Action]], repo: EventRepository
    ):
        # TODO Find if all actions have handlers
        self.handlers = handlers
        self.event_repo = repo or FileEventRepository()

    def log(self, event: Event, run: RunRecord, check: bool = True) -> None:
        self.event_repo.save_event(event, run, check)

    def execute(self, action: Action, run: RunRecord):
        # based on action execute a model call or a tool call or request approval etc
        with telemetry.action_span(action, run.id) as observed:
            # Only if the log is still what the action was derived from;
            # AppendConflict before anything has run.
            self.log(action.started(), run)
            self.handlers[type(action)].handle(action)
            finished = action.finished()
            observed.finish(finished)
            # The work happened: record it whatever else landed meanwhile.
            self.log(finished, run, check=False)
