"""AgentApp: an application's named agents and the one repository they share.

The class is library code; an instance is application code, built once in
the application's own module. The worker, the HTTP API and any CLI take that
instance and build nothing themselves (docs/state_machine.md, section 11.6).

    app = AgentApp(agents=[contract_agent], repo=FileEventRepository("./runs"))
    app.execute("contract_extraction", goal="...")
    app.resume(run_id)   # the agent that started the run, by RunStarted.agent_name
"""

import importlib
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Literal, NamedTuple, assert_never

from pydantic import BaseModel

from .agent import Agent
from .approval_service import ApprovalResult, ApprovalService, ApproveAction
from .errors import AgentError, AppendConflict, RepositoryError
from .event_repo import EventRepository
from .events import (
    ApprovalRequestFinished,
    Event,
    ModelCallStarted,
    OutcomeResolved,
    RunCancelled,
    RunStarted,
    Sent,
    ToolCallNotRun,
    WaitExpired,
    WaitKind,
)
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
    ToolCallPending,
)
from .tool_registry import ToolCall, ToolResult
from .types import AgentResponse


class LogLine(BaseModel):
    seq: int | None
    at: datetime | None
    event: str


StateKind = Literal["active", "suspended", "final"]


class RunStatus(BaseModel):
    """A run's derived state and a summary of its log (GET /runs/{id})."""

    run_id: str
    agent_name: str | None
    # The derived state's name, e.g. "AwaitingApproval"; None when no agent
    # of this app can derive it (no or unknown agent name).
    state: str | None
    kind: StateKind | None
    detail: dict[str, object]
    log: list[LogLine]


def describe_state(state: State) -> tuple[StateKind, dict[str, object]]:
    """The state's kind and the details worth showing for it."""
    match state:
        case Done(raw=raw):
            return "final", {"result": raw}
        case Failed(reason=reason) | Refused(reason=reason):
            return "final", {"reason": reason}
        case BudgetExceeded(reason=reason, kind=kind):
            return "final", {"reason": reason, "budget": kind}
        case InputNeeded(question=question):
            return "final", {"question": question}
        case Cancelled(by=by, reason=reason):
            return "final", {"cancelled_by": by, "reason": reason}
        case AwaitingApproval(tool_call=call) | AwaitingInput(tool_call=call) | AwaitingResolution(
            tool_call=call
        ):
            return "suspended", {"tool_call": asdict(call)}
        case ApprovalPending(tool_call=call):
            return "active", {"tool_call": asdict(call)}
        case ToolCallPending(calls=calls):
            return "active", {"tool_calls": [asdict(call) for call in calls]}
        case ModelCallPending():
            return "active", {}
        case _ as unknown:
            assert_never(unknown)


class ResolutionResult(StrEnum):
    """What provide_tool_result did. Only RESOLVED appends an event."""

    RESOLVED = "resolved"
    UNKNOWN_RUN = "unknown_run"
    NOT_WAITING = "not_waiting"
    WRONG_REQUEST = "wrong_request"


class CancelResult(StrEnum):
    """What cancel did. Only CANCELLED appends an event."""

    CANCELLED = "cancelled"
    UNKNOWN_RUN = "unknown_run"
    ALREADY_FINISHED = "already_finished"
    # The run kept changing under every attempt; asking again is safe.
    CONFLICT = "conflict"


CANCEL_ATTEMPTS = 3


@dataclass(frozen=True)
class WaitLimits:
    """How long a run may wait on a person before the worker expires the
    request (None: wait forever). Application policy, read when the worker
    runs; not part of an agent's hashed config, so changing a limit never
    stops a waiting run from resuming. Measured from the run's last log line,
    which is when it started waiting."""

    approval: timedelta | None = None
    input: timedelta | None = None
    resolution: timedelta | None = None

    def for_kind(self, kind: WaitKind) -> timedelta | None:
        return {"approval": self.approval, "input": self.input, "resolution": self.resolution}[kind]


WaitingFor = Literal["input", "resolution"]


class WaitingCall(NamedTuple):
    """A run suspended until a person supplies a tool result."""

    run_id: str
    tool_call: ToolCall
    waiting_for: WaitingFor


def _wait_of(state: object) -> tuple[WaitKind, ToolCall] | None:
    """What a suspended run waits on a person for, and the call."""
    match state:
        case AwaitingApproval(tool_call=call):
            return "approval", call
        case _:
            return _waiting_for(state)


def _waiting_for(state: object) -> tuple[WaitingFor, ToolCall] | None:
    """Both suspensions are answered with a tool result (OutcomeResolved)."""
    match state:
        case AwaitingInput(tool_call=call):
            return "input", call
        case AwaitingResolution(tool_call=call):
            return "resolution", call
        case _:
            return None


class AgentApp:
    def __init__(
        self,
        agents: Iterable[Agent],
        repo: EventRepository,
        wait_limits: WaitLimits | None = None,
    ) -> None:
        self.repo = repo
        self.wait_limits = wait_limits or WaitLimits()
        self.agents: dict[str, Agent] = {}
        for agent in agents:
            if not agent.name:
                raise AgentError("An agent in an AgentApp needs a name")
            if agent.name in self.agents:
                raise AgentError(f"Duplicate agent name - {agent.name}")
            agent.use_repository(repo)
            self.agents[agent.name] = agent

    def agent(self, name: str) -> Agent:
        if name not in self.agents:
            raise AgentError(f"Unknown agent - {name}")
        return self.agents[name]

    def execute(self, name: str, *, goal: str, system_prompt: str = "") -> AgentResponse:
        return self.agent(name).execute(goal=goal, system_prompt=system_prompt)

    def agent_for_run(self, run_id: str) -> Agent:
        """The agent that started the run, from its RunStarted."""
        first = self.repo.restore(run_id)[0]
        if not isinstance(first, RunStarted):
            raise AgentError(f"Run {run_id} does not start with RunStarted")
        if first.agent_name is None:
            raise AgentError(
                f"Run {run_id} has no agent name; resume it with Agent.resume"
            )
        return self.agent(first.agent_name)

    def resume(self, run_id: str) -> AgentResponse:
        agent = self.agent_for_run(run_id)
        state = agent.resume(run_id)
        return agent.get_agent_response(state, run_id)

    def run_status(self, run_id: str) -> RunStatus:
        """The run's derived state and log summary, finished runs included.
        Raises RepositoryError for an unknown run."""
        run = self.repo.get_run_record(run_id)
        first = run.log[0] if run.log else None
        agent_name = first.agent_name if isinstance(first, RunStarted) else None
        log = [LogLine(seq=e.seq, at=e.at, event=e.event.event_name) for e in run.entries]
        if agent_name not in self.agents:
            reason = "run has no agent name" if agent_name is None else "agent not in this app"
            return RunStatus(
                run_id=run_id,
                agent_name=agent_name,
                state=None,
                kind=None,
                detail={"reason": reason},
                log=log,
            )
        state = self.agents[agent_name].derive(run).state
        assert state is not None
        kind, detail = describe_state(state)
        return RunStatus(
            run_id=run_id,
            agent_name=agent_name,
            state=type(state).__name__,
            kind=kind,
            detail=detail,
            log=log,
        )

    def waiting_on(self, run_id: str) -> ToolCall | None:
        """The tool call the run is suspended on for a person's result, if
        any: an external tool's input, or an interrupted call to resolve."""
        agent = self.agent_for_run(run_id)
        waiting = _waiting_for(agent.derive(self.repo.get_run_record(run_id)).state)
        return waiting[1] if waiting else None

    def waiting_for_input(self) -> list[WaitingCall]:
        """Every run of these agents suspended until a person supplies a
        tool result, with what it waits for ("input" or "resolution")."""
        waiting: list[WaitingCall] = []
        for run in self.repo.get_running_logs():
            first = run.log[0] if run.log else None
            if not isinstance(first, RunStarted) or first.agent_name not in self.agents:
                continue
            agent = self.agent_for_run(run.id)
            found = _waiting_for(agent.derive(run).state)
            if found:
                waiting.append(WaitingCall(run.id, found[1], found[0]))
        return waiting

    def expire_waiting(self, now: datetime | None = None) -> list[str]:
        """Record WaitExpired for every run of these agents that has waited
        on a person longer than its limit; returns their ids. Appended only on
        the log the decision was made from, so an answer (or a cancel) that
        lands first wins."""
        now = now or datetime.now(UTC)
        expired: list[str] = []
        for run in self.repo.get_running_logs():
            first = run.log[0] if run.log else None
            if not isinstance(first, RunStarted) or first.agent_name not in self.agents:
                continue
            waiting = _wait_of(self.agents[first.agent_name].derive(run).state)
            if waiting is None:
                continue
            kind, call = waiting
            limit = self.wait_limits.for_kind(kind)
            since = run.entries[-1].at if run.entries else None
            if limit is None or since is None or now - since < limit:
                continue
            try:
                self.repo.save_event_with_run_id(
                    WaitExpired(
                        tool_call=call, waited_for=kind, limit_seconds=limit.total_seconds()
                    ),
                    run.id,
                    expected_seq=len(run.log),
                )
            except AppendConflict:
                continue  # answered or cancelled meanwhile
            expired.append(run.id)
        return expired

    def messages_sent(self, run_id: str, call: int = -1) -> list[Sent]:
        """What the run's model call number `call` (0-based; -1 the last)
        was sent, rebuilt from the log and checked against its hash."""
        run = self.repo.get_run_record(run_id)
        starts = [i for i, event in enumerate(run.log) if isinstance(event, ModelCallStarted)]
        return self.agent_for_run(run_id).messages_sent(run, starts[call])

    def approve(
        self, run_id: str, by: str, comment: str = "", *, approved: bool = True
    ) -> ApprovalResult:
        """Answer the approval request the run is waiting on, as `by`, one of the
        approvers the request named; `approved=False` denies it, and the model is
        told. The rules are ApprovalService's: the answer is recorded only if the
        run is still waiting on that request (a second answer is refused). Resume
        the run afterwards (`resume`, or the worker)."""
        try:
            last = self.repo.restore(run_id)[-1]
        except RepositoryError:
            return ApprovalResult.UNKNOWN_RUN
        call_id = last.tool_call.id if isinstance(last, ApprovalRequestFinished) else ""
        return ApprovalService(self.repo).approve_action(
            ApproveAction(comment, approved=approved, id=run_id, approver=by, tool_call_id=call_id)
        )

    def cancel(self, run_id: str, by: str, reason: str | None = None) -> CancelResult:
        """Record a person's request to stop the run (a RunCancelled fact).
        A suspended run ends as Cancelled when next derived (the worker files
        it); a run in progress finishes its current step and stops before the
        next one. A run already in a final state is left as it is."""
        for _ in range(CANCEL_ATTEMPTS):
            try:
                agent = self.agent_for_run(run_id)
                run = self.repo.get_run_record(run_id)
            except (AgentError, RepositoryError):
                return CancelResult.UNKNOWN_RUN
            state = agent.derive(run).state
            if state is not None and describe_state(state)[0] == "final":
                return CancelResult.ALREADY_FINISHED
            try:
                # Only on the log the decision was made from.
                self.repo.save_event_with_run_id(
                    RunCancelled(by=by, reason=reason), run_id, expected_seq=len(run.log)
                )
            except AppendConflict:
                continue  # the run moved on: decide again on the fresh log
            return CancelResult.CANCELLED
        return CancelResult.CONFLICT

    def provide_tool_result(
        self,
        run_id: str,
        tool_call_id: str,
        result: str,
        provided_by: str,
        *,
        is_error: bool = False,
    ) -> ResolutionResult:
        """Record a person's result for the external call the run waits on
        (an OutcomeResolved fact); the run continues when resumed.
        `is_error` records that the person reports a failure, for example an
        interrupted tool that did not act; the model gets the text either way."""
        return self._resolve(
            run_id,
            tool_call_id,
            ("input", "resolution"),
            lambda call: OutcomeResolved(
                tool_result=ToolResult(call.id, call.name, result, is_error=is_error),
                approver=provided_by,
            ),
        )

    def resolve_not_run(
        self, run_id: str, tool_call_id: str, stated_by: str, comment: str | None = None
    ) -> ResolutionResult:
        """Record a person's statement that the interrupted call the run waits
        on did not act (a ToolCallNotRun fact). When resumed, the same call runs
        again, still approved: no model call, no new approval. Only for a run
        awaiting a resolution, not for an input wait."""
        return self._resolve(
            run_id,
            tool_call_id,
            ("resolution",),
            lambda call: ToolCallNotRun(tool_call=call, stated_by=stated_by, comment=comment),
        )

    def _resolve(
        self,
        run_id: str,
        tool_call_id: str,
        kinds: tuple[WaitingFor, ...],
        fact: Callable[[ToolCall], Event],
    ) -> ResolutionResult:
        """Append the fact a person's answer makes, if the run waits on that
        call with one of `kinds`; otherwise append nothing and say why."""
        try:
            agent = self.agent_for_run(run_id)
            run = self.repo.get_run_record(run_id)
        except (AgentError, RepositoryError):
            return ResolutionResult.UNKNOWN_RUN
        waiting = _waiting_for(agent.derive(run).state)
        if waiting is None or waiting[0] not in kinds:
            return ResolutionResult.NOT_WAITING
        call = waiting[1]
        if call.id != tool_call_id:
            return ResolutionResult.WRONG_REQUEST
        try:
            # Only if nothing landed since the read the state was derived from.
            self.repo.save_event_with_run_id(fact(call), run_id, expected_seq=len(run.log))
        except AppendConflict:
            return ResolutionResult.NOT_WAITING
        return ResolutionResult.RESOLVED


def load_app(spec: str) -> AgentApp:
    """Load an AgentApp from "package.module:attribute", as uvicorn loads an
    app. The attribute is an AgentApp, or a function that builds one (so
    importing the module creates no clients)."""
    module_name, _, attribute = spec.partition(":")
    if not module_name or not attribute:
        raise AgentError(f"Expected 'module:attribute', got {spec!r}")
    target: object = getattr(importlib.import_module(module_name), attribute)
    if not isinstance(target, AgentApp) and callable(target):
        factory: Callable[[], object] = target
        target = factory()
    if not isinstance(target, AgentApp):
        raise AgentError(f"{spec} is not an AgentApp or a function returning one")
    return target
