"""Tracing and metrics for the agent loop, on the OpenTelemetry API only.

The library never configures the SDK. With no tracer or meter provider
installed, every span and measurement here is a no-op; an application turns
them on by installing providers and exporters before running agents
(docs/telemetry.md).

Spans
- `agent.run`: one per call to Agent.execute or Agent.resume. A run that
  stops for approval and is resumed later produces one `agent.run` span per
  process segment, tied together by `agent.run.id`, not one long trace.
- one child span per action: `chat <model>`, `execute_tool <tool>`,
  `request_approval <tool>`.

Metrics carry no run id (one series per run would be unbounded); spans and
logs do. Model and tool names follow the OpenTelemetry GenAI conventions
(`gen_ai.*`); run-level names use `agent.*`.
"""

import json
import time
from collections.abc import Generator
from contextlib import contextmanager

from opentelemetry import metrics, trace
from opentelemetry.trace import Span, Status, StatusCode
from opentelemetry.util.types import AttributeValue

from .events import (
    Action,
    CallModelAction,
    Event,
    ModelCallFinished,
    RequestApprovalAction,
    RunToolAction,
)
from .logs import capture_content, get_logger, run_context, set_capture_content
from .state import BudgetExceeded, Cancelled, Done, Failed, InputNeeded, Refused, State
from .types import Named, api_error_info

tracer = trace.get_tracer("tether")
meter = metrics.get_meter("tether")
logger = get_logger(__name__)

RUN_ID = "agent.run.id"
RUN_RESUMED = "agent.run.resumed"
RUN_STATE = "agent.run.state"
RUN_REASON = "agent.run.reason"
RUN_BUDGET_KIND = "agent.run.budget_kind"

token_usage = meter.create_histogram(
    "gen_ai.client.token.usage", unit="{token}", description="Tokens per model call"
)
operation_duration = meter.create_histogram(
    "gen_ai.client.operation.duration", unit="s", description="Model call duration"
)
tool_duration = meter.create_histogram(
    "agent.tool.duration", unit="s", description="Tool call duration"
)
runs = meter.create_counter(
    "agent.runs", unit="{run}", description="Run segments ended, by state"
)
run_turns = meter.create_histogram(
    "agent.run.turns", unit="{turn}", description="Model calls in the run so far"
)
approval_decisions = meter.create_counter(
    "agent.approval.decisions", unit="{decision}", description="Approval answers"
)
approval_wait = meter.create_histogram(
    "agent.approval.wait_time", unit="s", description="Approval request to answer"
)
derive_duration = meter.create_histogram(
    "agent.derive.duration", unit="s", description="Time to derive the state"
)
log_events = meter.create_histogram(
    "agent.log.events", unit="{event}", description="Events replayed per derive"
)
worker_resumed = meter.create_counter(
    "agent.worker.resumed", unit="{run}", description="Runs the worker resumed"
)
worker_lock_busy = meter.create_counter(
    "agent.worker.lock_busy",
    unit="{run}",
    description="Runs a worker skipped because another process holds the run's lease",
)


def configure(*, capture_content: bool = False) -> None:
    """Opt in to prompts, tool arguments and results in logs and spans."""
    set_capture_content(capture_content)


# --- runs --------------------------------------------------------------------


@contextmanager
def run_span(run_id: str, resumed: bool) -> Generator[Span]:
    with run_context(run_id):
        with tracer.start_as_current_span(
            "agent.run", attributes={RUN_ID: run_id, RUN_RESUMED: resumed}
        ) as span:
            logger.info("run %s", "resumed" if resumed else "started")
            yield span


def record_run_end(span: Span, state: State, log: list[Event]) -> None:
    state_name = type(state).__name__
    span.set_attribute(RUN_STATE, state_name)
    attributes: dict[str, AttributeValue] = {RUN_STATE: state_name}
    match state:
        case Failed(reason=reason):
            span.set_attribute(RUN_REASON, reason)
            span.set_status(Status(StatusCode.ERROR, reason))
            logger.error("run ended: Failed (%s)", reason)
        case Refused(reason=reason):
            span.set_attribute(RUN_REASON, reason)
            logger.info("run ended: Refused")
        case BudgetExceeded(reason=reason, kind=kind):
            span.set_attribute(RUN_REASON, reason)
            span.set_attribute(RUN_BUDGET_KIND, kind)
            attributes[RUN_BUDGET_KIND] = kind
            logger.warning("run ended: budget exceeded (%s)", kind)
        case Done():
            logger.info("run ended: Done")
        case InputNeeded():
            logger.info("run ended: input needed")
        case Cancelled(reason=reason):
            if reason:
                span.set_attribute(RUN_REASON, reason)
            logger.info("run ended: cancelled")
        case _:
            # Suspended (awaiting approval, input or resolution): continues later.
            logger.info("run suspended: %s", state_name)
    runs.add(1, attributes)
    run_turns.record(sum(isinstance(e, ModelCallFinished) for e in log), {RUN_STATE: state_name})


@contextmanager
def derive_timer(events: int) -> Generator[None]:
    started = time.perf_counter()
    yield
    derive_duration.record(time.perf_counter() - started)
    log_events.record(events)


# --- actions -----------------------------------------------------------------


class ActionTelemetry:
    """Span, metrics and debug log for one action. The Driver calls `finish`
    with the finished event; leaving the block records the duration, also
    when the handler raised."""

    def __init__(self, action: Action, name: str, span: Span) -> None:
        self.action = action
        self.name = name
        self.span = span
        self.started = time.perf_counter()
        self.finished: Event | None = None

    def finish(self, finished: Event) -> None:
        self.finished = finished
        _record_action_attributes(self.span, self.action, finished)
        logger.debug("%s finished: %s", self.name, finished.event_name)

    def close(self, error: BaseException | None) -> None:
        _record_action_metrics(self.action, time.perf_counter() - self.started, error)


@contextmanager
def action_span(action: Action, run_id: str) -> Generator[ActionTelemetry]:
    name, attributes = _describe(action)
    attributes[RUN_ID] = run_id
    with tracer.start_as_current_span(name, attributes=attributes) as span:
        observed = ActionTelemetry(action, name, span)
        logger.debug("%s started", name)
        try:
            yield observed
        except BaseException as error:
            observed.close(error)
            raise
        observed.close(None)


def _record_action_attributes(span: Span, action: Action, finished: Event) -> None:
    match action:
        case CallModelAction(result=result) if result:
            usage = result.usage or {}
            if "input_tokens" in usage:
                span.set_attribute("gen_ai.usage.input_tokens", usage["input_tokens"])
            if "output_tokens" in usage:
                span.set_attribute("gen_ai.usage.output_tokens", usage["output_tokens"])
            span.set_attribute("gen_ai.response.finish_reasons", [result.status.name])
            span.set_attribute("agent.model.tool_calls", len(result.tool_calls))
            failure = api_error_info(result)
            if failure:
                # Recorded as a result, not raised: mark the span here.
                span.set_attribute("error.type", str(failure["error_type"]))
                span.set_status(Status(StatusCode.ERROR, result.text or ""))
            if capture_content() and result.text:
                span.set_attribute("agent.model.output_text", result.text)
        case RunToolAction(tool_call=call, result=result) if result:
            span.set_attribute("agent.tool.is_error", result.is_error)
            if result.is_error:
                span.set_attribute("error.type", "tool_error")
                span.set_status(Status(StatusCode.ERROR, str(result.raw)))
                logger.warning("tool %s returned an error", call.name)
            if capture_content():
                span.set_attribute("gen_ai.tool.call.arguments", json.dumps(call.arguments))
                span.set_attribute("gen_ai.tool.call.result", result.text)
                logger.debug(
                    "tool %s arguments=%s result=%s",
                    call.name,
                    json.dumps(call.arguments),
                    result.text,
                )
        case RequestApprovalAction(approvers=approvers) if approvers:
            span.set_attribute("agent.approval.approvers", approvers)
        case _:
            pass


def _record_action_metrics(
    action: Action, duration: float, error: BaseException | None
) -> None:
    # Handlers wrap provider errors (e.g. ApiError in RunError); report the cause.
    cause = (error.__cause__ or error) if error else None
    error_type = type(cause).__name__ if cause else None
    match action:
        case CallModelAction(model=model, result=result):
            attributes: dict[str, AttributeValue] = {
                "gen_ai.operation.name": "chat",
                "gen_ai.request.model": _model_name(model),
            }
            if result:
                attributes["gen_ai.response.finish_reasons"] = [result.status.name]
                failure = api_error_info(result)
                if failure:
                    error_type = str(failure["error_type"])
                usage = result.usage or {}
                for kind in ("input", "output"):
                    if f"{kind}_tokens" in usage:
                        token_usage.record(
                            usage[f"{kind}_tokens"], {**attributes, "gen_ai.token.type": kind}
                        )
            if error_type:
                attributes["error.type"] = error_type
            operation_duration.record(duration, attributes)
        case RunToolAction(tool_call=call, result=result):
            attributes = {"gen_ai.tool.name": call.name}
            if error_type:
                attributes["error.type"] = error_type
            elif result and result.is_error:
                attributes["error.type"] = "tool_error"
            tool_duration.record(duration, attributes)
        case _:
            pass


def _model_name(model: object) -> str:
    config = getattr(model, "config", None)
    return getattr(config, "model", None) or type(model).__name__


def _describe(action: Action) -> tuple[str, dict[str, AttributeValue]]:
    match action:
        case CallModelAction(request=request, model=model):
            model_name = _model_name(model)
            choice = request.tool_choice
            return f"chat {model_name}", {
                "gen_ai.operation.name": "chat",
                "gen_ai.request.model": model_name,
                "gen_ai.request.max_tokens": request.max_tokens,
                "agent.request.tool_choice": choice.name
                if isinstance(choice, Named)
                else "auto",
                "agent.request.tools": len(request.tools),
            }
        case RunToolAction(tool_call=call):
            return f"execute_tool {call.name}", {
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": call.name,
                "gen_ai.tool.call.id": call.id,
            }
        case RequestApprovalAction(tool_call=call):
            return f"request_approval {call.name}", {
                "gen_ai.tool.name": call.name,
                "gen_ai.tool.call.id": call.id,
            }
        case _:
            return type(action).__name__, {}


# --- approvals and the worker -------------------------------------------------


def record_approval_decision(decision: str, waited_seconds: float | None) -> None:
    approval_decisions.add(1, {"agent.approval.decision": decision})
    if waited_seconds is not None:
        approval_wait.record(waited_seconds, {"agent.approval.decision": decision})


def record_worker_resumed() -> None:
    worker_resumed.add(1)


def record_worker_lock_busy() -> None:
    worker_lock_busy.add(1)
