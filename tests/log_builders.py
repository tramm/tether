"""Hand-built run logs for testing derivation without a model or handlers.

Each helper returns the events one action appends, so a log reads like the
run it describes:

    make_run(
        run_started(),
        *model_call(make_tool_call_result(call)),
        *tool_call(call),
    )
"""

from pathlib import Path
from typing import Any

from builders import make_tool_call_result

from tether.event_repo import FileEventRepository, RunRecord
from tether.events import (
    ApprovalGranted,
    ApprovalRequestFinished,
    ApprovalRequestStarted,
    Event,
    ModelCallFinished,
    ModelCallStarted,
    RunStarted,
    ToolCallFinished,
    ToolCallStarted,
)
from tether.tool_registry import ToolCall, ToolResult
from tether.types import Result

APPROVER = "default"


def run_started(goal: str = "Goal", system_prompt: str = "") -> RunStarted:
    return RunStarted(
        goal=goal, system_prompt=system_prompt, config_hash="", registry_hash=""
    )


def model_call(result: Result) -> list[Event]:
    return [ModelCallStarted(), ModelCallFinished(response=result)]


def messages_sent(agent, path: Path, run_id: str, call: int = -1):
    """What the agent's model call number `call` of the run was sent,
    rebuilt from the log (the log keeps a hash, not the messages)."""
    run = FileEventRepository(str(path)).get_run_record(run_id)
    starts = [i for i, event in enumerate(run.log) if isinstance(event, ModelCallStarted)]
    return agent.messages_sent(run, starts[call])


def model_call_with_tools(*calls: ToolCall) -> list[Event]:
    return model_call(make_tool_call_result(*calls))


def tool_finished(
    call: ToolCall, raw: Any = "ok", is_error: bool = False, is_terminal: bool = False
) -> ToolCallFinished:
    return ToolCallFinished(
        result=ToolResult(call.id, call.name, raw, is_error), is_terminal=is_terminal
    )


def tool_call(
    call: ToolCall, raw: Any = "ok", is_error: bool = False, is_terminal: bool = False
) -> list[Event]:
    return [
        ToolCallStarted(tool_call=call),
        tool_finished(call, raw, is_error, is_terminal),
    ]


def approval_requested(call: ToolCall) -> list[Event]:
    return [
        ApprovalRequestStarted(tool_call=call),
        ApprovalRequestFinished(tool_call=call, approvers=[APPROVER]),
    ]


def approval_granted(call: ToolCall) -> ApprovalGranted:
    return ApprovalGranted(tool_call=call, approvers=[APPROVER])


def make_run(*events: Event, id: str = "run") -> RunRecord:
    return RunRecord(id, list(events))


def write_run(path: Path, events: list[Event], id: str = "1.0_test") -> str:
    """Write events as a run log file; returns the run id."""
    repo = FileEventRepository(str(path))
    for event in events:
        repo.save_event_with_run_id(event, id)
    return id


def events_of(path: Path, run_id: str) -> list[Event]:
    return FileEventRepository(str(path)).restore(run_id)


def names_of(path: Path, run_id: str) -> list[str]:
    return [event.event_name for event in events_of(path, run_id)]
