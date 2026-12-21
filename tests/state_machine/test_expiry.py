"""Expiring requests nobody answers: the worker records WaitExpired once a
run has waited longer than the app's limit for that kind of wait.

An expired approval or question becomes an error result for the call and the
run continues; an expired resolution ends the run as Failed.
"""

from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from builders import (
    make_agent,
    make_agent_config,
    make_done_result,
    make_registry,
    make_registry_with_toolset,
    make_result_only_client,
    make_tool_call,
    make_tool_call_result,
    make_toolset_with_approval_and_idempotency,
)
from log_builders import (
    approval_requested,
    events_of,
    make_run,
    model_call_with_tools,
    names_of,
    run_started,
    write_run,
)
from tools import add_tool, get_weather

from tether import AgentApp, InputToolConfig, event_worker
from tether.agent import format_duration
from tether.app import CancelResult, ResolutionResult, WaitLimits
from tether.approval_service import ApprovalResult, ApprovalService, ApproveAction
from tether.event_repo import FileEventRepository
from tether.events import RunStarted, ToolCallStarted, WaitExpired
from tether.state import Failed, ModelCallPending
from tether.types import AgentOutcome

HOUR = timedelta(hours=1)


def weather_call():
    return make_tool_call(name="get_weather", arguments={"city": "Chennai"})


def ask_call():
    return make_tool_call(name="ask_user", arguments={"question": "Which city?"})


def gated_agent(*results):
    registry = make_registry_with_toolset(
        make_toolset_with_approval_and_idempotency(
            tools=[get_weather], approval_required=True, is_idempotent=True
        )
    )
    return make_agent(
        name="weather",
        registry=registry,
        client=make_result_only_client(list(results)),
        config=make_agent_config(),
    )


def asking_agent(*results):
    return make_agent(
        name="asker",
        registry=make_registry([add_tool]),
        client=make_result_only_client(list(results)),
        config=replace(make_agent_config(), input_tool=InputToolConfig()),
    )


def risky_agent(*results):
    """get_weather is not idempotent: interrupted, it waits for resolution."""
    registry = make_registry_with_toolset(
        make_toolset_with_approval_and_idempotency(tools=[get_weather], is_idempotent=False)
    )
    return make_agent(
        name="risky",
        registry=registry,
        client=make_result_only_client(list(results)),
        config=make_agent_config(),
    )


def app_of(run_dir: Path, agent, limits: WaitLimits | None = None) -> AgentApp:
    return AgentApp(agents=[agent], repo=FileEventRepository(str(run_dir)), wait_limits=limits)


def waited_since(run_dir: Path, run_id: str) -> datetime:
    at = FileEventRepository(str(run_dir)).get_run_record(run_id).entries[-1].at
    assert at is not None
    return at


def approval_run(run_dir: Path, call=None) -> str:
    call = call or weather_call()
    response = app_of(run_dir, gated_agent(make_tool_call_result(call))).execute(
        "weather", goal="Goal"
    )
    assert response.outcome == AgentOutcome.WAITING
    return response.id


def question_run(run_dir: Path, call=None) -> str:
    call = call or ask_call()
    response = app_of(run_dir, asking_agent(make_tool_call_result(call))).execute(
        "asker", goal="Goal"
    )
    assert response.outcome == AgentOutcome.WAITING
    return response.id


def interrupted_run(run_dir: Path) -> str:
    """A run of risky_agent whose log stops after ToolCallStarted."""
    probe = risky_agent(make_done_result())
    first = probe.event_repo.restore(probe.execute(goal="Goal").id)[0]
    assert isinstance(first, RunStarted)
    call = weather_call()
    return write_run(
        run_dir, [first, *model_call_with_tools(call), ToolCallStarted(tool_call=call)]
    )


# --- derive -------------------------------------------------------------------


def test_expired_approval_tells_the_model_and_continues():
    call = weather_call()
    run = make_run(
        run_started(),
        *model_call_with_tools(call),
        *approval_requested(call),
        WaitExpired(tool_call=call, waited_for="approval", limit_seconds=3600),
    )
    state = gated_agent().derive(run).state
    assert isinstance(state, ModelCallPending)
    [result] = state.context.messages[-1].results
    assert result.is_error and result.raw == "No approval within 1h: the approval request expired"


def test_expired_resolution_fails_the_run():
    call = weather_call()
    run = make_run(
        run_started(),
        *model_call_with_tools(call),
        ToolCallStarted(tool_call=call),
        WaitExpired(tool_call=call, waited_for="resolution", limit_seconds=5400),
    )
    assert risky_agent().derive(run).state == Failed(
        "tool call get_weather was interrupted and not resolved within 1h 30m",
        {"tool_call_id": call.id, "waited_for": "resolution"},
    )


@pytest.mark.parametrize(
    "seconds,text", [(0, "0s"), (45, "45s"), (90, "1m 30s"), (7200, "2h"), (90061, "1d 1h 1m 1s")]
)
def test_format_duration(seconds: int, text: str):
    assert format_duration(seconds) == text


# --- expire_waiting -------------------------------------------------------------


def test_nothing_expires_before_the_limit_or_without_one(run_dir: Path):
    run_id = approval_run(run_dir)
    since = waited_since(run_dir, run_id)
    assert app_of(run_dir, gated_agent()).expire_waiting(since + 100 * HOUR) == []
    limited = app_of(run_dir, gated_agent(), WaitLimits(approval=HOUR))
    assert limited.expire_waiting(since + HOUR - timedelta(seconds=1)) == []
    assert names_of(run_dir, run_id)[-1] == "ApprovalRequestFinished"


def test_limits_apply_per_kind(run_dir: Path):
    run_id = approval_run(run_dir)
    since = waited_since(run_dir, run_id)
    only_input = app_of(run_dir, gated_agent(), WaitLimits(input=HOUR))
    assert only_input.expire_waiting(since + 100 * HOUR) == []


def test_an_expired_approval_cannot_be_answered(run_dir: Path):
    call = weather_call()
    run_id = approval_run(run_dir, call)
    app = app_of(run_dir, gated_agent(), WaitLimits(approval=HOUR))
    assert app.expire_waiting(waited_since(run_dir, run_id) + HOUR) == [run_id]
    service = ApprovalService(app.repo)
    assert service.pending_for("default") == []
    answer = ApproveAction(
        approval_text="", approved=True, id=run_id, approver="default", tool_call_id=call.id
    )
    assert service.approve_action(answer) == ApprovalResult.NOT_WAITING


def test_an_answer_that_lands_first_wins(run_dir: Path):
    call = ask_call()
    run_id = question_run(run_dir, call)
    app = app_of(run_dir, asking_agent(), WaitLimits(input=HOUR))
    assert app.provide_tool_result(run_id, call.id, "Chennai", "ram") == ResolutionResult.RESOLVED
    assert app.expire_waiting(waited_since(run_dir, run_id) + 100 * HOUR) == []
    assert "WaitExpired" not in names_of(run_dir, run_id)


def test_a_cancelled_run_does_not_expire(run_dir: Path):
    run_id = approval_run(run_dir)
    app = app_of(run_dir, gated_agent(), WaitLimits(approval=HOUR))
    assert app.cancel(run_id, by="ram") == CancelResult.CANCELLED
    assert app.expire_waiting(waited_since(run_dir, run_id) + 100 * HOUR) == []


# --- the worker -----------------------------------------------------------------


def test_worker_expires_an_approval_and_the_run_finishes(run_dir: Path):
    run_id = approval_run(run_dir)
    app = app_of(run_dir, gated_agent(make_done_result("did without")), WaitLimits(approval=HOUR))
    assert event_worker.process_once(app, now=waited_since(run_dir, run_id) + 2 * HOUR) == [run_id]
    assert not (run_dir / f"{run_id}.jsonl").exists()
    events = events_of(run_dir, run_id)
    [result] = app.messages_sent(run_id)[-1].results
    assert result.raw == "No approval within 1h: the approval request expired"
    assert events[-1].response.text == "did without"
    assert "ToolCallStarted" not in names_of(run_dir, run_id)


def test_worker_expires_a_question(run_dir: Path):
    run_id = question_run(run_dir)
    app = app_of(run_dir, asking_agent(make_done_result("guessed")), WaitLimits(input=HOUR))
    assert event_worker.process_once(app, now=waited_since(run_dir, run_id) + HOUR) == [run_id]
    [result] = app.messages_sent(run_id)[-1].results
    assert result.raw == "No answer within 1h: the question expired"
    assert app.run_status(run_id).state == "Done"


def test_worker_expires_a_resolution_and_the_run_fails(run_dir: Path):
    run_id = interrupted_run(run_dir)
    app = app_of(run_dir, risky_agent(), WaitLimits(resolution=HOUR))
    # The resolution wait shows up only once something derives the run.
    assert app.waiting_for_input()[0].waiting_for == "resolution"
    assert event_worker.process_once(app, now=waited_since(run_dir, run_id) + HOUR) == [run_id]
    status = app.run_status(run_id)
    assert (status.state, status.kind) == ("Failed", "final")
    assert names_of(run_dir, run_id).count("ToolCallStarted") == 1
