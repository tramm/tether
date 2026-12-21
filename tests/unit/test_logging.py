"""Logging from the agent loop: levels, the run id on every record, no content
by default, and no output of its own."""

import logging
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
from tools import get_weather

from tether import telemetry
from tether.approval_service import ApprovalService, ApproveAction
from tether.event_repo import FileEventRepository
from tether.logs import RUN_ID_FIELD, RunIdFilter
from tether.types import AgentOutcome

SECRET = "Zanzibar-7731"


@pytest.fixture(autouse=True)
def debug_logs(caplog: pytest.LogCaptureFixture):
    caplog.set_level(logging.DEBUG, logger="tether")
    yield caplog
    telemetry.configure(capture_content=False)


def run_with_tool(registry=None, config=None):
    call = make_tool_call(name="get_weather", arguments={"city": SECRET})
    agent = make_agent(
        registry=registry or make_registry([get_weather]),
        client=make_result_only_client([make_tool_call_result(call), make_done_result()]),
        config=config or make_agent_config(),
    )
    return agent.execute(goal="Goal")


def messages(caplog: pytest.LogCaptureFixture, level: int) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == level]


def test_the_loop_prints_nothing(capsys: pytest.CaptureFixture[str]):
    run_with_tool()
    assert capsys.readouterr().out == ""


def test_run_start_and_end_are_info_with_the_run_id(caplog: pytest.LogCaptureFixture):
    response = run_with_tool()
    info = [r for r in caplog.records if r.levelno == logging.INFO]
    assert [r.getMessage() for r in info] == ["run started", "run ended: Done"]
    assert all(getattr(r, RUN_ID_FIELD) == response.id for r in info)


def test_every_record_during_a_run_carries_its_id(caplog: pytest.LogCaptureFixture):
    response = run_with_tool()
    assert caplog.records
    assert {getattr(r, RUN_ID_FIELD, None) for r in caplog.records} == {response.id}


def test_actions_are_debug(caplog: pytest.LogCaptureFixture):
    run_with_tool()
    debug = messages(caplog, logging.DEBUG)
    assert "execute_tool get_weather started" in debug
    assert "execute_tool get_weather finished: ToolCallFinished" in debug


def test_tool_arguments_stay_out_of_logs_by_default(caplog: pytest.LogCaptureFixture):
    run_with_tool()
    assert SECRET not in caplog.text


def test_tool_arguments_logged_when_content_capture_is_on(caplog: pytest.LogCaptureFixture):
    telemetry.configure(capture_content=True)
    run_with_tool()
    assert SECRET in caplog.text


def test_budget_exit_is_a_warning(caplog: pytest.LogCaptureFixture):
    response = run_with_tool(config=make_agent_config(max_turns=1))
    assert response.outcome == AgentOutcome.TURN_BUDGET_EXCEEDED
    assert messages(caplog, logging.WARNING) == ["run ended: budget exceeded (TURNS)"]


def test_tool_error_is_a_warning(caplog: pytest.LogCaptureFixture):
    call = make_tool_call(name="get_weather", arguments={})
    agent = make_agent(
        registry=make_registry([get_weather]),
        client=make_result_only_client([make_tool_call_result(call), make_done_result()]),
        config=make_agent_config(),
    )
    agent.execute(goal="Goal")
    assert messages(caplog, logging.WARNING) == ["tool get_weather returned an error"]
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


def test_approval_decision_is_info_with_the_run_id(
    caplog: pytest.LogCaptureFixture, run_dir: Path
):
    registry = make_registry_with_toolset(
        make_toolset_with_approval_and_idempotency(tools=[get_weather], approval_required=True)
    )
    response = run_with_tool(registry=registry)
    caplog.clear()
    repo = FileEventRepository(str(run_dir))
    waiting_on = repo.restore(response.id)[-1].tool_call.id
    ApprovalService(repo).approve_action(
        ApproveAction(
            "ok", approved=True, id=response.id, approver="default", tool_call_id=waiting_on
        )
    )
    [record] = [r for r in caplog.records if r.levelno == logging.INFO]
    assert record.getMessage() == "approval granted for get_weather by default"
    assert getattr(record, RUN_ID_FIELD) == response.id


def test_library_adds_only_a_null_handler():
    handlers = logging.getLogger("tether").handlers
    assert handlers and all(isinstance(h, logging.NullHandler) for h in handlers)


def test_run_id_filter_marks_records_outside_a_run():
    record = logging.LogRecord("app", logging.INFO, __file__, 1, "hello", None, None)
    assert RunIdFilter().filter(record)
    assert getattr(record, RUN_ID_FIELD) == "-"
