"""GET /runs/{id} and AgentApp.run_status: the derived state and the log
(GET /runs/{id}; docs/state_machine.md, section 11.7)."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from builders import (
    make_agent,
    make_agent_config,
    make_done_result,
    make_registry,
    make_registry_with_toolset,
    make_result_only_client,
    make_terminal_call,
    make_tool_call,
    make_tool_call_result,
    make_toolset_with_approval_and_idempotency,
)
from fake_client import FakeResultModel
from fastapi.testclient import TestClient
from log_builders import run_started, write_run
from tools import add_tool, get_weather

from tether import AgentApp, InputToolConfig
from tether.api.http import create_api
from tether.errors import ApiError, RepositoryError
from tether.event_repo import FileEventRepository
from tether.tool_registry import TerminalToolConfig
from tether.types import AgentOutcome


def app_with(run_dir: Path, *results, registry=None, config=None, client=None) -> AgentApp:
    agent = make_agent(
        name="agent",
        registry=registry or make_registry([add_tool]),
        client=client or make_result_only_client(list(results)),
        config=config or make_agent_config(),
    )
    return AgentApp(agents=[agent], repo=FileEventRepository(str(run_dir)))


def test_finished_run_is_final_with_its_result(run_dir: Path):
    app = app_with(run_dir, make_done_result("hello"))
    run_id = app.execute("agent", goal="Goal").id
    status = app.run_status(run_id)
    assert (status.agent_name, status.state, status.kind) == ("agent", "Done", "final")
    assert status.detail == {"result": "hello"}
    assert [line.event for line in status.log] == ["RunStarted", "ModelCallStarted", "ModelCallFinished"]
    assert [line.seq for line in status.log] == [0, 1, 2]
    assert all(line.at is not None for line in status.log)


def test_finished_run_is_readable_after_moving_to_done(run_dir: Path):
    """execute files a finished run in done/; its status still reads."""
    app = app_with(run_dir, make_done_result("hello"))
    run_id = app.execute("agent", goal="Goal").id
    assert not (run_dir / f"{run_id}.jsonl").exists()
    assert app.run_status(run_id).state == "Done"


def test_run_waiting_on_approval_is_suspended_with_the_call(run_dir: Path):
    registry = make_registry_with_toolset(
        make_toolset_with_approval_and_idempotency(tools=[get_weather], approval_required=True)
    )
    call = make_tool_call(name="get_weather", arguments={"city": "Chennai"})
    app = app_with(run_dir, make_tool_call_result(call), registry=registry)
    status = app.run_status(app.execute("agent", goal="Goal").id)
    assert (status.state, status.kind) == ("AwaitingApproval", "suspended")
    assert status.detail == {
        "tool_call": {"id": call.id, "name": "get_weather", "arguments": {"city": "Chennai"}}
    }


def test_run_waiting_on_input_is_suspended(run_dir: Path):
    call = make_tool_call(name="ask_user", arguments={"question": "Which city?"})
    config = replace(make_agent_config(), input_tool=InputToolConfig())
    app = app_with(run_dir, make_tool_call_result(call), config=config)
    status = app.run_status(app.execute("agent", goal="Goal").id)
    assert (status.state, status.kind) == ("AwaitingInput", "suspended")
    assert status.detail["tool_call"]["arguments"] == {"question": "Which city?"}


def test_needs_input_is_final_with_the_question(run_dir: Path):
    call = make_terminal_call({"outcome": "needs_input", "reason": "which city?"})
    config = make_agent_config(terminal_tool=TerminalToolConfig())
    app = app_with(run_dir, make_tool_call_result(call), config=config)
    status = app.run_status(app.execute("agent", goal="Goal").id)
    assert (status.state, status.kind, status.detail) == (
        "InputNeeded",
        "final",
        {"question": "which city?"},
    )


class RaisingModel(FakeResultModel):
    def call(self, *args: Any, **kwargs: Any) -> Any:
        raise ApiError("boom", code=500, request=None, response=None)


def test_failed_model_call_is_final(run_dir: Path):
    """A failed model call is recorded, so status agrees with the caller."""
    app = app_with(run_dir, client=RaisingModel([]))
    status = app.run_status(app.execute("agent", goal="Goal").id)
    assert (status.state, status.kind) == ("Failed", "final")


def test_run_without_an_agent_name_has_no_state(run_dir: Path):
    run_id = write_run(run_dir, [run_started()])
    status = app_with(run_dir).run_status(run_id)
    assert (status.state, status.kind) == (None, None)
    assert status.detail == {"reason": "run has no agent name"}
    assert [line.event for line in status.log] == ["RunStarted"]


def test_unknown_run_raises(run_dir: Path):
    with pytest.raises(RepositoryError):
        app_with(run_dir).run_status("1.0_missing")


def test_status_of_a_run_that_ran_out_of_turns_is_final(run_dir: Path):
    """Budgets are decided in derive, so the log alone says the run ended."""
    call = make_tool_call(name="get_weather", arguments={"city": "Chennai"})
    registry = make_registry_with_toolset(
        make_toolset_with_approval_and_idempotency(tools=[get_weather], is_idempotent=True)
    )
    agent = make_agent(
        name="agent",
        registry=registry,
        client=make_result_only_client([make_tool_call_result(call)]),
        config=make_agent_config(max_turns=1),
    )
    app = AgentApp(agents=[agent], repo=FileEventRepository(str(run_dir)))
    response = app.execute("agent", goal="Goal")
    assert response.outcome == AgentOutcome.TURN_BUDGET_EXCEEDED
    status = app.run_status(response.id)
    assert (status.state, status.kind) == ("BudgetExceeded", "final")


# --- HTTP ------------------------------------------------------------------------


def test_http_run_status(run_dir: Path):
    app = app_with(run_dir, make_done_result("hello"))
    run_id = app.execute("agent", goal="Goal").id
    body = TestClient(create_api(app)).get(f"/runs/{run_id}").json()
    assert (body["run_id"], body["state"], body["kind"]) == (run_id, "Done", "final")
    assert body["detail"] == {"result": "hello"}
    assert next(line["event"] for line in body["log"]) == "RunStarted"


def test_http_run_status_serialises_a_structured_result(run_dir: Path):
    terminal = make_terminal_call({"outcome": "completed", "payload": {"answer": "windy"}})
    config = make_agent_config(terminal_tool=TerminalToolConfig())
    app = app_with(run_dir, make_tool_call_result(terminal), config=config)
    run_id = app.execute("agent", goal="Goal").id
    body = TestClient(create_api(app)).get(f"/runs/{run_id}").json()
    assert body["detail"] == {"result": {"answer": "windy"}}


def test_http_unknown_run_is_not_found(run_dir: Path):
    response = TestClient(create_api(app_with(run_dir))).get("/runs/1.0_missing")
    assert response.status_code == 404


def test_http_awaiting_input_is_not_taken_as_a_run_id(run_dir: Path):
    response = TestClient(create_api(app_with(run_dir))).get("/runs/awaiting-input")
    assert response.status_code == 200 and response.json() == []
