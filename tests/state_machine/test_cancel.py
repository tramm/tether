"""Cancelling a run: a person records RunCancelled, and the run ends as
Cancelled on its next derive, whatever it was doing or waiting on.
"""

from collections.abc import Callable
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
from fake_client import FakeResultModel
from fastapi.testclient import TestClient
from log_builders import (
    approval_requested,
    make_run,
    model_call_with_tools,
    names_of,
    run_started,
)
from tools import get_weather

from tether import AgentApp, event_worker
from tether.api.http import create_api
from tether.app import CancelResult
from tether.approval_service import ApprovalResult, ApprovalService, ApproveAction
from tether.event_repo import FileEventRepository
from tether.events import RunCancelled, ToolCallStarted
from tether.state import Cancelled
from tether.tool_registry import add_tool as tool
from tether.types import AgentOutcome

TOKENS = {"token-ram": "ram"}


def gated_agent(*results, name: str = "weather"):
    registry = make_registry_with_toolset(
        make_toolset_with_approval_and_idempotency(
            tools=[get_weather], approval_required=True, is_idempotent=True
        )
    )
    return make_agent(
        name=name,
        registry=registry,
        client=make_result_only_client(list(results)),
        config=make_agent_config(),
    )


def weather_call():
    return make_tool_call(name="get_weather", arguments={"city": "Chennai"})


def app_of(run_dir: Path, agent) -> AgentApp:
    return AgentApp(agents=[agent], repo=FileEventRepository(str(run_dir)))


def waiting_run(run_dir: Path) -> tuple[AgentApp, str]:
    """A run suspended on approval."""
    app = app_of(run_dir, gated_agent(make_tool_call_result(weather_call())))
    response = app.execute("weather", goal="Goal")
    assert response.outcome == AgentOutcome.WAITING
    return app, response.id


# --- derive -------------------------------------------------------------------


def test_cancel_ends_a_suspended_run():
    call = weather_call()
    run = make_run(
        run_started(),
        *model_call_with_tools(call),
        *approval_requested(call),
        RunCancelled(by="ram", reason="wrong city"),
    )
    assert gated_agent().derive(run).state == Cancelled("ram", "wrong city")


def test_cancel_ends_an_active_run():
    """Even mid-run (a tool call started, never finished)."""
    call = weather_call()
    run = make_run(
        run_started(),
        *model_call_with_tools(call),
        ToolCallStarted(tool_call=call),
        RunCancelled(by="ram"),
    )
    assert gated_agent().derive(run).state == Cancelled("ram")


def test_the_first_cancel_counts():
    run = make_run(run_started(), RunCancelled(by="ram", reason="first"), RunCancelled(by="sita"))
    assert gated_agent().derive(run).state == Cancelled("ram", "first")


# --- AgentApp -----------------------------------------------------------------


def test_cancel_a_waiting_run(run_dir: Path):
    app, run_id = waiting_run(run_dir)
    assert app.cancel(run_id, by="ram", reason="not needed") == CancelResult.CANCELLED
    status = app.run_status(run_id)
    assert (status.state, status.kind) == ("Cancelled", "final")
    assert status.detail == {"cancelled_by": "ram", "reason": "not needed"}
    # Nothing is waiting on anyone any more.
    service = ApprovalService(app.repo)
    assert service.pending_for("default") == []
    answer = ApproveAction(
        approval_text="", approved=True, id=run_id, approver="default", tool_call_id=weather_call().id
    )
    assert service.approve_action(answer) != ApprovalResult.GRANTED


def test_cancel_a_finished_run_is_refused(run_dir: Path):
    app = app_of(run_dir, gated_agent(make_done_result("end")))
    run_id = app.execute("weather", goal="Goal").id
    assert app.cancel(run_id, by="ram") == CancelResult.ALREADY_FINISHED
    assert names_of(run_dir, run_id).count("RunCancelled") == 0


def test_cancel_twice_or_unknown(run_dir: Path):
    app, run_id = waiting_run(run_dir)
    assert app.cancel(run_id, by="ram") == CancelResult.CANCELLED
    assert app.cancel(run_id, by="sita") == CancelResult.ALREADY_FINISHED
    assert app.cancel("1.0_missing", by="ram") == CancelResult.UNKNOWN_RUN


def test_worker_files_a_cancelled_run(run_dir: Path):
    app, run_id = waiting_run(run_dir)
    app.cancel(run_id, by="ram")
    assert event_worker.process_once(app) == [run_id]
    assert not (run_dir / f"{run_id}.jsonl").exists()
    assert names_of(run_dir, run_id)[-1] == "RunCancelled"  # nothing ran after it
    assert app.resume(run_id).outcome == AgentOutcome.CANCELLED


# --- a run in progress ----------------------------------------------------------


ON_CALL: list[Callable[[], None]] = []


@tool
def slow_lookup(city: str) -> str:
    """Look something up about a city."""
    for hook in ON_CALL:
        hook()
    return f"facts about {city}"


@pytest.fixture
def cancel_during_tool():
    yield ON_CALL
    ON_CALL.clear()


class HookedModel(FakeResultModel):
    """Runs the hooks during the model call, as a slow call would let a
    person act meanwhile."""

    def call(self, *args, **kwargs):
        for hook in ON_CALL:
            hook()
        return super().call(*args, **kwargs)


def lookup_app(run_dir: Path, client) -> tuple[AgentApp, list[str]]:
    """An app whose agent remembers the id of the run it starts."""
    agent = make_agent(
        name="lookup", registry=make_registry([slow_lookup]), client=client, config=make_agent_config()
    )
    app = app_of(run_dir, agent)  # sets the agent's repository
    run_ids: list[str] = []
    original = agent.event_repo.create_run_record

    def remember(started):
        run = original(started)
        run_ids.append(run.id)
        return run

    agent.event_repo.create_run_record = remember  # type: ignore[method-assign]
    return app, run_ids


def test_cancel_during_a_tool_stops_before_the_next_model_call(
    run_dir: Path, cancel_during_tool: list
):
    """The step under way finishes and is recorded; nothing runs after it."""
    call = make_tool_call(name="slow_lookup", arguments={"city": "Chennai"})
    app, run_ids = lookup_app(
        run_dir, make_result_only_client([make_tool_call_result(call), make_done_result("end")])
    )
    cancel_during_tool.append(lambda: app.cancel(run_ids[0], by="ram", reason="stop"))
    response = app.execute("lookup", goal="Goal")
    assert response.outcome == AgentOutcome.CANCELLED
    assert response.error_info == {"cancelled_by": "ram"}
    names = names_of(run_dir, response.id)
    assert names.count("ModelCallStarted") == 1
    assert names[-2:] == ["RunCancelled", "ToolCallFinished"]


def test_cancel_during_the_last_model_call_wins_over_its_answer(
    run_dir: Path, cancel_during_tool: list
):
    """The model's final answer lands after the cancel; the caller is told
    Cancelled, as the log says, not Done."""
    app, run_ids = lookup_app(run_dir, HookedModel([make_done_result("end")]))
    cancel_during_tool.append(lambda: app.cancel(run_ids[0], by="ram"))
    response = app.execute("lookup", goal="Goal")
    assert response.outcome == AgentOutcome.CANCELLED
    assert names_of(run_dir, response.id)[-2:] == ["RunCancelled", "ModelCallFinished"]


# --- HTTP ---------------------------------------------------------------------


def test_http_cancel(run_dir: Path):
    app, run_id = waiting_run(run_dir)
    api = TestClient(create_api(app, approver_tokens=TOKENS))
    auth = {"Authorization": "Bearer token-ram"}
    assert api.post(f"/runs/{run_id}/cancel", json={"reason": "stop"}).status_code == 401
    response = api.post(f"/runs/{run_id}/cancel", json={"reason": "stop"}, headers=auth)
    assert response.status_code == 200
    assert response.json() == {"run_id": run_id, "cancelled_by": "ram", "reason": "stop"}
    assert api.post(f"/runs/{run_id}/cancel", headers=auth).status_code == 409
    assert api.post("/runs/1.0_missing/cancel", headers=auth).status_code == 404
    assert api.get(f"/runs/{run_id}").json()["state"] == "Cancelled"
