"""Approval flow end to end: stall, approve through ApprovalService or HTTP, resume.

Section 10.1 and example C of docs/state_machine.md. The worker is tested one
pass at a time (`process_once`); its polling loop just repeats that.
"""

from pathlib import Path

import pytest
from builders import (
    make_agent,
    make_agent_config,
    make_done_result,
    make_registry_with_toolset,
    make_result_only_client,
    make_tool_call,
    make_tool_call_result,
    make_toolset_with_approval_and_idempotency,
)
from fake_client import FakeResultModel
from fastapi.testclient import TestClient
from log_builders import events_of, messages_sent, names_of
from tools import get_horoscope, get_weather

from tether import AgentApp, event_worker
from tether.api.http import create_api
from tether.approval_service import ApprovalResult, ApprovalService, ApproveAction
from tether.approvals import Person
from tether.errors import AgentError, ApiError
from tether.event_repo import FileEventRepository
from tether.events import (
    ApprovalDenied,
    ApprovalGranted,
    ApprovalRequestFinished,
)
from tether.state import Done
from tether.tool_registry import DefaultToolset
from tether.types import AgentOutcome


def approval_registry():
    """get_weather needs approval; get_horoscope does not."""
    tool_set = make_toolset_with_approval_and_idempotency(
        tools=[get_weather], approval_required=True, is_idempotent=True
    )
    make_toolset_with_approval_and_idempotency(
        tools=[get_horoscope], tool_set=tool_set, is_idempotent=True
    )
    return make_registry_with_toolset(tool_set)


def stalled_run(registry, *calls):
    agent = make_agent(
        registry=registry,
        client=make_result_only_client([make_tool_call_result(*calls)]),
        config=make_agent_config(),
    )
    response = agent.execute(goal="Goal")
    assert response.outcome == AgentOutcome.WAITING
    return response


def resume(registry, run_id: str, *results):
    agent = make_agent(
        registry=registry,
        client=make_result_only_client(list(results)),
        config=make_agent_config(),
    )
    return agent.resume(run_id)


def open_request(run_dir: Path, run_id: str) -> str:
    """The tool call id the run is waiting on approval for."""
    last = events_of(run_dir, run_id)[-1]
    assert isinstance(last, ApprovalRequestFinished)
    return last.tool_call.id


def approve(
    run_dir: Path,
    run_id: str,
    approved: bool = True,
    approver: str = "default",
    comment: str = "ok",
    tool_call_id: str | None = None,
) -> ApprovalResult:
    return ApprovalService(FileEventRepository(str(run_dir))).approve_action(
        ApproveAction(
            comment,
            approved=approved,
            id=run_id,
            approver=approver,
            tool_call_id=tool_call_id or open_request(run_dir, run_id),
        )
    )


def test_example_c_runs_free_tools_then_waits_then_resumes(run_dir: Path):
    registry = approval_registry()
    free = make_tool_call(name="get_horoscope", arguments={"sign": "leo"})
    gated = make_tool_call(name="get_weather", arguments={"city": "Chennai"})
    response = stalled_run(registry, free, gated)
    assert names_of(run_dir, response.id)[-4:] == [
        "ToolCallStarted",
        "ToolCallFinished",
        "ApprovalRequestStarted",
        "ApprovalRequestFinished",
    ]

    approve(run_dir, response.id)
    assert resume(registry, response.id, make_done_result("end")) == Done(raw="end")
    assert names_of(run_dir, response.id)[-5:] == [
        "ApprovalGranted",
        "ToolCallStarted",
        "ToolCallFinished",
        "ModelCallStarted",
        "ModelCallFinished",
    ]


def test_resume_before_an_answer_stays_waiting(run_dir: Path):
    registry = approval_registry()
    call = make_tool_call(name="get_weather", arguments={"city": "Chennai"})
    response = stalled_run(registry, call)
    state = resume(registry, response.id)
    assert type(state).__name__ == "AwaitingApproval"
    assert names_of(run_dir, response.id)[-1] == "ApprovalRequestFinished"


# --- ApprovalService ---------------------------------------------------------


def test_approver_sees_runs_waiting_on_them(run_dir: Path):
    registry = approval_registry()
    call = make_tool_call(name="get_weather", arguments={"city": "Chennai"})
    waiting = stalled_run(registry, call)
    service = ApprovalService(FileEventRepository(str(run_dir)))
    [found] = service.pending_for("default")
    assert (found.run_id, found.tool_call_id, found.tool_name) == (waiting.id, call.id, "get_weather")
    assert found.arguments == {"city": "Chennai"}
    assert found.approvers == ["default"]
    assert found.requested_at is not None
    assert service.pending_for("someone-else") == []


def test_answered_runs_drop_out_of_the_approver_list(run_dir: Path):
    registry = approval_registry()
    call = make_tool_call(name="get_weather", arguments={"city": "Chennai"})
    response = stalled_run(registry, call)
    approve(run_dir, response.id)
    assert ApprovalService(FileEventRepository(str(run_dir))).pending_for("default") == []


@pytest.mark.parametrize(
    "approved,event,result",
    [
        (True, ApprovalGranted, ApprovalResult.GRANTED),
        (False, ApprovalDenied, ApprovalResult.DENIED),
    ],
)
def test_approve_action_appends_the_answer_with_its_comment(
    run_dir: Path, approved: bool, event: type, result: ApprovalResult
):
    call = make_tool_call(name="get_weather", arguments={"city": "Chennai"})
    response = stalled_run(approval_registry(), call)
    assert approve(run_dir, response.id, approved=approved, comment="looks fine") == result
    last = events_of(run_dir, response.id)[-1]
    assert isinstance(last, event)
    assert last.tool_call == call and last.approvers == ["default"]
    assert last.comment == "looks fine"


def test_approve_action_refuses_a_run_not_waiting(run_dir: Path):
    call = make_tool_call(name="get_weather", arguments={"city": "Chennai"})
    response = stalled_run(approval_registry(), call)
    assert approve(run_dir, response.id) == ApprovalResult.GRANTED
    again = approve(run_dir, response.id, tool_call_id=call.id)
    assert again == ApprovalResult.NOT_WAITING
    assert names_of(run_dir, response.id).count("ApprovalGranted") == 1


def test_approve_action_refuses_an_approver_not_on_the_request(run_dir: Path):
    call = make_tool_call(name="get_weather", arguments={"city": "Chennai"})
    response = stalled_run(approval_registry(), call)
    assert approve(run_dir, response.id, approver="intruder") == ApprovalResult.NOT_AN_APPROVER
    assert names_of(run_dir, response.id)[-1] == "ApprovalRequestFinished"


def test_approve_action_refuses_another_tool_call(run_dir: Path):
    call = make_tool_call(name="get_weather", arguments={"city": "Chennai"})
    response = stalled_run(approval_registry(), call)
    other = make_tool_call(name="get_weather", arguments={"city": "Delhi"})
    result = approve(run_dir, response.id, tool_call_id=other.id)
    assert result == ApprovalResult.WRONG_REQUEST
    assert names_of(run_dir, response.id)[-1] == "ApprovalRequestFinished"


def test_approve_action_refuses_an_unknown_run(run_dir: Path):
    assert approve(run_dir, "1.0_missing", tool_call_id="call_x") == ApprovalResult.UNKNOWN_RUN


def test_empty_comment_is_stored_as_none(run_dir: Path):
    call = make_tool_call(name="get_weather", arguments={"city": "Chennai"})
    response = stalled_run(approval_registry(), call)
    approve(run_dir, response.id, comment="")
    assert events_of(run_dir, response.id)[-1].comment is None


# --- HTTP API ----------------------------------------------------------------

TOKENS = {"token-default": "default", "token-ram": "ram"}


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def api(run_dir: Path) -> TestClient:
    # The approval endpoints only read and append run logs; no agents needed.
    app = AgentApp(agents=[], repo=FileEventRepository(str(run_dir)))
    return TestClient(create_api(app, approver_tokens=TOKENS))


def post_answer(api: TestClient, run_id: str, tool_call_id: str, token: str | None = "token-default", **body):
    return api.post(
        f"/runs/{run_id}/approvals",
        json={"tool_call_id": tool_call_id, "approved": True, **body},
        headers=bearer(token) if token else {},
    )


def test_http_approvals_lists_runs_for_the_approver(api: TestClient):
    registry = approval_registry()
    call = make_tool_call(name="get_weather", arguments={"city": "Chennai"})
    response = stalled_run(registry, call)
    listed = api.get("/approvals", params={"approver": "default"})
    assert listed.status_code == 200
    assert [item["run_id"] for item in listed.json()] == [response.id]
    assert api.get("/approvals", params={"approver": "nobody"}).json() == []


def test_http_approvals_has_the_fields_the_approvals_page_reads(api: TestClient):
    """approvals.html reads exactly these; change them and the page breaks."""
    registry = approval_registry()
    call = make_tool_call(name="get_weather", arguments={"city": "Chennai"})
    response = stalled_run(registry, call)
    [item] = api.get("/approvals", params={"approver": "default"}).json()
    assert set(item) == {
        "run_id",
        "tool_call_id",
        "tool_name",
        "arguments",
        "approvers",
        "requested_at",
    }
    assert (item["run_id"], item["tool_call_id"], item["tool_name"]) == (
        response.id,
        call.id,
        "get_weather",
    )
    assert item["arguments"] == {"city": "Chennai"}
    assert item["approvers"] == ["default"]
    assert item["requested_at"]


def test_http_log_is_gone(api: TestClient):
    assert api.get("/log", params={"approver": "default"}).status_code == 404


def test_http_serves_the_approvals_page(api: TestClient):
    page = api.get("/ui/approvals")
    assert page.status_code == 200
    assert page.headers["content-type"].startswith("text/html")
    assert "/approvals?" in page.text and "Bearer " in page.text and "/log" not in page.text
    assert "/runs/awaiting-input" in page.text and "/tool-results" in page.text
    assert "did_not_run: true" in page.text  # an interrupted call can be run again from the page


def test_http_approval_grants_with_a_comment_and_the_run_resumes(api: TestClient, run_dir: Path):
    registry = approval_registry()
    call = make_tool_call(name="get_weather", arguments={"city": "Chennai"})
    response = stalled_run(registry, call)
    answer = post_answer(api, response.id, call.id, comment="looks fine")
    assert answer.status_code == 200
    assert answer.json() == {
        "run_id": response.id,
        "tool_call_id": call.id,
        "decision": "granted",
        "approver": "default",
    }
    granted = events_of(run_dir, response.id)[-1]
    assert isinstance(granted, ApprovalGranted) and granted.comment == "looks fine"
    assert resume(registry, response.id, make_done_result("end")) == Done(raw="end")


def test_http_denial_is_recorded(api: TestClient, run_dir: Path):
    call = make_tool_call(name="get_weather", arguments={"city": "Chennai"})
    response = stalled_run(approval_registry(), call)
    answer = post_answer(api, response.id, call.id, approved=False, comment="not today")
    assert answer.status_code == 200 and answer.json()["decision"] == "denied"
    denied = events_of(run_dir, response.id)[-1]
    assert isinstance(denied, ApprovalDenied) and denied.comment == "not today"


@pytest.mark.parametrize("token", [None, "wrong-token"], ids=["no token", "unknown token"])
def test_http_answer_needs_a_valid_token(api: TestClient, run_dir: Path, token):
    call = make_tool_call(name="get_weather", arguments={"city": "Chennai"})
    response = stalled_run(approval_registry(), call)
    answer = post_answer(api, response.id, call.id, token=token)
    assert answer.status_code == 401
    assert names_of(run_dir, response.id)[-1] == "ApprovalRequestFinished"


def test_http_answer_from_an_approver_not_on_the_request_is_forbidden(api: TestClient, run_dir: Path):
    call = make_tool_call(name="get_weather", arguments={"city": "Chennai"})
    response = stalled_run(approval_registry(), call)
    answer = post_answer(api, response.id, call.id, token="token-ram")
    assert answer.status_code == 403
    assert names_of(run_dir, response.id)[-1] == "ApprovalRequestFinished"


def test_http_repeat_answer_is_a_conflict(api: TestClient, run_dir: Path):
    call = make_tool_call(name="get_weather", arguments={"city": "Chennai"})
    response = stalled_run(approval_registry(), call)
    assert post_answer(api, response.id, call.id).status_code == 200
    again = post_answer(api, response.id, call.id)
    assert again.status_code == 409 and again.json()["detail"] == "not_waiting"
    assert names_of(run_dir, response.id).count("ApprovalGranted") == 1


def test_http_answer_for_another_tool_call_is_a_conflict(api: TestClient, run_dir: Path):
    call = make_tool_call(name="get_weather", arguments={"city": "Chennai"})
    response = stalled_run(approval_registry(), call)
    answer = post_answer(api, response.id, "call_other")
    assert answer.status_code == 409 and answer.json()["detail"] == "wrong_request"


def test_http_answer_for_an_unknown_run_is_not_found(api: TestClient):
    assert post_answer(api, "1.0_missing", "call_x").status_code == 404


def test_http_answers_are_refused_without_configured_tokens(run_dir: Path):
    app = AgentApp(agents=[], repo=FileEventRepository(str(run_dir)))
    api = TestClient(create_api(app))
    call = make_tool_call(name="get_weather", arguments={"city": "Chennai"})
    response = stalled_run(approval_registry(), call)
    assert post_answer(api, response.id, call.id).status_code == 401


def test_http_get_approve_is_gone(api: TestClient):
    """State changes only through POST; a GET can be repeated by browsers."""
    assert api.get("/approve", params={"id": "x"}).status_code in (404, 405)


# --- worker ------------------------------------------------------------------


def weather_app(run_dir: Path, *results) -> AgentApp:
    """A one-agent app; a new app per process segment, as a worker builds its
    own from the application module."""
    agent = make_agent(
        name="weather",
        registry=approval_registry(),
        client=make_result_only_client(list(results)),
        config=make_agent_config(),
    )
    return AgentApp(agents=[agent], repo=FileEventRepository(str(run_dir)))


def stalled_app_run(run_dir: Path) -> str:
    call = make_tool_call(name="get_weather", arguments={"city": "Chennai"})
    response = weather_app(run_dir, make_tool_call_result(call)).execute("weather", goal="Goal")
    assert response.outcome == AgentOutcome.WAITING
    return response.id


def test_worker_resumes_a_granted_run_and_files_it(run_dir: Path):
    run_id = stalled_app_run(run_dir)
    approve(run_dir, run_id)
    assert event_worker.process_once(weather_app(run_dir, make_done_result("end"))) == [run_id]
    assert not (run_dir / f"{run_id}.jsonl").exists()
    done = FileEventRepository(str(run_dir / "done")).restore(run_id)
    assert [e.event_name for e in done][-3:] == ["ToolCallFinished", "ModelCallStarted", "ModelCallFinished"]


def test_worker_leaves_runs_still_waiting(run_dir: Path):
    run_id = stalled_app_run(run_dir)
    assert event_worker.process_once(weather_app(run_dir)) == []
    assert (run_dir / f"{run_id}.jsonl").exists()


def test_worker_resumes_a_denied_run_without_running_the_tool(run_dir: Path):
    """The model sees the denial as an error result and answers."""
    run_id = stalled_app_run(run_dir)
    approve(run_dir, run_id, approved=False, comment="not today")
    app = weather_app(run_dir, make_done_result("understood"))
    assert event_worker.process_once(app) == [run_id]
    done = FileEventRepository(str(run_dir / "done")).restore(run_id)
    names = [e.event_name for e in done]
    assert names[names.index("ApprovalDenied") :] == [
        "ApprovalDenied",
        "ModelCallStarted",
        "ModelCallFinished",
    ]
    [denied] = app.messages_sent(run_id)[-1].results
    assert denied.is_error and denied.raw == "Approval denied by default: not today"


def test_worker_skips_a_run_being_resumed_elsewhere(run_dir: Path):
    run_id = stalled_app_run(run_dir)
    approve(run_dir, run_id)
    app = weather_app(run_dir, make_done_result("end"))
    with app.repo.lease(run_id) as held:
        assert held
        assert event_worker.process_once(app) == []
    assert event_worker.process_once(app) == [run_id]


def test_worker_resumes_other_runs_while_one_is_busy(run_dir: Path):
    busy = stalled_app_run(run_dir)
    free = stalled_app_run(run_dir)
    approve(run_dir, busy)
    approve(run_dir, free)
    app = weather_app(run_dir, make_done_result("end"))
    with app.repo.lease(busy):
        assert event_worker.process_once(app) == [free]


class FailingModel(FakeResultModel):
    def call(self, *args, **kwargs):
        raise ApiError("boom", code=500, request=None, response=None)


def test_worker_files_a_run_that_fails_on_a_model_error(run_dir: Path):
    """The failure is in the log, so the run filed in done/ derives Failed."""
    run_id = stalled_app_run(run_dir)
    approve(run_dir, run_id)
    app = weather_app(run_dir)
    app.agents["weather"].model = FailingModel([])
    assert event_worker.process_once(app) == [run_id]
    assert not (run_dir / f"{run_id}.jsonl").exists()
    status = app.run_status(run_id)
    assert (status.state, status.kind) == ("Failed", "final")


def test_worker_skips_a_run_whose_resume_raises(run_dir: Path, monkeypatch):
    """One broken run is logged and left; the others are still resumed."""
    broken_run, good_run = stalled_app_run(run_dir), stalled_app_run(run_dir)
    approve(run_dir, broken_run)
    approve(run_dir, good_run)
    app = weather_app(run_dir, make_done_result("end"))
    resume = app.resume

    def broken(run_id: str):
        if run_id == broken_run:
            raise AgentError("broken run")
        return resume(run_id)

    monkeypatch.setattr(app, "resume", broken)
    assert event_worker.process_once(app) == [good_run]
    assert (run_dir / f"{broken_run}.jsonl").exists()


# --- no approvers --------------------------------------------------------------


def test_approval_tool_on_a_toolset_without_approvers_is_refused():
    tool_set = DefaultToolset([])
    with pytest.raises(AgentError, match="no approvers"):
        tool_set.add_tool(get_weather, approval_required=True)


def test_no_approvers_at_request_time_is_a_denial(run_dir: Path):
    """Approvers that vanish after setup (or come from a lookup that finds
    nobody) deny the call once; the model is told and the run finishes."""
    tool_set = DefaultToolset([Person("ram")])
    tool_set.add_tool(get_weather, approval_required=True)
    tool_set.approver_group.approvers.clear()
    call = make_tool_call(name="get_weather", arguments={"city": "Chennai"})
    agent = make_agent(
        registry=make_registry_with_toolset(tool_set),
        client=make_result_only_client([make_tool_call_result(call), make_done_result("ok")]),
        config=make_agent_config(),
    )
    response = agent.execute(goal="Goal")
    assert response.outcome == AgentOutcome.COMPLETED
    events = events_of(run_dir, response.id)
    [denied] = [e for e in events if isinstance(e, ApprovalDenied)]
    assert denied.approvers == [] and denied.comment == "no approvers configured"
    assert names_of(run_dir, response.id).count("ApprovalRequestStarted") == 1
    [result] = messages_sent(agent, run_dir, response.id)[-1].results
    assert result.is_error and result.raw == "Approval denied: no approvers configured"
