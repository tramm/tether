"""A tool call started but never finished: the process stopped mid-call.

An idempotent tool runs again. An approved tool is not asked about again.
A non-idempotent tool may or may not have run, so the run suspends
(AwaitingResolution) until a person supplies its result, through the same
path as an answer to an input request.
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
    make_toolset_with_approval_and_idempotency,
)
from fastapi.testclient import TestClient
from log_builders import (
    approval_granted,
    approval_requested,
    events_of,
    make_run,
    model_call_with_tools,
    names_of,
    run_started,
    write_run,
)
from tools import get_weather

from tether import AgentApp, event_worker
from tether.agent import Agent
from tether.api.http import create_api
from tether.app import ResolutionResult, WaitingCall
from tether.errors import RepositoryError
from tether.event_repo import FileEventRepository
from tether.events import (
    Event,
    ModelCallFinished,
    OutcomeResolved,
    RunCancelled,
    RunStarted,
    ToolCallFinished,
    ToolCallNotRun,
    ToolCallStarted,
)
from tether.state import (
    AwaitingResolution,
    Cancelled,
    ModelCallPending,
    ToolCallPending,
)
from tether.tool_registry import ToolCall, ToolResult, ToolResults
from tether.types import AgentOutcome, Result, Waiting

TOKENS = {"token-ram": "ram"}


def registry(is_idempotent: bool = False, approval_required: bool = False):
    return make_registry_with_toolset(
        make_toolset_with_approval_and_idempotency(
            tools=[get_weather],
            approval_required=approval_required,
            is_idempotent=is_idempotent,
        )
    )


def weather_call():
    return make_tool_call(name="get_weather", arguments={"city": "Chennai"})


def agent(*results: Result, is_idempotent: bool = False, approval_required: bool = False) -> Agent:
    return make_agent(
        name="weather",
        registry=registry(is_idempotent, approval_required),
        client=make_result_only_client(list(results)),
        config=make_agent_config(),
    )


def interrupted_run(run_dir: Path, call, *, approval_required: bool = False) -> str:
    """A run whose log stops right after ToolCallStarted, with the hashes the
    agent above writes, so resume accepts it."""
    probe = agent(make_done_result(), approval_required=approval_required)
    first = probe.event_repo.restore(probe.execute(goal="Goal").id)[0]
    assert isinstance(first, RunStarted)
    approval = [*approval_requested(call), approval_granted(call)] if approval_required else []
    return write_run(
        run_dir,
        [first, *model_call_with_tools(call), *approval, ToolCallStarted(tool_call=call)],
    )


# --- derive -------------------------------------------------------------------


def test_approved_tool_interrupted_is_not_asked_again():
    call = weather_call()
    run = make_run(
        run_started(),
        *model_call_with_tools(call),
        *approval_requested(call),
        approval_granted(call),
        ToolCallStarted(tool_call=call),
    )
    gated = agent(is_idempotent=True, approval_required=True)
    assert gated.derive(run).state == ToolCallPending([call])


def test_interrupted_non_idempotent_tool_waits_for_resolution():
    call = weather_call()
    run = make_run(run_started(), *model_call_with_tools(call), ToolCallStarted(tool_call=call))
    assert agent().derive(run).state == AwaitingResolution(call)


def test_approved_non_idempotent_tool_interrupted_waits_for_resolution():
    call = weather_call()
    run = make_run(
        run_started(),
        *model_call_with_tools(call),
        *approval_requested(call),
        approval_granted(call),
        ToolCallStarted(tool_call=call),
    )
    assert agent(approval_required=True).derive(run).state == AwaitingResolution(call)


# --- "it did not run": derive, one test per row of state_machine.md 10.3.1 ----


def gated_interrupted(call: ToolCall) -> list[Event]:
    return [
        run_started(),
        *model_call_with_tools(call),
        *approval_requested(call),
        approval_granted(call),
        ToolCallStarted(tool_call=call),
    ]


def test_not_run_reopens_the_same_call_without_asking_again():
    call = weather_call()
    run = make_run(*gated_interrupted(call), ToolCallNotRun(tool_call=call, stated_by="ram"))
    assert agent(approval_required=True).derive(run).state == ToolCallPending([call])


def test_not_run_then_interrupted_again_waits_for_resolution_again():
    call = weather_call()
    run = make_run(
        *gated_interrupted(call),
        ToolCallNotRun(tool_call=call, stated_by="ram"),
        ToolCallStarted(tool_call=call),
    )
    assert agent(approval_required=True).derive(run).state == AwaitingResolution(call)


def test_not_run_then_finished_continues():
    call = weather_call()
    run = make_run(
        *gated_interrupted(call),
        ToolCallNotRun(tool_call=call, stated_by="ram"),
        ToolCallStarted(tool_call=call),
        ToolCallFinished(result=ToolResult(call.id, call.name, "31C"), is_terminal=False),
    )
    assert isinstance(agent(approval_required=True).derive(run).state, ModelCallPending)


def test_not_run_on_an_ungated_tool_reopens_it():
    call = weather_call()
    run = make_run(
        run_started(),
        *model_call_with_tools(call),
        ToolCallStarted(tool_call=call),
        ToolCallNotRun(tool_call=call, stated_by="ram"),
    )
    assert agent().derive(run).state == ToolCallPending([call])


def test_cancel_after_not_run_wins():
    call = weather_call()
    run = make_run(
        *gated_interrupted(call),
        ToolCallNotRun(tool_call=call, stated_by="ram"),
        RunCancelled(by="sam"),
    )
    assert isinstance(agent(approval_required=True).derive(run).state, Cancelled)


def test_new_call_still_asks_for_approval():
    call = weather_call()
    run = make_run(run_started(), *model_call_with_tools(call))
    assert agent(approval_required=True).derive(run).state.__class__.__name__ == "ApprovalPending"


# --- resume -------------------------------------------------------------------


def test_approved_idempotent_tool_reruns_without_a_new_request(run_dir: Path):
    call = weather_call()
    run_id = interrupted_run(run_dir, call, approval_required=True)
    gated = agent(make_done_result("end"), is_idempotent=True, approval_required=True)
    gated.resume(run_id)
    names = [e.event_name for e in events_of(run_dir, run_id)]
    assert names.count("ApprovalRequestStarted") == 1
    assert names.count("ToolCallStarted") == 2


def test_resume_suspends_without_running_the_tool_again(run_dir: Path):
    call = weather_call()
    run_id = interrupted_run(run_dir, call)
    assert agent(make_done_result("end")).resume(run_id) == AwaitingResolution(call)
    assert names_of(run_dir, run_id).count("ToolCallStarted") == 1


def test_stalled_response_carries_the_tool_call_id(run_dir: Path):
    call = weather_call()
    run_id = interrupted_run(run_dir, call)
    stuck = agent()
    response = stuck.get_agent_response(AwaitingResolution(call), run_id)
    assert response.outcome == AgentOutcome.WAITING
    assert response.waiting == Waiting("resolution", call.id, "get_weather")


# --- resolving ----------------------------------------------------------------


def test_resolve_then_worker_resumes_and_finishes(run_dir: Path):
    call = weather_call()
    run_id = interrupted_run(run_dir, call)
    app = AgentApp(agents=[agent(make_done_result("Sunny"))], repo=FileEventRepository(str(run_dir)))

    assert app.waiting_for_input() == [WaitingCall(run_id, call, "resolution")]
    assert app.provide_tool_result(run_id, call.id, "31C", "ram") == ResolutionResult.RESOLVED
    assert app.waiting_for_input() == []

    assert event_worker.process_once(app) == [run_id]
    done = FileEventRepository(str(run_dir / "done")).restore(run_id)
    assert sum(isinstance(e, ToolCallStarted) for e in done) == 1
    resolved = next(e for e in done if isinstance(e, OutcomeResolved))
    assert resolved.approver == "ram"
    [result] = app.messages_sent(run_id)[-1].results
    assert (result.id, result.raw) == (call.id, "31C")
    assert done[-1].response.text == "Sunny"


def test_resolution_reported_as_an_error_is_kept_as_an_error(run_dir: Path):
    call = weather_call()
    run_id = interrupted_run(run_dir, call)
    app = AgentApp(agents=[agent(make_done_result("Not sent"))], repo=FileEventRepository(str(run_dir)))

    not_run = "The tool did not run: the process stopped first."
    assert app.provide_tool_result(run_id, call.id, not_run, "ram", is_error=True) == ResolutionResult.RESOLVED

    resolved = next(e for e in FileEventRepository(str(run_dir)).restore(run_id) if isinstance(e, OutcomeResolved))
    assert resolved.tool_result is not None
    assert (resolved.tool_result.raw, resolved.tool_result.is_error) == (not_run, True)
    assert event_worker.process_once(app) == [run_id]
    sent = app.messages_sent(run_id)[-1]
    assert isinstance(sent, ToolResults)
    [result] = sent.results
    assert (result.raw, result.is_error) == (not_run, True)


def test_not_run_reruns_the_same_approved_call_and_finishes(run_dir: Path):
    call = weather_call()
    run_id = interrupted_run(run_dir, call, approval_required=True)
    app = AgentApp(
        agents=[agent(make_done_result("Sunny"), approval_required=True)],
        repo=FileEventRepository(str(run_dir)),
    )

    assert app.resolve_not_run(run_id, call.id, "ram", comment="checked: nothing went out") == ResolutionResult.RESOLVED
    assert app.waiting_for_input() == []
    assert event_worker.process_once(app) == [run_id]

    done = FileEventRepository(str(run_dir / "done")).restore(run_id)
    names = [e.event_name for e in done]
    assert names.count("ToolCallStarted") == 2  # the interrupted attempt and the rerun
    assert names.count("ApprovalRequestStarted") == 1  # no new approval
    assert names.count("ModelCallStarted") == 2  # the one that asked for the tool, and the final one
    stated = next(e for e in done if isinstance(e, ToolCallNotRun))
    assert (stated.tool_call.id, stated.stated_by, stated.comment) == (call.id, "ram", "checked: nothing went out")
    last = done[-1]
    assert isinstance(last, ModelCallFinished) and last.response.text == "Sunny"


def test_not_run_is_refused_unless_awaiting_a_resolution_on_that_call(run_dir: Path):
    call = weather_call()
    run_id = interrupted_run(run_dir, call)
    app = AgentApp(agents=[agent(make_done_result())], repo=FileEventRepository(str(run_dir)))
    assert app.resolve_not_run(run_id, "call_other", "ram") == ResolutionResult.WRONG_REQUEST
    assert app.resolve_not_run("1.0_missing", call.id, "ram") == ResolutionResult.UNKNOWN_RUN
    assert app.resolve_not_run(run_id, call.id, "ram") == ResolutionResult.RESOLVED
    assert app.resolve_not_run(run_id, call.id, "ram") == ResolutionResult.NOT_WAITING
    assert names_of(run_dir, run_id).count("ToolCallNotRun") == 1


def test_http_did_not_run(run_dir: Path):
    call = weather_call()
    run_id = interrupted_run(run_dir, call)
    app = AgentApp(agents=[agent()], repo=FileEventRepository(str(run_dir)))
    api = TestClient(create_api(app, approver_tokens=TOKENS))
    auth = {"Authorization": "Bearer token-ram"}
    url = f"/runs/{run_id}/tool-results"

    assert api.post(url, json={"tool_call_id": call.id}, headers=auth).status_code == 422
    both = {"tool_call_id": call.id, "result": "31C", "did_not_run": True}
    assert api.post(url, json=both, headers=auth).status_code == 422
    answer = api.post(url, json={"tool_call_id": call.id, "did_not_run": True}, headers=auth)
    assert answer.status_code == 200
    assert names_of(run_dir, run_id)[-1] == "ToolCallNotRun"
    again = api.post(url, json={"tool_call_id": call.id, "did_not_run": True}, headers=auth)
    assert again.status_code == 409


def test_resolution_for_another_call_is_refused(run_dir: Path):
    run_id = interrupted_run(run_dir, weather_call())
    app = AgentApp(agents=[agent()], repo=FileEventRepository(str(run_dir)))
    assert app.provide_tool_result(run_id, "call_other", "31C", "ram") == ResolutionResult.WRONG_REQUEST


def test_http_lists_and_resolves(run_dir: Path):
    call = weather_call()
    run_id = interrupted_run(run_dir, call)
    app = AgentApp(agents=[agent()], repo=FileEventRepository(str(run_dir)))
    api = TestClient(create_api(app, approver_tokens=TOKENS))

    assert api.get("/runs/awaiting-input").json() == [
        {
            "run_id": run_id,
            "tool_call_id": call.id,
            "tool_name": "get_weather",
            "arguments": {"city": "Chennai"},
            "waiting_for": "resolution",
        }
    ]
    answer = api.post(
        f"/runs/{run_id}/tool-results",
        json={"tool_call_id": call.id, "result": "31C"},
        headers={"Authorization": "Bearer token-ram"},
    )
    assert answer.status_code == 200
    assert names_of(run_dir, run_id)[-1] == "OutcomeResolved"
    assert api.get("/runs/awaiting-input").json() == []


def test_http_resolution_can_report_an_error(run_dir: Path):
    call = weather_call()
    run_id = interrupted_run(run_dir, call)
    app = AgentApp(agents=[agent()], repo=FileEventRepository(str(run_dir)))
    api = TestClient(create_api(app, approver_tokens=TOKENS))

    answer = api.post(
        f"/runs/{run_id}/tool-results",
        json={"tool_call_id": call.id, "result": "did not run", "is_error": True},
        headers={"Authorization": "Bearer token-ram"},
    )
    assert answer.status_code == 200
    resolved = FileEventRepository(str(run_dir)).restore(run_id)[-1]
    assert isinstance(resolved, OutcomeResolved) and resolved.tool_result is not None
    assert resolved.tool_result.is_error is True


# --- the log itself -----------------------------------------------------------


def test_undecodable_line_is_rejected(run_dir: Path):
    run_id = write_run(run_dir, [run_started()])
    with open(run_dir / f"{run_id}.jsonl", "a") as log:
        log.write("not json\n")
    with pytest.raises(RepositoryError):
        FileEventRepository(str(run_dir)).restore(run_id)
