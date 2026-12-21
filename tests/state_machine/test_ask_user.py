"""Asking the user: the opt-in built-in input tool and toolset tools marked
external. The run suspends on the call; a person supplies its result
(OutcomeResolved); the run continues with that result.
"""

from dataclasses import replace
from pathlib import Path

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
from fastapi.testclient import TestClient
from log_builders import (
    events_of,
    make_run,
    messages_sent,
    model_call_with_tools,
    names_of,
    run_started,
)
from tools import add_tool, get_weather

from tether import AgentApp, InputToolConfig, event_worker
from tether.api.http import create_api
from tether.app import ResolutionResult, WaitingCall
from tether.config import AgentConfig
from tether.errors import AgentError
from tether.event_repo import FileEventRepository
from tether.events import OutcomeResolved
from tether.state import AwaitingInput, ModelCallPending
from tether.tool_registry import (
    DefaultToolset,
    TerminalToolConfig,
    ToolRegistry,
    ToolResult,
    ToolResults,
)
from tether.types import AgentOutcome, Message, Waiting

ASK = InputToolConfig()
TERMINAL = TerminalToolConfig()


def ask_call(question: str = "Which city?"):
    return make_tool_call(name="ask_user", arguments={"question": question})


def asking_config(**overrides) -> AgentConfig:
    return replace(make_agent_config(**overrides), input_tool=ASK)


def asking_agent(*results, registry: ToolRegistry | None = None, name: str = "asker"):
    return make_agent(
        name=name,
        registry=registry or make_registry([add_tool]),
        client=make_result_only_client(list(results)),
        config=asking_config(),
    )


def asking_app(run_dir: Path, *results) -> AgentApp:
    return AgentApp(agents=[asking_agent(*results)], repo=FileEventRepository(str(run_dir)))


# --- registry ----------------------------------------------------------------


def test_input_tool_is_registered_only_when_configured():
    plain = make_agent(registry=make_registry([add_tool]), config=make_agent_config())
    assert plain.registry.get_tool("ask_user") is None
    agent = asking_agent()
    assert agent.registry.get_tool("ask_user") is not None
    assert agent.registry.is_external("ask_user")
    assert agent.registry.get_schema("ask_user")["required"] == ["question"]


def test_registering_the_same_input_tool_twice_is_a_no_op():
    registry = ToolRegistry()
    registry.register_input_tool(ASK)
    registry.register_input_tool(ASK)
    assert [tool.name for tool in registry.get_tools()] == ["ask_user"]


def test_toolset_tools_can_be_external():
    registry = make_registry_with_toolset(
        make_toolset_with_approval_and_idempotency(tools=[get_weather])
    )
    assert not registry.is_external("get_weather")
    tool_set = DefaultToolset()
    tool_set.add_tool(get_weather, external=True)
    assert make_registry_with_toolset(tool_set).is_external("get_weather")


def test_a_tool_cannot_be_external_and_need_approval():
    with pytest.raises(AgentError, match="external and need approval"):
        DefaultToolset().add_tool(get_weather, external=True, approval_required=True)


def test_an_external_tool_is_never_run():
    registry = ToolRegistry()
    registry.register_input_tool(ASK)
    with pytest.raises(Exception, match="answered by a person"):
        registry.dispatch(ask_call())


# --- the terminal tool offers needs_input only without an input tool ---------


def needs_input_call():
    return make_terminal_call({"outcome": "needs_input", "reason": "which city?"})


def test_without_an_input_tool_needs_input_ends_the_run():
    agent = make_agent(
        registry=make_registry([add_tool]),
        client=make_result_only_client([make_tool_call_result(needs_input_call())]),
        config=make_agent_config(terminal_tool=TERMINAL),
    )
    response = agent.execute(goal="Goal")
    assert response.outcome == AgentOutcome.INPUT_NEEDED
    assert response.raw == "which city?"


def test_with_an_input_tool_needs_input_is_not_offered(run_dir: Path):
    """The model's needs_input fails validation and comes back as an error."""
    agent = make_agent(
        registry=make_registry([add_tool]),
        client=make_result_only_client(
            [
                make_tool_call_result(needs_input_call()),
                make_tool_call_result(make_terminal_call({"outcome": "completed", "payload": {"answer": "ok"}})),
            ]
        ),
        config=asking_config(terminal_tool=TERMINAL),
    )
    response = agent.execute(goal="Goal")
    assert response.outcome == AgentOutcome.COMPLETED
    finished = [e for e in events_of(run_dir, response.id) if e.event_name == "ToolCallFinished"]
    assert finished[0].result.is_error
    schema = agent.registry.get_schema(TERMINAL.name)
    assert "needs_input" not in schema["properties"]["outcome"]["enum"]


def test_input_instruction_is_in_the_system_prompt(run_dir: Path):
    agent = asking_agent(make_done_result())
    response = agent.execute(goal="Goal")
    system = messages_sent(agent, run_dir, response.id, 0)[0]
    assert isinstance(system, Message) and system.role == "system"
    assert ASK.instruction in system.content


# --- derive --------------------------------------------------------------------


def test_asking_suspends_the_run():
    call = ask_call()
    agent = asking_agent()
    state = agent.derive(make_run(run_started(), *model_call_with_tools(call))).state
    assert state == AwaitingInput(call)


def test_an_answer_continues_the_run_with_it_as_the_tool_result():
    call = ask_call()
    agent = asking_agent()
    run_ctx = agent.derive(
        make_run(
            run_started(),
            *model_call_with_tools(call),
            OutcomeResolved(tool_result=ToolResult(call.id, call.name, "Chennai"), approver="ram"),
        )
    )
    assert isinstance(run_ctx.state, ModelCallPending)
    results = run_ctx.context.messages[-1]
    assert isinstance(results, ToolResults)
    assert [(r.id, r.raw, r.is_error) for r in results.results] == [(call.id, "Chennai", False)]


def test_an_external_toolset_tool_suspends_the_same_way():
    tool_set = DefaultToolset()
    tool_set.add_tool(get_weather, external=True)
    call = make_tool_call(name="get_weather", arguments={"city": "Chennai"})
    agent = make_agent(registry=make_registry_with_toolset(tool_set), config=make_agent_config())
    state = agent.derive(make_run(run_started(), *model_call_with_tools(call))).state
    assert state == AwaitingInput(call)


# --- end to end ------------------------------------------------------------------


def test_asking_reports_the_question_and_call(run_dir: Path):
    call = ask_call("Which city?")
    response = asking_app(run_dir, make_tool_call_result(call)).execute("asker", goal="Goal")
    assert response.outcome == AgentOutcome.WAITING
    assert response.raw == "Which city?"
    assert response.waiting == Waiting("input", call.id, "ask_user")
    assert names_of(run_dir, response.id)[-1] == "ModelCallFinished"


def test_answer_then_worker_resumes_and_finishes(run_dir: Path):
    call = ask_call()
    run_id = asking_app(run_dir, make_tool_call_result(call)).execute("asker", goal="Goal").id

    app = asking_app(run_dir, make_done_result("Windy in Chennai"))
    assert app.waiting_for_input() == [WaitingCall(run_id, call, "input")]
    assert app.provide_tool_result(run_id, call.id, "Chennai", "ram") == ResolutionResult.RESOLVED
    assert app.waiting_for_input() == []

    assert event_worker.process_once(app) == [run_id]
    done = FileEventRepository(str(run_dir / "done")).restore(run_id)
    resolved = next(e for e in done if isinstance(e, OutcomeResolved))
    assert resolved.approver == "ram"
    [answer] = app.messages_sent(run_id)[-1].results
    assert (answer.id, answer.raw) == (call.id, "Chennai")
    assert done[-1].response.text == "Windy in Chennai"


def test_answer_refusals(run_dir: Path):
    call = ask_call()
    run_id = asking_app(run_dir, make_tool_call_result(call)).execute("asker", goal="Goal").id
    app = asking_app(run_dir)
    assert app.provide_tool_result(run_id, "call_other", "x", "ram") == ResolutionResult.WRONG_REQUEST
    assert app.provide_tool_result("1.0_missing", call.id, "x", "ram") == ResolutionResult.UNKNOWN_RUN
    assert app.provide_tool_result(run_id, call.id, "Chennai", "ram") == ResolutionResult.RESOLVED
    assert app.provide_tool_result(run_id, call.id, "again", "ram") == ResolutionResult.NOT_WAITING
    assert names_of(run_dir, run_id).count("OutcomeResolved") == 1


def test_worker_leaves_runs_still_waiting_for_input(run_dir: Path):
    call = ask_call()
    run_id = asking_app(run_dir, make_tool_call_result(call)).execute("asker", goal="Goal").id
    assert event_worker.process_once(asking_app(run_dir)) == []
    assert (run_dir / f"{run_id}.jsonl").exists()


# --- HTTP ------------------------------------------------------------------------

TOKENS = {"token-ram": "ram"}


@pytest.fixture
def api(run_dir: Path) -> TestClient:
    return TestClient(create_api(asking_app(run_dir), approver_tokens=TOKENS))


def stalled(run_dir: Path, question: str = "Which city?"):
    call = ask_call(question)
    run_id = asking_app(run_dir, make_tool_call_result(call)).execute("asker", goal="Goal").id
    return run_id, call


def post(api: TestClient, run_id: str, tool_call_id: str, token: str | None = "token-ram"):
    return api.post(
        f"/runs/{run_id}/tool-results",
        json={"tool_call_id": tool_call_id, "result": "Chennai"},
        headers={"Authorization": f"Bearer {token}"} if token else {},
    )


def test_http_lists_runs_awaiting_input(api: TestClient, run_dir: Path):
    run_id, call = stalled(run_dir)
    listed = api.get("/runs/awaiting-input").json()
    assert listed == [
        {
            "run_id": run_id,
            "tool_call_id": call.id,
            "tool_name": "ask_user",
            "arguments": {"question": "Which city?"},
            "waiting_for": "input",
        }
    ]


def test_http_answer_is_recorded(api: TestClient, run_dir: Path):
    run_id, call = stalled(run_dir)
    answer = post(api, run_id, call.id)
    assert answer.status_code == 200
    assert answer.json() == {"run_id": run_id, "tool_call_id": call.id, "provided_by": "ram"}
    assert names_of(run_dir, run_id)[-1] == "OutcomeResolved"
    assert api.get("/runs/awaiting-input").json() == []


@pytest.mark.parametrize(
    "case,status",
    [("no token", 401), ("wrong call", 409), ("unknown run", 404), ("repeat", 409)],
)
def test_http_answer_refusals(api: TestClient, run_dir: Path, case: str, status: int):
    run_id, call = stalled(run_dir)
    if case == "no token":
        response = post(api, run_id, call.id, token=None)
    elif case == "wrong call":
        response = post(api, run_id, "call_other")
    elif case == "unknown run":
        response = post(api, "1.0_missing", call.id)
    else:
        assert post(api, run_id, call.id).status_code == 200
        response = post(api, run_id, call.id)
    assert response.status_code == status
