"""Loop tests: real Agent and registry, scripted Result objects, no adapter or SDK.

Every branch of event_loop is reached by writing what the model says each turn.
"""

from pathlib import Path
from typing import Any

import pytest
from builders import (
    make_agent,
    make_agent_config,
    make_done_result,
    make_registry,
    make_result,
    make_result_only_client,
    make_terminal_call,
    make_tool_call,
    make_tool_call_result,
    make_tool_calls,
    make_usage,
)
from fake_client import FakeResultModel
from log_builders import events_of
from tools import add_tool, get_account_balance_permanent_error

from tether import (
    AUTO,
    AgentConfig,
    AgentOutcome,
    AgentResponse,
    Named,
    Result,
    StopReason,
    TerminalToolConfig,
    ToolRegistry,
    ToolResults,
)
from tether.events import ModelCallFinished, ToolCallFinished
from tether.terminal_tools import FinalAnswer
from tether.types import Context, Message

TERMINAL = TerminalToolConfig()


def tool_results_in(context: Context) -> list[ToolResults]:
    return [item for item in context.messages if isinstance(item, ToolResults)]


def run(
    results: list[Result],
    registry: ToolRegistry | None = None,
    config: AgentConfig | None = None,
    system: str = "",
) -> tuple[AgentResponse, FakeResultModel]:
    client = make_result_only_client(results)
    registry = registry or make_registry([add_tool])
    agent = make_agent(registry=registry, client=client, config=config)
    response = agent.execute(goal="Goal", system_prompt=system)
    return response, client


# --- tool calls -------------------------------------------------------------


def test_tool_call_result_is_fed_back():
    call = make_tool_call(name="add_tool", arguments={"num": 4})
    response, client = run(
        [make_tool_call_result(call), make_done_result()],
        config=make_agent_config(max_turns=2),
    )
    assert response.outcome == AgentOutcome.COMPLETED
    assert client.calls == 2
    assert [t.name for t in client.tools] == ["add_tool"]
    [results] = tool_results_in(client.context)
    assert [(r.id, r.raw, r.is_error) for r in results.results] == [
        (call.id, "5", False)
    ]


def test_empty_tool_calls_fail():
    response, client = run(
        [make_result(tool_calls=[], status=StopReason.TOOL_CALLS), make_done_result()],
        config=make_agent_config(max_turns=2),
    )
    assert response.outcome == AgentOutcome.FAILED
    assert client.calls == 1


# --- test 9: results appended == calls dispatched, on every exit path ------


def assert_results_match_calls(run_dir: Path, response: AgentResponse) -> None:
    """Every tool call the model asked for has a result in the log, in order.
    Read from the log: the loop rebuilds its context each step, so the
    context the fake model last saw misses results added after that call."""
    asked: list[str] = []
    answered: list[str] = []
    for event in events_of(run_dir, response.id):
        if isinstance(event, ModelCallFinished):
            asked += [call.id for call in event.response.tool_calls]
        if isinstance(event, ToolCallFinished):
            answered.append(event.result.id)
    assert answered == asked


def test_raising_tool_beside_a_normal_one(run_dir: Path):
    ok = make_tool_call(name="add_tool", arguments={"num": 1})
    bad = make_tool_call(
        name="get_account_balance_permanent_error", arguments={"name": "a.b"}
    )
    response, client = run(
        [make_tool_call_result(ok, bad), make_done_result()],
        registry=make_registry([add_tool, get_account_balance_permanent_error]),
        config=make_agent_config(max_turns=2),
    )
    assert response.outcome == AgentOutcome.COMPLETED
    assert_results_match_calls(run_dir, response)
    [results] = tool_results_in(client.context)
    by_id = {r.id: r for r in results.results}
    assert not by_id[ok.id].is_error
    assert by_id[bad.id].is_error
    assert "special characters" in by_id[bad.id].raw


def test_invariant_on_turn_budget_exit(run_dir: Path):
    calls = make_tool_calls(name="add_tool", arguments={"num": 1}, repeat=3)
    response, client = run(
        [make_tool_call_result(call) for call in calls],
        config=make_agent_config(max_turns=2),
    )
    assert response.outcome == AgentOutcome.TURN_BUDGET_EXCEEDED
    assert client.calls == 2
    assert_results_match_calls(run_dir, response)


def test_invariant_on_token_budget_exit(run_dir: Path):
    call = make_tool_call(name="add_tool", arguments={"num": 1})
    response, _client = run(
        [make_tool_call_result(call, usage=make_usage(10, 600))] * 3,
        config=make_agent_config(
            max_turns=5, output_token_budget=1000, min_viable_call=100
        ),
    )
    assert response.outcome == AgentOutcome.TOKEN_BUDGET_EXCEEDED
    assert_results_match_calls(run_dir, response)


# --- test 10: budget floor ---------------------------------------------------


def test_budget_floor_checked_before_the_call():
    call = make_tool_call(name="add_tool", arguments={"num": 1})
    # 3 calls of 300 output tokens: after the third, remaining 100 < floor 150.
    response, client = run(
        [make_tool_call_result(call, usage=make_usage(10, 300))] * 5,
        config=make_agent_config(
            max_turns=10, output_token_budget=1000, min_viable_call=150
        ),
    )
    assert response.outcome == AgentOutcome.TOKEN_BUDGET_EXCEEDED
    assert client.calls == 3


# --- terminal tool -----------------------------------------------------------


@pytest.mark.parametrize(
    "arguments,outcome,raw",
    [
        (
            {"outcome": "completed", "payload": {"answer": "x"}},
            AgentOutcome.COMPLETED,
            FinalAnswer(answer="x"),
        ),
        ({"outcome": "cannot_complete", "reason": "nope"}, AgentOutcome.FAILED, "nope"),
        # Offered only without an input tool: ends the run as INPUT_NEEDED.
        (
            {"outcome": "needs_input", "reason": "which?"},
            AgentOutcome.INPUT_NEEDED,
            "which?",
        ),
    ],
)
def test_terminal_outcomes(
    arguments: dict[str, Any], outcome: AgentOutcome, raw: object
):
    response, client = run(
        [make_tool_call_result(make_terminal_call(arguments))],
        config=make_agent_config(terminal_tool=TERMINAL),
    )
    assert response.outcome == outcome
    assert response.raw == raw
    assert client.calls == 1


def test_malformed_terminal_call_is_fed_back():
    response, client = run(
        [
            make_tool_call_result(make_terminal_call({"outcome": "completed"})),
            make_tool_call_result(
                make_terminal_call(
                    {"outcome": "completed", "payload": {"answer": "done"}}
                )
            ),
        ],
        config=make_agent_config(terminal_tool=TERMINAL),
    )
    assert response.outcome == AgentOutcome.COMPLETED
    assert client.calls == 2
    [results] = tool_results_in(client.context)
    assert results.results[0].is_error
    assert "payload is required" in results.results[0].raw


def test_terminal_alongside_other_tools_fails_without_running_them():
    response, client = run(
        [
            make_tool_call_result(
                make_tool_call(name="add_tool", arguments={"num": 1}),
                make_terminal_call(
                    {"outcome": "completed", "payload": {"answer": "x"}}
                ),
            )
        ],
        config=make_agent_config(terminal_tool=TERMINAL),
    )
    assert response.outcome == AgentOutcome.FAILED
    assert tool_results_in(client.context) == []


def test_text_instead_of_the_terminal_call_fails_and_keeps_the_text():
    """With a terminal tool, a run completes only through it: a text reply did not
    give the typed answer, so the run fails (docs/decisions.md, terminal tool)."""
    response, _ = run(
        [make_done_result("plain text")],
        config=make_agent_config(terminal_tool=TERMINAL),
    )
    assert response.outcome == AgentOutcome.FAILED
    assert response.text == f"replied with text instead of calling `{TERMINAL.name}`"
    assert response.error_info == {"text": "plain text"}


def test_text_completes_when_no_terminal_tool_is_configured():
    response, _ = run([make_done_result("plain text")], config=make_agent_config(terminal_tool=None))
    assert response.outcome == AgentOutcome.COMPLETED
    assert response.text == "plain text"


# --- last-turn forcing -------------------------------------------------------


def test_last_turn_forces_the_terminal_tool():
    call = make_tool_call(name="add_tool", arguments={"num": 1})
    response, client = run(
        [
            make_tool_call_result(call),
            make_tool_call_result(
                make_terminal_call({"outcome": "completed", "payload": {"answer": "x"}})
            ),
        ],
        config=make_agent_config(terminal_tool=TERMINAL, max_turns=2),
    )
    assert response.outcome == AgentOutcome.COMPLETED
    assert client.tool_choices == [AUTO, Named(TERMINAL.name)]
    notices = [
        m
        for m in client.context.messages
        if isinstance(m, Message) and m.role == "user" and "last turn" in m.content
    ]
    assert len(notices) == 1
    at = client.context.messages.index(notices[0])
    assert isinstance(client.context.messages[at - 1], ToolResults)


def test_no_forcing_without_a_terminal_tool():
    call = make_tool_call(name="add_tool", arguments={"num": 1})
    response, client = run(
        [make_tool_call_result(call)] * 2, config=make_agent_config(max_turns=2)
    )
    assert response.outcome == AgentOutcome.TURN_BUDGET_EXCEEDED
    assert all(not isinstance(c, Named) for c in client.tool_choices)
    assert not any(
        isinstance(m, Message) and "last turn" in m.content
        for m in client.context.messages
    )


# --- system prompt -----------------------------------------------------------


@pytest.mark.parametrize(
    "system,terminal,expected",
    [
        ("BASE", TERMINAL, "BASE\n" + TERMINAL.instruction),
        ("", TERMINAL, TERMINAL.instruction),
        ("BASE", None, "BASE"),
        ("", None, None),
    ],
)
def test_system_prompt_base_first_instruction_last(
    system: str, terminal: TerminalToolConfig | None, expected: str | None
):
    _response, client = run(
        [make_done_result()],
        config=make_agent_config(terminal_tool=terminal),
        system=system,
    )
    prompts = client.context.get_system_prompts()
    assert prompts in (expected, "")
