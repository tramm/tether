"""The last turn asks for the terminal tool, but where the model rejects a forced choice
the adapter sends `auto`, and the model may call another tool instead. What happens
today, recorded as behaviour (docs/decisions.md: the last turn when the forced choice is
not sent)."""

from builders import (
    make_agent,
    make_agent_config,
    make_registry,
    make_registry_with_toolset,
    make_result_only_client,
    make_tool_call,
    make_tool_call_result,
    make_toolset_with_approval_and_idempotency,
)
from tools import add_tool, get_weather

from tether.tool_registry import TerminalToolConfig
from tether.types import AgentOutcome

LAST_TURN = make_agent_config(terminal_tool=TerminalToolConfig(), max_turns=2)


def test_another_tool_on_the_last_turn_runs_then_the_run_ends_without_an_answer():
    first = make_tool_call(name="add_tool", arguments={"num": 1})
    last = make_tool_call(name="add_tool", arguments={"num": 2})  # not the terminal tool
    client = make_result_only_client([make_tool_call_result(first), make_tool_call_result(last)])
    agent = make_agent(registry=make_registry([add_tool]), client=client, config=LAST_TURN)

    response = agent.execute(goal="Goal")

    names = [type(e.event).__name__ for e in agent.event_repo.get_run_record(response.id).entries]
    assert names.count("ToolCallFinished") == 2  # the last turn's tool ran
    assert response.outcome == AgentOutcome.TURN_BUDGET_EXCEEDED  # and no answer


def test_a_tool_needing_approval_on_the_last_turn_still_asks_a_person():
    registry = make_registry_with_toolset(
        make_toolset_with_approval_and_idempotency(
            tools=[get_weather], approval_required=True, is_idempotent=True
        )
    )
    first = make_tool_call(name="get_weather", arguments={"city": "Chennai"})
    client = make_result_only_client([make_tool_call_result(first)])
    config = make_agent_config(terminal_tool=TerminalToolConfig(), max_turns=1)
    agent = make_agent(registry=registry, client=client, config=config)

    response = agent.execute(goal="Goal")

    # A person is asked to approve a call whose result no model turn can use.
    assert response.outcome == AgentOutcome.WAITING
