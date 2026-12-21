import pytest
from builders import make_agent, make_model
from conftest import CustomTool, custom_terminal_tool

from tether import AgentConfig, AgentOutcome, ApiType
from tether.events import ModelCallStarted


def assert_requests_rebuild(agent, run_id: str) -> None:
    """Every model call's messages rebuild from the log and match the
    hash it recorded, with real provider output in the context."""
    run = agent.event_repo.get_run_record(run_id)
    calls = [i for i, e in enumerate(run.log) if isinstance(e, ModelCallStarted)]
    assert calls
    for index in calls:
        agent.messages_sent(run, index)


@pytest.mark.parametrize(
    "registry_str,api_type",
    [
        (
            "registry_basic_weather",
            ApiType.CONVERSE,
        ),
        (
            "registry_basic_weather",
            ApiType.RESPONSES,
        ),
        (
            "registry_basic_weather",
            ApiType.COMPLETIONS,
        ),
    ],
)
@pytest.mark.slow
def test_completed_call(
    registry_str: str, api_type: ApiType, request: pytest.FixtureRequest
):

    goal, registry = request.getfixturevalue(registry_str)
    client = make_model(api_type)
    config = AgentConfig(
        max_turns=3,
        input_token_budget=1000,
        output_token_budget=1000,
        terminal_tool=None,
    )
    agent = make_agent(api_type, registry, client, config)
    response = agent.execute(goal=goal)
    assert "windy" in response.text
    assert response.outcome == AgentOutcome.COMPLETED
    assert_requests_rebuild(agent, response.id)


@pytest.mark.parametrize(
    "registry_str,api_type",
    [
        (
            "registry_basic_weather",
            ApiType.CONVERSE,
        ),
        (
            "registry_basic_weather",
            ApiType.RESPONSES,
        ),
        (
            "registry_basic_weather",
            ApiType.COMPLETIONS,
        ),
    ],
)
@pytest.mark.slow
def test_without_terminal_tool(
    registry_str: str, api_type: ApiType, request: pytest.FixtureRequest
):

    goal, registry = request.getfixturevalue(registry_str)
    client = make_model(api_type)
    config = AgentConfig(
        max_turns=3,
        input_token_budget=1000,
        output_token_budget=1000,
        terminal_tool=None,
    )
    agent = make_agent(api_type, registry, client, config)
    print(agent.config)
    response = agent.execute(goal=goal)
    assert "windy" in response.text
    assert response.outcome == AgentOutcome.COMPLETED
    assert_requests_rebuild(agent, response.id)


@pytest.mark.parametrize(
    "registry_str,api_type",
    [
        (
            "registry_basic_weather",
            ApiType.CONVERSE,
        ),
        (
            "registry_basic_weather",
            ApiType.RESPONSES,
        ),
        (
            "registry_basic_weather",
            ApiType.COMPLETIONS,
        ),
    ],
)
@pytest.mark.slow
def test_with_custom_terminal_tool(
    registry_str: str, api_type: ApiType, request: pytest.FixtureRequest
):

    goal, registry = request.getfixturevalue(registry_str)
    client = make_model(api_type)
    config = AgentConfig(
        max_turns=3,
        input_token_budget=1000,
        output_token_budget=1000,
        terminal_tool=custom_terminal_tool,
    )
    agent = make_agent(api_type, registry, client, config)
    response = agent.execute(goal=goal)
    print(response.raw)
    tool = CustomTool.model_validate(response.raw)
    assert "windy" in tool.answer and tool.confidence > 80
    assert_requests_rebuild(agent, response.id)


@pytest.mark.parametrize(
    "api_type", [ApiType.CONVERSE, ApiType.RESPONSES, ApiType.COMPLETIONS]
)
@pytest.mark.slow
def test_raising_tool_ends_via_terminal(
    api_type: ApiType, request: pytest.FixtureRequest
):
    """The only tool always raises; the model must give up through submit_result.
    Whether it reports cannot_complete or needs_input is the model's call."""
    goal, registry = request.getfixturevalue("registry_with_error_raise")
    client = make_model(api_type)
    config = AgentConfig(
        max_turns=5,
        input_token_budget=5000,
        output_token_budget=5000,
    )
    agent = make_agent(api_type, registry, client, config)
    response = agent.execute(goal=goal)
    assert response.outcome in {AgentOutcome.FAILED, AgentOutcome.INPUT_NEEDED}
    assert_requests_rebuild(agent, response.id)


@pytest.mark.parametrize("api_type", [ApiType.RESPONSES])
@pytest.mark.slow
def test_turns_exhaustion(api_type: ApiType, request: pytest.FixtureRequest):
    goal, registry = request.getfixturevalue("registry_reminders")
    client = make_model(api_type)
    config = AgentConfig(
        max_turns=2,
        input_token_budget=1000,
        output_token_budget=1000,
        terminal_tool=None,
    )
    agent = make_agent(api_type, registry, client, config)
    response = agent.execute(goal=goal)
    assert response.outcome == AgentOutcome.TURN_BUDGET_EXCEEDED


@pytest.mark.slow
def test_anthropic_tool_then_terminal_answer(request: pytest.FixtureRequest):
    """claude-haiku-5-5 through the whole loop: a tool call, then the typed
    answer through the terminal tool; every request rebuilds from the log."""
    from tether import TerminalToolConfig

    goal, registry = request.getfixturevalue("registry_basic_weather")
    client = make_model(ApiType.ANTHROPIC)
    config = AgentConfig(
        max_turns=4,
        input_token_budget=50_000,
        output_token_budget=10_000,
        max_output_tokens_per_call=2_000,
        terminal_tool=TerminalToolConfig(),
    )
    agent = make_agent(ApiType.ANTHROPIC, registry, client, config)
    response = agent.execute(goal=goal)
    assert response.outcome == AgentOutcome.COMPLETED
    assert "windy" in str(response.raw).lower()
    assert_requests_rebuild(agent, response.id)
