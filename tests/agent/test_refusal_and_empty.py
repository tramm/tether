import pytest
from builders import make_agent, make_agent_config, make_fake_client

from tether import ApiType
from tether.types import AgentOutcome, StopReason


@pytest.mark.parametrize(
    "registry_str,api_type,mock_data",
    [
        ("registry_horoscope", ApiType.COMPLETIONS, "refusal_synthetic_completions"),
        ("registry_horoscope", ApiType.RESPONSES, "refusal_synthetic"),
    ],
)
def test_refusal_message(
    registry_str: str, api_type: ApiType, mock_data: str, request: pytest.FixtureRequest
):
    goal, registry = request.getfixturevalue(registry_str)
    client = make_fake_client(api_type)
    client.add_fake_results(request.getfixturevalue(mock_data))
    agent = make_agent(api_type, registry, client)
    response = agent.execute(goal=goal)
    final_response = client.results[-1]
    assert final_response.status == StopReason.REFUSAL
    assert response.outcome == AgentOutcome.REFUSED


@pytest.mark.parametrize(
    "registry_str,api_type,mock_data",
    [
        # ("registry_horoscope", ApiType.COMPLETIONS, "refusal_synthetic_completions"),
        ("registry_horoscope", ApiType.RESPONSES, "multi_message_response_synthetic"),
    ],
)
def test_multi_meesage_response(
    registry_str: str, api_type: ApiType, mock_data: str, request: pytest.FixtureRequest
):
    goal, registry = request.getfixturevalue(registry_str)
    client = make_fake_client(api_type)
    client.add_fake_results(request.getfixturevalue(mock_data))
    # a text answer, so no terminal tool (with one, text is a failure)
    agent = make_agent(api_type, registry, client, make_agent_config(terminal_tool=None))
    response = agent.execute(goal=goal)
    final_response = client.results[-1]
    assert final_response.status == StopReason.DONE
    assert "\n" in response.text
