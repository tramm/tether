import pytest
from builders import make_agent, make_fake_client

from tether import AgentOutcome, ApiType


@pytest.mark.parametrize(
    "registry_str,api_type,mock_data",
    [
        (
            "registry_horoscope",
            ApiType.RESPONSES,
            "empty_call_responses",
        ),
        (
            "registry_horoscope",
            ApiType.COMPLETIONS,
            "empty_call_completions",
        ),
        ("registry_horoscope", ApiType.CONVERSE, "empty_call_converse"),
    ],
)
def test_empty_outputs(
    registry_str: str, api_type: ApiType, mock_data: str, request: pytest.FixtureRequest
):
    goal, registry = request.getfixturevalue(registry_str)
    client = make_fake_client(api_type)
    client.add_fake_results(request.getfixturevalue(mock_data))
    agent = make_agent(api_type, registry, client)
    response = agent.execute(goal=goal)
    assert response.outcome == AgentOutcome.FAILED
    assert "Empty" in response.text
