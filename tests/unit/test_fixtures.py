from typing import Any

import pytest
from builders import make_agent, make_agent_config, make_fake_client
from openai.types.chat import ChatCompletion

from tether import ApiType


def test_if_tool_call_present(single_tool_call_completions: list[dict[str, Any]]):
    call = single_tool_call_completions[0]
    choice = call["choices"][0]
    assert choice["message"]["tool_calls"] is not None


def test_single_tool_call_loop(single_tool_call_completions: list[Any]):
    call_one = ChatCompletion.model_validate(single_tool_call_completions[0])
    assert call_one.choices[0].finish_reason == "tool_calls"


@pytest.mark.parametrize(
    "registry_str,api_type,mock_data",
    [
        ("registry_horoscope", ApiType.COMPLETIONS, "single_tool_call_completions"),
        ("registry_horoscope", ApiType.RESPONSES, "single_tool_call"),
        ("registry_horoscope", ApiType.CONVERSE, "single_tool_call_converse"),
    ],
)
def test_single_call_fake_client(
    registry_str: str, api_type: ApiType, mock_data: str, request: pytest.FixtureRequest
):
    goal, registry = request.getfixturevalue(registry_str)
    client = make_fake_client(api_type)
    client.add_fake_results(request.getfixturevalue(mock_data))
    agent = make_agent(api_type, registry, client, make_agent_config())
    response = agent.execute(goal=goal)
    assert "otter" in response.text
