"""Test 8: parallel tool calls survive parse, dispatch and render.

Pipeline: parallel fixture in, the second rendered request out. The tool
results in that request pair one-to-one with the tool calls of the first
response, same ids, same order. Parse: the same fixture into Model.parse gives
one ToolCall per tool-call block, so a pipeline failure can be localised.
"""

from typing import Any

import pytest
from builders import make_agent, make_fake_client, make_model_on_fake
from conftest import load_fixture
from fake_client import parse_response

from tether import ApiType, StopReason

CASES = [
    (ApiType.RESPONSES, "parallel_tool_call"),
    (ApiType.COMPLETIONS, "parallel_tool_call_completions"),
    (ApiType.CONVERSE, "synthetic/converse/parallel_tool_call"),
]


def tool_call_ids(api_type: ApiType, response: dict[str, Any]) -> list[str]:
    """Ids of the tool calls in one raw fixture response."""
    match api_type:
        case ApiType.RESPONSES:
            return [
                item["call_id"]
                for item in response["output"]
                if item["type"] == "function_call"
            ]
        case ApiType.COMPLETIONS:
            calls: list[dict[str, Any]] = (
                response["choices"][0]["message"]["tool_calls"] or []
            )
            return [call["id"] for call in calls]
        case ApiType.CONVERSE:
            return [
                block["toolUse"]["toolUseId"]
                for block in response["output"]["message"]["content"]
                if "toolUse" in block
            ]


def tool_result_ids(api_type: ApiType, request: dict[str, Any]) -> list[str]:
    """Ids of the tool results in one captured request, in wire order.
    For Converse they must all sit in the last user message."""
    match api_type:
        case ApiType.RESPONSES:
            return [
                item["call_id"]
                for item in request["input"]
                if isinstance(item, dict) and item.get("type") == "function_call_output"
            ]
        case ApiType.COMPLETIONS:
            return [
                m["tool_call_id"]
                for m in request["messages"]
                if isinstance(m, dict) and m.get("role") == "tool"
            ]
        case ApiType.CONVERSE:
            last = request["messages"][-1]
            assert last["role"] == "user"
            # Results lead the message; a last-turn notice may follow as text.
            blocks = last["content"]
            results = [b for b in blocks if "toolResult" in b]
            assert blocks[: len(results)] == results
            return [block["toolResult"]["toolUseId"] for block in results]


@pytest.mark.parametrize("api_type,fixture_name", CASES)
def test_parse_one_tool_call_per_block(api_type: ApiType, fixture_name: str):
    fixture = load_fixture(fixture_name)
    parallel = [r for r in fixture if len(tool_call_ids(api_type, r)) > 1]
    assert parallel, "fixture has no parallel tool-call response"
    model, _ = make_model_on_fake(api_type)
    for response in parallel:
        result = model.parse(parse_response(api_type, response))
        assert result.status == StopReason.TOOL_CALLS
        assert [c.id for c in result.tool_calls] == tool_call_ids(api_type, response)


@pytest.mark.parametrize("api_type,fixture_name", CASES)
def test_results_paired_by_id_in_order(
    api_type: ApiType, fixture_name: str, request: pytest.FixtureRequest
):
    goal, registry = request.getfixturevalue("registry_reminders")
    fixture = load_fixture(fixture_name)
    client = make_fake_client(api_type, script=fixture)
    make_agent(api_type, registry, client).execute(goal=goal)

    tool_call_turns = [r for r in fixture if tool_call_ids(api_type, r)]
    assert any(len(tool_call_ids(api_type, r)) > 1 for r in tool_call_turns)
    # Request N+1 carries the results for response N.
    for index, response in enumerate(tool_call_turns):
        expected = tool_call_ids(api_type, response)
        sent = tool_result_ids(api_type, client.calls[index + 1])
        # Earlier turns' results are still in the request; the tail is this turn's.
        assert sent[-len(expected) :] == expected
