"""Render tests: hand-built Context in, the request each Model would send out.

`Model.render` is pure, so no fake SDK and no canned response are involved.
"""

import json
from typing import Any

import pytest
from builders import (
    make_assistant_turn,
    make_context,
    make_model_on_fake,
    make_registry,
    make_tool_call,
    make_tool_results,
)
from tools import add_tool

from tether import AUTO, ApiType, Named, ToolRegistry
from tether.types import Context, Message

ALL = [ApiType.RESPONSES, ApiType.COMPLETIONS, ApiType.CONVERSE]


def render(
    api_type: ApiType,
    context: Context,
    registry: ToolRegistry | None = None,
    tool_choice: Any = AUTO,
) -> dict[str, Any]:
    model, _ = make_model_on_fake(api_type)
    tools = (registry or make_registry([add_tool])).get_tools()
    return model.render(context, tools, 50, tool_choice)


def sequence(api_type: ApiType, request: dict[str, Any]) -> list[Any]:
    return request["input"] if api_type == ApiType.RESPONSES else request["messages"]


# --- Converse ----------------------------------------------------------------


def test_converse_folds_results_into_one_user_message():
    calls = [make_tool_call(name="add_tool", arguments={"num": i}) for i in range(3)]
    context = make_context()
    context.add_item(make_assistant_turn(ApiType.CONVERSE, calls))
    context.add_item(make_tool_results(calls, errors=frozenset({calls[2].id})))

    messages = render(ApiType.CONVERSE, context)["messages"]

    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    blocks = messages[-1]["content"]
    assert [b["toolResult"]["toolUseId"] for b in blocks] == [c.id for c in calls]
    assert blocks[0]["toolResult"]["content"] == [{"text": f"result for {calls[0].id}"}]


def test_converse_omits_tool_config_for_empty_registry():
    request = render(ApiType.CONVERSE, make_context(), registry=ToolRegistry())
    assert "toolConfig" not in request
    assert set(request) == {"modelId", "messages", "inferenceConfig"}
    assert request["inferenceConfig"] == {"maxTokens": 50}


def test_converse_system_is_one_entry():
    request = render(ApiType.CONVERSE, make_context(system="BASE\nINSTRUCTION"))
    assert request["system"] == [{"text": "BASE\nINSTRUCTION"}]
    assert [m["role"] for m in request["messages"]] == ["user"]


def test_converse_omits_system_when_absent():
    assert "system" not in render(ApiType.CONVERSE, make_context())


@pytest.mark.parametrize(
    "tool_choice,expected",
    [(AUTO, {"auto": {}}), (Named("add_tool"), {"tool": {"name": "add_tool"}})],
)
def test_converse_tool_choice(tool_choice: Any, expected: dict[str, Any]):
    request = render(ApiType.CONVERSE, make_context(), tool_choice=tool_choice)
    assert request["toolConfig"]["toolChoice"] == expected
    assert [t["toolSpec"]["name"] for t in request["toolConfig"]["tools"]] == [
        "add_tool"
    ]


def test_converse_user_message_after_results_is_folded_in():
    """Converse rejects consecutive user messages; a notice joins the results."""
    calls = [make_tool_call(name="add_tool", arguments={"num": 1})]
    context = make_context()
    context.add_item(make_assistant_turn(ApiType.CONVERSE, calls))
    context.add_item(make_tool_results(calls))
    context.add_item(Message("last turn", "text", "user"))

    messages = render(ApiType.CONVERSE, context)["messages"]

    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert messages[-1]["content"][-1] == {"text": "last turn"}
    assert "toolResult" in messages[-1]["content"][0]


# --- OpenAI ------------------------------------------------------------------


@pytest.mark.parametrize("api_type", [ApiType.RESPONSES, ApiType.COMPLETIONS])
def test_openai_tool_output_is_encoded_once(api_type: ApiType):
    calls = [make_tool_call(name="add_tool", arguments={"num": 1})]
    context = make_context()
    context.add_item(make_assistant_turn(api_type, calls))
    context.add_item(make_tool_results(calls))

    items = sequence(api_type, render(api_type, context))
    if api_type == ApiType.RESPONSES:
        outputs = [
            i["output"] for i in items if i.get("type") == "function_call_output"
        ]
    else:
        outputs = [i["content"] for i in items if i.get("role") == "tool"]
    assert outputs == [f"result for {calls[0].id}"]


@pytest.mark.parametrize(
    "api_type,tool_choice,expected",
    [
        (ApiType.RESPONSES, AUTO, "auto"),
        (
            ApiType.RESPONSES,
            Named("add_tool"),
            {"type": "function", "name": "add_tool"},
        ),
        (ApiType.COMPLETIONS, AUTO, "auto"),
        (
            ApiType.COMPLETIONS,
            Named("add_tool"),
            {"type": "function", "function": {"name": "add_tool"}},
        ),
    ],
)
def test_openai_tool_choice(api_type: ApiType, tool_choice: Any, expected: Any):
    request = render(api_type, make_context(), tool_choice=tool_choice)
    assert request["tool_choice"] == expected


def test_completions_messages_carry_role_and_content_only():
    items = sequence(
        ApiType.COMPLETIONS, render(ApiType.COMPLETIONS, make_context(system="SYS"))
    )
    assert items == [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "goal"},
    ]


# --- all three ---------------------------------------------------------------


@pytest.mark.parametrize("api_type", ALL)
def test_tool_schema_has_no_root_title_or_description(api_type: ApiType):
    request = render(api_type, make_context())
    match api_type:
        case ApiType.RESPONSES:
            [tool] = request["tools"]
            params = tool["parameters"]
        case ApiType.COMPLETIONS:
            [tool] = request["tools"]
            params = tool["function"]["parameters"]
        case ApiType.CONVERSE:
            [tool] = request["toolConfig"]["tools"]
            params = tool["toolSpec"]["inputSchema"]["json"]
    assert "title" not in params and "description" not in params
    assert params["additionalProperties"] is False
    assert json.dumps(params)  # serialisable
