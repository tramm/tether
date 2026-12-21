"""Model.parse against the stop-reason table in docs/decisions.md.

Converse: one synthetic fixture per stop reason. Responses and Chat: the
recorded single-call fixtures with the status / finish_reason swapped.
"""

import copy
from typing import Any

import pytest
from builders import make_model_on_fake
from conftest import load_fixture
from fake_client import parse_response

from tether import ApiType, StopReason


def parse(api_type: ApiType, response: dict[str, Any]):
    model, _ = make_model_on_fake(api_type)
    return model.parse(parse_response(api_type, response))


CONVERSE = [
    ("end_turn", "single_tool_call_converse", -1, StopReason.DONE),
    ("end_turn (no text)", "synthetic/converse/empty_call", -1, StopReason.EMPTY),
    ("tool_use", "single_tool_call_converse", 0, StopReason.TOOL_CALLS),
    ("max_tokens", "synthetic/converse/stop_max_tokens", 0, StopReason.TRUNCATED),
    ("stop_sequence", "synthetic/converse/stop_stop_sequence", 0, StopReason.DONE),
    (
        "guardrail_intervened",
        "synthetic/converse/stop_guardrail_intervened",
        0,
        StopReason.ERROR,
    ),
    (
        "content_filtered",
        "synthetic/converse/stop_content_filtered",
        0,
        StopReason.FILTERED,
    ),
    (
        "malformed_model_output",
        "synthetic/converse/stop_malformed_model_output",
        0,
        StopReason.ERROR,
    ),
    (
        "malformed_tool_use",
        "synthetic/converse/stop_malformed_tool_use",
        0,
        StopReason.ERROR,
    ),
    (
        "model_context_window_exceeded",
        "synthetic/converse/stop_model_context_window_exceeded",
        0,
        StopReason.ERROR,
    ),
]


@pytest.mark.parametrize("label,fixture_name,index,expected", CONVERSE)
def test_converse_stop_reason(
    label: str, fixture_name: str, index: int, expected: StopReason
):
    response = load_fixture(fixture_name)[index]
    result = parse(ApiType.CONVERSE, response)
    assert result.status == expected, label
    assert result.usage["input_tokens"] == response["usage"]["inputTokens"]
    assert result.output == [response["output"]["message"]]


def test_converse_unknown_stop_reason_is_an_error():
    response = copy.deepcopy(load_fixture("single_tool_call_converse")[-1])
    response["stopReason"] = "something_new"
    result = parse(ApiType.CONVERSE, response)
    assert result.status == StopReason.ERROR
    assert "something_new" in result.stop_detail


def test_converse_tool_use_without_tool_blocks_has_no_calls():
    response = copy.deepcopy(load_fixture("single_tool_call_converse")[-1])
    response["stopReason"] = "tool_use"
    result = parse(ApiType.CONVERSE, response)
    assert result.status == StopReason.TOOL_CALLS
    assert result.tool_calls == []


COMPLETIONS = [
    ("stop", StopReason.DONE),
    ("length", StopReason.TRUNCATED),
    ("content_filter", StopReason.FILTERED),
    ("function_call", StopReason.ERROR),  # legacy value, no analogue
]


@pytest.mark.parametrize("finish_reason,expected", COMPLETIONS)
def test_completions_finish_reason(finish_reason: str, expected: StopReason):
    response = copy.deepcopy(load_fixture("single_tool_call_completions")[-1])
    response["choices"][0]["finish_reason"] = finish_reason
    assert parse(ApiType.COMPLETIONS, response).status == expected


def test_completions_tool_calls():
    response = load_fixture("single_tool_call_completions")[0]
    result = parse(ApiType.COMPLETIONS, response)
    assert result.status == StopReason.TOOL_CALLS
    assert len(result.tool_calls) == 1


RESPONSES = [
    ("completed", None, StopReason.DONE),
    ("incomplete", "max_output_tokens", StopReason.TRUNCATED),
    ("incomplete", "content_filter", StopReason.FILTERED),
    ("incomplete", None, StopReason.ERROR),
    ("failed", None, StopReason.ERROR),
    ("cancelled", None, StopReason.ERROR),
]


@pytest.mark.parametrize("status,reason,expected", RESPONSES)
def test_responses_status(status: str, reason: str | None, expected: StopReason):
    response = copy.deepcopy(load_fixture("single_tool_call")[-1])
    response["status"] = status
    response["incomplete_details"] = {"reason": reason} if reason else None
    assert parse(ApiType.RESPONSES, response).status == expected


def test_responses_tool_calls():
    response = load_fixture("single_tool_call")[0]
    result = parse(ApiType.RESPONSES, response)
    assert result.status == StopReason.TOOL_CALLS
    assert len(result.tool_calls) == 1
