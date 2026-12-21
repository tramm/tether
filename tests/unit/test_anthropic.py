"""The Anthropic Messages adapter on a fake SDK (docs/anthropic_adapter.md).

Responses are hand-written in the API's JSON shape; recorded ones live in
tests/fixtures/ (step 3 of Part 3)."""

from typing import Any

import anthropic
import httpx
import pytest
from builders import (
    make_agent,
    make_agent_config,
    make_client_config,
    make_fake_client,
    make_registry,
)
from tools import get_horoscope

from tether import (
    AgentOutcome,
    ApiType,
    ClientConfig,
    StopReason,
    ToolResult,
    ToolResults,
)
from tether.anthropic import AnthropicModel
from tether.anthropic.api import forced_tool_choice_allowed
from tether.errors import ApiError, ApiRateLimitError, ApiTransientError
from tether.types import AUTO, AssistantTurn, Context, Message, Named


def message(content: list[dict[str, Any]], stop: str, usage: dict[str, int] | None = None,
            stop_details: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-5-5",
        "content": content, "stop_reason": stop, "stop_sequence": None, "stop_details": stop_details,
        "usage": usage or {"input_tokens": 100, "output_tokens": 20,
                           "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0},
    }


def tool_use(call_id: str, name: str = "get_horoscope", **arguments: Any) -> dict[str, Any]:
    return {"type": "tool_use", "id": call_id, "name": name, "input": arguments or {"sign": "leo"}}


def text(value: str) -> dict[str, Any]:
    return {"type": "text", "text": value}


def call(response: dict[str, Any], model: str = "claude-sonnet-5-5", choice: Any = AUTO) -> tuple[Any, Any]:
    client = make_fake_client(ApiType.ANTHROPIC, script=[response])
    client.api.config = make_client_config(ApiType.ANTHROPIC, model=model)
    context = Context([Message("You read horoscopes.", "message", "system"), Message("Leo?", "message", "user")])
    result = client.call(context, make_registry([get_horoscope]).get_tools(), 500, choice)
    return result, client.calls[0]


# --- parse --------------------------------------------------------------------


def test_single_tool_call():
    result, _ = call(message([text("Looking."), tool_use("toolu_1")], "tool_use"))
    assert result.status == StopReason.TOOL_CALLS
    assert [(c.id, c.name, c.arguments) for c in result.tool_calls] == [("toolu_1", "get_horoscope", {"sign": "leo"})]
    # the assistant turn is kept as the API returned it, for replay
    assert result.output == [{"role": "assistant", "content": [text("Looking."), tool_use("toolu_1")]}]


def test_parallel_tool_calls():
    result, _ = call(message([tool_use("toolu_1"), tool_use("toolu_2", sign="aries")], "tool_use"))
    assert [c.id for c in result.tool_calls] == ["toolu_1", "toolu_2"]


def test_truncated():
    result, _ = call(message([text("The stars say")], "max_tokens"))
    assert (result.status, result.stop_detail) == (StopReason.TRUNCATED, "max_output_tokens")


def test_refusal_keeps_its_category():
    details = {"type": "refusal", "category": "cyber", "explanation": "declined"}
    result, _ = call(message([], "refusal", stop_details=details))
    assert result.status == StopReason.REFUSAL
    assert result.stop_detail == "refusal - cyber - declined"


@pytest.mark.parametrize("stop", ["model_context_window_exceeded", "pause_turn", "something_new"])
def test_other_stops_are_errors(stop: str):
    result, _ = call(message([text("x")], stop))
    assert result.status == StopReason.ERROR


def test_end_turn_text_is_joined_and_thinking_is_not_text():
    thinking = {"type": "thinking", "thinking": "", "signature": "sig"}
    result, _ = call(message([thinking, text("Fortune "), text("favours you.")], "end_turn"))
    assert (result.status, result.text) == (StopReason.DONE, "Fortune favours you.")
    assert result.output[0]["content"][0] == thinking  # replayed unchanged


def test_end_turn_without_text_is_empty():
    result, _ = call(message([], "end_turn"))
    assert result.status == StopReason.EMPTY


def test_usage_input_counts_cached_tokens():
    usage = {"input_tokens": 50, "cache_read_input_tokens": 1000, "cache_creation_input_tokens": 200,
             "output_tokens": 30}
    result, _ = call(message([text("ok")], "end_turn", usage))
    assert result.usage == {"input_tokens": 1250, "output_tokens": 30, "cached_tokens": 1000,
                            "cache_write_tokens": 200, "total_tokens": 1280}


# --- render -------------------------------------------------------------------


def test_request_shape():
    _, request = call(message([text("ok")], "end_turn"))
    assert request["model"] == "claude-sonnet-5-5"
    assert request["max_tokens"] == 500
    assert request["system"] == [{"type": "text", "text": "You read horoscopes."}]
    assert request["messages"] == [{"role": "user", "content": [text("Leo?")]}]
    assert request["cache_control"] == {"type": "ephemeral"}
    assert request["tool_choice"] == {"type": "auto"}
    [tool] = request["tools"]
    assert tool["name"] == "get_horoscope" and "input_schema" in tool
    assert not {"thinking", "temperature", "top_p", "top_k"} & request.keys()


def test_forced_choice_is_sent_where_the_model_accepts_it():
    result, request = call(message([text("ok")], "end_turn"), model="claude-haiku-5-5",
                           choice=Named("get_horoscope"))
    assert request["tool_choice"] == {"type": "tool", "name": "get_horoscope"}
    assert result.raw["tool_choice_sent"] == {"type": "tool", "name": "get_horoscope"}


def test_forced_choice_becomes_auto_where_the_model_rejects_it_and_the_result_says_so():
    result, request = call(message([text("ok")], "end_turn"), model="claude-sonnet-5-5",
                           choice=Named("get_horoscope"))
    assert request["tool_choice"] == {"type": "auto"}
    assert result.raw["tool_choice_sent"] == {"type": "auto"}


def test_thinking_is_sent_only_when_configured():
    configured = AnthropicModel(
        ClientConfig(model="claude-haiku-5-5", thinking={"type": "disabled"}), None  # type: ignore[arg-type]
    )
    context = Context([Message("Leo?", "message", "user")])
    assert configured.render(context, [], 500, AUTO)["thinking"] == {"type": "disabled"}
    default = AnthropicModel(ClientConfig(model="claude-haiku-5-5"), None)  # type: ignore[arg-type]
    assert "thinking" not in default.render(context, [], 500, AUTO)


def test_forced_choice_override_wins():
    assert forced_tool_choice_allowed("claude-sonnet-5-5", override=True)
    assert not forced_tool_choice_allowed("claude-haiku-5-5", override=False)
    assert not forced_tool_choice_allowed("anthropic.claude-opus-5-5")


def test_history_replay_tool_results_and_the_notice():
    model = AnthropicModel(make_client_config(ApiType.ANTHROPIC), None)  # type: ignore[arg-type]
    turn = {"role": "assistant", "content": [{"type": "thinking", "thinking": "", "signature": "s"},
                                             tool_use("toolu_1"), tool_use("toolu_2")]}
    context = Context([
        Message("Leo?", "message", "user"),
        AssistantTurn([turn]),
        ToolResults([ToolResult("toolu_1", "get_horoscope", "sunny"),
                     ToolResult("toolu_2", "get_horoscope", "denied", is_error=True)]),
        Message("This is your last turn: call submit_result.", "message", "user"),
    ])
    request = model.render(context, [], 500, AUTO)
    assert request["messages"] == [
        {"role": "user", "content": [text("Leo?")]},
        turn,  # unchanged, thinking block included
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "toolu_1", "content": "sunny", "is_error": False},
            {"type": "tool_result", "tool_use_id": "toolu_2", "content": "denied", "is_error": True},
            text("This is your last turn: call submit_result."),  # after the results, same message
        ]},
    ]
    assert "tools" not in request and "tool_choice" not in request


# --- errors -------------------------------------------------------------------

REQUEST = httpx.Request("POST", "https://api.anthropic.com/v1/messages")


def status_error(cls: type[anthropic.APIStatusError], status: int) -> anthropic.APIStatusError:
    return cls("boom", response=httpx.Response(status, request=REQUEST), body=None)


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (status_error(anthropic.RateLimitError, 429), ApiRateLimitError),
        (status_error(anthropic.InternalServerError, 500), ApiTransientError),
        (status_error(anthropic.OverloadedError, 529), ApiTransientError),
        (anthropic.APIConnectionError(request=REQUEST), ApiTransientError),
        (anthropic.APITimeoutError(request=REQUEST), ApiTransientError),
    ],
)
def test_transient_errors(error: Exception, expected: type[Exception]):
    model = make_fake_client(ApiType.ANTHROPIC, exception=error).api
    with pytest.raises(expected):
        model.send({"model": "claude-sonnet-5-5", "max_tokens": 1, "messages": []})


SPEND_CAP_BODY = {
    "type": "error",
    "error": {
        "type": "rate_limit_error",
        "message": "You have reached your monthly spend limit.",
        "details": {"error_code": "enforced_spend_limit_reached"},
    },
}


def spend_cap_error() -> anthropic.RateLimitError:
    # The shape the API reference gives: a 429, rate_limit_error, no retry-after header.
    return anthropic.RateLimitError(
        f"Error code: 429 - {SPEND_CAP_BODY}",
        response=httpx.Response(429, request=REQUEST, json=SPEND_CAP_BODY),
        body=SPEND_CAP_BODY,
    )


def test_spend_cap_is_permanent_not_a_rate_limit():
    model = make_fake_client(ApiType.ANTHROPIC, exception=spend_cap_error()).api
    with pytest.raises(ApiError) as raised:
        model.send({"model": "claude-haiku-5-5", "max_tokens": 1, "messages": []})
    assert not isinstance(raised.value, ApiTransientError)
    assert raised.value.code == "enforced_spend_limit_reached"
    assert "spend cap" in str(raised.value)


def test_a_spend_cap_fails_the_run_after_one_call():
    """Not retried (one call), the run FAILED, the code recorded and not retryable."""
    client = make_fake_client(ApiType.ANTHROPIC, exception=spend_cap_error())
    agent = make_agent(ApiType.ANTHROPIC, make_registry([get_horoscope]), client,
                       make_agent_config(terminal_tool=None))
    response = agent.execute(goal="Horoscope for leo")
    assert response.outcome == AgentOutcome.FAILED
    assert len(client.calls) == 1
    assert response.error_info is not None
    assert response.error_info["code"] == "enforced_spend_limit_reached"
    assert response.error_info["retryable"] is False


@pytest.mark.parametrize("cls,status", [(anthropic.BadRequestError, 400), (anthropic.AuthenticationError, 401),
                                        (anthropic.NotFoundError, 404)])
def test_permanent_errors(cls: type[anthropic.APIStatusError], status: int):
    model = make_fake_client(ApiType.ANTHROPIC, exception=status_error(cls, status)).api
    with pytest.raises(ApiError) as raised:
        model.send({"model": "claude-sonnet-5-5", "max_tokens": 1, "messages": []})
    assert not isinstance(raised.value, ApiTransientError) and raised.value.code == status


def test_provider_turns_sdk_retries_off(monkeypatch: pytest.MonkeyPatch):
    from tether import AnthropicProvider

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-used")
    provider = AnthropicProvider(ClientConfig(model="claude-sonnet-5-5", timeout_s=9))
    assert provider.client.max_retries == 0 and provider.client.timeout == 9


# --- through the loop ---------------------------------------------------------


def test_a_run_through_the_agent_loop():
    script = [
        message([tool_use("toolu_1")], "tool_use"),
        message([text("A good week for Leo.")], "end_turn"),
    ]
    client = make_fake_client(ApiType.ANTHROPIC, script=script)
    agent = make_agent(ApiType.ANTHROPIC, make_registry([get_horoscope]), client,
                       make_agent_config(terminal_tool=None, max_output_tokens_per_call=200))
    response = agent.execute(goal="Horoscope for leo")
    assert response.outcome == AgentOutcome.COMPLETED
    second = client.calls[1]["messages"]
    assert second[1]["content"] == [tool_use("toolu_1")]
    assert second[2]["content"][0]["type"] == "tool_result"
    assert second[2]["content"][0]["tool_use_id"] == "toolu_1"


def test_recorded_run_replays():
    """A real claude-haiku-5-5 run (tests/fixtures/single_tool_call_anthropic.json,
    recorded with tests/fixture_recorder.py): get_weather, then a thinking block
    and submit_result. Replayed offline, it completes with the same typed answer,
    the first assistant turn goes back unchanged, and usage sums the three input
    fields as the API reported them."""
    from conftest import load_fixture
    from tools import get_weather

    from tether import TerminalToolConfig, ToolRegistry

    fixture = load_fixture("single_tool_call_anthropic")
    registry = ToolRegistry()
    registry.add(get_horoscope)
    registry.add(get_weather)
    client = make_fake_client(ApiType.ANTHROPIC, script=fixture)
    config = make_agent_config(terminal_tool=TerminalToolConfig(), max_turns=4, input_token_budget=50_000,
                               output_token_budget=10_000, max_output_tokens_per_call=2_000)
    response = make_agent(ApiType.ANTHROPIC, registry, client, config).execute(
        goal="whats the weather like in Chennai"
    )
    assert response.outcome == AgentOutcome.COMPLETED
    assert "windy" in str(getattr(response.raw, "answer", "")).lower()
    assert client.calls[1]["messages"][1]["content"] == fixture[0]["content"]  # replayed as recorded
    second = client.results[1]
    assert any(b["type"] == "thinking" and b.get("signature") for b in second.output[0]["content"])
    usage = fixture[1]["usage"]
    expected_input = usage["input_tokens"] + usage["cache_read_input_tokens"] + usage["cache_creation_input_tokens"]
    assert second.usage["input_tokens"] == expected_input
    assert second.usage["cached_tokens"] == usage["cache_read_input_tokens"]
