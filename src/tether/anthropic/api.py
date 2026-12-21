"""The Anthropic Messages API behind the `Model` interface.

Design and its reasons: docs/anthropic_adapter.md. In short:
- the system prompt is the top-level `system`; assistant turns are replayed as
  the content blocks the API returned, unchanged (thinking blocks included);
- a turn's tool results go in one user message, each with `is_error`, and a
  user message that follows them (the last-turn notice) is appended to that
  message as a text block, after the results;
- `input_tokens` from the API excludes cached tokens, so the run's input is the
  sum of the three input fields;
- caching is automatic (top-level `cache_control`) on every request;
- models that reject a forced `tool_choice` get `auto` instead, and the result
  records the choice actually sent, so the run's log shows the downgrade;
- thinking is left at the model's default; no sampling parameters are sent.
"""

from typing import Any, cast

import anthropic

from ..errors import ApiError, ApiRateLimitError, ApiTransientError
from ..logs import capture_content, get_logger
from ..model import Model
from ..tool_registry import Tool, ToolResults
from ..types import (
    ApiType,
    Auto,
    Context,
    Message,
    Named,
    Result,
    StopReason,
    ToolCall,
    ToolChoice,
)

logger = get_logger(__name__)

# Models that return a 400 for tool_choice "any" or "tool" (docs/anthropic_adapter.md, section 0).
REJECTS_FORCED_TOOL_CHOICE = frozenset(
    {
        "claude-sonnet-5-5",
        "claude-opus-5-5",
        "claude-fable-5-1",
        "claude-fable-5-2",
        "claude-mythos-5-1",
        "claude-mythos-5-2",
    }
)

CACHE_CONTROL = {"type": "ephemeral"}


def forced_tool_choice_allowed(model: str, override: bool | None = None) -> bool:
    """Whether `tool_choice` may force a tool on this model; `override` wins."""
    if override is not None:
        return override
    return model.removeprefix("anthropic.") not in REJECTS_FORCED_TOOL_CHOICE


class AnthropicModel(Model[anthropic.Anthropic]):
    api_type = ApiType.ANTHROPIC

    # --- render -----------------------------------------------------------------

    def _to_tool_params(self, tools: list[Tool]) -> list[dict[str, Any]]:
        return [
            {"name": tool.name, "description": tool.description or " ", "input_schema": tool.schema}
            for tool in tools
        ]

    def _to_tool_choice(self, tool_choice: ToolChoice) -> dict[str, Any]:
        match tool_choice:
            case Auto():
                return {"type": "auto"}
            case Named(name=name):
                if forced_tool_choice_allowed(self.config.model, self.config.forced_tool_choice):
                    return {"type": "tool", "name": name}
                # Forcing is rejected on this model: the last-turn notice still asks for
                # the tool; the result records that "auto" was sent.
                return {"type": "auto"}

    def _messages(self, context: Context) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        for item in context.messages:
            if isinstance(item, ToolResults):
                messages.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": result.id,
                                "content": result.text,
                                "is_error": result.is_error,
                            }
                            for result in item.results
                        ],
                    }
                )
            elif isinstance(item, Message):
                if item.role != "user":
                    continue  # the system prompt goes in `system`
                block = {"type": "text", "text": item.content}
                if messages and messages[-1]["role"] == "user":
                    # After tool results (the last-turn notice): same message, results first.
                    messages[-1]["content"].append(block)
                else:
                    messages.append({"role": "user", "content": [block]})
            else:
                messages += item.items  # the assistant message as the API returned it
        return messages

    def render(
        self,
        context: Context,
        tools: list[Tool],
        max_call_tokens: int,
        tool_choice: ToolChoice,
    ) -> dict[str, Any]:
        request: dict[str, Any] = {
            "model": self.config.model,
            "max_tokens": max_call_tokens,
            "messages": self._messages(context),
            "cache_control": CACHE_CONTROL,
        }
        if system := context.get_system_prompts():
            request["system"] = [{"type": "text", "text": system}]
        if self.config.thinking is not None:
            request["thinking"] = dict(self.config.thinking)
        if tools:
            request["tools"] = self._to_tool_params(tools)
            request["tool_choice"] = self._to_tool_choice(tool_choice)
        return request

    # --- send -------------------------------------------------------------------

    def send(self, request: dict[str, Any]) -> dict[str, Any]:
        """The response as a dict, with the tool_choice that was sent."""
        if capture_content():
            logger.debug("anthropic request %s", request)
        try:
            create: Any = self.client.messages.create  # overloads; the request is a plain dict
            response: Any = create(**request)
        except anthropic.RateLimitError as error:
            if _is_spend_cap(error):
                # Same 429 as a rate limit, but retrying cannot help: permanent.
                raise ApiError(
                    f"monthly spend cap reached ({SPEND_CAP}): {error}",
                    code=SPEND_CAP,
                    request=request,
                    response=_error_body(error),
                ) from error
            raise ApiRateLimitError(str(error)) from error
        except anthropic.APIConnectionError as error:  # includes APITimeoutError
            raise ApiTransientError(str(error), code=type(error).__name__) from error
        except anthropic.APIStatusError as error:
            # 5xx: InternalServerError, 503, 504, and OverloadedError (529).
            if error.status_code >= 500:
                raise ApiTransientError(str(error), code=error.status_code) from error
            raise ApiError(
                str(error), code=error.status_code, request=request, response=_error_body(error)
            ) from error
        message = cast(
            dict[str, Any], response if isinstance(response, dict) else response.model_dump(mode="json")
        )
        if capture_content():
            logger.debug("anthropic response %s", message)
        return {"message": message, "tool_choice_sent": request.get("tool_choice")}

    # --- parse ------------------------------------------------------------------

    def parse(self, response: dict[str, Any]) -> Result:
        message: dict[str, Any] = response["message"]
        blocks: list[dict[str, Any]] = list(message.get("content") or [])
        text = "".join(b["text"] for b in blocks if b.get("type") == "text" and b.get("text"))
        tool_calls = [
            ToolCall(b["id"], b["name"], b.get("input") or {}) for b in blocks if b.get("type") == "tool_use"
        ]
        reason, detail = _stop(message, text)
        output = [{"role": "assistant", "content": blocks}]
        raw = {"message": message, "tool_choice_sent": response.get("tool_choice_sent")}
        return Result(text, _usage(message.get("usage") or {}), output, tool_calls, raw, reason, detail)


def _stop(message: dict[str, Any], text: str) -> tuple[StopReason, str]:
    match message.get("stop_reason"):
        case "end_turn" | "stop_sequence":
            return (StopReason.DONE, "") if text else (StopReason.EMPTY, "Empty response")
        case "tool_use":
            return StopReason.TOOL_CALLS, ""
        case "max_tokens":
            return StopReason.TRUNCATED, "max_output_tokens"
        case "refusal":
            details: dict[str, Any] = message.get("stop_details") or {}
            parts = [str(details[k]) for k in ("category", "explanation") if details.get(k)]
            return StopReason.REFUSAL, " - ".join(["refusal", *parts])
        case "model_context_window_exceeded" | "pause_turn" as reason:
            return StopReason.ERROR, f"Incomplete Output - {reason}"
        case unknown:
            return StopReason.ERROR, f"Unknown stop reason - {unknown}"


def _usage(usage: dict[str, Any]) -> dict[str, Any]:
    """`input_tokens` excludes cached tokens; the run's input is all three fields."""
    uncached = int(usage.get("input_tokens") or 0)
    cache_read = int(usage.get("cache_read_input_tokens") or 0)
    cache_write = int(usage.get("cache_creation_input_tokens") or 0)
    output = int(usage.get("output_tokens") or 0)
    total_input = uncached + cache_read + cache_write
    return {
        "input_tokens": total_input,
        "output_tokens": output,
        "cached_tokens": cache_read,
        "cache_write_tokens": cache_write,
        "total_tokens": total_input + output,
    }


SPEND_CAP = "enforced_spend_limit_reached"


def _is_spend_cap(error: anthropic.APIStatusError) -> bool:
    """A 429 whose body names the monthly spend cap (error.details.error_code),
    as the API reference describes it; not yet observed in this project."""
    body = error.body
    if not isinstance(body, dict):
        return False
    inner = cast(dict[str, Any], body).get("error")
    if not isinstance(inner, dict):
        return False
    details = cast(dict[str, Any], inner).get("details")
    return isinstance(details, dict) and cast(dict[str, Any], details).get("error_code") == SPEND_CAP


def _error_body(error: anthropic.APIStatusError) -> object:
    try:
        return error.response.json()
    except Exception:  # noqa: BLE001 - the body is best-effort context
        return None
