"""The OpenAI adapters send a strict tool in strict mode, with its strict schema."""

import pytest
from pydantic import BaseModel

from tether import ClientConfig, OpenAIProvider, TerminalToolConfig, ToolRegistry
from tether.openai.api import CompletionsModel, ResponsesModel
from tether.tool_registry import strict_schema


class Payload(BaseModel):
    answer: str


def terminal(strict: bool):
    reg = ToolRegistry()
    reg.register_terminal_tool(TerminalToolConfig(payload=Payload, strict=strict))
    assert reg.terminal_tool is not None
    return reg.terminal_tool


@pytest.fixture
def config(monkeypatch: pytest.MonkeyPatch) -> ClientConfig:
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    return ClientConfig(model="gpt-test")


def test_chat_completions_sends_strict_tools_strictly(config: ClientConfig):
    model = CompletionsModel(config, OpenAIProvider(config))
    strict, plain = model._to_tool_params([terminal(True), terminal(False)])  # pyright: ignore[reportPrivateUsage]
    assert strict["function"].get("strict") is True
    assert strict["function"]["parameters"] == strict_schema(terminal(True).schema)
    assert "strict" not in plain["function"]
    assert plain["function"]["parameters"] == terminal(False).schema


def test_responses_sends_strict_tools_strictly(config: ClientConfig):
    model = ResponsesModel(config, OpenAIProvider(config))
    strict, plain = model._format_tool_schema([terminal(True), terminal(False)])  # pyright: ignore[reportPrivateUsage]
    assert strict["strict"] is True
    assert strict["parameters"] == strict_schema(terminal(True).schema)
    assert plain["strict"] is False
