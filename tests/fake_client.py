"""Fakes for the SDK seam.

ReplayEngine  - returns scripted responses in order and records every call's kwargs.
make_sdk_client - the attribute path each model walks, as SimpleNamespaces
                  ending in the engine. A wrong path raises AttributeError.
FakeProvider  - hands the shaped client to a real Model.
FakeModel     - real Model on a FakeProvider; keeps the Context and Results
                seen by the loop and exposes the captured requests.
FakeResultModel - scripted Result objects, no Model, no SDK.
"""

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, cast

from openai.types.chat import ChatCompletion
from openai.types.responses import Response

from tether import (
    AUTO,
    ApiType,
    ClientConfig,
    Model,
    Provider,
    Result,
    ToolChoice,
)
from tether.errors import AgentError
from tether.tool_registry import Tool
from tether.types import Context

Script = list[Any]


def parse_response(api_type: ApiType, item: Any) -> Any:
    if not isinstance(item, dict):
        return item
    item = cast(dict[str, Any], item)
    match api_type:
        case ApiType.RESPONSES:
            return Response.model_validate(item)
        case ApiType.COMPLETIONS:
            return ChatCompletion.model_validate(item)
        case ApiType.CONVERSE | ApiType.ANTHROPIC:
            return item


class ReplayEngine:
    calls: list[dict[str, Any]]
    script: Script

    def __init__(self, api_type: ApiType, script: Script | None = None):
        self.api_type = api_type
        self.script = list(script or [])
        self.calls = []

    def set_script(self, script: Script) -> None:
        self.script = list(script)
        self.calls = []

    def next(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if len(self.calls) > len(self.script):
            raise AgentError("Fake client ran out of scripted responses")
        item = self.script[len(self.calls) - 1]
        if isinstance(item, BaseException):
            raise item
        return parse_response(self.api_type, item)


def make_sdk_client(api_type: ApiType, create: Callable[..., Any]) -> Any:
    match api_type:
        case ApiType.RESPONSES:
            return SimpleNamespace(responses=SimpleNamespace(create=create))
        case ApiType.COMPLETIONS:
            return SimpleNamespace(
                chat=SimpleNamespace(completions=SimpleNamespace(create=create))
            )
        case ApiType.CONVERSE:
            return SimpleNamespace(converse=create)
        case ApiType.ANTHROPIC:
            return SimpleNamespace(messages=SimpleNamespace(create=create))


class FakeProvider(Provider[Any]):
    engine: ReplayEngine

    def __init__(
        self,
        api_type: ApiType,
        script: Script | None = None,
        exception: Exception | None = None,
    ):
        # `exception` raises on every call; a script can also carry exceptions
        # as items to fail some calls and answer others.
        self.engine = ReplayEngine(api_type, script)
        create = self.engine.next
        if exception:

            def create(**kwargs: Any) -> Any:
                self.engine.calls.append(kwargs)
                raise exception

        self._client = make_sdk_client(api_type, create)

    @property
    def client(self) -> Any:
        return self._client


class FakeModel(Model[Any]):
    """Real Model on a fake SDK. Records what the loop handed it."""

    context: Context
    results: list[Result]

    def __init__(
        self,
        config: ClientConfig,
        model: type[Model[Any]],
        api_type: ApiType,
        provider: FakeProvider | None = None,
    ):
        self.results = []
        self.tool_choices: list[ToolChoice] = []
        self.provider = provider or FakeProvider(api_type)
        self.api = model(config, self.provider)

    def add_fake_results(self, responses: Script):
        self.provider.engine.set_script(responses)

    @property
    def calls(self) -> list[dict[str, Any]]:
        """kwargs of every SDK call, i.e. the rendered requests."""
        return self.provider.engine.calls

    def render(
        self,
        context: Context,
        tools: list[Tool],
        max_call_tokens: int,
        tool_choice: ToolChoice,
    ) -> dict[str, Any]:
        return self.api.render(context, tools, max_call_tokens, tool_choice)

    def send(self, request: dict[str, Any]) -> Any:
        return self.api.send(request)

    def parse(self, response: Any) -> Result:
        return self.api.parse(response)

    def call(
        self,
        context: Context,
        tools: list[Tool],
        max_call_tokens: int,
        tool_choice: ToolChoice = AUTO,
    ) -> Result:
        self.context = context
        self.tool_choices.append(tool_choice)
        result = self.api.call(context, tools, max_call_tokens, tool_choice)
        self.results.append(result)
        return result


class FakeResultModel(Model[Any]):
    """Scripted Result objects. Drives the loop with no Model or SDK."""

    context: Context
    results: list[Result]
    calls: int

    def __init__(self, results: list[Result]):
        self.results = results
        self.tool_choices: list[ToolChoice] = []
        self.calls = 0

    def render(
        self,
        context: Context,
        tools: list[Tool],
        max_call_tokens: int,
        tool_choice: ToolChoice,
    ) -> dict[str, Any]:
        raise NotImplementedError("scripted results only")

    def send(self, request: dict[str, Any]) -> Any:
        raise NotImplementedError("scripted results only")

    def parse(self, response: Any) -> Result:
        raise NotImplementedError("scripted results only")

    def call(
        self,
        context: Context,
        tools: list[Tool],
        max_call_tokens: int,
        tool_choice: ToolChoice = AUTO,
    ) -> Result:
        self.context = context
        self.tools = tools
        self.tool_choices.append(tool_choice)
        if self.calls >= len(self.results):
            raise AgentError("Fake client ran out of scripted results")
        result = self.results[self.calls]
        self.calls += 1
        return result
