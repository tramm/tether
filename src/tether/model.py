from abc import ABC, abstractmethod
from typing import Any, ClassVar, Generic

from typing_extensions import TypeVar

from .config import ClientConfig
from .retry import retry
from .tool_registry import Tool
from .types import AUTO, ApiType, Context, Result, ToolChoice

ClientInterface = TypeVar("ClientInterface", default=Any)


class Provider(ABC, Generic[ClientInterface]):
    """Owns the SDK client. Tests inject one with a fake client behind it."""

    _client: ClientInterface
    config: ClientConfig

    def __init__(self, config: ClientConfig) -> None:
        self.config = config

    @property
    @abstractmethod
    def client(self) -> ClientInterface:
        raise NotImplementedError()


class Model(ABC, Generic[ClientInterface]):
    """One model behind one provider API.

    A call is render -> send -> parse. Subclasses implement the three
    provider-specific steps; `call` and its retry live here.
    """

    api_type: ClassVar[ApiType]
    _provider: Provider[ClientInterface]
    config: ClientConfig

    def __init__(self, config: ClientConfig, provider: Provider[ClientInterface]):
        self.config = config
        self._provider = provider

    @property
    def client(self) -> ClientInterface:
        return self._provider.client

    @abstractmethod
    def render(
        self,
        context: Context,
        tools: list[Tool],
        max_call_tokens: int,
        tool_choice: ToolChoice,
    ) -> dict[str, Any]:
        """Context and tools -> the kwargs handed to the SDK. Pure, no I/O."""
        raise NotImplementedError("Base class")

    @abstractmethod
    def send(self, request: dict[str, Any]) -> Any:
        """One SDK call. Maps SDK exceptions to ApiError / ApiTransientError."""
        raise NotImplementedError("Base class")

    @abstractmethod
    def parse(self, response: Any) -> Result:
        """Provider response -> Result with its StopReason."""
        raise NotImplementedError("Base class")

    @retry
    def call(
        self,
        context: Context,
        tools: list[Tool],
        max_call_tokens: int,
        tool_choice: ToolChoice = AUTO,
    ) -> Result:
        request = self.render(context, tools, max_call_tokens, tool_choice)
        return self.parse(self.send(request))
