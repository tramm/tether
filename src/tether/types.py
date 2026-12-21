from dataclasses import dataclass
from enum import Enum, StrEnum, auto
from typing import Any, Literal, cast

from pydantic import BaseModel

from .tool_registry import ToolCall, ToolResult, ToolResults

Role = Literal["user", "system", "developer", "assistant"]


@dataclass
class Message:
    content: str
    type: str
    role: Role

    def to_dict(self) -> dict[str, object]:
        return {"role": self.role, "content": self.content, "type": self.type}

    def __str__(self) -> str:
        return str(self.to_dict())


@dataclass
class AssistantTurn:
    items: list[Any]


class Context:
    messages: list[Message | AssistantTurn | ToolResults]

    def __init__(
        self, messages: list[Message | AssistantTurn | ToolResults] | None = None
    ) -> None:
        self.messages: list[Message | AssistantTurn | ToolResults] = messages or []

    def add_item(self, message: Message | AssistantTurn | ToolResults) -> None:
        self.messages.append(message)

    def get_system_prompts(self) -> str:
        """The system prompt (the first message when its role is system), or ""."""
        message = self.messages[0]
        if (
            isinstance(message, Message)
            and message.role == "system"
            and message.content
        ):
            return message.content
        else:
            return ""

    # # TODO fix the __str__
    # def __str__(self) -> str:
    #     _str = ""
    #     for message in self.messages:
    #         _str.join(str(message))
    #     return _str


class AgentOutcome(Enum):
    COMPLETED = auto()  # completed with goal achieved
    INPUT_NEEDED = auto()  # Agent needs additional input to continue
    # Waiting on a person (approval, an answer, a resolution); resumes once
    # they act. AgentResponse.waiting says what to answer.
    WAITING = auto()
    STALLED = auto()  # Agent unable to continue meaningfully - same tool calls or empty response / tool calls  - happens probably before tokens exceeded or turns exceeded
    FAILED = (
        auto()
    )  # Exceptions occured while processing - timeouts, unrecoverable tool errors etc
    TOKEN_BUDGET_EXCEEDED = auto()
    TURN_BUDGET_EXCEEDED = auto()
    REFUSED = auto()  # Model refused request
    CANCELLED = auto()  # A person cancelled the run


WaitKind = Literal["approval", "input", "resolution"]


@dataclass(frozen=True)
class Waiting:
    """What a WAITING run needs from a person, and the call to answer."""

    kind: WaitKind
    tool_call_id: str
    tool_name: str


@dataclass
class AgentResponse:
    raw: object
    outcome: AgentOutcome
    error_info: dict[str, object] | None = None
    id: str = ""
    # Set when the outcome is WAITING.
    waiting: Waiting | None = None

    @property
    def model(self):
        if isinstance(self.raw, BaseModel):
            return self.raw

    @property
    def text(self) -> str:
        if isinstance(self.raw, str):
            return self.raw
        else:
            return ""


class ApiType(Enum):
    RESPONSES = "responses"
    COMPLETIONS = "completions"
    CONVERSE = "converse"
    ANTHROPIC = "anthropic"


class StopReason(Enum):
    DONE = auto()  # stop / completed, no tool calls
    TOOL_CALLS = auto()  # model wants tools
    TRUNCATED = auto()  # length / incomplete:max_output_tokens
    FILTERED = auto()  # content_filter
    EMPTY = auto()  # No response and No tool calls
    REFUSAL = auto()
    ERROR = auto()  # failed


@dataclass
class Result:
    text: str | None
    usage: dict[str, Any]
    output: list[
        dict[str, Any]
    ]  # this call's assistant items, replayed verbatim next call
    tool_calls: list[ToolCall]
    raw: object
    status: StopReason
    stop_detail: str


def api_error_info(result: Result) -> dict[str, object] | None:
    """The details of a model call that failed with an API error, as the
    model handler recorded them; None for any other result."""
    raw: object = result.raw
    if result.status is not StopReason.ERROR or not isinstance(raw, dict):
        return None
    info: object = cast(dict[str, object], raw).get("api_error")
    return cast(dict[str, object], info) if isinstance(info, dict) else None


@dataclass(frozen=True)
class Auto:
    """Model decides whether to call a tool."""


@dataclass(frozen=True)
class Named:
    """Model must call the named tool."""

    name: str


ToolChoice = Auto | Named
AUTO = Auto()


@dataclass
class Usage:
    input_token_used: int = 0
    output_token_used: int = 0


@dataclass
class Budget:
    input_token_budget: int
    output_token_budget: int

    def is_exhausted(self, usage: Usage) -> tuple[bool, bool]:
        return (
            usage.input_token_used > self.input_token_budget,
            usage.output_token_used > self.output_token_budget,
        )

    def remaining_output_tokens(self, usage: Usage) -> int:
        return self.output_token_budget - usage.output_token_used


class ToolCallPendingReason(StrEnum):
    new = "new"
    started = "started"
    approval_request_started = "approval_request_started"
    approval_requested = "approval_requested"
    approval_granted = "approval_granted"
    finished = "finished"


@dataclass
class PendingToolCall:
    id: str
    status: ToolCallPendingReason
    tool_call: ToolCall
    result: ToolResult | None = None
    is_terminal: bool | None = None
    # Survives the later ToolCallStarted, so an approved call interrupted
    # mid-run is not asked about again.
    approved: bool = False
