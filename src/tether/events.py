import hashlib
import json
from dataclasses import dataclass
from enum import Enum, auto
from typing import Annotated, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Discriminator, TypeAdapter

from .model import Model
from .tool_registry import (
    TerminalToolConfig,
    Tool,
    ToolCall,
    ToolRegistry,
    ToolResult,
    ToolResults,
)
from .errors import AgentError
from .types import AssistantTurn, Context, Message, Named, Result, ToolChoice, WaitKind


class ActionType(Enum):
    CallModel = auto()
    RunTool = auto()
    ApproveRequest = auto()


@dataclass
class ModelRequest:
    context: Context  # as sent: the derived context, plus the notice if any
    tools: list[Tool]
    tool_choice: ToolChoice
    max_tokens: int
    # The last-turn notice step added to the context (not in the derived one).
    notice: str | None = None


Sent = Message | AssistantTurn | ToolResults
_SENT: TypeAdapter[list[Sent]] = TypeAdapter(list[Sent])


def context_hash(messages: list[Sent]) -> str:
    """A stable hash of the messages a model call was sent, as they are
    written to the log (JSON), so a context rebuilt from the log can be
    checked against it."""
    dumped = json.dumps(_SENT.dump_python(messages, mode="json"), sort_keys=True)
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest()


class RunStarted(BaseModel):
    goal: str
    system_prompt: str
    config_hash: str | None
    registry_hash: str | None
    # Which agent of an AgentApp started the run; None in logs written before
    # agents had names, or by an agent without one.
    agent_name: str | None = None
    event_name: Literal["RunStarted"] = "RunStarted"
    model_config = ConfigDict(arbitrary_types_allowed=True)


# TODO A model call started should have the fully created request which a Model can use - no transformations after this and the handler needs to create this
class ModelCallStarted(BaseModel):
    """What a model call was made with. The messages themselves are not
    copied: they are derived from the log before this line (rule 2), and
    `Agent.messages_sent` rebuilds them and checks them against the hash."""

    context_hash: str | None = None
    message_count: int | None = None
    tools: list[str] = []  # names offered; schemas are in RunStarted's registry hash
    forced_tool: str | None = None  # the tool the model had to call (last turn), else auto
    max_tokens: int | None = None
    notice: str | None = None  # the last-turn notice added to this request only
    # Legacy: older versions copied every message here; read, never written.
    messages: list[Message | AssistantTurn | ToolResults] | None = None
    event_name: Literal["ModelCallStarted"] = "ModelCallStarted"
    model_config = ConfigDict(arbitrary_types_allowed=True)


class ModelCallFinished(BaseModel):
    response: Result
    event_name: Literal["ModelCallFinished"] = "ModelCallFinished"
    model_config = ConfigDict(arbitrary_types_allowed=True)


class ToolCallStarted(BaseModel):
    tool_call: ToolCall
    event_name: Literal["ToolCallStarted"] = "ToolCallStarted"
    model_config = ConfigDict(arbitrary_types_allowed=True)


class ToolCallFinished(BaseModel):
    result: ToolResult
    is_terminal: bool
    event_name: Literal["ToolCallFinished"] = "ToolCallFinished"
    model_config = ConfigDict(arbitrary_types_allowed=True)


class ApprovalRequestStarted(BaseModel):
    tool_call: ToolCall
    event_name: Literal["ApprovalRequestStarted"] = "ApprovalRequestStarted"
    model_config = ConfigDict(arbitrary_types_allowed=True)


class ApprovalRequestFinished(BaseModel):
    tool_call: ToolCall
    approvers: list[str]
    event_name: Literal["ApprovalRequestFinished"] = "ApprovalRequestFinished"
    model_config = ConfigDict(arbitrary_types_allowed=True)


class ApprovalDenied(BaseModel):
    tool_call: ToolCall
    approvers: list[str]
    # The approver's reason, as given with the answer.
    comment: str | None = None
    event_name: Literal["ApprovalDenied"] = "ApprovalDenied"
    model_config = ConfigDict(arbitrary_types_allowed=True)


class ApprovalGranted(BaseModel):
    tool_call: ToolCall
    approvers: list[str]
    # The approver's reason, as given with the answer.
    comment: str | None = None
    event_name: Literal["ApprovalGranted"] = "ApprovalGranted"
    model_config = ConfigDict(arbitrary_types_allowed=True)


class OutcomeResolved(BaseModel):
    tool_result: ToolResult | None = None
    approver: str
    event_name: Literal["OutcomeResolved"] = "OutcomeResolved"
    model_config = ConfigDict(arbitrary_types_allowed=True)


class ToolCallNotRun(BaseModel):
    """A person stated that an interrupted call did not act. The call is
    reopened: derive moves it from started back to new, its approval kept, so
    the same call runs again with no model call and no new approval. Written
    only while the run awaits a resolution on that call."""

    tool_call: ToolCall
    stated_by: str
    comment: str | None = None
    event_name: Literal["ToolCallNotRun"] = "ToolCallNotRun"
    model_config = ConfigDict(arbitrary_types_allowed=True)


class WaitExpired(BaseModel):
    """Nobody answered the request the run was suspended on within the
    app's limit for that kind of wait; written by the worker. An expired
    approval or question becomes an error result for the call and the run
    continues; an expired resolution ends the run as Failed."""

    tool_call: ToolCall
    waited_for: WaitKind
    limit_seconds: float
    event_name: Literal["WaitExpired"] = "WaitExpired"
    model_config = ConfigDict(arbitrary_types_allowed=True)


class RunCancelled(BaseModel):
    """A person asked for the run to stop. The run ends as Cancelled on its
    next derive; a step already running finishes and is recorded first."""

    by: str
    reason: str | None = None
    event_name: Literal["RunCancelled"] = "RunCancelled"


class Failure(BaseModel):
    """Legacy: written by older versions when a handler left no result.
    Nothing writes it now (a missing result raises); kept so old logs read."""

    error: str
    event_name: Literal["Failure"] = "Failure"


Event = Annotated[
    RunStarted
    | ModelCallStarted
    | ModelCallFinished
    | ToolCallStarted
    | ToolCallFinished
    | ApprovalRequestStarted
    | ApprovalRequestFinished
    | ApprovalDenied
    | ApprovalGranted
    | OutcomeResolved
    | ToolCallNotRun
    | RunCancelled
    | WaitExpired
    | Failure,
    Discriminator("event_name"),
]


@dataclass
class Action(Protocol):
    def started(self) -> Event:
        raise NotImplementedError()

    def finished(self) -> Event:
        raise NotImplementedError()


def no_result(action: Action) -> AgentError:
    """A handler returned without setting its action's result: a bug, never
    an outcome. Raised rather than logged, so it fails once instead of the
    step being derived and run again forever."""
    return AgentError(f"{type(action).__name__}: handler left no result")


@dataclass
class CallModelAction(Action):
    request: ModelRequest
    model: Model
    result: Result | None = None
    type: ActionType = ActionType.CallModel

    def started(self) -> Event:
        request = self.request
        messages = request.context.messages
        choice = request.tool_choice
        return ModelCallStarted(
            context_hash=context_hash(messages),
            message_count=len(messages),
            tools=[tool.name for tool in request.tools],
            forced_tool=choice.name if isinstance(choice, Named) else None,
            max_tokens=request.max_tokens,
            notice=request.notice,
        )

    def finished(self) -> Event:
        if self.result is None:
            raise no_result(self)
        return ModelCallFinished(response=self.result)


@dataclass
class RunToolAction(Action):
    tool_call: ToolCall
    registry: ToolRegistry
    terminal_tool: TerminalToolConfig | None = None
    result: ToolResult | None = None
    type: ActionType = ActionType.RunTool

    def started(self) -> Event:
        return ToolCallStarted(tool_call=self.tool_call)

    def finished(self) -> Event:
        is_terminal = (
            self.terminal_tool is not None
            and self.tool_call.name == self.terminal_tool.name
        )
        if self.result is None:
            raise no_result(self)
        return ToolCallFinished(result=self.result, is_terminal=is_terminal)


@dataclass
class RequestApprovalAction(Action):
    tool_call: ToolCall
    registry: ToolRegistry
    approvers: list[str] | None = None
    type: ActionType = ActionType.ApproveRequest

    def started(self) -> Event:
        return ApprovalRequestStarted(tool_call=self.tool_call)

    def finished(self) -> Event:
        if self.approvers is None:
            raise no_result(self)
        if not self.approvers:
            # Nobody can approve: a denial, so the model is told and the
            # run carries on (add_tool already refuses a static empty list).
            return ApprovalDenied(
                tool_call=self.tool_call,
                approvers=[],
                comment="no approvers configured",
            )
        return ApprovalRequestFinished(approvers=self.approvers, tool_call=self.tool_call)
