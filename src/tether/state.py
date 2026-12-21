from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel

from .tool_registry import ToolCall
from .types import Context, ToolChoice


@dataclass
class ModelCallPending:
    context: Context
    tool_choice: ToolChoice
    # Set by derive on the last turn; step adds it to the request.
    notice: str | None = None


@dataclass
class ToolCallPending:
    calls: list[ToolCall]


@dataclass
class Done:
    raw: object

    @property
    def text(self):
        if isinstance(self.raw, str):
            return self.raw

    @property
    def model(self):
        if isinstance(self.raw, BaseModel):
            return self.raw


@dataclass
class Failed:
    reason: str
    error_info: dict[str, object] | None = None


@dataclass
class Refused:
    reason: str
    error_info: dict[str, object] | None = None


@dataclass
class BudgetExceeded:
    reason: str
    kind: Literal["INPUT_TOKENS", "OUTPUT_TOKENS", "MINIMUM_VIABLE_TOKENS", "TURNS"]


@dataclass
class ApprovalPending:
    tool_call: ToolCall


@dataclass
class AwaitingApproval:
    tool_call: ToolCall


@dataclass
class AwaitingResolution:
    tool_call: ToolCall


@dataclass
class AwaitingInput:
    """Suspended on an external tool call (e.g. the built-in input tool)
    until a person supplies its result."""

    tool_call: ToolCall


@dataclass
class InputNeeded:
    """Final: the terminal tool said `needs_input` (only offered when the
    agent has no input tool). Not resumable."""

    question: str


@dataclass
class Cancelled:
    """Final: a person cancelled the run (RunCancelled)."""

    by: str
    reason: str | None = None


Suspended = AwaitingApproval | AwaitingResolution | AwaitingInput
# The run is over: nothing resumes it.
Final = Done | Failed | BudgetExceeded | Refused | InputNeeded | Cancelled
# Where a run stops for now: over (Final), or waiting on a person (Suspended).
Terminal = Final | Suspended
State = ModelCallPending | ToolCallPending | ApprovalPending | Terminal
