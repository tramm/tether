from dataclasses import asdict, dataclass
from typing import Any, Protocol

from .tool_registry import InputToolConfig, TerminalToolConfig


class MustRetry(Protocol):
    max_retries: int = 3


DEFAULT_TERMINAL_CONFIG = TerminalToolConfig()


@dataclass(frozen=True)
class AgentConfig:  # everything the loop reads
    terminal_tool: TerminalToolConfig | None = DEFAULT_TERMINAL_CONFIG
    # Opt-in: lets the model ask the user and suspend until answered. With it,
    # the terminal tool no longer offers `needs_input`.
    input_tool: InputToolConfig | None = None
    max_turns: int = 3
    input_token_budget: int = 1000
    output_token_budget: int = 1000
    max_output_tokens_per_call: int = 250
    min_viable_call: int = 150

    @property
    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        del d["terminal_tool"]
        return d

    # ... later: tool_choice policy, stall thresholds


@dataclass(frozen=True)
class ClientConfig(MustRetry):  # everything the adapter reads
    model: str
    max_retries: int = 3
    timeout_s: int = 30
    # converse
    region: str = "ap-south-1"
    # anthropic: whether tool_choice may force a tool; None = known from the model
    # (docs/anthropic_adapter.md, section 0)
    forced_tool_choice: bool | None = None
    # anthropic: sent as the request's `thinking` when set (for example
    # {"type": "disabled"}); None leaves the model's default
    thinking: dict[str, Any] | None = None
