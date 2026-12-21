from typing import Annotated, Literal, Self

from pydantic import BaseModel, Field, model_validator

TERMINAL_TOOL_TEMPLATE = """
When you have the complete answer, call `{name}` with it. 
This is the only way to finish — do not reply with the answer as text. 
Do not call `{name}` alongside other tools in the same turn.
"""

LAST_TURN_NOTICE_TEMPLATE = """
This is your last turn. Call `{name}` now with the best answer you have,
or with outcome `cannot_complete` and the reason.
"""

LAST_TURN_ANSWER_NOTICE_TEMPLATE = """
This is your last turn. Call `{name}` now with the best answer you have.
"""

INPUT_TOOL_TEMPLATE = """
If you need information only the user can give, call `{name}` with one clear
question. The run pauses until the user answers; the answer comes back as the
result of that call.
"""


class FinalAnswer(BaseModel):
    answer: Annotated[str, Field(description="summary final result")]


class AskUser(BaseModel):
    """Arguments of the built-in tool that asks the user a question."""

    question: Annotated[str, Field(description="one clear question for the user")]


class TerminalTool(BaseModel):
    outcome: Literal["completed", "cannot_complete", "needs_input"]
    payload: BaseModel | None = None
    reason: str | None = None

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.outcome == "completed" and self.payload is None:
            raise ValueError("payload is required when outcome is 'completed'")
        if self.outcome != "completed" and not self.reason:
            raise ValueError("reason is required when outcome is not 'completed'")
        return self
