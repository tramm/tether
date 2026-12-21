from typing import Annotated

from pydantic import Field

from tether import add_tool as tool
from tether.tool_registry import ToolRegistry

_registry = ToolRegistry()


def get_registry():
    return _registry


@tool
def get_horoscope(
    sign: Annotated[str, Field(description="star sign of the person")],
) -> str:
    """Get today's horoscope for an astrological sign."""

    if not sign or not type(sign) == str:
        raise AttributeError("Need a sign to predict your day")
    return f"{sign}: Next Tuesday you will befriend a baby otter."
