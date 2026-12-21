from datetime import date
from typing import Annotated

from pydantic import Field

from tether.tool_registry import add_tool as tool


@tool
def get_weather_conditions(
    city: Annotated[str, Field(description="city travelling to")],
    date: Annotated[date, Field(description="date for temperature reading")],
):
    """Get weather condition for a particular dat in a city."""
    return f"Its windy in {city} on {date}"


@tool
def get_max_temperature(
    city: Annotated[str, Field(description="city travelling to")],
    date: Annotated[date, Field(description="date for temperature reading")],
):
    """Get Get a particular date's maximum temperature."""
    # can randomize later on
    temp = "90F"
    return f"Max temp on {date} in {city} is {temp} "


@tool
def cancel_travel_email(
    content: Annotated[
        str, Field(description="content for the travel cancellation email")
    ],
):
    """Cancel travel plans email sender."""
    agency = "wishful travels"
    email_id = "ram@mail.com"
    return f"mail with content - {content} - sent to the travel agency {agency} from address {email_id}"


@tool
def add_tool(num: int):
    """Simpe add 1 to a given number tool."""
    return num + 1


@tool
def get_weather(
    city: Annotated[str, Field(description="city for the weather forecast")],
):
    """Get weather forecast for a city."""
    return f"Its windy in {city}"


@tool
def get_account_balance_error(
    name: Annotated[str, Field(description="name of acccount holder")],
) -> int:
    """Find the balance of account holder."""

    if not name or not type(name) == str:
        raise AttributeError("Need a sign to predict your day")
    if "." in name:
        raise TypeError(
            "Name should not have special characters , try first_name last_name}"
        )
    else:
        return 100


@tool
def get_account_balance_permanent_error(
    name: Annotated[str, Field(description="name of acccount holder")],
) -> int:
    """Find the balance of account holder."""

    if not name or not type(name) == str:
        raise AttributeError("Need a sign to predict your day")
    if "." in name:
        raise TypeError(
            "Name should not have special characters , try first_name last_name}"
        )
    else:
        raise TypeError(
            "Cannot Find the user in the database - invalid first name or last name"
        )


@tool
def submit_result(
    summary: Annotated[str, Field(description="summary final result")],
    balance: Annotated[str, Field(description="balance computed for the account")],
) -> str:
    """Final response from the model"""

    if not summary or not type(summary) == str:
        raise AttributeError("Need a sign to predict your day")

    return summary + str(balance) + " is this accurate ? check this again ? "


@tool
def get_horoscope(
    sign: Annotated[str, Field(description="star sign of the person")],
) -> str:
    """Get today's horoscope for an astrological sign."""

    if not sign or not type(sign) == str:
        raise AttributeError("Need a sign to predict your day")
    return f"{sign}: Next Tuesday you will befriend a baby otter."


@tool
def no_args() -> str:
    """Get the time of day."""

    return "No args ..but fine"
