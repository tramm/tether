import datetime
from typing import Annotated, Any

from pydantic import Field

from tether import add_tool as tool
from tether.tool_registry import Tool, ToolRegistry

_registry = ToolRegistry()


def get_registry():
    _registry.add(list_vendors)
    _registry.add(get_vendor_record)
    _registry.add(get_contract)
    _registry.add(schedule_reminder)
    return _registry


@tool
def list_vendors(
    category: Annotated[str, Field(description="category of the purchase items")],
) -> dict[int, str]:
    """Get a list of vendors for this category of purchase"""

    if not category or not type(category) == str:
        raise AttributeError("Need a sign to predict your day")

    return {1: "ram enterprises inc"}


@tool
def get_vendor_record(
    vendor_id: Annotated[int, Field(description="vendor id")],
) -> dict[str, Any]:
    """Get vendor db record based on the vendor id."""

    if not vendor_id or not type(vendor_id) == int:
        raise AttributeError("Invalid vendor id")
    record = {"id": 1, "start_date": "25-10-2025", "contract_period": 12}
    return record


@tool
def get_contract(
    vendor_id: Annotated[int, Field(description="vendor id")],
) -> str:
    """Get vendor contract based on the vendor id."""

    if not vendor_id or not type(vendor_id) == int:
        raise AttributeError("Invalid vendor id")
    return f"{vendor_id}: do not pay this vendor within 30 days"


@tool
def schedule_reminder(
    vendor_id: Annotated[int, Field(description="vendor id")],
    reminder_date: Annotated[datetime.datetime, Field(description="date for reminder")],
    note: Annotated[str, Field(description="Note on the reminder")],
) -> str:
    """Schedule reminder for contract renewal."""

    if not vendor_id or not type(vendor_id) == int:
        raise AttributeError("Invalid vendor id")
    return f"reminder set for {reminder_date} with note {note} for {vendor_id}"


tool_list: list[Tool] = [
    list_vendors,
    get_vendor_record,
    get_contract,
    schedule_reminder,
]
