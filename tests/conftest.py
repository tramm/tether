import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import builders
import pytest
from builders import make_registry
from pydantic import BaseModel, Field
from tools import (
    cancel_travel_email,
    get_account_balance_permanent_error,
    get_horoscope,
    get_max_temperature,
    get_weather,
    get_weather_conditions,
    submit_result,
)

from examples import APP_TOOLS
from tether import TerminalToolConfig, ToolRegistry


@pytest.fixture(autouse=True)
def sleeps():
    """Retry never sleeps in the suite; tests can read the requested delays."""
    requested: list[float] = []
    with patch("tether.retry.sleep", requested.append):
        yield requested


@pytest.fixture(autouse=True)
def run_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Run logs written through the builders land in a per-test folder."""
    path = tmp_path / "runs"
    monkeypatch.setattr(builders, "RUN_LOG_DIR", str(path))
    return path


def load_fixture(name: str) -> list[dict[str, Any]]:
    with open(Path("./tests/fixtures") / f"{name}.json", "r") as file:
        return json.load(file)


SYSTEM_PROMPT_WITH_TERMINAL_TOOL = """
You are a banking assistant. Use the provided tools to answer the user's goal.

When you have completed the task, call submit_result with a summary of what you
did and account balance if you are sure. Do not answer in plain text — the run only
ends when submit_result is called.

If you cannot proceed without more information from the user, call submit_result
with a summary explaining what you need.
"""


@pytest.fixture
def single_tool_call():
    with open(Path("./tests/fixtures/single_tool_call.json"), "r") as file:
        data = json.load(file)
    return data


@pytest.fixture
def empty_call_responses():
    with open(Path("./tests/fixtures/synthetic/empty_responses.json"), "r") as file:
        data = json.load(file)
    return data


@pytest.fixture
def empty_call_completions():
    with open(Path("./tests/fixtures/synthetic/empty_completions.json"), "r") as file:
        data = json.load(file)
    return data


@pytest.fixture
def single_tool_call_completions():
    with open(Path("./tests/fixtures/single_tool_call_completions.json"), "r") as file:
        data = json.load(file)
    return data


@pytest.fixture
def single_tool_call_converse():
    with open(Path("./tests/fixtures/single_tool_call_converse.json"), "r") as file:
        data = json.load(file)
    return data


@pytest.fixture
def parallel_tool_call_converse():
    with open(
        Path("./tests/fixtures/synthetic/converse/parallel_tool_call.json"),
        "r",
    ) as file:
        data = json.load(file)
    return data


@pytest.fixture
def empty_call_converse():
    with open(
        Path("./tests/fixtures/synthetic/converse/empty_call.json"),
        "r",
    ) as file:
        data = json.load(file)
    return data


@pytest.fixture
def parallel_tool_call():
    with open(Path("./tests/fixtures/parallel_tool_call.json"), "r") as file:
        data = json.load(file)
    return data


@pytest.fixture
def parallel_tool_call_completions():
    with open(
        Path("./tests/fixtures/parallel_tool_call_completions.json"), "r"
    ) as file:
        data = json.load(file)
    return data


@pytest.fixture
def refusal_synthetic():
    with open(Path("./tests/fixtures/synthetic/refusal.json"), "r") as file:
        data = json.load(file)
    return data


@pytest.fixture
def refusal_synthetic_completions():
    with open(Path("./tests/fixtures/synthetic/refusal_completions.json"), "r") as file:
        data = json.load(file)
    return data


@pytest.fixture
def multi_message_response_synthetic():
    with open(
        Path("./tests/fixtures/synthetic/muti_message_response.json"), "r"
    ) as file:
        data = json.load(file)
    return data


@pytest.fixture
def load_evet_repo():
    return load_fixture("synthtic/events/1.jsonl")


@pytest.fixture
def registry_reminders():
    return (
        "Which active SaaS vendors renew in the next 90 days? Check the start date of the vendor and the contract for renewal terms and set a reminder 30 days before renewal",
        make_registry(APP_TOOLS["reminders"]),
    )


@pytest.fixture
def registry_parallel_tools():
    registry = ToolRegistry()
    registry.add(get_weather_conditions)
    registry.add(get_max_temperature)
    registry.add(cancel_travel_email)

    return registry


@pytest.fixture
def registry_horoscope():
    registry = ToolRegistry()
    goal = "what does my horoscope look like , im a sagitarrius"
    registry.add(get_horoscope)
    return (goal, registry)


@pytest.fixture
def registry_basic_weather():
    registry = ToolRegistry()
    goal = "whats the weather like in Chennai"
    registry.add(get_horoscope)
    registry.add(get_weather)
    return (goal, registry)


@pytest.fixture
def registry_with_error_raise():
    registry = ToolRegistry()
    goal = "find out if customer ram.tangirala has a balance in account"
    registry.add(get_account_balance_permanent_error)
    # registry.add(submit_result)
    return (goal, registry)


@pytest.fixture
def registry_with_permanent_error_raise():
    registry = ToolRegistry()
    goal = "find out if customer ram.tangirala has a balance in the checking account"
    registry.add(get_account_balance_permanent_error)
    registry.add(submit_result)
    return (goal, registry)


class CustomTool(BaseModel):
    answer: str = Field(description="The Final response")
    confidence: int = Field(description="Confidence level that the reponse is accurate")


custom_terminal_tool = TerminalToolConfig(
    name="submit_result", description="Final Response", payload=CustomTool
)
