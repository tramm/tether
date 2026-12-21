from pathlib import Path

from builders import (
    make_agent,
    make_agent_config,
    make_done_result,
    make_registry,
    make_registry_with_toolset,
    make_result_only_client,
    make_tool_call,
    make_tool_call_result,
    make_toolset_with_approval_and_idempotency,
)
from fake_client import FakeResultModel
from tools import add_tool, get_horoscope, get_weather

from tether import AgentConfig
from tether.event_repo import FileEventRepository
from tether.tool_registry import ToolRegistry
from tether.types import AgentOutcome, AgentResponse, Result


def run(
    results: list[Result],
    registry: ToolRegistry | None = None,
    config: AgentConfig | None = None,
    system: str = "",
) -> tuple[AgentResponse, FakeResultModel]:
    client = make_result_only_client(results)
    registry = registry or make_registry([add_tool])
    agent = make_agent(registry=registry, client=client, config=config)
    response = agent.execute(goal="Goal", system_prompt=system)
    return response, client


def test_complete_log(run_dir: Path):
    tool_set = make_toolset_with_approval_and_idempotency(
        tools=[get_horoscope, get_weather],
        is_idempotent=True,
        approval_required=False,
    )
    registry = make_registry_with_toolset(tool_set)
    response, _ = run(
        [
            make_tool_call_result(
                make_tool_call(name="get_horoscope", arguments={"sign": "sagitarius"})
            ),
            make_done_result(),
        ],
        registry,
        make_agent_config(max_turns=2),
    )

    repo = FileEventRepository(str(run_dir))
    events = repo.restore(response.id)
    assert events[-1].event_name == "ModelCallFinished"
    assert response.outcome == AgentOutcome.COMPLETED


def test_tool_call_log(run_dir: Path):
    tool_set = make_toolset_with_approval_and_idempotency(
        tools=[get_horoscope, get_weather],
        is_idempotent=True,
        approval_required=False,
    )
    registry = make_registry_with_toolset(tool_set)
    response, _ = run(
        [
            make_tool_call_result(
                make_tool_call(name="get_horoscope", arguments={"sign": "sagitarius"})
            )
        ],
        registry,
        make_agent_config(max_turns=1),
    )

    repo = FileEventRepository(str(run_dir))
    events = repo.restore(response.id)
    assert events[-1].event_name == "ToolCallFinished"


def test_approval_tool_call_log(run_dir: Path):
    tool_set = make_toolset_with_approval_and_idempotency(
        tools=[get_horoscope, get_weather],
        is_idempotent=True,
        approval_required=True,
    )
    registry = make_registry_with_toolset(tool_set)
    response, _ = run(
        [
            make_tool_call_result(
                make_tool_call(name="get_horoscope", arguments={"sign": "sagitarius"})
            )
        ],
        registry,
    )

    repo = FileEventRepository(str(run_dir))
    events = repo.restore(response.id)
    assert events[-1].event_name == "ApprovalRequestFinished"
