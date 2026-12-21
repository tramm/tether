"""AgentApp.approve: answer the open approval request without naming it."""

from pathlib import Path

from builders import (
    make_agent_config,
    make_terminal_call,
    make_tool_call,
    make_tool_call_result,
)
from fake_client import FakeResultModel
from tools import get_weather

from tether import (
    Agent,
    AgentApp,
    AgentOutcome,
    ApprovalResult,
    DefaultToolset,
    Person,
    ToolRegistry,
)
from tether.event_repo import FileEventRepository
from tether.tool_registry import TerminalToolConfig

WEATHER = make_tool_call(name="get_weather", arguments={"city": "Chennai"})
FINISH = make_terminal_call({"outcome": "completed", "payload": {"answer": "Windy"}})


def app_with(run_dir: Path, *results: object) -> AgentApp:
    toolset = DefaultToolset(approvers=[Person("ram")])
    toolset.add_tool(get_weather, approval_required=True)
    registry = ToolRegistry()
    registry.add_toolset(toolset)
    config = make_agent_config(terminal_tool=TerminalToolConfig())
    repo = FileEventRepository(str(run_dir))  # also to the Agent, or it creates ./runs
    agent = Agent(FakeResultModel(list(results)), registry, config, name="weather", repo=repo)  # type: ignore[arg-type]
    return AgentApp([agent], repo)


def waiting_run(run_dir: Path) -> str:
    response = app_with(run_dir, make_tool_call_result(WEATHER)).execute("weather", goal="Weather?")
    assert response.outcome == AgentOutcome.WAITING
    return response.id


def test_approve_then_resume_runs_the_tool_and_finishes(run_dir: Path):
    run_id = waiting_run(run_dir)
    resumer = app_with(run_dir, make_tool_call_result(FINISH))  # a new app: nothing in memory
    assert resumer.approve(run_id, by="ram", comment="ok") == ApprovalResult.GRANTED
    assert resumer.resume(run_id).outcome == AgentOutcome.COMPLETED


def test_deny_is_recorded_and_the_model_is_told(run_dir: Path):
    run_id = waiting_run(run_dir)
    resumer = app_with(run_dir, make_tool_call_result(FINISH))
    assert resumer.approve(run_id, by="ram", comment="not now", approved=False) == ApprovalResult.DENIED
    assert resumer.resume(run_id).outcome == AgentOutcome.COMPLETED


def test_only_a_named_approver_and_only_once(run_dir: Path):
    run_id = waiting_run(run_dir)
    app = app_with(run_dir)
    assert app.approve(run_id, by="sam") == ApprovalResult.NOT_AN_APPROVER
    assert app.approve(run_id, by="ram") == ApprovalResult.GRANTED
    assert app.approve(run_id, by="ram") == ApprovalResult.NOT_WAITING  # a second answer is refused


def test_unknown_run(run_dir: Path):
    assert app_with(run_dir).approve("1.0_no-such-run", by="ram") == ApprovalResult.UNKNOWN_RUN
