"""AgentApp: named agents sharing one repository; resume by the run's agent."""

import sys
from pathlib import Path

import pytest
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
from log_builders import run_started, write_run
from tools import add_tool, get_weather

from tether import AgentApp, AgentConfig
from tether.app import load_app
from tether.errors import AgentError
from tether.event_repo import FileEventRepository
from tether.events import RunStarted
from tether.tool_registry import TerminalToolConfig, ToolRegistry
from tether.tool_registry import add_tool as add_tool_decorator
from tether.types import AgentOutcome
from tether.utils import hash


def named(name: str, *results, registry=None, config=None):
    return make_agent(
        name=name,
        registry=registry or make_registry([add_tool]),
        client=make_result_only_client(list(results)),
        config=config or make_agent_config(),
    )


def make_app(run_dir: Path, *agents) -> AgentApp:
    return AgentApp(agents=agents, repo=FileEventRepository(str(run_dir)))


def test_agents_are_found_by_name(run_dir: Path):
    first, second = named("first"), named("second")
    app = make_app(run_dir, first, second)
    assert app.agent("first") is first and app.agent("second") is second


def test_every_agent_needs_a_name(run_dir: Path):
    with pytest.raises(AgentError, match="needs a name"):
        make_app(run_dir, make_agent(config=make_agent_config()))


def test_names_are_unique(run_dir: Path):
    with pytest.raises(AgentError, match="Duplicate"):
        make_app(run_dir, named("same"), named("same"))


def test_unknown_agent_is_refused(run_dir: Path):
    with pytest.raises(AgentError, match="Unknown agent"):
        make_app(run_dir, named("first")).agent("other")


def test_agents_share_the_app_repository(tmp_path: Path):
    repo = FileEventRepository(str(tmp_path / "shared"))
    first, second = named("first"), named("second")
    AgentApp(agents=[first, second], repo=repo)
    assert first.event_repo is repo and second.event_repo is repo
    assert first.driver.event_repo is repo


def test_execute_records_the_agent_name(run_dir: Path):
    app = make_app(run_dir, named("first", make_done_result("hi")))
    response = app.execute("first", goal="Goal")
    assert response.outcome == AgentOutcome.COMPLETED
    started = app.repo.restore(response.id)[0]
    assert isinstance(started, RunStarted) and started.agent_name == "first"


def test_agent_for_run_is_the_one_that_started_it(run_dir: Path):
    starter = make_app(run_dir, named("plain"), named("other", make_done_result()))
    run_id = starter.execute("other", goal="Goal").id
    # Another process builds its own app with the same names.
    other_process = make_app(run_dir, named("plain"), named("other"))
    assert other_process.agent_for_run(run_id) is other_process.agent("other")


def test_resume_returns_a_response_from_the_right_agent(run_dir: Path):
    registry = make_registry([add_tool])
    call = make_tool_call(name="add_tool", arguments={"num": 1})
    config = make_agent_config(max_turns=3)
    first = make_app(run_dir, named("tooled", make_tool_call_result(call), registry=registry, config=config))
    run = first.agent("tooled").event_repo.create_run_record(
        RunStarted(
            goal="Goal",
            system_prompt="",
            config_hash=hash(config.as_dict),
            registry_hash=hash(registry.fingerprint()),
            agent_name="tooled",
        )
    )
    second = make_app(
        run_dir,
        named("plain", make_done_result("wrong agent")),
        named("tooled", make_done_result("right agent"), registry=registry, config=config),
    )
    response = second.resume(run.id)
    assert response.outcome == AgentOutcome.COMPLETED
    assert response.raw == "right agent"


def test_resume_refuses_a_changed_agent(run_dir: Path):
    original = make_app(run_dir, named("agent", make_done_result(), config=make_agent_config(max_turns=3)))
    run_id = original.execute("agent", goal="Goal").id
    changed = make_app(run_dir, named("agent", make_done_result(), config=make_agent_config(max_turns=4)))
    with pytest.raises(AgentError, match="Incompatible"):
        changed.resume(run_id)


def test_resume_of_a_run_without_an_agent_name_is_refused(run_dir: Path):
    run_id = write_run(run_dir, [run_started()])
    with pytest.raises(AgentError, match="no agent name"):
        make_app(run_dir, named("agent")).resume(run_id)


# --- load_app ----------------------------------------------------------------


@pytest.fixture
def app_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run_dir: Path):
    """A throwaway application module exposing an instance, a factory and junk."""
    (tmp_path / "fake_application.py").write_text(
        "from builders import make_agent, make_agent_config\n"
        "from tether import AgentApp\n"
        "from tether.event_repo import FileEventRepository\n"
        f"REPO = {str(run_dir)!r}\n"
        "def build_app():\n"
        "    return AgentApp([make_agent(name='a', config=make_agent_config())], FileEventRepository(REPO))\n"
        "app = build_app()\n"
        "not_an_app = 42\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    yield "fake_application"
    sys.modules.pop("fake_application", None)


def test_load_app_takes_an_instance_or_a_factory(app_module: str):
    assert list(load_app(f"{app_module}:app").agents) == ["a"]
    assert list(load_app(f"{app_module}:build_app").agents) == ["a"]


@pytest.mark.parametrize("attribute", ["not_an_app", ""])
def test_load_app_refuses_anything_else(app_module: str, attribute: str):
    with pytest.raises(AgentError):
        load_app(f"{app_module}:{attribute}")


# --- hashes stored in RunStarted ---------------------------------------------


def test_config_hash_ignores_the_terminal_tool():
    with_terminal = AgentConfig(terminal_tool=TerminalToolConfig())
    without = AgentConfig(terminal_tool=None)
    assert hash(with_terminal.as_dict) == hash(without.as_dict)


def test_config_hash_follows_the_budgets():
    assert hash(AgentConfig(max_turns=3).as_dict) != hash(AgentConfig(max_turns=4).as_dict)


def test_registry_hash_follows_the_tool_schemas():
    one, two = ToolRegistry(), ToolRegistry()
    one.add(add_tool)
    two.add(add_tool)
    assert hash(one.fingerprint()) == hash(two.fingerprint())
    two.add(get_weather)
    assert hash(one.fingerprint()) != hash(two.fingerprint())


def same_arguments_tool(name: str, description: str):
    def run(num: int) -> int:
        return num

    run.__name__ = name
    run.__doc__ = description
    return add_tool_decorator(run)


def test_registry_hash_follows_tool_names():
    one, two = ToolRegistry(), ToolRegistry()
    one.add(same_arguments_tool("add_one", "Add one."))
    two.add(same_arguments_tool("add_two", "Add one."))
    assert one.get_schemas() == two.get_schemas()  # same arguments
    assert hash(one.fingerprint()) != hash(two.fingerprint())


def test_registry_hash_follows_tool_descriptions():
    one, two = ToolRegistry(), ToolRegistry()
    one.add(same_arguments_tool("add", "Add one."))
    two.add(same_arguments_tool("add", "Add two."))
    assert hash(one.fingerprint()) != hash(two.fingerprint())


def test_registry_hash_ignores_registration_order():
    one, two = ToolRegistry(), ToolRegistry()
    one.add(add_tool)
    one.add(get_weather)
    two.add(get_weather)
    two.add(add_tool)
    assert hash(one.fingerprint()) == hash(two.fingerprint())


def test_registry_hash_ignores_approval_and_idempotency_settings():
    """By design: a resumed run follows the current policy (decisions.md)."""
    def registry(approval: bool, idempotent: bool) -> ToolRegistry:
        return make_registry_with_toolset(
            make_toolset_with_approval_and_idempotency(
                tools=[get_weather], approval_required=approval, is_idempotent=idempotent
            )
        )

    assert hash(registry(True, True).fingerprint()) == hash(registry(False, False).fingerprint())
