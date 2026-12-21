"""Crash and resume: a run cut short anywhere picks up from its log.

Sections 8 and 9 of docs/state_machine.md; example C is in test_approval.py.
"""

from pathlib import Path

import pytest
from builders import (
    make_agent,
    make_agent_config,
    make_done_result,
    make_registry,
    make_registry_with_toolset,
    make_result_only_client,
    make_terminal_call,
    make_tool_call,
    make_tool_call_result,
    make_toolset_with_approval_and_idempotency,
)
from log_builders import (
    approval_granted,
    approval_requested,
    events_of,
    model_call_with_tools,
    write_run,
)
from tools import add_tool, get_weather

from tether.agent import Agent
from tether.config import AgentConfig
from tether.errors import AgentError
from tether.events import (
    Event,
    ModelCallFinished,
    ModelCallStarted,
    RunStarted,
    ToolCallFinished,
    ToolCallNotRun,
    ToolCallStarted,
)
from tether.state import AwaitingResolution, Done, ToolCallPending
from tether.tool_registry import TerminalToolConfig, ToolRegistry, ToolResult
from tether.types import AgentOutcome, Result


def scripted_agent(results: list[Result], registry: ToolRegistry, config: AgentConfig) -> Agent:
    return make_agent(registry=registry, client=make_result_only_client(results), config=config)


def two_tool_turns() -> list[Result]:
    a = make_tool_call(name="add_tool", arguments={"num": 1})
    b = make_tool_call(name="add_tool", arguments={"num": 2})
    return [make_tool_call_result(a), make_tool_call_result(b), make_done_result("end")]


def tool_turn_then_terminal() -> list[Result]:
    a = make_tool_call(name="add_tool", arguments={"num": 1})
    terminal = make_terminal_call({"outcome": "completed", "payload": {"answer": "2"}})
    return [make_tool_call_result(a), make_tool_call_result(terminal)]


# A normal run already derives its state from the log on every step, so a
# resumed run shares all of derive's logic with it; derive bugs are caught by
# test_derive.py, not here. What a resume adds is reading the log back from
# the file, so these scenarios catch events that do not survive the round trip.
SCENARIOS = [
    pytest.param(two_tool_turns, None, id="plain"),
    pytest.param(tool_turn_then_terminal, TerminalToolConfig(), id="terminal"),
]


def test_resuming_a_finished_terminal_run_does_not_call_the_model(run_dir: Path):
    """The terminal result reads back as a dict; replay validates it into the
    terminal envelope again, so the run is seen as finished."""
    registry = make_registry([add_tool])
    config = make_agent_config(terminal_tool=TerminalToolConfig())
    terminal = make_terminal_call({"outcome": "completed", "payload": {"answer": "x"}})
    live = scripted_agent([make_tool_call_result(terminal)], registry, config)
    response = live.execute(goal="Goal")
    assert response.outcome == AgentOutcome.COMPLETED

    client = make_result_only_client([make_done_result("second call")])
    agent = make_agent(registry=registry, client=client, config=config)
    assert agent.resume(response.id) == Done(raw=response.raw)
    assert client.calls == 0


def test_a_terminal_result_that_no_longer_fits_the_tool_is_refused(run_dir: Path):
    registry = make_registry([add_tool])
    config = make_agent_config(terminal_tool=TerminalToolConfig())
    terminal = make_terminal_call({"outcome": "completed", "payload": {"answer": "x"}})
    started = hashed_run_started(registry, config)
    run_id = write_run(
        run_dir,
        [
            started,
            *model_call_with_tools(terminal),
            ToolCallStarted(tool_call=terminal),
            ToolCallFinished(
                result=ToolResult(terminal.id, terminal.name, {"outcome": "bogus"}),
                is_terminal=True,
            ),
        ],
    )
    agent = scripted_agent([], registry, config)
    with pytest.raises(AgentError, match="does not match the terminal tool"):
        agent.resume(run_id)


def requests_answered(events: list[Event]) -> list[list[object]]:
    """The context sent on each model call that got an answer, in order.
    A call cut short before its answer is made again on resume; only the
    attempt that was answered counts."""
    answered: list[list[object]] = []
    sent: list[object] | None = None
    for event in events:
        if isinstance(event, ModelCallStarted):
            # What was sent: the hash of the messages and the call's settings.
            sent = [event.context_hash, event.forced_tool, event.notice, event.tools]
        if isinstance(event, ModelCallFinished):
            answered.append(sent)
    return answered


def tools_finished(events: list[Event]) -> list[str]:
    return [e.result.id for e in events if isinstance(e, ToolCallFinished)]


@pytest.mark.parametrize("scenario,terminal", SCENARIOS)
def test_any_prefix_resumes_to_the_same_run(run_dir: Path, scenario, terminal):
    """Remove events from the end one at a time; resuming each prefix must
    replay the same run: same end, same context on every model call, every
    tool finished once, and the model asked only for the missing turns."""
    registry = make_registry([add_tool])
    config = make_agent_config(max_turns=5, terminal_tool=terminal)
    results = scenario()
    full = scripted_agent(results, registry, config).execute(goal="Goal")
    log = events_of(run_dir, full.id)
    end = Done(raw=full.raw)

    for cut in range(1, len(log) + 1):
        prefix = log[:cut]
        answered = sum(isinstance(e, ModelCallFinished) for e in prefix)
        run_id = write_run(run_dir, prefix, id=f"1.0_cut{cut}")
        client = make_result_only_client(results[answered:])
        agent = make_agent(registry=registry, client=client, config=config)
        where = f"cut after event {cut} of {len(log)}"

        assert agent.resume(run_id) == end, where
        assert client.calls == len(results) - answered, where
        resumed = events_of(run_dir, run_id)
        assert requests_answered(resumed) == requests_answered(log), where
        assert tools_finished(resumed) == tools_finished(log), where


def test_resume_appends_to_the_same_file(run_dir: Path):
    registry, config = make_registry([add_tool]), make_agent_config()
    run_id = write_run(run_dir, [hashed_run_started(registry, config)])
    scripted_agent([make_done_result()], registry, config).resume(run_id)
    assert [e.event_name for e in events_of(run_dir, run_id)] == [
        "RunStarted",
        "ModelCallStarted",
        "ModelCallFinished",
    ]


def hashed_run_started(registry: ToolRegistry, config: AgentConfig) -> RunStarted:
    """RunStarted with the hashes an agent built from these would write."""
    agent = scripted_agent([make_done_result()], registry, config)
    response = agent.execute(goal="Goal")
    first = agent.event_repo.restore(response.id)[0]
    assert isinstance(first, RunStarted)
    return first


def test_any_prefix_after_did_not_run_resumes_to_the_same_run(run_dir: Path):
    """An approved, non-idempotent call interrupted, then stated "did not run"
    (state_machine.md 10.3.1). Every prefix from that statement on resumes to
    the same run: the same call runs once more with no new approval; a prefix
    cut inside the rerun waits for a resolution again, as any interruption."""
    registry = make_registry_with_toolset(
        make_toolset_with_approval_and_idempotency(tools=[get_weather], approval_required=True, is_idempotent=False)
    )
    config = make_agent_config()
    call = make_tool_call(name="get_weather", arguments={"city": "Chennai"})
    log: list[Event] = [
        hashed_run_started(registry, config),
        *model_call_with_tools(call),
        *approval_requested(call),
        approval_granted(call),
        ToolCallStarted(tool_call=call),
        ToolCallNotRun(tool_call=call, stated_by="ram"),
        ToolCallStarted(tool_call=call),
        ToolCallFinished(result=ToolResult(call.id, call.name, "31C"), is_terminal=False),
    ]
    for cut in range(len(log) - 2, len(log) + 1):  # from the prefix ending in ToolCallNotRun
        prefix = log[:cut]
        run_id = write_run(run_dir, prefix, id=f"1.0_notrun{cut}")
        client = make_result_only_client([make_done_result("end")])
        agent = make_agent(registry=registry, client=client, config=config)
        where = f"cut after event {cut} of {len(log)}"
        state = agent.resume(run_id)
        resumed = events_of(run_dir, run_id)
        if isinstance(prefix[-1], ToolCallStarted):
            assert state == AwaitingResolution(call), where
            continue
        assert state == Done(raw="end"), where
        names = [e.event_name for e in resumed]
        assert names.count("ApprovalRequestStarted") == 1, where
        assert names.count("ToolCallStarted") == 2, where
        assert tools_finished(resumed) == [call.id], where
        assert client.calls == 1, where


@pytest.mark.parametrize("is_idempotent", [True, False])
def test_interrupted_tool_on_resume(run_dir: Path, is_idempotent: bool):
    registry = make_registry_with_toolset(
        make_toolset_with_approval_and_idempotency(tools=[get_weather], is_idempotent=is_idempotent)
    )
    config = make_agent_config()
    call = make_tool_call(name="get_weather", arguments={"city": "Chennai"})
    run_id = write_run(
        run_dir,
        [
            hashed_run_started(registry, config),
            *model_call_with_tools(call),
            ToolCallStarted(tool_call=call),
        ],
    )
    state = scripted_agent([make_done_result("end")], registry, config).resume(run_id)
    if is_idempotent:
        assert state == Done(raw="end")
        names = [e.event_name for e in events_of(run_dir, run_id)]
        assert names.count("ToolCallStarted") == 2
    else:
        assert state == AwaitingResolution(call)
        names = [e.event_name for e in events_of(run_dir, run_id)]
        assert names.count("ToolCallStarted") == 1


def test_resume_with_a_different_config_is_refused(run_dir: Path):
    registry = make_registry([add_tool])
    run_id = write_run(run_dir, [hashed_run_started(registry, make_agent_config(max_turns=3))])
    agent = scripted_agent([make_done_result()], registry, make_agent_config(max_turns=4))
    with pytest.raises(AgentError):
        agent.resume(run_id)


def test_resume_with_a_different_registry_is_refused(run_dir: Path):
    config = make_agent_config()
    run_id = write_run(run_dir, [hashed_run_started(make_registry([add_tool]), config)])
    agent = scripted_agent([make_done_result()], make_registry([add_tool, get_weather]), config)
    with pytest.raises(AgentError):
        agent.resume(run_id)


def test_resume_needs_run_started_first(run_dir: Path):
    call = make_tool_call(name="add_tool")
    run_id = write_run(run_dir, model_call_with_tools(call))
    agent = scripted_agent([], make_registry([add_tool]), make_agent_config())
    with pytest.raises(AgentError):
        agent.resume(run_id)


def test_resume_reaches_tool_call_pending_from_the_log_alone(run_dir: Path):
    """The model is never asked again for a call it already made."""
    registry, config = make_registry([add_tool]), make_agent_config()
    call = make_tool_call(name="add_tool", arguments={"num": 1})
    run_id = write_run(run_dir, [hashed_run_started(registry, config), *model_call_with_tools(call)])
    agent = scripted_agent([make_done_result()], registry, config)
    run = agent.event_repo.get_run_record(run_id)
    assert agent.derive(run).state == ToolCallPending([call])
