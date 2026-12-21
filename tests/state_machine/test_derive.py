"""Replay (accumulate_log), state choice (_derive) and step, on hand-built logs.

No model is called and no handler runs: each test builds a log, derives, and
checks the RunContext or the state. Section 5 of docs/state_machine.md is the
spec these follow.
"""

import pytest
from builders import (
    make_agent,
    make_agent_config,
    make_done_result,
    make_registry,
    make_registry_with_toolset,
    make_result,
    make_terminal_call,
    make_tool_call,
    make_tool_call_result,
    make_toolset_with_approval_and_idempotency,
    make_usage,
)
from log_builders import (
    approval_granted,
    approval_requested,
    make_run,
    model_call,
    model_call_with_tools,
    run_started,
    tool_call,
)
from tools import add_tool, get_horoscope, get_weather

from tether.errors import RunError
from tether.events import (
    ApprovalDenied,
    CallModelAction,
    ModelCallStarted,
    OutcomeResolved,
    RequestApprovalAction,
    RunToolAction,
    ToolCallStarted,
)
from tether.state import (
    ApprovalPending,
    AwaitingApproval,
    AwaitingResolution,
    BudgetExceeded,
    Done,
    Failed,
    InputNeeded,
    ModelCallPending,
    Refused,
    ToolCallPending,
)
from tether.tool_registry import (
    TerminalToolConfig,
    ToolRegistry,
    ToolResult,
    ToolResults,
)
from tether.types import (
    AUTO,
    AssistantTurn,
    Message,
    Named,
    StopReason,
    ToolCallPendingReason,
)

TERMINAL = TerminalToolConfig()


def make_toolset_registry(approval_required: bool, is_idempotent: bool) -> ToolRegistry:
    tool_set = make_toolset_with_approval_and_idempotency(
        tools=[get_horoscope, get_weather],
        approval_required=approval_required,
        is_idempotent=is_idempotent,
    )
    return make_registry_with_toolset(tool_set)


def derive(*events, registry=None, config=None):
    agent = make_agent(
        registry=registry or make_registry([add_tool]),
        config=config or make_agent_config(),
    )
    return agent.derive(make_run(*events))


def state_of(*events, registry=None, config=None):
    return derive(*events, registry=registry, config=config).state


# --- pass 1: replay ----------------------------------------------------------


def test_run_started_adds_system_then_goal():
    ctx = derive(
        run_started(goal="Goal", system_prompt="Base"),
        config=make_agent_config(terminal_tool=TERMINAL),
    ).context
    system, goal = ctx.messages
    assert isinstance(system, Message) and system.role == "system"
    assert system.content == "Base\n" + TERMINAL.instruction
    assert goal == Message("Goal", "text", "user")


def test_run_started_without_system_prompt_has_only_the_goal():
    ctx = derive(run_started(goal="Goal")).context
    assert ctx.messages == [Message("Goal", "text", "user")]


def test_model_call_counts_calls_and_usage():
    run_ctx = derive(
        run_started(),
        *model_call(make_done_result(usage=make_usage(10, 4))),
        *model_call(make_done_result(usage=make_usage(5, 1))),
    )
    assert run_ctx.calls == 2
    assert (run_ctx.usage.input_token_used, run_ctx.usage.output_token_used) == (15, 5)


def test_model_call_appends_an_assistant_turn():
    output = [{"type": "message", "content": "hi"}]
    run_ctx = derive(run_started(), *model_call(make_result(output=output)))
    assert run_ctx.context.messages[-1] == AssistantTurn(output)


def test_model_call_marks_its_tool_calls_new():
    a, b = make_tool_call(name="add_tool"), make_tool_call(name="add_tool")
    run_ctx = derive(run_started(), *model_call_with_tools(a, b))
    assert [(p.id, p.status) for p in run_ctx.pending_tool_calls] == [
        (a.id, ToolCallPendingReason.new),
        (b.id, ToolCallPendingReason.new),
    ]
    assert run_ctx.status == StopReason.TOOL_CALLS


def test_model_call_started_clears_the_status():
    run_ctx = derive(
        run_started(), *model_call(make_done_result()), ModelCallStarted(messages=[])
    )
    assert run_ctx.status is None


def test_tool_results_group_into_one_entry_in_order():
    a, b = make_tool_call(name="add_tool"), make_tool_call(name="add_tool")
    run_ctx = derive(
        run_started(), *model_call_with_tools(a, b), *tool_call(a), *tool_call(b)
    )
    results = run_ctx.context.messages[-1]
    assert isinstance(results, ToolResults)
    assert [r.id for r in results.results] == [a.id, b.id]
    assert all(
        p.status == ToolCallPendingReason.finished for p in run_ctx.pending_tool_calls
    )


@pytest.mark.parametrize(
    "events,status",
    [
        (lambda c: [ToolCallStarted(tool_call=c)], ToolCallPendingReason.started),
        (lambda c: approval_requested(c)[:1], ToolCallPendingReason.approval_request_started),
        (lambda c: approval_requested(c), ToolCallPendingReason.approval_requested),
        (
            lambda c: [*approval_requested(c), approval_granted(c)],
            ToolCallPendingReason.approval_granted,
        ),
        (
            lambda c: [
                *approval_requested(c),
                ApprovalDenied(tool_call=c, approvers=["default"]),
            ],
            ToolCallPendingReason.finished,
        ),
    ],
)
def test_events_move_the_pending_call(events, status):
    call = make_tool_call(name="add_tool")
    run_ctx = derive(run_started(), *model_call_with_tools(call), *events(call))
    [pending] = run_ctx.pending_tool_calls
    assert pending.status == status


def test_a_new_model_call_replaces_the_pending_calls():
    a, b = make_tool_call(name="add_tool"), make_tool_call(name="add_tool")
    run_ctx = derive(
        run_started(), *model_call_with_tools(a), *tool_call(a), *model_call_with_tools(b)
    )
    assert [p.id for p in run_ctx.pending_tool_calls] == [b.id]


# --- pass 2: state choice ----------------------------------------------------


def test_fresh_run_needs_a_model_call():
    state = state_of(run_started())
    assert isinstance(state, ModelCallPending)
    assert state.tool_choice == AUTO


def test_model_call_in_flight_is_made_again():
    state = state_of(run_started(), ModelCallStarted(messages=[]))
    assert isinstance(state, ModelCallPending)


def test_new_tool_call_is_pending():
    call = make_tool_call(name="add_tool")
    assert state_of(run_started(), *model_call_with_tools(call)) == ToolCallPending(
        [call]
    )


def test_tool_calls_run_one_at_a_time_in_order():
    a, b = make_tool_call(name="add_tool"), make_tool_call(name="add_tool")
    log = [run_started(), *model_call_with_tools(a, b)]
    assert state_of(*log) == ToolCallPending([a])
    assert state_of(*log, *tool_call(a)) == ToolCallPending([b])


def test_all_tools_finished_goes_back_to_the_model():
    a, b = make_tool_call(name="add_tool"), make_tool_call(name="add_tool")
    state = state_of(
        run_started(), *model_call_with_tools(a, b), *tool_call(a), *tool_call(b)
    )
    assert isinstance(state, ModelCallPending)


@pytest.mark.parametrize("is_idempotent", [True, False])
def test_interrupted_tool(is_idempotent: bool):
    call = make_tool_call(name="get_weather", arguments={"city": "Chennai"})
    state = state_of(
        run_started(),
        *model_call_with_tools(call),
        ToolCallStarted(tool_call=call),
        registry=make_toolset_registry(approval_required=False, is_idempotent=is_idempotent),
    )
    if is_idempotent:
        assert state == ToolCallPending([call])
    else:
        assert state == AwaitingResolution(call)


def test_tool_outside_a_toolset_counts_as_idempotent():
    call = make_tool_call(name="add_tool")
    state = state_of(
        run_started(), *model_call_with_tools(call), ToolCallStarted(tool_call=call)
    )
    assert state == ToolCallPending([call])


def test_tool_needing_approval_asks_first():
    call = make_tool_call(name="get_weather", arguments={"city": "Chennai"})
    registry = make_toolset_registry(approval_required=True, is_idempotent=True)
    assert state_of(
        run_started(), *model_call_with_tools(call), registry=registry
    ) == ApprovalPending(call)


def test_approval_request_cut_short_is_asked_again():
    call = make_tool_call(name="get_weather", arguments={"city": "Chennai"})
    registry = make_toolset_registry(approval_required=True, is_idempotent=True)
    state = state_of(
        run_started(),
        *model_call_with_tools(call),
        approval_requested(call)[0],
        registry=registry,
    )
    assert state == ApprovalPending(call)


def test_approval_requested_suspends():
    call = make_tool_call(name="get_weather", arguments={"city": "Chennai"})
    registry = make_toolset_registry(approval_required=True, is_idempotent=True)
    state = state_of(
        run_started(), *model_call_with_tools(call), *approval_requested(call), registry=registry
    )
    assert state == AwaitingApproval(call)


def test_approval_granted_runs_the_tool():
    call = make_tool_call(name="get_weather", arguments={"city": "Chennai"})
    registry = make_toolset_registry(approval_required=True, is_idempotent=True)
    state = state_of(
        run_started(),
        *model_call_with_tools(call),
        *approval_requested(call),
        approval_granted(call),
        registry=registry,
    )
    assert state == ToolCallPending([call])


def test_denial_is_an_error_result_and_the_model_is_called_again():
    call = make_tool_call(name="get_weather", arguments={"city": "Chennai"})
    registry = make_toolset_registry(approval_required=True, is_idempotent=True)
    run_ctx = derive(
        run_started(),
        *model_call_with_tools(call),
        *approval_requested(call),
        ApprovalDenied(tool_call=call, approvers=["ram"], comment="not today"),
        registry=registry,
    )
    assert isinstance(run_ctx.state, ModelCallPending)
    results = run_ctx.context.messages[-1]
    assert isinstance(results, ToolResults)
    [denied] = results.results
    assert (denied.id, denied.is_error) == (call.id, True)
    assert denied.raw == "Approval denied by ram: not today"


def test_denial_without_a_comment_names_the_approver():
    call = make_tool_call(name="get_weather", arguments={"city": "Chennai"})
    run_ctx = derive(
        run_started(),
        *model_call_with_tools(call),
        *approval_requested(call),
        ApprovalDenied(tool_call=call, approvers=["ram"]),
        registry=make_toolset_registry(approval_required=True, is_idempotent=True),
    )
    assert run_ctx.context.messages[-1].results[0].raw == "Approval denied by ram"


def test_denial_moves_on_to_the_next_call():
    first = make_tool_call(name="get_weather", arguments={"city": "Chennai"})
    second = make_tool_call(name="get_horoscope", arguments={"sign": "leo"})
    registry = make_registry_with_toolset(
        make_toolset_with_approval_and_idempotency(tools=[get_weather], approval_required=True)
    )
    registry.add_toolset(make_toolset_with_approval_and_idempotency(tools=[get_horoscope]))
    state = state_of(
        run_started(),
        *model_call_with_tools(first, second),
        *approval_requested(first),
        ApprovalDenied(tool_call=first, approvers=["default"]),
        registry=registry,
    )
    assert state == ToolCallPending([second])


def test_call_waiting_on_approval_blocks_later_calls():
    first = make_tool_call(name="get_weather", arguments={"city": "Chennai"})
    second = make_tool_call(name="get_horoscope", arguments={"sign": "leo"})
    registry = make_toolset_registry(approval_required=True, is_idempotent=True)
    state = state_of(
        run_started(),
        *model_call_with_tools(first, second),
        *approval_requested(first),
        registry=registry,
    )
    assert state == AwaitingApproval(first)


def terminal_result(arguments: dict) -> object:
    """The validated envelope the terminal tool returns, as ToolHandler stores it."""
    registry = ToolRegistry()
    registry.register_terminal_tool(TERMINAL)
    return registry.dispatch(make_terminal_call(arguments))


@pytest.mark.parametrize(
    "arguments,expected",
    [
        ({"outcome": "completed", "payload": {"answer": "x"}}, Done),
        ({"outcome": "cannot_complete", "reason": "nope"}, Failed),
        ({"outcome": "needs_input", "reason": "which?"}, InputNeeded),
    ],
)
def test_terminal_tool_outcome(arguments: dict, expected: type):
    call = make_terminal_call(arguments)
    state = state_of(
        run_started(),
        *model_call_with_tools(call),
        *tool_call(call, raw=terminal_result(arguments), is_terminal=True),
        config=make_agent_config(terminal_tool=TERMINAL),
    )
    assert isinstance(state, expected)


def test_terminal_tool_completed_carries_the_payload():
    arguments = {"outcome": "completed", "payload": {"answer": "x"}}
    call = make_terminal_call(arguments)
    state = state_of(
        run_started(),
        *model_call_with_tools(call),
        *tool_call(call, raw=terminal_result(arguments), is_terminal=True),
        config=make_agent_config(terminal_tool=TERMINAL),
    )
    assert isinstance(state, Done)
    assert state.raw.answer == "x"


def test_malformed_terminal_call_goes_back_to_the_model():
    call = make_terminal_call({"outcome": "completed"})
    state = state_of(
        run_started(),
        *model_call_with_tools(call),
        *tool_call(call, raw="payload is required", is_error=True, is_terminal=True),
        config=make_agent_config(terminal_tool=TERMINAL),
    )
    assert isinstance(state, ModelCallPending)


@pytest.mark.parametrize(
    "status,expected",
    [
        (StopReason.DONE, Done),
        (StopReason.REFUSAL, Refused),
        (StopReason.ERROR, Failed),
        (StopReason.FILTERED, Failed),
        (StopReason.TRUNCATED, Failed),
        (StopReason.EMPTY, Failed),
        (StopReason.TOOL_CALLS, Failed),
    ],
)
def test_stop_reason_without_tool_calls(status: StopReason, expected: type):
    state = state_of(run_started(), *model_call(make_result(text="t", status=status)))
    assert isinstance(state, expected)


def test_done_carries_the_text():
    state = state_of(run_started(), *model_call(make_done_result("answer")))
    assert state == Done(raw="answer")


def last_turn_log():
    call = make_tool_call(name="add_tool")
    return [run_started(), *model_call_with_tools(call), *tool_call(call)]


def test_last_turn_forces_the_terminal_tool_and_carries_the_notice():
    run_ctx = derive(*last_turn_log(), config=make_agent_config(terminal_tool=TERMINAL, max_turns=2))
    assert run_ctx.state == ModelCallPending(
        run_ctx.context, Named(TERMINAL.name), TERMINAL.notice
    )
    # derive decides; it does not add the notice to the context.
    assert all(
        not (isinstance(m, Message) and m.content == TERMINAL.notice)
        for m in run_ctx.context.messages
    )


def test_derive_twice_gives_the_same_state():
    agent = make_agent(
        registry=make_registry([add_tool]),
        config=make_agent_config(terminal_tool=TERMINAL, max_turns=2),
    )
    run = make_run(*last_turn_log())
    first, second = agent.derive(run).state, agent.derive(run).state
    assert isinstance(first, ModelCallPending) and isinstance(second, ModelCallPending)
    assert (first.tool_choice, first.notice) == (second.tool_choice, second.notice)
    assert first.context.messages == second.context.messages


def test_step_adds_the_last_turn_notice_to_the_request_only():
    agent = make_agent(
        registry=make_registry([add_tool]),
        config=make_agent_config(terminal_tool=TERMINAL, max_turns=2),
    )
    run_ctx = agent.derive(make_run(*last_turn_log()))
    [action] = agent.step(run_ctx.state)
    assert action.request.tool_choice == Named(TERMINAL.name)
    assert action.request.context.messages[-1] == Message(TERMINAL.notice, "text", "user")
    assert len(action.request.context.messages) == len(run_ctx.context.messages) + 1


# --- budgets, decided in derive before a model call --------------------------


@pytest.mark.parametrize(
    "usage,config,kind",
    [
        (make_usage(2000, 0), {}, "INPUT_TOKENS"),
        (make_usage(0, 2000), {}, "OUTPUT_TOKENS"),
        (make_usage(0, 900), {}, "MINIMUM_VIABLE_TOKENS"),
        (make_usage(0, 0), {"max_turns": 1}, "TURNS"),
    ],
)
def test_spent_budget_stops_the_next_model_call(usage, config: dict, kind: str):
    call = make_tool_call(name="add_tool")
    state = state_of(
        run_started(),
        *model_call(make_tool_call_result(call, usage=usage)),
        *tool_call(call),
        config=make_agent_config(**config),
    )
    assert isinstance(state, BudgetExceeded) and state.kind == kind


def test_spent_budget_does_not_stop_pending_tool_calls():
    """The last answer can still run its tools, the terminal tool included."""
    call = make_terminal_call({"outcome": "completed", "payload": {"answer": "x"}})
    state = state_of(
        run_started(),
        *model_call(make_tool_call_result(call, usage=make_usage(5000, 5000))),
        config=make_agent_config(terminal_tool=TERMINAL, max_turns=1),
    )
    assert state == ToolCallPending([call])


def test_terminal_call_alongside_other_calls_fails_before_any_runs():
    other = make_tool_call(name="add_tool")
    terminal = make_terminal_call({"outcome": "completed", "payload": {"answer": "x"}})
    state = state_of(
        run_started(),
        *model_call_with_tools(other, terminal),
        config=make_agent_config(terminal_tool=TERMINAL),
    )
    assert isinstance(state, Failed)
    assert "alongside other tools" in state.reason


def test_no_forcing_before_the_last_turn():
    state = state_of(
        run_started(), config=make_agent_config(terminal_tool=TERMINAL, max_turns=3)
    )
    assert isinstance(state, ModelCallPending) and state.tool_choice == AUTO


def test_outcome_resolved_finishes_the_call():
    """A result a person supplied finishes its call even when it joins the
    results of earlier calls in the same turn."""
    a = make_tool_call(name="add_tool", arguments={"num": 1})
    b = make_tool_call(name="add_tool", arguments={"num": 2})
    run_ctx = derive(
        run_started(),
        *model_call_with_tools(a, b),
        *tool_call(a),
        OutcomeResolved(tool_result=ToolResult(b.id, b.name, "3"), approver="default"),
    )
    assert isinstance(run_ctx.state, ModelCallPending)
    results = run_ctx.context.messages[-1]
    assert isinstance(results, ToolResults)
    assert [r.id for r in results.results] == [a.id, b.id]


# --- step --------------------------------------------------------------------


def test_step_model_call_pending_builds_the_request():
    config = make_agent_config(max_output_tokens_per_call=99)
    agent = make_agent(config=config)
    run_ctx = agent.derive(make_run(run_started()))
    [action] = agent.step(run_ctx.state)
    assert isinstance(action, CallModelAction)
    assert action.request.max_tokens == 99
    assert action.request.tool_choice == AUTO
    assert action.request.context is run_ctx.context


def test_step_tool_call_pending_gives_one_action_per_call():
    a, b = make_tool_call(name="add_tool"), make_tool_call(name="add_tool")
    actions = make_agent(config=make_agent_config()).step(ToolCallPending([a, b]))
    assert [type(x) for x in actions] == [RunToolAction, RunToolAction]
    assert [x.tool_call for x in actions] == [a, b]


def test_step_approval_pending_requests_approval():
    call = make_tool_call(name="add_tool")
    [action] = make_agent(config=make_agent_config()).step(ApprovalPending(call))
    assert isinstance(action, RequestApprovalAction)
    assert action.tool_call == call


@pytest.mark.parametrize(
    "state",
    [
        Done(raw="x"),
        Failed(reason="x"),
        Refused(reason="x"),
        BudgetExceeded(reason="x", kind="TURNS"),
        AwaitingApproval(make_tool_call()),
        AwaitingResolution(make_tool_call()),
    ],
)
def test_step_on_a_terminal_or_suspended_state_raises(state):
    with pytest.raises(RunError):
        make_agent(config=make_agent_config()).step(state)


# --- the last turn when the terminal call is requested, not forced ------------
# docs/state_machine.md 6.1: on a model that rejects a forced tool choice the
# adapter sends `auto`, so the last reply can be any of four things. Each test
# is one row of that table, as derive stands today.

LAST_TURN = make_agent_config(terminal_tool=TERMINAL, max_turns=2)
FIRST = make_tool_call(name="add_tool", arguments={"num": 1})
BEFORE_LAST = [run_started(), *model_call_with_tools(FIRST), *tool_call(FIRST)]


def test_last_turn_asks_for_the_terminal_tool_with_its_notice():
    state = state_of(*BEFORE_LAST, config=LAST_TURN)
    assert isinstance(state, ModelCallPending)
    assert state.tool_choice == Named(TERMINAL.name) and state.notice


def test_last_turn_reply_terminal_call_completes():
    arguments = {"outcome": "completed", "payload": {"answer": "x"}}
    call = make_terminal_call(arguments)
    state = state_of(
        *BEFORE_LAST,
        *model_call_with_tools(call),
        *tool_call(call, raw=terminal_result(arguments), is_terminal=True),
        config=LAST_TURN,
    )
    assert isinstance(state, Done) and state.raw.answer == "x"


def test_last_turn_reply_text_fails_and_keeps_the_text():
    """Row 2: with a terminal tool, a text reply is a failure on any turn, the
    last included (docs/state_machine.md 6.1)."""
    state = state_of(*BEFORE_LAST, *model_call(make_done_result("Leo: a good week.")), config=LAST_TURN)
    assert state == Failed(
        f"replied with text instead of calling `{TERMINAL.name}`", {"text": "Leo: a good week."}
    )


def test_last_turn_reply_other_tool_runs_it_then_stops_on_turns():
    other = make_tool_call(name="add_tool", arguments={"num": 2})
    replied = [*BEFORE_LAST, *model_call_with_tools(other)]
    # the tool still runs: tool calls go ahead whatever the budgets
    assert state_of(*replied, config=LAST_TURN) == ToolCallPending([other])
    state = state_of(*replied, *tool_call(other), config=LAST_TURN)
    assert isinstance(state, BudgetExceeded) and state.kind == "TURNS"


def test_last_turn_reply_empty_fails():
    empty = make_result(text="", status=StopReason.EMPTY)
    state = state_of(*BEFORE_LAST, *model_call(empty), config=LAST_TURN)
    assert state == Failed("Empty Response")
