"""Driver bookkeeping and whole runs on a scripted model, checked through the log.

The worked examples are section 14 of docs/state_machine.md.
"""

from pathlib import Path
from typing import Any

import pytest
from builders import (
    make_agent,
    make_agent_config,
    make_done_result,
    make_registry,
    make_registry_with_toolset,
    make_result,
    make_result_only_client,
    make_terminal_call,
    make_tool_call,
    make_tool_call_result,
    make_toolset_with_approval_and_idempotency,
    make_usage,
)
from fake_client import FakeResultModel
from log_builders import events_of, messages_sent, names_of, run_started
from tools import add_tool, get_weather

from tether._handlers import RequestApprovalHandler
from tether.agent import Driver
from tether.errors import AgentError, ApiError, ApiTransientError
from tether.event_repo import FileEventRepository, RunRecord
from tether.events import (
    Action,
    ApprovalRequestFinished,
    CallModelAction,
    ModelCallFinished,
    ModelCallStarted,
    RequestApprovalAction,
    RunStarted,
    RunToolAction,
    ToolCallFinished,
    context_hash,
    no_result,
)
from tether.state import Done, Failed
from tether.tool_registry import TerminalToolConfig
from tether.types import AgentOutcome, Message, Named, StopReason

TERMINAL = TerminalToolConfig()


# --- Driver ------------------------------------------------------------------


class RecordingAction(Action):
    def __init__(self, leaves_result: bool) -> None:
        self.leaves_result = leaves_result
        self.result: Any = None

    def started(self):
        return RunStarted(goal="started", system_prompt="", config_hash="", registry_hash="")

    def finished(self):
        if self.result is None:
            raise no_result(self)
        return RunStarted(goal="finished", system_prompt="", config_hash="", registry_hash="")


class RecordingHandler:
    def __init__(self) -> None:
        self.seen_log: list[str] = []

    def handle(self, action: RecordingAction) -> None:
        if action.leaves_result:
            action.result = "done"


def make_driver(run_dir: Path) -> tuple[Driver, RunRecord]:
    repo = FileEventRepository(str(run_dir))
    run = RunRecord("1.0_driver", [])
    return Driver({RecordingAction: RecordingHandler()}, repo), run


def test_driver_logs_started_then_finished(run_dir: Path):
    driver, run = make_driver(run_dir)
    driver.execute(RecordingAction(leaves_result=True), run)
    assert [e.goal for e in run.log] == ["started", "finished"]
    assert names_of(run_dir, run.id) == ["RunStarted", "RunStarted"]


def test_driver_raises_when_the_handler_leaves_no_result(run_dir: Path):
    """A missing result is a bug: it raises instead of writing an event that
    derive would ignore (and so run the step again forever)."""
    driver, run = make_driver(run_dir)
    with pytest.raises(AgentError, match="left no result"):
        driver.execute(RecordingAction(leaves_result=False), run)
    assert [e.goal for e in run.log] == ["started"]


@pytest.mark.parametrize(
    "action",
    [
        lambda: CallModelAction(request=None, model=None),  # type: ignore[arg-type]
        lambda: RunToolAction(tool_call=make_tool_call(), registry=None),  # type: ignore[arg-type]
        lambda: RequestApprovalAction(tool_call=make_tool_call(), registry=None),  # type: ignore[arg-type]
    ],
)
def test_every_action_raises_without_a_result(action):
    with pytest.raises(AgentError, match="left no result"):
        action().finished()


def test_approval_handler_refuses_a_tool_that_needs_no_approval():
    registry = make_registry_with_toolset(
        make_toolset_with_approval_and_idempotency(tools=[get_weather], approval_required=False)
    )
    action = RequestApprovalAction(tool_call=make_tool_call(name="get_weather"), registry=registry)
    with pytest.raises(AgentError, match="does not need approval"):
        RequestApprovalHandler().handle(action)


class RaisingModel(FakeResultModel):
    def call(self, *args: Any, **kwargs: Any) -> Any:
        raise ApiError("boom", code=500, request={"r": 1}, response=None)


API_ERROR = {"error_type": "ApiError", "code": 500, "retryable": False, "response": None}


def test_model_api_error_fails_the_run_with_error_info(run_dir: Path):
    agent = make_agent(client=RaisingModel([]), config=make_agent_config())
    response = agent.execute(goal="Goal")
    assert response.outcome == AgentOutcome.FAILED
    # The request is not copied into the log; its messages already are.
    assert response.error_info == API_ERROR


def test_model_api_error_is_recorded_and_derives_failed(run_dir: Path):
    """The failure is a fact in the log, so anyone deriving the run later
    (status, worker, resume) sees the same Failed the caller got."""
    agent = make_agent(client=RaisingModel([]), config=make_agent_config())
    run_id = agent.execute(goal="Goal").id
    last = events_of(run_dir, run_id)[-1]
    assert isinstance(last, ModelCallFinished)
    assert last.response.status == StopReason.ERROR
    state = agent.derive(agent.event_repo.get_run_record(run_id)).state
    assert state == Failed("boom", API_ERROR)
    again = make_agent(client=RaisingModel([]), config=make_agent_config())
    assert again.resume(run_id) == Failed("boom", API_ERROR)
    assert names_of(run_dir, run_id).count("ModelCallStarted") == 1


class ThrottledModel(FakeResultModel):
    def call(self, *args: Any, **kwargs: Any) -> Any:
        error = ApiTransientError("throttled", code=429)
        raise ApiError("Max retries reached", code=429, request=None, response=None, retryable=True) from error


def test_exhausted_retries_are_recorded_as_retryable(run_dir: Path):
    response = make_agent(client=ThrottledModel([]), config=make_agent_config()).execute(goal="Goal")
    assert response.outcome == AgentOutcome.FAILED
    assert response.error_info == {
        "error_type": "ApiTransientError",
        "code": 429,
        "retryable": True,
        "response": None,
    }


# --- whole runs --------------------------------------------------------------


def run(results, registry=None, config=None, goal="Goal", system=""):
    client = make_result_only_client(results)
    agent = make_agent(
        registry=registry or make_registry([add_tool]),
        client=client,
        config=config or make_agent_config(),
    )
    return agent.execute(goal=goal, system_prompt=system), client


def test_example_a_no_tools(run_dir: Path):
    response, _ = run([make_done_result("hello")])
    assert response.outcome == AgentOutcome.COMPLETED
    assert response.raw == "hello"
    assert names_of(run_dir, response.id) == [
        "RunStarted",
        "ModelCallStarted",
        "ModelCallFinished",
    ]


def test_example_b_one_tool_then_terminal(run_dir: Path):
    call = make_tool_call(name="add_tool", arguments={"num": 1})
    terminal = make_terminal_call({"outcome": "completed", "payload": {"answer": "2"}})
    response, _ = run(
        [make_tool_call_result(call), make_tool_call_result(terminal)],
        config=make_agent_config(terminal_tool=TERMINAL),
    )
    assert response.outcome == AgentOutcome.COMPLETED
    assert names_of(run_dir, response.id) == [
        "RunStarted",
        "ModelCallStarted",
        "ModelCallFinished",
        "ToolCallStarted",
        "ToolCallFinished",
        "ModelCallStarted",
        "ModelCallFinished",
        "ToolCallStarted",
        "ToolCallFinished",
    ]
    finished = [e for e in events_of(run_dir, response.id) if isinstance(e, ToolCallFinished)]
    assert next((e.result.raw, e.is_terminal) for e in finished) == ("2", False)
    assert finished[1].is_terminal


def test_run_started_records_goal_prompt_and_hashes(run_dir: Path):
    response, _ = run([make_done_result()], goal="My goal", system="Base")
    started = events_of(run_dir, response.id)[0]
    assert isinstance(started, RunStarted)
    assert (started.goal, started.system_prompt) == ("My goal", "Base")
    assert started.config_hash and started.registry_hash


def test_model_call_started_records_the_request_not_the_messages(run_dir: Path):
    agent = make_agent(
        registry=make_registry([add_tool]),
        client=make_result_only_client([make_done_result()]),
        config=make_agent_config(),
    )
    response = agent.execute(goal="My goal")
    started = events_of(run_dir, response.id)[1]
    assert isinstance(started, ModelCallStarted)
    assert started.messages is None
    assert started.tools == ["add_tool"]
    assert (started.forced_tool, started.notice) == (None, None)
    assert started.max_tokens == make_agent_config().max_output_tokens_per_call
    assert started.message_count == 1
    sent = [Message("My goal", "text", "user")]
    assert started.context_hash == context_hash(sent)
    assert messages_sent(agent, run_dir, response.id) == sent


def test_rebuilt_context_is_checked_against_the_hash(run_dir: Path):
    agent = make_agent(client=make_result_only_client([make_done_result()]), config=make_agent_config())
    run_id = agent.execute(goal="My goal").id
    run = FileEventRepository(str(run_dir)).get_run_record(run_id)
    run.log[1] = run.log[1].model_copy(update={"context_hash": "not it"})
    with pytest.raises(AgentError, match="does not match what was sent"):
        agent.messages_sent(run, 1)


def test_an_older_log_with_copied_messages_still_reads(run_dir: Path):
    agent = make_agent(client=make_result_only_client([]), config=make_agent_config())
    copied = [Message("Old goal", "text", "user")]
    run = RunRecord("1.0_old", [run_started(), ModelCallStarted(messages=copied)])
    assert agent.messages_sent(run, 1) == copied


def test_response_id_names_the_run_file(run_dir: Path):
    """A finished run is filed in done/ by the agent itself."""
    response, _ = run([make_done_result()])
    assert response.id.startswith("1.0_")
    assert (run_dir / "done" / f"{response.id}.jsonl").exists()
    assert not (run_dir / f"{response.id}.jsonl").exists()


def test_a_waiting_run_is_not_filed(run_dir: Path):
    registry = make_registry_with_toolset(
        make_toolset_with_approval_and_idempotency(tools=[get_weather], approval_required=True)
    )
    call = make_tool_call(name="get_weather", arguments={"city": "Chennai"})
    response, _ = run([make_tool_call_result(call)], registry=registry)
    assert response.outcome == AgentOutcome.WAITING
    assert (run_dir / f"{response.id}.jsonl").exists()


def test_resuming_a_filed_run_derives_it_and_appends_nothing(run_dir: Path):
    agent = make_agent(client=make_result_only_client([make_done_result()]), config=make_agent_config())
    run_id = agent.execute(goal="Goal").id
    before = names_of(run_dir, run_id)
    assert agent.resume(run_id) == Done(raw="DONE")
    assert names_of(run_dir, run_id) == before
    assert (run_dir / "done" / f"{run_id}.jsonl").exists()


def tool_results_match_calls(run_dir: Path, run_id: str) -> None:
    """Every tool call the model asked for has a ToolCallFinished, in order."""
    asked: list[str] = []
    answered: list[str] = []
    for event in events_of(run_dir, run_id):
        if isinstance(event, ModelCallFinished) and event.response.status == StopReason.TOOL_CALLS:
            asked += [c.id for c in event.response.tool_calls]
        if isinstance(event, ToolCallFinished):
            answered.append(event.result.id)
    assert asked == answered


def test_turn_budget_exit_answers_every_call_first(run_dir: Path):
    calls = [make_tool_call(name="add_tool", arguments={"num": 1}) for _ in range(3)]
    response, client = run(
        [make_tool_call_result(c) for c in calls], config=make_agent_config(max_turns=2)
    )
    assert response.outcome == AgentOutcome.TURN_BUDGET_EXCEEDED
    assert client.calls == 2
    tool_results_match_calls(run_dir, response.id)


@pytest.mark.parametrize(
    "usage,config,outcome",
    [
        (make_usage(2000, 0), {}, AgentOutcome.TOKEN_BUDGET_EXCEEDED),
        (make_usage(0, 2000), {}, AgentOutcome.TOKEN_BUDGET_EXCEEDED),
        (make_usage(0, 900), {}, AgentOutcome.TOKEN_BUDGET_EXCEEDED),
        (make_usage(0, 0), {"max_turns": 1}, AgentOutcome.TURN_BUDGET_EXCEEDED),
    ],
    ids=["input", "output", "minimum-viable", "turns"],
)
def test_budget_exits(run_dir: Path, usage, config: dict, outcome: AgentOutcome):
    call = make_tool_call(name="add_tool", arguments={"num": 1})
    response, client = run(
        [make_tool_call_result(call, usage=usage), make_done_result()],
        config=make_agent_config(**config),
    )
    assert response.outcome == outcome
    assert client.calls == 1
    tool_results_match_calls(run_dir, response.id)


def test_budget_kind_is_reported(run_dir: Path):
    call = make_tool_call(name="add_tool", arguments={"num": 1})
    response, _ = run([make_tool_call_result(call, usage=make_usage(0, 900)), make_done_result()])
    assert "not enough for a viable turn" in response.raw


def test_last_turn_notice_is_sent_and_logged(run_dir: Path):
    call = make_tool_call(name="add_tool", arguments={"num": 1})
    terminal = make_terminal_call({"outcome": "completed", "payload": {"answer": "x"}})
    response, client = run(
        [make_tool_call_result(call), make_tool_call_result(terminal)],
        config=make_agent_config(terminal_tool=TERMINAL, max_turns=2),
    )
    assert client.tool_choices[-1] == Named(TERMINAL.name)
    last_request = [e for e in events_of(run_dir, response.id) if isinstance(e, ModelCallStarted)][-1]
    assert (last_request.forced_tool, last_request.notice) == (TERMINAL.name, TERMINAL.notice)
    config = make_agent_config(terminal_tool=TERMINAL, max_turns=2)
    rebuilt = make_agent(registry=make_registry([add_tool]), client=make_result_only_client([]), config=config)
    assert messages_sent(rebuilt, run_dir, response.id)[-1] == Message(TERMINAL.notice, "text", "user")


def test_refusal_ends_as_refused(run_dir: Path):
    response, _ = run([make_result(text="no", status=StopReason.REFUSAL)])
    assert response.outcome == AgentOutcome.REFUSED


def test_approval_needed_stalls_with_the_request_logged(run_dir: Path):
    registry = make_registry_with_toolset(
        make_toolset_with_approval_and_idempotency(tools=[get_weather], approval_required=True)
    )
    call = make_tool_call(name="get_weather", arguments={"city": "Chennai"})
    response, _ = run([make_tool_call_result(call)], registry=registry)
    assert response.outcome == AgentOutcome.WAITING
    last = events_of(run_dir, response.id)[-1]
    assert isinstance(last, ApprovalRequestFinished)
    assert last.approvers == ["default"]


def test_execute_takes_goal_and_prompt_positionally(run_dir: Path):
    """The call shape main had, which applications use: execute(goal, prompt)."""
    agent = make_agent(client=make_result_only_client([make_done_result("ok")]), config=make_agent_config())
    response = agent.execute("My goal", "Base")
    assert response.outcome == AgentOutcome.COMPLETED
    started = events_of(run_dir, response.id)[0]
    assert isinstance(started, RunStarted)
    assert (started.goal, started.system_prompt) == ("My goal", "Base")
