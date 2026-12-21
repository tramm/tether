"""Concurrent writers to one run (docs/state_machine.md, section 9).

Answers (approvals, tool results) and the agent decide on a read of the
log; the append only lands if the log is still that long (compare-and-
append under the run file's lock). One process runs a run at a time (the
run's lease). Interleavings are forced with a repository that lets a
competing writer in right after a read; the threaded tests run them for real.
"""

import threading
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
from builders import (
    make_agent,
    make_agent_config,
    make_done_result,
    make_registry_with_toolset,
    make_result_only_client,
    make_tool_call,
    make_tool_call_result,
    make_toolset_with_approval_and_idempotency,
)
from log_builders import events_of, names_of
from tools import get_weather

from tether import AgentApp, InputToolConfig, event_worker
from tether.app import ResolutionResult
from tether.approval_service import ApprovalResult, ApprovalService, ApproveAction
from tether.errors import AppendConflict, RunBusy
from tether.event_repo import FileEventRepository, LoggedEvent, RunRecord
from tether.events import Event, ModelCallStarted
from tether.types import AgentOutcome


class InterleavingRepository(FileEventRepository):
    """Runs `competitor` once, right after the first read of a run, before
    the reader appends: the window a concurrent writer could land in."""

    def __init__(self, path: str, competitor: Callable[[], object]) -> None:
        super().__init__(path)
        self.competitor: Callable[[], object] | None = competitor

    def restore_entries(self, id: str) -> list[LoggedEvent]:
        entries = super().restore_entries(id)
        competitor, self.competitor = self.competitor, None
        if competitor:
            competitor()
        return entries


def approval_registry():
    return make_registry_with_toolset(
        make_toolset_with_approval_and_idempotency(
            tools=[get_weather], approval_required=True, is_idempotent=True
        )
    )


def gated_app(run_dir: Path, *results) -> AgentApp:
    agent = make_agent(
        name="agent",
        registry=approval_registry(),
        client=make_result_only_client(list(results)),
        config=make_agent_config(),
    )
    return AgentApp(agents=[agent], repo=FileEventRepository(str(run_dir)))


def waiting_for_approval(run_dir: Path) -> tuple[str, str]:
    call = make_tool_call(name="get_weather", arguments={"city": "Chennai"})
    response = gated_app(run_dir, make_tool_call_result(call)).execute("agent", goal="Goal")
    assert response.outcome == AgentOutcome.WAITING
    return response.id, call.id


def answer(run_id: str, tool_call_id: str, approved: bool) -> ApproveAction:
    return ApproveAction("", approved=approved, id=run_id, approver="default", tool_call_id=tool_call_id)


# --- approvals -----------------------------------------------------------------


def test_an_answer_that_lands_after_the_read_wins_and_the_other_is_refused(run_dir: Path):
    run_id, call_id = waiting_for_approval(run_dir)
    rival = ApprovalService(FileEventRepository(str(run_dir)))
    racing = InterleavingRepository(
        str(run_dir), lambda: rival.approve_action(answer(run_id, call_id, approved=False))
    )
    result = ApprovalService(racing).approve_action(answer(run_id, call_id, approved=True))
    assert result == ApprovalResult.NOT_WAITING
    names = names_of(run_dir, run_id)
    assert names[-1] == "ApprovalDenied" and "ApprovalGranted" not in names


def test_simultaneous_answers_record_exactly_one(run_dir: Path):
    run_id, call_id = waiting_for_approval(run_dir)
    start = threading.Barrier(8)
    results: list[ApprovalResult] = []

    def approve(approved: bool) -> None:
        service = ApprovalService(FileEventRepository(str(run_dir)))
        start.wait()
        results.append(service.approve_action(answer(run_id, call_id, approved)))

    threads = [threading.Thread(target=approve, args=(i % 2 == 0,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    decided = [r for r in results if r in (ApprovalResult.GRANTED, ApprovalResult.DENIED)]
    assert len(decided) == 1
    assert results.count(ApprovalResult.NOT_WAITING) == 7
    names = names_of(run_dir, run_id)
    assert names.count("ApprovalGranted") + names.count("ApprovalDenied") == 1


# --- tool results (asking the user) ----------------------------------------------


def asking_app(run_dir: Path, repo: FileEventRepository | None = None, *results) -> AgentApp:
    agent = make_agent(
        name="asker",
        registry=approval_registry(),
        client=make_result_only_client(list(results)),
        config=replace(make_agent_config(), input_tool=InputToolConfig()),
    )
    return AgentApp(agents=[agent], repo=repo or FileEventRepository(str(run_dir)))


def waiting_for_input(run_dir: Path) -> tuple[str, str]:
    call = make_tool_call(name="ask_user", arguments={"question": "Which city?"})
    response = asking_app(run_dir, None, make_tool_call_result(call)).execute("asker", goal="Goal")
    assert response.outcome == AgentOutcome.WAITING
    return response.id, call.id


def test_a_second_answer_that_raced_in_is_refused(run_dir: Path):
    run_id, call_id = waiting_for_input(run_dir)
    rival = asking_app(run_dir)
    racing = InterleavingRepository(
        str(run_dir), lambda: rival.provide_tool_result(run_id, call_id, "Delhi", "sam")
    )
    result = asking_app(run_dir, racing).provide_tool_result(run_id, call_id, "Chennai", "ram")
    assert result == ResolutionResult.NOT_WAITING
    resolved = [e for e in events_of(run_dir, run_id) if e.event_name == "OutcomeResolved"]
    assert [(e.tool_result.raw, e.approver) for e in resolved] == [("Delhi", "sam")]


def test_simultaneous_tool_results_record_exactly_one(run_dir: Path):
    run_id, call_id = waiting_for_input(run_dir)
    start = threading.Barrier(6)
    results: list[ResolutionResult] = []

    def provide(who: str) -> None:
        app = asking_app(run_dir)
        start.wait()
        results.append(app.provide_tool_result(run_id, call_id, f"from {who}", who))

    threads = [threading.Thread(target=provide, args=(f"p{i}",)) for i in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert results.count(ResolutionResult.RESOLVED) == 1
    assert names_of(run_dir, run_id).count("OutcomeResolved") == 1


# --- the agent -------------------------------------------------------------------


class ConflictOnce(FileEventRepository):
    """Refuses the first checked append of a model call, as if another writer
    had appended between the agent's derive and its append."""

    def __init__(self, path: str) -> None:
        super().__init__(path)
        self.refused = False

    def save_event(self, event: Event, run: RunRecord, check: bool = True) -> LoggedEvent:
        if check and isinstance(event, ModelCallStarted) and not self.refused:
            self.refused = True
            raise AppendConflict(run.id, expected=len(run.log), actual=len(run.log) + 1)
        return super().save_event(event, run, check)


def test_agent_derives_again_after_a_conflict_and_finishes(run_dir: Path):
    repo = ConflictOnce(str(run_dir))
    agent = make_agent(
        client=make_result_only_client([make_done_result("end")]),
        config=make_agent_config(),
    )
    agent.use_repository(repo)
    response = agent.execute(goal="Goal")
    assert repo.refused
    assert response.outcome == AgentOutcome.COMPLETED and response.raw == "end"
    assert names_of(run_dir, response.id) == ["RunStarted", "ModelCallStarted", "ModelCallFinished"]


# --- one runner per run ----------------------------------------------------------


def test_resume_refuses_a_run_held_elsewhere(run_dir: Path):
    run_id, _ = waiting_for_approval(run_dir)
    app = gated_app(run_dir)
    with app.repo.lease(run_id):
        with pytest.raises(RunBusy):
            app.resume(run_id)
    assert app.resume(run_id).outcome == AgentOutcome.WAITING


def test_two_workers_resume_each_run_once(run_dir: Path):
    service = ApprovalService(FileEventRepository(str(run_dir)))
    runs = [waiting_for_approval(run_dir) for _ in range(4)]
    for run_id, call_id in runs:
        assert service.approve_action(answer(run_id, call_id, True)) == ApprovalResult.GRANTED

    start = threading.Barrier(2)

    def work() -> None:
        app = gated_app(run_dir, *[make_done_result("end") for _ in runs])
        start.wait()
        event_worker.process_once(app)

    workers = [threading.Thread(target=work) for _ in range(2)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()

    done = FileEventRepository(str(run_dir / "done"))
    for run_id, _ in runs:
        names = [e.event_name for e in done.restore(run_id)]
        # The approved tool ran once and the model answered once.
        assert names.count("ToolCallStarted") == 1
        assert names.count("ModelCallFinished") == 2
        assert names[-1] == "ModelCallFinished"
