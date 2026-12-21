import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from builders import make_done_result, make_tool_call, make_tool_call_result
from log_builders import run_started, write_run

from tether.errors import AppendConflict, RepositoryError
from tether.event_repo import FileEventRepository, RunRecord
from tether.events import (
    ApprovalDenied,
    ApprovalGranted,
    ApprovalRequestFinished,
    ApprovalRequestStarted,
    Event,
    Failure,
    ModelCallFinished,
    ModelCallStarted,
    OutcomeResolved,
    RunStarted,
    ToolCallFinished,
    ToolCallStarted,
)
from tether.tool_registry import ToolResult, ToolResults
from tether.types import AssistantTurn, Message

repo = FileEventRepository(path="./tests/fixtures/synthetic/events")


def test_restore_log():
    run_log = repo.restore("1")
    assert len(run_log) == 7


def test_wrong_id():
    with pytest.raises(RepositoryError):
        repo.restore("unknown")


def test_wrong_repo_path():
    with pytest.raises(RepositoryError):
        wrong_repo = FileEventRepository(path="./tests/fixes")
        wrong_repo.restore("unknown")


def test_incomplete_log():
    with pytest.raises(RepositoryError):
        repo.restore("incomplete")


def test_repo_restore_events():
    events = repo.restore("tool_call")
    assert isinstance(events[0], ToolCallStarted)
    assert events[0].tool_call.name == "get_weather"


def test_move_run_log(tmp_path: Path):
    repo = FileEventRepository(path=str(tmp_path))
    run = repo.create_run_record(
        RunStarted(goal="goal", system_prompt="", config_hash="", registry_hash="")
    )
    repo.move_to_done(run.id)
    assert not (tmp_path / f"{run.id}.jsonl").exists()
    assert (tmp_path / "done" / f"{run.id}.jsonl").exists()


def test_move_unknown_run_log(tmp_path: Path):
    repo = FileEventRepository(path=str(tmp_path))
    with pytest.raises(RepositoryError):
        repo.move_to_done("unknown")


# --- every event survives a write and a read ---------------------------------

CALL = make_tool_call(name="get_weather", arguments={"city": "Chennai"})
OTHER = make_tool_call(name="add_tool", arguments={"num": 1})

EVENTS: list[Event] = [
    run_started(goal="Goal", system_prompt="Base"),
    ModelCallStarted(
        messages=[
            Message("Goal", "text", "user"),
            AssistantTurn([{"type": "function_call", "call_id": CALL.id}]),
            ToolResults([ToolResult(CALL.id, CALL.name, "windy")]),
        ]
    ),
    ModelCallFinished(response=make_tool_call_result(CALL, OTHER)),
    ModelCallFinished(response=make_done_result("answer")),
    ToolCallStarted(tool_call=CALL),
    ToolCallFinished(result=ToolResult(CALL.id, CALL.name, "windy"), is_terminal=False),
    ToolCallFinished(result=ToolResult(CALL.id, CALL.name, "boom", True), is_terminal=False),
    ApprovalRequestStarted(tool_call=CALL),
    ApprovalRequestFinished(tool_call=CALL, approvers=["default", "ram"]),
    ApprovalGranted(tool_call=CALL, approvers=["ram"]),
    ApprovalGranted(tool_call=CALL, approvers=["ram"], comment="looks fine"),
    ApprovalDenied(tool_call=CALL, approvers=["ram"]),
    ApprovalDenied(tool_call=CALL, approvers=["ram"], comment="not today"),
    OutcomeResolved(tool_result=ToolResult(CALL.id, CALL.name, "done"), approver="ram"),
    Failure(error="No result in the action"),
]


@pytest.mark.parametrize("event", EVENTS, ids=lambda e: e.event_name)
def test_event_reads_back_unchanged(tmp_path: Path, event: Event):
    run_id = write_run(tmp_path, [event])
    [restored] = FileEventRepository(str(tmp_path)).restore(run_id)
    assert type(restored) is type(event)
    assert restored == event


def test_tool_calls_read_back_as_tool_calls(tmp_path: Path):
    """Guards the nested tool_calls shape that once broke restoring ./runs."""
    run_id = write_run(tmp_path, [ModelCallFinished(response=make_tool_call_result(CALL, OTHER))])
    [restored] = FileEventRepository(str(tmp_path)).restore(run_id)
    assert restored.response.tool_calls == [CALL, OTHER]


def test_events_keep_their_order(tmp_path: Path):
    run_id = write_run(tmp_path, EVENTS)
    assert FileEventRepository(str(tmp_path)).restore(run_id) == EVENTS


# --- run records -------------------------------------------------------------


def test_create_run_record_writes_run_started(tmp_path: Path):
    repo = FileEventRepository(str(tmp_path))
    run = repo.create_run_record(run_started())
    assert run.log == [run_started()]
    assert repo.restore(run.id) == [run_started()]


def test_run_ids_carry_the_format_version_and_are_unique(tmp_path: Path):
    repo = FileEventRepository(str(tmp_path))
    ids = {repo.create_run_record(run_started()).id for _ in range(5)}
    assert len(ids) == 5
    assert all(id.startswith("1.0_") for id in ids)


def test_save_event_appends_to_file_and_record(tmp_path: Path):
    repo = FileEventRepository(str(tmp_path))
    run = repo.create_run_record(run_started())
    repo.save_event(ToolCallStarted(tool_call=CALL), run)
    assert [e.event_name for e in run.log] == ["RunStarted", "ToolCallStarted"]
    assert repo.restore(run.id) == run.log


def test_get_run_record(tmp_path: Path):
    run_id = write_run(tmp_path, [run_started(), ToolCallStarted(tool_call=CALL)])
    record = FileEventRepository(str(tmp_path)).get_run_record(run_id)
    assert record == RunRecord(run_id, [run_started(), ToolCallStarted(tool_call=CALL)])


def test_repository_creates_its_folder(tmp_path: Path):
    FileEventRepository(str(tmp_path / "runs"))
    assert (tmp_path / "runs").is_dir()


def test_get_logs_filters_on_the_last_event(tmp_path: Path):
    waiting = write_run(tmp_path, [run_started(), *approval_events()], id="1.0_waiting")
    write_run(tmp_path, [run_started()], id="1.0_started")
    found = FileEventRepository(str(tmp_path)).get_logs(ApprovalRequestFinished)
    assert [record.id for record in found] == [waiting]


def test_get_logs_skips_the_done_folder(tmp_path: Path):
    repo = FileEventRepository(str(tmp_path))
    run = repo.create_run_record(run_started())
    repo.move_to_done(run.id)
    assert repo.get_logs(RunStarted) == []


def approval_events() -> list[Event]:
    return [
        ApprovalRequestStarted(tool_call=CALL),
        ApprovalRequestFinished(tool_call=CALL, approvers=["default"]),
    ]


# --- log-line stamps: seq and at (docs/telemetry.md, Timestamps) -------------


def test_lines_are_stamped_with_seq_and_utc_time(tmp_path: Path):
    before = datetime.now(UTC)
    run_id = write_run(tmp_path, EVENTS[:4])
    after = datetime.now(UTC)
    entries = FileEventRepository(str(tmp_path)).restore_entries(run_id)
    assert [entry.seq for entry in entries] == [0, 1, 2, 3]
    assert all(entry.at is not None and entry.at.tzinfo is not None for entry in entries)
    times = [entry.at for entry in entries if entry.at]
    assert len(times) == 4
    assert times == sorted(times)
    assert before - timedelta(seconds=1) <= times[0] and times[-1] <= after + timedelta(seconds=1)
    assert [entry.event for entry in entries] == EVENTS[:4]


def test_the_stamps_are_on_the_line_not_the_event(tmp_path: Path):
    run_id = write_run(tmp_path, [run_started()])
    [line] = (tmp_path / f"{run_id}.jsonl").read_text().splitlines()
    record = json.loads(line)
    assert list(record) == ["seq", "at", "name", "content"]
    assert "at" not in record["content"] and "seq" not in record["content"]


def test_lines_without_stamps_read_back_as_none(tmp_path: Path):
    line = {"name": "RunStarted", "content": json.loads(run_started().model_dump_json())}
    (tmp_path / "1.0_old.jsonl").write_text(json.dumps(line) + "\n")
    [entry] = FileEventRepository(str(tmp_path)).restore_entries("1.0_old")
    assert (entry.seq, entry.at) == (None, None)
    assert entry.event == run_started()


def test_two_writers_continue_one_sequence(tmp_path: Path):
    """Unchecked appends from two writers still share one sequence."""
    first, second = FileEventRepository(str(tmp_path)), FileEventRepository(str(tmp_path))
    run = first.create_run_record(run_started())
    second.save_event_with_run_id(ToolCallStarted(tool_call=CALL), run.id)
    first.save_event(ToolCallStarted(tool_call=OTHER), run, check=False)
    assert [e.seq for e in first.restore_entries(run.id)] == [0, 1, 2]


# --- compare-and-append (docs/state_machine.md, section 9) -------------------


def test_append_with_the_expected_length_succeeds(tmp_path: Path):
    repo = FileEventRepository(str(tmp_path))
    run = repo.create_run_record(run_started())
    entry = repo.save_event_with_run_id(ToolCallStarted(tool_call=CALL), run.id, expected_seq=1)
    assert entry.seq == 1


def test_append_after_someone_else_appended_conflicts_and_writes_nothing(tmp_path: Path):
    repo = FileEventRepository(str(tmp_path))
    run = repo.create_run_record(run_started())
    repo.save_event_with_run_id(ToolCallStarted(tool_call=CALL), run.id)
    with pytest.raises(AppendConflict) as conflict:
        repo.save_event_with_run_id(ToolCallStarted(tool_call=OTHER), run.id, expected_seq=1)
    assert (conflict.value.expected, conflict.value.actual) == (1, 2)
    assert len(repo.restore(run.id)) == 2


def test_saving_through_a_stale_record_conflicts(tmp_path: Path):
    repo = FileEventRepository(str(tmp_path))
    run = repo.create_run_record(run_started())
    repo.save_event_with_run_id(ToolCallStarted(tool_call=CALL), run.id)
    with pytest.raises(AppendConflict):
        repo.save_event(ToolCallStarted(tool_call=OTHER), run)
    assert run.log == [run_started()]  # the record is left as it was


def test_lease_is_exclusive_per_run(tmp_path: Path):
    repo = FileEventRepository(str(tmp_path))
    with repo.lease("1.0_a") as first:
        with repo.lease("1.0_a") as second, repo.lease("1.0_b") as other_run:
            assert first and not second and other_run
    with repo.lease("1.0_a") as again:
        assert again


def test_lease_files_do_not_show_as_runs(tmp_path: Path):
    repo = FileEventRepository(str(tmp_path))
    repo.create_run_record(run_started())
    with repo.lease("1.0_a"):
        assert len(repo.get_logs(RunStarted)) == 1


def test_save_returns_the_stamped_entry_and_keeps_the_record_in_step(tmp_path: Path):
    repo = FileEventRepository(str(tmp_path))
    run = repo.create_run_record(run_started())
    entry = repo.save_event(ToolCallStarted(tool_call=CALL), run)
    assert entry.seq == 1 and entry.event == ToolCallStarted(tool_call=CALL)
    assert [e.seq for e in run.entries] == [0, 1]
    assert repo.get_run_record(run.id).entries == run.entries


def test_get_logs_reads_only_run_logs(tmp_path: Path):
    """The run folder also holds the worker's lock and done/."""
    repo = FileEventRepository(str(tmp_path))
    repo.create_run_record(run_started())
    (tmp_path / ".worker.lock").write_text("")
    (tmp_path / "lock").write_text("")
    assert len(repo.get_logs(RunStarted)) == 1
