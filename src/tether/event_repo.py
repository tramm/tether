import fcntl
import json
import os
import uuid
from collections.abc import Generator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol, TextIO

from pydantic import TypeAdapter

from .errors import AppendConflict, RepositoryError
from .events import Event
from .logs import get_logger

logger = get_logger(__name__)


@dataclass
class LoggedEvent:
    """An event with the log line's metadata, stamped by the repository on
    append: `seq` orders lines within a run, `at` is when the line was
    written (UTC). Lines written before stamping read back with None.
    `derive` never reads these (docs/telemetry.md, Timestamps)."""

    seq: int | None
    at: datetime | None
    event: Event


@dataclass
class RunRecord:
    id: str  # have to work on id gen
    log: list[Event]
    # Log-line metadata, kept beside the events; not part of equality.
    entries: list[LoggedEvent] = field(default_factory=list[LoggedEvent], compare=False)


class EventRepository(Protocol):
    def create_run_record(self, event: Event) -> RunRecord:
        raise NotImplementedError()

    def get_run_record(self, id: str) -> RunRecord:
        raise NotImplementedError()

    def restore(self, id: str) -> list[Event]:
        raise NotImplementedError()

    def restore_entries(self, id: str) -> list[LoggedEvent]:
        raise NotImplementedError()

    def save_event(self, event: Event, run: RunRecord, check: bool = True) -> LoggedEvent:
        """Append through a record; with `check`, only if the log still has
        exactly the record's events (else AppendConflict)."""
        raise NotImplementedError()

    def get_logs(self, last_event: type[Event]) -> list[RunRecord]:
        raise NotImplementedError()

    def save_event_with_run_id(
        self, event: Event, run_id: str, expected_seq: int | None = None
    ) -> LoggedEvent:
        """Append; with `expected_seq`, only if the log has exactly that many
        events (else AppendConflict), so a decision made on a read cannot
        land after someone else's append."""
        raise NotImplementedError()

    def lease(self, run_id: str) -> AbstractContextManager[bool]:
        """Hold the right to run `run_id` (yields False if someone else does)."""
        raise NotImplementedError()

    def move_to_done(self, id: str) -> None:
        raise NotImplementedError()

    def get_running_logs(self) -> list[RunRecord]:
        """Every run not yet moved to done."""
        raise NotImplementedError()


class FileEventRepository(EventRepository):
    path: Path

    def __init__(self, path: str = "./runs") -> None:
        self.path = Path(path)
        if not self.path.exists():
            try:
                self.path.mkdir(parents=False)
            except Exception as error:  # noqa: BLE001 - any failure to create the folder is a repository error
                raise RepositoryError(str(error), id="")
        self.version = "1.0"

    def _create_id(self) -> str:
        # TODO id strategy for repo
        id = uuid.uuid4()
        return f"{self.version}_{id}"

    def create_run_record(self, event: Event) -> RunRecord:
        # TODO create the file with initial record
        run = RunRecord(self._create_id(), [])
        self.save_event(event, run)
        return run

    def get_run_record(self, id: str) -> RunRecord:
        entries = self.restore_entries(id)
        # TODO validate the record
        return RunRecord(id, [entry.event for entry in entries], entries)

    def restore(self, id: str) -> list[Event]:
        return [entry.event for entry in self.restore_entries(id)]

    def _open_run(self, id: str) -> TextIO:
        """Open a run for reading: the run folder, or done/ once finished.
        Opened rather than checked first, since another process may move
        the file to done/ in between."""
        for file_path in (self.path / f"{id}.jsonl", self.path / "done" / f"{id}.jsonl"):
            try:
                return open(file_path, "r")
            except FileNotFoundError:
                continue
        raise RepositoryError("Invalid run file", id=id)

    def restore_entries(self, id: str) -> list[LoggedEvent]:
        """Read a run, from the run folder or, once finished, from done/."""
        entries: list[LoggedEvent] = []
        event_adapter: TypeAdapter[Event] = TypeAdapter(Event)
        run_file = self._open_run(id)
        with run_file:
            for line in run_file:
                try:
                    if not line.endswith("\n"):
                        raise RepositoryError("Corrupt run log", id=id)
                    line_dict = json.loads(line)
                    at = line_dict.get("at")
                    entries.append(
                        LoggedEvent(
                            seq=line_dict.get("seq"),
                            at=datetime.fromisoformat(at) if at else None,
                            event=event_adapter.validate_python(line_dict["content"]),
                        )
                    )
                except json.JSONDecodeError as error:
                    # Never skip a line: derive would see a different run.
                    raise RepositoryError(
                        "Corrupt run log: a line is not JSON", id=id
                    ) from error
        return entries

    def save_event(self, event: Event, run: RunRecord, check: bool = True) -> LoggedEvent:
        entry = self._append(event, run.id, len(run.log) if check else None)
        run.log.append(event)
        run.entries.append(entry)
        return entry

    def save_event_with_run_id(
        self, event: Event, run_id: str, expected_seq: int | None = None
    ) -> LoggedEvent:
        return self._append(event, run_id, expected_seq)

    @contextmanager
    def lease(self, run_id: str) -> Generator[bool]:
        """A per-run lock file under .leases/, held while the run executes."""
        leases = self.path / ".leases"
        leases.mkdir(exist_ok=True)
        lock_file = open(leases / f"{run_id}.lock", "w")  # noqa: SIM115 - held across the yield, closed below
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock_file.close()
            yield False
            return
        try:
            yield True
        finally:
            lock_file.close()

    def _get_id_from_file_name(self, file_name: str) -> str:
        name_without_version = file_name.split("_")[1]
        return self.version + "_" + name_without_version.split(".")[0]

    def get_logs(self, last_event: type[Event]) -> list[RunRecord]:
        runs: list[RunRecord] = []
        # Only run logs: the folder also holds done/ and the worker's lock.
        for file in self.path.glob("*.jsonl"):
            if file.is_file():
                id = self._get_id_from_file_name(file.name)
                events = self.restore(id)
                if isinstance(events[-1], last_event):
                    runs.append(RunRecord(id=id, log=events))
        return runs

    def get_running_logs(self) -> list[RunRecord]:
        runs: list[RunRecord] = []
        for file in self.path.glob("*.jsonl"):
            if file.is_file():
                id = self._get_id_from_file_name(file.name)
                # With entries: the worker reads when a run started waiting.
                runs.append(self.get_run_record(id))
        return runs

    def move_to_done(self, id: str) -> None:
        path = self.path / f"{id}.jsonl"
        if not path.exists():
            raise RepositoryError("Invalid path or wrong id", id=id)
        done_path = self.path / "done"
        done_path.mkdir(exist_ok=True)
        path.rename(done_path / f"{id}.jsonl")

    def _append(
        self, event: Event, run_id: str, expected_seq: int | None = None
    ) -> LoggedEvent:
        """Append one line, stamped with `seq` and `at` under an exclusive
        lock, so two writers to the same run cannot take the same `seq`; with
        `expected_seq`, the length check happens under the same lock."""
        file_path = self.path / f"{run_id}.jsonl"
        with open(file_path, "a+") as run_file:
            fcntl.flock(run_file, fcntl.LOCK_EX)
            run_file.seek(0)
            seq = sum(1 for _ in run_file)
            if expected_seq is not None and seq != expected_seq:
                raise AppendConflict(run_id, expected=expected_seq, actual=seq)
            now = datetime.now(UTC)
            # Milliseconds, as written, so the in-memory stamp equals the restored one.
            at = now.replace(microsecond=now.microsecond // 1000 * 1000)
            line = {
                "seq": seq,
                "at": at.isoformat(timespec="milliseconds"),
                "name": event.__class__.__name__,
                "content": json.loads(event.model_dump_json()),
            }
            run_file.write(json.dumps(line) + "\n")
            run_file.flush()
            os.fsync(run_file.fileno())
        return LoggedEvent(seq, at, event)
