"""Approval logic over the run logs: what is waiting for whom, and recording
an answer. Kept out of event_repo.py so the repository stays storage only,
and separate from approvals.py, which tool_registry imports for Person and
Group, to avoid an import cycle.
"""

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel

from . import telemetry
from .errors import AppendConflict, RepositoryError
from .event_repo import EventRepository
from .events import ApprovalDenied, ApprovalGranted, ApprovalRequestFinished
from .logs import get_logger

logger = get_logger(__name__)


@dataclass
class ApproveAction:
    approval_text: str
    approved: bool
    id: str
    approver: str
    # The request being answered; refused if it is no longer the open one.
    tool_call_id: str


class ApprovalResult(StrEnum):
    """What approve_action did. Only GRANTED and DENIED append an event."""

    GRANTED = "granted"
    DENIED = "denied"
    UNKNOWN_RUN = "unknown_run"
    NOT_WAITING = "not_waiting"
    WRONG_REQUEST = "wrong_request"
    NOT_AN_APPROVER = "not_an_approver"


class PendingApproval(BaseModel):
    """A run waiting for an approver's answer (the API's response shape)."""

    run_id: str
    tool_call_id: str
    tool_name: str
    arguments: object
    approvers: list[str]
    requested_at: datetime | None


class ApprovalService:
    def __init__(self, repo: EventRepository) -> None:
        self.repo = repo

    def pending_for(self, approver: str) -> list[PendingApproval]:
        """Runs whose last event is an approval request naming `approver`."""
        pending: list[PendingApproval] = []
        for record in self.repo.get_logs(ApprovalRequestFinished):
            requested = self.repo.restore_entries(record.id)[-1]
            event = requested.event
            if isinstance(event, ApprovalRequestFinished) and approver in event.approvers:
                pending.append(
                    PendingApproval(
                        run_id=record.id,
                        tool_call_id=event.tool_call.id,
                        tool_name=event.tool_call.name,
                        arguments=event.tool_call.arguments,
                        approvers=event.approvers,
                        requested_at=requested.at,
                    )
                )
        return pending

    def approve_action(self, action: ApproveAction) -> ApprovalResult:
        """Append the answer if the run is waiting on exactly this request and
        the approver is one it named; otherwise append nothing and say why."""
        try:
            entries = self.repo.restore_entries(action.id)
        except RepositoryError:
            return self._ignored(action, ApprovalResult.UNKNOWN_RUN)
        requested = entries[-1]
        last_event = requested.event
        if not isinstance(last_event, ApprovalRequestFinished):
            return self._ignored(action, ApprovalResult.NOT_WAITING)
        if last_event.tool_call.id != action.tool_call_id:
            return self._ignored(action, ApprovalResult.WRONG_REQUEST)
        if action.approver not in last_event.approvers:
            return self._ignored(action, ApprovalResult.NOT_AN_APPROVER)

        answer = ApprovalGranted if action.approved else ApprovalDenied
        event = answer(
            tool_call=last_event.tool_call,
            approvers=[action.approver],
            comment=action.approval_text or None,
        )
        try:
            # Only if nothing landed since the read the checks were made on.
            answered = self.repo.save_event_with_run_id(
                event, action.id, expected_seq=len(entries)
            )
        except AppendConflict:
            return self._ignored(action, ApprovalResult.NOT_WAITING)
        result = ApprovalResult.GRANTED if action.approved else ApprovalResult.DENIED
        waited = (
            (answered.at - requested.at).total_seconds()
            if answered.at and requested.at
            else None
        )
        telemetry.record_approval_decision(result.value, waited)
        logger.info(
            "approval %s for %s by %s",
            result.value,
            last_event.tool_call.name,
            action.approver,
            extra={"agent_run_id": action.id},
        )
        return result

    def _ignored(self, action: ApproveAction, result: ApprovalResult) -> ApprovalResult:
        logger.info(
            "approval answer for run %s ignored: %s",
            action.id,
            result.value,
            extra={"agent_run_id": action.id},
        )
        return result
