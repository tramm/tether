# FastAPI registers the route handlers through decorators, so they are never called by name.
# pyright: reportUnusedFunction=false
import secrets
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, model_validator

from ..app import AgentApp, CancelResult, ResolutionResult, RunStatus
from ..approval_service import (
    ApprovalResult,
    ApprovalService,
    ApproveAction,
    PendingApproval,
)
from ..errors import RepositoryError

APPROVALS_PAGE = Path(__file__).with_name("approvals.html")

# What each refused answer means over HTTP; GRANTED and DENIED are 200.
REFUSED_STATUS = {
    ApprovalResult.UNKNOWN_RUN: 404,
    ApprovalResult.NOT_WAITING: 409,
    ApprovalResult.WRONG_REQUEST: 409,
    ApprovalResult.NOT_AN_APPROVER: 403,
}


class ApprovalAnswer(BaseModel):
    tool_call_id: str
    approved: bool
    comment: str = ""


class ToolResultAnswer(BaseModel):
    """Either the call's `result` (with `is_error` if it failed), or
    `did_not_run` for an interrupted call that never acted; not both."""

    tool_call_id: str
    result: str | None = None
    is_error: bool = False
    did_not_run: bool = False
    comment: str | None = None

    @model_validator(mode="after")
    def one_answer(self) -> "ToolResultAnswer":
        if self.did_not_run == (self.result is not None):
            raise ValueError("give either result or did_not_run, not both and not neither")
        if self.did_not_run and self.is_error:
            raise ValueError("is_error goes with a result, not with did_not_run")
        return self


RESOLUTION_REFUSED_STATUS = {
    ResolutionResult.UNKNOWN_RUN: 404,
    ResolutionResult.NOT_WAITING: 409,
    ResolutionResult.WRONG_REQUEST: 409,
}


class CancelRequest(BaseModel):
    reason: str | None = None


CANCEL_REFUSED_STATUS = {
    CancelResult.UNKNOWN_RUN: 404,
    CancelResult.ALREADY_FINISHED: 409,
    CancelResult.CONFLICT: 409,
}


def create_api(app: AgentApp, approver_tokens: Mapping[str, str] | None = None) -> FastAPI:
    """The HTTP API over an application's AgentApp; every request uses the
    app's repository. Serve with uvicorn's --factory, e.g. a function that
    returns create_api(build_app(), tokens).

    `approver_tokens` maps a bearer token to the approver it identifies.
    Answering an approval needs one; with none configured, every answer is
    refused."""
    api = FastAPI()
    approvals = ApprovalService(repo=app.repo)
    tokens = dict(approver_tokens or {})
    bearer = HTTPBearer(auto_error=False)

    def approver(
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    ) -> str:
        if credentials:
            for token, name in tokens.items():
                if secrets.compare_digest(token, credentials.credentials):
                    return name
        raise HTTPException(
            status_code=401,
            detail="a valid approver token is required",
            headers={"WWW-Authenticate": "Bearer"},
        )

    @api.get("/")
    def basic_get() -> dict[str, str]:
        return {"message": "hello"}

    @api.get("/ui/approvals", response_class=HTMLResponse)
    def approvals_page() -> str:
        return APPROVALS_PAGE.read_text()

    @api.get("/approvals", response_model=list[PendingApproval])
    def pending_approvals(approver: str) -> list[PendingApproval]:
        return approvals.pending_for(approver)

    @api.post("/runs/{run_id}/approvals")
    def answer_approval(
        run_id: str, answer: ApprovalAnswer, approver: str = Depends(approver)
    ) -> dict[str, str]:
        result = approvals.approve_action(
            ApproveAction(
                answer.comment,
                approved=answer.approved,
                id=run_id,
                approver=approver,
                tool_call_id=answer.tool_call_id,
            )
        )
        if result in REFUSED_STATUS:
            raise HTTPException(status_code=REFUSED_STATUS[result], detail=result.value)
        return {
            "run_id": run_id,
            "tool_call_id": answer.tool_call_id,
            "decision": result.value,
            "approver": approver,
        }

    @api.get("/runs/awaiting-input")
    def runs_awaiting_input() -> list[dict[str, object]]:
        return [
            {
                "run_id": waiting.run_id,
                "tool_call_id": waiting.tool_call.id,
                "tool_name": waiting.tool_call.name,
                "arguments": waiting.tool_call.arguments,
                "waiting_for": waiting.waiting_for,
            }
            for waiting in app.waiting_for_input()
        ]

    @api.post("/runs/{run_id}/tool-results")
    def provide_tool_result(
        run_id: str, answer: ToolResultAnswer, approver: str = Depends(approver)
    ) -> dict[str, str]:
        if answer.result is None:  # did_not_run (the validator allows nothing else)
            result = app.resolve_not_run(
                run_id, answer.tool_call_id, stated_by=approver, comment=answer.comment
            )
        else:
            result = app.provide_tool_result(
                run_id,
                answer.tool_call_id,
                answer.result,
                provided_by=approver,
                is_error=answer.is_error,
            )
        if result in RESOLUTION_REFUSED_STATUS:
            raise HTTPException(
                status_code=RESOLUTION_REFUSED_STATUS[result], detail=result.value
            )
        return {"run_id": run_id, "tool_call_id": answer.tool_call_id, "provided_by": approver}

    @api.post("/runs/{run_id}/cancel")
    def cancel_run(
        run_id: str, request: CancelRequest | None = None, approver: str = Depends(approver)
    ) -> dict[str, str | None]:
        reason = request.reason if request else None
        result = app.cancel(run_id, by=approver, reason=reason)
        if result in CANCEL_REFUSED_STATUS:
            raise HTTPException(status_code=CANCEL_REFUSED_STATUS[result], detail=result.value)
        return {"run_id": run_id, "cancelled_by": approver, "reason": reason}

    @api.get("/runs/{run_id}", response_model=RunStatus)
    def run_status(run_id: str) -> RunStatus:
        # Declared after /runs/awaiting-input so that path is not taken as an id.
        try:
            return app.run_status(run_id)
        except RepositoryError:
            raise HTTPException(status_code=404, detail="unknown_run") from None

    return api
