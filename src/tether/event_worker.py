"""Resume runs whose approval request was answered.

Generic: it takes the application's AgentApp and builds nothing itself.

    python -m tether.event_worker examples.horoscope.main:build_app

Granted runs go on to run the tool; denied runs go back to the model, which
sees the denial as an error result for that call. Runs whose external tool
call (e.g. the built-in input tool) got a result go back to the model with it.
Runs whose interrupted call a person stated did not run (ToolCallNotRun) run
that call again.
"""

import argparse
import time
from datetime import datetime

from . import telemetry
from .app import AgentApp, load_app
from .errors import AgentError, RunBusy
from .events import (
    ApprovalDenied,
    ApprovalGranted,
    OutcomeResolved,
    RunCancelled,
    ToolCallNotRun,
    WaitExpired,
)
from .logs import get_logger

logger = get_logger(__name__)


def process_once(app: AgentApp, now: datetime | None = None) -> list[str]:
    """One pass: resume every answered run, move finished ones to done.
    Returns the ids of the runs it resumed. A run another process is
    resuming (it holds the run's lease) is skipped; other runs are not
    held up, so several workers can share the folder."""
    resumed: list[str] = []
    for run_id in app.expire_waiting(now):
        logger.info("wait expired", extra={"agent_run_id": run_id})
    answered = (
        app.repo.get_logs(ApprovalGranted)
        + app.repo.get_logs(ApprovalDenied)
        + app.repo.get_logs(OutcomeResolved)
        + app.repo.get_logs(ToolCallNotRun)
        # Resuming a cancelled run derives Cancelled and files it.
        + app.repo.get_logs(RunCancelled)
        + app.repo.get_logs(WaitExpired)
    )
    for run in answered:
        try:
            response = app.resume(run.id)
        except RunBusy:
            telemetry.record_worker_lock_busy()
            logger.debug("run is being resumed elsewhere; skipped", extra={"agent_run_id": run.id})
            continue
        except AgentError:
            # One broken run (refused resume, corrupt log, a handler bug)
            # must not stop the worker; the run stays where it is.
            logger.exception("resume failed", extra={"agent_run_id": run.id})
            continue
        telemetry.record_worker_resumed()
        logger.info("resumed run", extra={"agent_run_id": run.id})
        resumed.append(run.id)
        # A run that finished is filed by the agent itself.
        logger.debug("run is %s", response.outcome.name, extra={"agent_run_id": run.id})
    return resumed


def run_worker(app: AgentApp, poll_seconds: float = 5.0) -> None:
    while True:
        process_once(app)
        time.sleep(poll_seconds)


def main() -> None:
    parser = argparse.ArgumentParser(description="Resume runs whose approval was answered.")
    parser.add_argument("app", help="the application's AgentApp, as module:attribute")
    parser.add_argument("--poll-seconds", type=float, default=5.0)
    args = parser.parse_args()
    run_worker(load_app(args.app), args.poll_seconds)


if __name__ == "__main__":
    main()
