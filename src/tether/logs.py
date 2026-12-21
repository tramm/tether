"""Logging helpers: the current run id on every record, and content capture.

Kept free of other agents imports so any module can use it; telemetry.py
builds on it.

- `get_logger(name)` returns a logger that adds `agent_run_id` to every
  record it emits, read from a context variable set while a run is active.
  No call site passes the run id.
- `RunIdFilter` is for the application's handlers: it gives records from any
  logger an `agent_run_id` (`-` outside a run), so a format string can use
  `%(agent_run_id)s` safely.
- Content (prompts, tool arguments and results) stays out of logs and spans
  unless the application calls `set_capture_content(True)`.
"""

import logging
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

RUN_ID_FIELD = "agent_run_id"

_run_id: ContextVar[str | None] = ContextVar("agent_run_id", default=None)
_capture_content = False


def current_run_id() -> str | None:
    return _run_id.get()


@contextmanager
def run_context(run_id: str) -> Generator[None]:
    token = _run_id.set(run_id)
    try:
        yield
    finally:
        _run_id.reset(token)


def set_capture_content(enabled: bool) -> None:
    global _capture_content
    _capture_content = enabled


def capture_content() -> bool:
    return _capture_content


class _RunLogger(logging.LoggerAdapter[logging.Logger]):
    def process(self, msg: Any, kwargs: Any) -> tuple[Any, Any]:
        extra = dict(kwargs.get("extra") or {})
        extra.setdefault(RUN_ID_FIELD, _run_id.get())
        kwargs["extra"] = extra
        return msg, kwargs


def get_logger(name: str) -> logging.LoggerAdapter[logging.Logger]:
    return _RunLogger(logging.getLogger(name))


class RunIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if getattr(record, RUN_ID_FIELD, None) is None:
            setattr(record, RUN_ID_FIELD, _run_id.get() or "-")
        return True
