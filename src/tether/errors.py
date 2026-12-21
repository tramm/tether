from typing import Any


class AgentError(Exception):
    def __init__(self, message: str) -> None:
        super().__init__(message)


class ApiError(Exception):
    def __init__(
        self,
        message: str,
        *,
        code: int | str | None,
        request: object | None,
        response: object | None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.request = request
        self.response = response
        # True when the same call could succeed later (throttling, outage):
        # recorded with the failure, for a person or policy to retry the run.
        self.retryable = retryable


class ApiTransientError(ApiError):
    def __init__(self, message: str, *, code: int | str) -> None:
        super().__init__(message, code=code, request=None, response=None, retryable=True)


class ApiRateLimitError(ApiTransientError):
    def __init__(self, message: str) -> None:
        super().__init__(message, code=429)


# A 429 that is a spend cap, not a rate limit: retrying cannot help until access
# resumes. The adapters raise a permanent ApiError with one of these codes; the
# eval runners stop a run on them. Anthropic: error.details.error_code on the
# Messages API; OpenAI: error.code.
SPEND_CAP_CODES = ("enforced_spend_limit_reached", "insufficient_quota")


class ResponseGenerationError(AgentError):
    def __init__(self, message: str, *, result: object) -> None:
        super().__init__(message)


class ToolError(Exception):
    def __init__(self, message: str, *, name: str, id: str | None) -> None:
        super().__init__(message)
        self.tool_name = name
        self.id = id


class RunError(AgentError):
    def __init__(
        self, message: str, *, action: object, error_info: dict[str, Any]
    ) -> None:
        super().__init__(message)
        # TODO change to identify what the run record holds
        self.action = action
        self.error_info = error_info


class RepositoryError(AgentError):
    def __init__(self, message: str, *, id: str) -> None:
        super().__init__(message)
        # TODO change to identify what the run record holds
        self.id = id


class AppendConflict(RepositoryError):
    """The run's log changed since it was read; nothing was appended."""

    def __init__(self, id: str, *, expected: int, actual: int) -> None:
        super().__init__(
            f"Run {id} has {actual} events, expected {expected}; it changed since it was read",
            id=id,
        )
        self.expected = expected
        self.actual = actual


class RunBusy(AgentError):
    """Another process holds the run's lease (it is being resumed there)."""

    def __init__(self, id: str) -> None:
        super().__init__(f"Run {id} is being resumed elsewhere")
        self.id = id
