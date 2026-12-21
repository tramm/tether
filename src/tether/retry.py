from collections.abc import Callable
from random import random
from time import sleep
from typing import Any, Concatenate

from .errors import AgentError, ApiError, ApiTransientError
from .logs import get_logger

logger = get_logger(__name__)

INITIAL_DELAY: float = 1
MAX_RETRY_DELAY: float = 20
MAX_ATTEMPTS: int = 100


def retry[**P, T](
    func: Callable[Concatenate[Any, P], T],
) -> Callable[Concatenate[Any, P], T]:
    """Retry on ApiTransientError. `config.max_retries` is the total number of
    attempts; the last failure raises ApiError without sleeping first."""

    def wrapper(self: Any, *args: P.args, **kwargs: P.kwargs) -> T:
        config = getattr(self, "config", None)
        if not config or not config.max_retries:
            raise AgentError("Invalid config , No Retry limit")
        attempts = min(config.max_retries, MAX_ATTEMPTS)
        for attempt in range(attempts):
            try:
                return func(self, *args, **kwargs)
            except ApiTransientError as error:
                if attempt == attempts - 1:
                    raise ApiError(
                        f"Max retries reached while retrying {error!s}",
                        code=error.code,
                        request=error.request,
                        response=error.response,
                        retryable=True,
                    ) from error
                backoff = min(INITIAL_DELAY * 2**attempt, MAX_RETRY_DELAY)
                sleep_seconds = backoff * (1 - 0.25 * random())
                logger.warning(
                    "Transient error %s, attempt %d of %d, sleeping %.2fs",
                    error,
                    attempt + 1,
                    attempts,
                    sleep_seconds,
                )
                sleep(sleep_seconds)
        raise AgentError("Retry loop exited unexpectedly")

    return wrapper
