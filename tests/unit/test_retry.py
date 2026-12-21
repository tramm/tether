from dataclasses import dataclass

import pytest

from tether.errors import AgentError, ApiError, ApiTransientError
from tether.retry import INITIAL_DELAY, MAX_RETRY_DELAY, retry


@dataclass
class Config:
    max_retries: int


class Flaky:
    def __init__(self, failures: int, max_retries: int = 3):
        self.config = Config(max_retries)
        self.failures = failures
        self.attempts = 0

    @retry
    def call(self) -> str:
        self.attempts += 1
        if self.attempts <= self.failures:
            raise ApiTransientError("blip", code=503)
        return "ok"


def test_succeeds_after_failures(sleeps: list[float]):
    flaky = Flaky(failures=2)
    assert flaky.call() == "ok"
    assert flaky.attempts == 3
    assert len(sleeps) == 2


def test_raises_api_error_after_max_attempts(sleeps: list[float]):
    flaky = Flaky(failures=10, max_retries=3)
    with pytest.raises(ApiError) as exc_info:
        flaky.call()
    assert flaky.attempts == 3
    assert len(sleeps) == 2  # no sleep after the last failure
    assert exc_info.value.code == 503
    assert isinstance(exc_info.value.__cause__, ApiTransientError)


def test_backoff_grows_and_is_capped(sleeps: list[float]):
    flaky = Flaky(failures=10, max_retries=8)
    with pytest.raises(ApiError):
        flaky.call()
    for attempt, delay in enumerate(sleeps):
        backoff = min(INITIAL_DELAY * 2**attempt, MAX_RETRY_DELAY)
        assert 0.75 * backoff <= delay <= backoff


def test_missing_retry_config_is_an_error():
    flaky = Flaky(failures=0, max_retries=0)
    with pytest.raises(AgentError):
        flaky.call()
