"""SDK errors through the Converse adapter, the retry and the loop.

Scripts mix exceptions and responses: [error, response] is "fails once, then
succeeds"; `exception=` fails every call.
"""

from typing import Any, cast

import pytest
from botocore.client import ClientError
from botocore.exceptions import (
    EndpointConnectionError,
    HTTPClientError,
    NoCredentialsError,
    ReadTimeoutError,
)
from builders import make_agent, make_agent_config, make_fake_client
from conftest import load_fixture

from tether import AgentOutcome, ApiType, ToolRegistry


def client_error(code: str, status: int | None = None) -> ClientError:
    body: dict[str, Any] = {"Error": {"Code": code, "Message": f"{code} happened"}}
    if status is not None:
        body["ResponseMetadata"] = {"RequestId": "req-123", "HTTPStatusCode": status}
    return ClientError(cast(Any, body), "Converse")


@pytest.fixture
def converse_script() -> list[dict[str, Any]]:
    return load_fixture("single_tool_call_converse")


def run_converse(
    registry: ToolRegistry,
    goal: str,
    script: list[Any],
    exception: Exception | None = None,
):
    client = make_fake_client(ApiType.CONVERSE, script=script, exception=exception)
    agent = make_agent(ApiType.CONVERSE, registry, client, make_agent_config())
    return agent.execute(goal=goal), client


TRANSIENT = [
    EndpointConnectionError(endpoint_url="somewhere"),
    ReadTimeoutError(endpoint_url="somewhere"),
    HTTPClientError(error="socket"),
    client_error("ThrottlingException", 429),
    client_error("ServiceUnavailableException", 503),
    client_error("InternalServerException", 500),
    client_error("ModelTimeoutException", 408),
    client_error("ModelNotReadyException", 429),
    client_error("ThrottlingException"),  # no ResponseMetadata at all
]

PERMANENT = [
    client_error("ValidationException", 400),
    client_error("AccessDeniedException", 403),
    client_error("ResourceNotFoundException", 404),
    NoCredentialsError(),
]


@pytest.mark.parametrize("error", TRANSIENT, ids=lambda e: type(e).__name__)
def test_transient_error_is_retried_then_succeeds(
    error: Exception,
    converse_script: list[Any],
    registry_horoscope: tuple[str, ToolRegistry],
    sleeps: list[float],
):
    goal, registry = registry_horoscope
    response, client = run_converse(registry, goal, [error, *converse_script])
    assert response.outcome == AgentOutcome.COMPLETED
    assert len(client.calls) == 1 + len(converse_script)
    assert len(sleeps) == 1


@pytest.mark.parametrize("error", PERMANENT, ids=lambda e: type(e).__name__)
def test_permanent_error_fails_without_retry(
    error: Exception,
    converse_script: list[Any],
    registry_horoscope: tuple[str, ToolRegistry],
    sleeps: list[float],
):
    goal, registry = registry_horoscope
    response, client = run_converse(registry, goal, [error, *converse_script])
    assert response.outcome == AgentOutcome.FAILED
    assert len(client.calls) == 1
    assert sleeps == []
    assert response.error_info is not None


def test_retries_exhausted_carries_the_transient_code(
    converse_script: list[Any],
    registry_horoscope: tuple[str, ToolRegistry],
    sleeps: list[float],
):
    goal, registry = registry_horoscope
    response, client = run_converse(
        registry,
        goal,
        converse_script,
        exception=client_error("ThrottlingException", 429),
    )
    assert response.outcome == AgentOutcome.FAILED
    assert len(client.calls) == 3  # max_retries is the attempt count
    assert len(sleeps) == 2  # no sleep after the last failure
    assert response.error_info and response.error_info["code"] == 429
    assert response.error_info["retryable"] is True
    assert response.error_info["error_type"] == "ApiTransientError"
    assert "Max retries" in response.text


def test_api_error_carries_status_and_request_id(
    converse_script: list[Any], registry_horoscope: tuple[str, ToolRegistry]
):
    goal, registry = registry_horoscope
    response, _ = run_converse(
        registry, goal, [client_error("ValidationException", 400), *converse_script]
    )
    assert response.outcome == AgentOutcome.FAILED
    assert response.error_info is not None
    assert response.error_info["code"] == 400
    metadata = cast(dict[str, Any], response.error_info["response"])
    assert metadata["RequestId"] == "req-123"
    assert "ValidationException happened" in response.text


def test_client_error_without_metadata_uses_the_error_code(
    converse_script: list[Any], registry_horoscope: tuple[str, ToolRegistry]
):
    goal, registry = registry_horoscope
    response, _ = run_converse(
        registry, goal, [client_error("ValidationException"), *converse_script]
    )
    assert response.outcome == AgentOutcome.FAILED
    assert response.error_info and response.error_info["code"] == "ValidationException"


def test_transport_error_code_is_the_class_name(
    converse_script: list[Any], registry_horoscope: tuple[str, ToolRegistry]
):
    goal, registry = registry_horoscope
    response, _ = run_converse(registry, goal, [NoCredentialsError(), *converse_script])
    assert response.error_info and response.error_info["code"] == "NoCredentialsError"


@pytest.mark.parametrize("error", [AssertionError("a"), KeyError("k")])
def test_programming_errors_propagate(
    error: Exception,
    converse_script: list[Any],
    registry_horoscope: tuple[str, ToolRegistry],
):
    goal, registry = registry_horoscope
    with pytest.raises(type(error)):
        run_converse(registry, goal, [error, *converse_script])
