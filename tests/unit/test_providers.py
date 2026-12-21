"""Provider construction without network, and the recorder against a fake."""

import json
import os
from pathlib import Path
from typing import Any

import fixture_recorder
import pytest
from builders import make_agent, make_client_config, make_registry
from conftest import load_fixture
from fake_client import FakeProvider
from fixture_recorder import RecordingProvider
from tools import get_horoscope

from tether import (
    AgentOutcome,
    ApiType,
    BedrockProvider,
    ConverseModel,
    OpenAIProvider,
)


def test_bedrock_provider_builds_a_converse_client():
    config = make_client_config(ApiType.CONVERSE, region="us-east-1", timeout=7)
    provider = BedrockProvider(config)
    client: Any = provider.client
    assert callable(client.converse)
    assert client.meta.region_name == "us-east-1"
    assert client.meta.config.read_timeout == 7
    assert client.meta.config.retries["total_max_attempts"] == 1


@pytest.mark.skipif(not os.environ.get("OPENAI_API_KEY"), reason="needs an API key")
def test_openai_provider_builds_a_client():
    provider = OpenAIProvider(make_client_config(ApiType.RESPONSES, timeout=7))
    assert callable(provider.client.responses.create)
    assert callable(provider.client.chat.completions.create)
    assert provider.client.max_retries == 0
    assert provider.client.timeout == 7


def test_recorder_forwards_and_remembers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    fixture = load_fixture("single_tool_call_converse")
    registry = make_registry([get_horoscope])
    config = make_client_config(ApiType.CONVERSE)
    real = FakeProvider(ApiType.CONVERSE, script=fixture)
    provider = RecordingProvider(ApiType.CONVERSE, real)
    agent = make_agent(
        ApiType.CONVERSE, registry, ConverseModel(config, provider), None
    )

    response = agent.execute(goal="horoscope for sagittarius")

    # The recorded Nova run answered in text instead of calling the default
    # terminal tool: a failure, with the text kept.
    assert response.outcome == AgentOutcome.FAILED
    assert response.error_info and "horoscope" in str(response.error_info["text"]).lower()
    assert provider.engine.responses == fixture
    assert len(provider.engine.calls) == len(fixture)
    monkeypatch.setattr(fixture_recorder, "FIXTURES", tmp_path)
    path = provider.engine.write("recorded")
    assert json.loads(path.read_text()) == fixture
