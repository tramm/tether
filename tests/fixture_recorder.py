"""Record real SDK responses as replay fixtures.

Same shape as the replay fake (see fake_client.py) with a real client behind
the leaf: every call is forwarded, the response remembered, and the list
written once at the end. Run deliberately, with credentials:

    python tests/fixture_recorder.py converse my_fixture "goal text"

Record model behaviour you cannot invent (a real refusal, a real truncated
response). Hand-write fixtures for API structure (parallel tool use, each
stop reason).
"""

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from builders import make_agent_config, make_client_config, make_registry
from fake_client import make_sdk_client
from tools import get_account_balance_permanent_error

from tether import (
    Agent,
    AgentConfig,
    AnthropicModel,
    AnthropicProvider,
    ApiType,
    BedrockProvider,
    CompletionsModel,
    ConverseModel,
    Model,
    OpenAIProvider,
    Provider,
    ResponsesModel,
    ToolRegistry,
)

FIXTURES = Path("./tests/fixtures")


def real_leaf(api_type: ApiType, client: Any) -> Callable[..., Any]:
    match api_type:
        case ApiType.RESPONSES:
            return client.responses.create
        case ApiType.COMPLETIONS:
            return client.chat.completions.create
        case ApiType.CONVERSE:
            return client.converse
        case ApiType.ANTHROPIC:
            return client.messages.create


class RecordingEngine:
    def __init__(self, api_type: ApiType, client: Any):
        self.forward = real_leaf(api_type, client)
        self.calls: list[dict[str, Any]] = []
        self.responses: list[dict[str, Any]] = []

    def next(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        response: Any = self.forward(**kwargs)
        if isinstance(response, dict):
            as_dict = cast(dict[str, Any], response)
        else:
            as_dict = cast(dict[str, Any], json.loads(response.model_dump_json()))
        self.responses.append(as_dict)
        return cast(Any, response)

    def write(self, file_name: str) -> Path:
        path = FIXTURES / f"{file_name}.json"
        path.write_text(json.dumps(self.responses, indent=2) + "\n", encoding="utf-8")
        return path


class RecordingProvider(Provider[Any]):
    def __init__(self, api_type: ApiType, real_provider: Provider[Any]) -> None:
        self.engine = RecordingEngine(api_type, real_provider.client)
        self._client = make_sdk_client(api_type, self.engine.next)

    @property
    def client(self) -> Any:
        return self._client


def make_recording_model(api_type: ApiType) -> tuple[Model[Any], RecordingEngine]:
    config = make_client_config(api_type)
    match api_type:
        case ApiType.RESPONSES:
            provider = RecordingProvider(api_type, OpenAIProvider(config))
            return ResponsesModel(config, provider), provider.engine
        case ApiType.COMPLETIONS:
            provider = RecordingProvider(api_type, OpenAIProvider(config))
            return CompletionsModel(config, provider), provider.engine
        case ApiType.CONVERSE:
            provider = RecordingProvider(api_type, BedrockProvider(config))
            return ConverseModel(config, provider), provider.engine
        case ApiType.ANTHROPIC:
            provider = RecordingProvider(api_type, AnthropicProvider(config))
            return AnthropicModel(config, provider), provider.engine


def record(
    api_type: ApiType,
    file_name: str,
    goal: str,
    registry: ToolRegistry,
    config: AgentConfig | None = None,
) -> Path:
    model, engine = make_recording_model(api_type)
    agent = Agent(model, registry, config or make_agent_config())
    response = agent.execute(goal=goal)
    print(response)
    path = engine.write(file_name)
    print(f"{len(engine.responses)} responses -> {path}")
    return path


if __name__ == "__main__":
    api_type = ApiType(sys.argv[1])
    file_name = sys.argv[2]
    goal = (
        sys.argv[3]
        if len(sys.argv) > 3
        else "Get the account balance for ram.tangirala"
    )
    record(
        api_type,
        file_name,
        goal,
        make_registry([get_account_balance_permanent_error]),
    )
