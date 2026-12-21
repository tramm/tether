import json
from itertools import count
from typing import Any

from fake_client import FakeModel, FakeProvider, FakeResultModel, ReplayEngine

from tether import (
    AnthropicModel,
    AnthropicProvider,
    ApiType,
    BedrockProvider,
    ClientConfig,
    CompletionsModel,
    ConverseModel,
    Model,
    OpenAIProvider,
    ResponsesModel,
    StopReason,
    ToolCall,
    ToolRegistry,
    ToolResult,
    ToolResults,
)
from tether.agent import Agent
from tether.config import AgentConfig
from tether.event_repo import FileEventRepository
from tether.tool_registry import DefaultToolset, TerminalToolConfig, Tool, Toolset
from tether.types import AssistantTurn, Context, Message, Result

_ids = count(1)

# Where agents built here write run logs. The autouse `run_dir` fixture in
# conftest points it at a per-test tmp folder so tests never touch ./runs.
RUN_LOG_DIR = "./runs"


def make_tool_calls(
    id: str | None = None,
    name: str = "ok_tool",
    arguments: dict[str, Any] | None = None,
    repeat: int = 1,
) -> list[ToolCall]:
    tool_calls: list[ToolCall] = []
    for _ in range(repeat):
        tool_calls.append(
            ToolCall(
                id or f"call_{next(_ids)}",
                name,
                arguments={} if arguments is None else arguments,
            )
        )
    return tool_calls


def make_tool_call(
    id: str | None = None,
    name: str = "ok_tool",
    arguments: dict[str, Any] | None = None,
) -> ToolCall:
    return ToolCall(
        id or f"call_{next(_ids)}",
        name,
        arguments={} if arguments is None else arguments,
    )


def make_registry(
    tools: list[Tool] | None = None,
) -> ToolRegistry:
    reg = ToolRegistry()
    if tools:
        for tool in tools:
            reg.add(tool)
    return reg


def make_registry_with_toolset(tool_set: Toolset | None = None) -> ToolRegistry:
    reg = ToolRegistry()
    if tool_set:
        reg.add_toolset(tool_set)
    return reg


def make_toolset_with_approval_and_idempotency(
    tools: list[Tool],
    tool_set: Toolset | None = None,
    approval_required: bool = False,
    is_idempotent: bool = False,
) -> Toolset:
    if not tool_set:
        tool_set = DefaultToolset()
    for tool in tools:
        tool_set.add_tool(
            tool, is_idempotent=is_idempotent, approval_required=approval_required
        )
    return tool_set


def make_result_only_client(results: list[Result]):
    return FakeResultModel(results)


def make_agent(
    api_type: ApiType = ApiType.RESPONSES,
    registry: ToolRegistry | None = None,
    client: Model[Any] | None = None,
    config: AgentConfig | None = None,
    name: str | None = None,
):
    if not registry:
        registry = make_registry()
    client = client or make_fake_client(api_type)
    return Agent(
        client,
        registry,
        config or AgentConfig(),
        name=name,
        repo=FileEventRepository(RUN_LOG_DIR),
    )


def make_client_config(
    api: ApiType,
    region: str = "ap-south-1",
    model: str = "",
    max_retries: int = 3,
    timeout: int = 30,
):
    match api:
        case ApiType.CONVERSE:
            if not model:
                model = "apac.amazon.nova-pro-v1:0"
        case ApiType.RESPONSES | ApiType.COMPLETIONS:
            model = "gpt-5.6"
        case ApiType.ANTHROPIC:
            model = model or "claude-haiku-5-5"  # the model of the Part 3 run

    return ClientConfig(
        model=model, region=region, max_retries=max_retries, timeout_s=timeout
    )


def make_agent_config(
    terminal_tool: TerminalToolConfig | None = None,
    max_turns: int = 3,
    input_token_budget: int = 1000,
    output_token_budget: int = 1000,
    max_output_tokens_per_call: int = 250,
    min_viable_call: int = 150,
):
    return AgentConfig(
        max_turns=max_turns,
        input_token_budget=input_token_budget,
        output_token_budget=output_token_budget,
        max_output_tokens_per_call=max_output_tokens_per_call,
        min_viable_call=min_viable_call,
        terminal_tool=terminal_tool,
    )


models: dict[ApiType, type[Model[Any]]] = {
    ApiType.CONVERSE: ConverseModel,
    ApiType.RESPONSES: ResponsesModel,
    ApiType.COMPLETIONS: CompletionsModel,
    ApiType.ANTHROPIC: AnthropicModel,
}


def make_fake_client(
    api_type: ApiType,
    script: list[Any] | None = None,
    exception: Exception | None = None,
) -> FakeModel:
    provider = FakeProvider(api_type, script=script, exception=exception)
    return FakeModel(
        make_client_config(api_type),
        models[api_type],
        api_type,
        provider=provider,
    )


def make_model_on_fake(
    api_type: ApiType, script: list[Any] | None = None
) -> tuple[Model[Any], ReplayEngine]:
    """Real Model on a fake SDK, without the FakeModel wrapper.
    Returns (model, engine) so tests can read the captured requests."""
    provider = FakeProvider(api_type, script=script)
    model = models[api_type](make_client_config(api_type), provider)
    return model, provider.engine


def make_usage(input_tokens: int = 0, output_tokens: int = 0) -> dict[str, Any]:
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }


def make_output() -> list[Any]:
    return []


def make_result(
    text: str = "",
    tool_calls: list[ToolCall] | None = None,
    status: StopReason = StopReason.TOOL_CALLS,
    usage: dict[str, object] | None = None,
    output: Any | None = None,
    stop_detail="",
    raw: object | None = None,
):
    return Result(
        text=text,
        tool_calls=tool_calls or [],
        status=status,
        usage=usage or make_usage(),
        output=output or make_output(),
        stop_detail=stop_detail,
        raw=raw,
    )


def make_tool_call_result(*tool_calls: ToolCall, usage: dict[str, Any] | None = None):
    return make_result(tool_calls=list(tool_calls), usage=usage)


def make_terminal_call(arguments: dict[str, Any], name: str = "submit_result"):
    return make_tool_call(name=name, arguments=arguments)


def make_done_result(text: str = "DONE", usage: dict[str, Any] | None = None):
    return make_result(text=text, status=StopReason.DONE, usage=usage, raw={})


# --- hand-built contexts for render tests ---------------------------------


def make_context(goal: str = "goal", system: str = "") -> Context:
    context = Context()
    if system:
        context.add_item(Message(system, "text", "system"))
    context.add_item(Message(goal, "text", "user"))
    return context


def make_assistant_turn(api_type: ApiType, tool_calls: list[ToolCall]) -> AssistantTurn:
    """The raw assistant message each provider replays, holding N tool calls."""
    match api_type:
        case ApiType.ANTHROPIC:
            return AssistantTurn(
                [
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments}
                            for call in tool_calls
                        ],
                    }
                ]
            )
        case ApiType.CONVERSE:
            return AssistantTurn(
                [
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "toolUse": {
                                    "toolUseId": call.id,
                                    "name": call.name,
                                    "input": call.arguments,
                                }
                            }
                            for call in tool_calls
                        ],
                    }
                ]
            )
        case ApiType.RESPONSES:
            return AssistantTurn(
                [
                    {
                        "type": "function_call",
                        "call_id": call.id,
                        "name": call.name,
                        "arguments": json.dumps(call.arguments),
                    }
                    for call in tool_calls
                ]
            )
        case ApiType.COMPLETIONS:
            return AssistantTurn(
                [
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": call.id,
                                "type": "function",
                                "function": {
                                    "name": call.name,
                                    "arguments": json.dumps(call.arguments),
                                },
                            }
                            for call in tool_calls
                        ],
                    }
                ]
            )


def make_tool_results(tool_calls: list[ToolCall], errors: frozenset[str] = frozenset()):
    return ToolResults(
        [
            ToolResult(call.id, call.name, f"result for {call.id}", call.id in errors)
            for call in tool_calls
        ]
    )


def make_model(api_type: ApiType) -> Model[Any]:
    """Real Model on a real provider: network."""
    config = make_client_config(api_type)
    match api_type:
        case ApiType.RESPONSES:
            return ResponsesModel(config, OpenAIProvider(config))
        case ApiType.COMPLETIONS:
            return CompletionsModel(config, OpenAIProvider(config))
        case ApiType.CONVERSE:
            return ConverseModel(config, BedrockProvider(config))
        case ApiType.ANTHROPIC:
            return AnthropicModel(config, AnthropicProvider(config))
