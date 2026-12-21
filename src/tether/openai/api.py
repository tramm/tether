import json
from typing import Any, cast

from openai import APIConnectionError as OpenAIConnectionError
from openai import APIError as OpenAiApIError
from openai import APIStatusError as OpenAiStatusError
from openai import OpenAI, RateLimitError
from openai.types.chat import (
    ChatCompletion,
    ChatCompletionFunctionToolParam,
    ChatCompletionMessage,
    ChatCompletionMessageParam,
    ChatCompletionToolChoiceOptionParam,
    ChatCompletionToolMessageParam,
)
from openai.types.responses import (
    FunctionToolParam,
    Response,
    ResponseInputItemParam,
    ResponseInputParam,
)
from openai.types.responses.response_create_params import (
    ToolChoice as ResponsesToolChoice,
)
from openai.types.responses.response_output_message import ResponseOutputMessage

from ..config import ClientConfig
from ..errors import (
    ApiError,
    ApiRateLimitError,
    ApiTransientError,
)
from ..logs import capture_content, get_logger
from ..model import Model, Provider
from ..tool_registry import Tool, ToolResults, strict_schema
from ..types import (
    ApiType,
    AssistantTurn,
    Auto,
    Context,
    Message,
    Named,
    Result,
    StopReason,
    ToolCall,
    ToolChoice,
)

logger = get_logger(__name__)


class OpenAIModel(Model[OpenAI]):
    """Shared SDK call and error mapping for both OpenAI APIs."""

    def __init__(self, config: ClientConfig, provider: Provider[OpenAI]):
        super().__init__(config, provider)
        if not self.config or not self.config.model:
            raise ApiError(
                "Invalid Api configuration", code=0, request=None, response=None
            )

    def _create(self, request: dict[str, Any]) -> Any:
        raise NotImplementedError

    def send(self, request: dict[str, Any]) -> Any:
        try:
            response = self._create(request)
        except RateLimitError as rate_error:
            if getattr(rate_error, "code", None) == "insufficient_quota":
                # The quota or spend limit is used up: retrying cannot help.
                raise ApiError(
                    f"quota exhausted (insufficient_quota): {rate_error}",
                    code="insufficient_quota",
                    request=request,
                    response=rate_error.body,
                ) from rate_error
            raise ApiRateLimitError("retry error") from rate_error
        except OpenAiStatusError as stat_error:
            if stat_error.status_code and stat_error.status_code >= 500:
                raise ApiTransientError(str(stat_error), code=stat_error.status_code)
            else:
                raise ApiError(
                    str(stat_error),
                    code=stat_error.status_code,
                    request=request,
                    response=None,
                )
        except OpenAIConnectionError as conn_error:
            raise ApiTransientError(str(conn_error), code=0)
        except OpenAiApIError as error:
            raise ApiError(
                str(error), code=0, request=error.request, response=error.body
            ) from error
        if capture_content():
            logger.debug("openai response %s", response)
        return response


class ResponsesModel(OpenAIModel):
    api_type = ApiType.RESPONSES

    def _format_tool_output(
        self, tool_results: ToolResults
    ) -> list[ResponseInputItemParam]:
        return [
            {
                "type": "function_call_output",
                "call_id": tool_result.id,
                "output": tool_result.text,  # Must be string
            }
            for tool_result in tool_results.results
        ]

    def _to_responses_tool_param(self, tool: Tool) -> FunctionToolParam:
        return {
            "type": "function",
            "name": tool.name,
            "description": tool.description,
            "parameters": strict_schema(tool.schema) if tool.strict else tool.schema,
            "strict": tool.strict,
        }

    def _format_tool_schema(self, tools: list[Tool]) -> list[FunctionToolParam]:
        return [self._to_responses_tool_param(tool) for tool in tools]

    def _to_tool_choice(self, tool_choice: ToolChoice) -> ResponsesToolChoice:
        match tool_choice:
            case Auto():
                return "auto"
            case Named(name=name):
                return {"type": "function", "name": name}

    def handle_message_output(
        self, messages: list[ResponseOutputMessage]
    ) -> tuple[str, str]:
        text_output: list[str] = []
        refusal_output: list[str] = []
        for message in messages:
            if len(text_output) > 0:
                text_output.append("\n")
            for content in message.content:
                if content.type == "output_text":
                    text_output.append(content.text)
                else:
                    refusal_output.append(content.refusal)
        return ("".join(text_output), "".join(refusal_output))

    # def _to_result(self, response: Response) -> Result:
    #     # if incomplete check for content or tokens exceeded
    #     # return either a
    #     # create a tool calls list
    #     # create a message list
    #     # check if any message has refusal if so return a Refusal object
    #     # else return a Done object
    #     #

    def parse(self, response: Response) -> Result:
        tool_calls: list[ToolCall] = []
        stop_detail = ""
        output: list[Any] = []
        output_text = ""
        match response.status:
            case "incomplete":
                if response.incomplete_details and response.incomplete_details.reason:
                    if response.incomplete_details.reason == "max_output_tokens":
                        reason = StopReason.TRUNCATED
                        stop_detail = "max_output_tokens"
                    else:
                        reason = StopReason.FILTERED
                        stop_detail = "content_filtered"
                else:
                    reason = StopReason.ERROR
                    stop_detail = "Incomplete Output - no stop details"
            case "completed":
                messages: list[ResponseOutputMessage] = []
                for item in response.output:
                    if (
                        item.type == "message"
                        and item.content
                        and len(item.content) > 0
                    ):
                        messages.append(item)
                    if item.type == "function_call":
                        arguments = json.loads(item.arguments)
                        tool_calls.append(ToolCall(item.call_id, item.name, arguments))
                text, refusal = self.handle_message_output(messages)
                if refusal:
                    reason = StopReason.REFUSAL
                    output_text = refusal
                elif not tool_calls:
                    output_text = text
                    if not output_text:
                        reason = StopReason.EMPTY
                        stop_detail = "Empty response from model"
                    else:
                        reason = StopReason.DONE
                else:
                    # TODO handle if output_text is not empty ?
                    reason = StopReason.TOOL_CALLS
            case "queued" | "failed" | "in_progress" | "cancelled":
                reason = StopReason.ERROR
                stop_detail = f"Invalid Status {response.status}"
            case _:
                reason = StopReason.ERROR
                stop_detail = f"Unknown Status {response.status}"
        output += [
            item.model_dump(mode="json", exclude_unset=True)
            for item in response.output
        ]
        usage: dict[str, object] = {}
        if response.usage:
            usage["total_tokens"] = response.usage.total_tokens
            usage["input_tokens"] = response.usage.input_tokens
            usage["output_tokens"] = response.usage.output_tokens
            usage["cached_tokens"] = response.usage.input_tokens_details.cached_tokens
            usage["reasoning_tokens"] = (
                response.usage.output_tokens_details.reasoning_tokens
            )

        res = Result(
            output_text,
            usage,
            output,
            tool_calls,
            response,
            reason,
            stop_detail,
        )
        return res

    def _create_input_from_context(self, context: Context) -> ResponseInputParam:
        messages: list[ResponseInputItemParam] = []
        for item in context.messages:
            if isinstance(item, ToolResults):
                messages += self._format_tool_output(item)
            elif isinstance(item, Message):
                messages.append({"role": item.role, "content": item.content})
            else:
                messages += item.items
        return messages

    def render(
        self,
        context: Context,
        tools: list[Tool],
        max_call_tokens: int,
        tool_choice: ToolChoice,
    ) -> dict[str, Any]:
        return {
            "model": self.config.model,
            "tools": self._format_tool_schema(tools),
            "input": self._create_input_from_context(context),
            "max_output_tokens": max_call_tokens,
            "tool_choice": self._to_tool_choice(tool_choice),
        }

    def _create(self, request: dict[str, Any]) -> Response:
        # `create` is overloaded on `stream`; the kwargs dict erases that.
        return cast(Response, self.client.responses.create(**request))


class CompletionsModel(OpenAIModel):
    api_type = ApiType.COMPLETIONS

    def message_to_result(self, message: ChatCompletionMessage) -> dict[str, str]:
        return message.model_dump()

    def parse(self, response: ChatCompletion) -> Result:
        tool_calls: list[ToolCall] = []
        output: list[Any] = []
        stop_detail = ""
        choice = response.choices[0]
        message = choice.message
        match choice.finish_reason:
            case "length":
                reason = StopReason.TRUNCATED
                stop_detail = "Truncated as max output tokens reached"
            case "content_filter":
                reason = StopReason.FILTERED
                stop_detail = "Content Filter Error"
            case "tool_calls":
                if not choice.message.tool_calls:
                    reason = StopReason.ERROR
                    stop_detail = "No tool calls present in api message"
                else:
                    for item in choice.message.tool_calls:
                        if item.type == "function":
                            arguments = json.loads(item.function.arguments)
                            tool_calls.append(
                                ToolCall(item.id, item.function.name, arguments)
                            )
                    reason = StopReason.TOOL_CALLS
            case "stop":
                if message.refusal:
                    reason = StopReason.REFUSAL
                    stop_detail = message.refusal
                else:
                    if message.content:
                        reason = StopReason.DONE
                    else:
                        reason = StopReason.EMPTY
                        stop_detail = "Empty response"
            case _:
                reason = StopReason.ERROR
                stop_detail = "unknown finish reason"
        output.append(self.message_to_result(message))
        usage: dict[str, Any] = {}
        if response.usage:
            usage["total_tokens"] = response.usage.total_tokens
            usage["input_tokens"] = response.usage.prompt_tokens
            usage["output_tokens"] = response.usage.completion_tokens
            usage["cached_tokens"] = (
                response.usage.prompt_tokens_details.cached_tokens
                if response.usage.prompt_tokens_details
                else 0
            )
            usage["reasoning_tokens"] = (
                response.usage.completion_tokens_details.reasoning_tokens
                if response.usage.completion_tokens_details
                else 0
            )
        return Result(
            message.content,
            usage,
            output,
            tool_calls,
            response,
            reason,
            stop_detail,
        )

    def _to_tool_params(
        self, tools: list[Tool]
    ) -> list[ChatCompletionFunctionToolParam]:
        new_schemas: list[Any] = []
        for tool in tools:
            schema = tool.schema
            function: dict[str, Any] = {
                "name": tool.name,
                "description": tool.description,
                "parameters": strict_schema(schema) if tool.strict else schema,
            }
            if tool.strict:
                function["strict"] = True
            new_schema: dict[str, Any] = {"type": "function", "function": function}
            new_schemas.append(new_schema)
        return new_schemas

    def _format_tool_output(
        self, tool_results: ToolResults
    ) -> list[ChatCompletionToolMessageParam]:
        return [
            {
                "role": "tool",
                "tool_call_id": tool_result.id,
                "content": tool_result.text,  # Must be string
            }
            for tool_result in tool_results.results
        ]

    def _create_input_from_context(
        self, context: Context
    ) -> list[ChatCompletionMessageParam]:
        chats: list[Any] = []
        for item in context.messages:
            if isinstance(item, ToolResults):
                chats += self._format_tool_output(item)
            elif isinstance(item, AssistantTurn):
                chats += item.items
            else:
                chats.append({"role": item.role, "content": item.content})
        return chats

    def _to_tool_choice(
        self, tool_choice: ToolChoice
    ) -> ChatCompletionToolChoiceOptionParam:
        match tool_choice:
            case Auto():
                return "auto"
            case Named(name=name):
                return {"type": "function", "function": {"name": name}}

    def render(
        self,
        context: Context,
        tools: list[Tool],
        max_call_tokens: int,
        tool_choice: ToolChoice,
    ) -> dict[str, Any]:
        return {
            "model": self.config.model,
            "messages": self._create_input_from_context(context),
            "tools": self._to_tool_params(tools),
            "max_completion_tokens": max_call_tokens,
            "tool_choice": self._to_tool_choice(tool_choice),
            "extra_body": {"reasoning_effort": "none"},
        }

    def _create(self, request: dict[str, Any]) -> ChatCompletion:
        return cast(ChatCompletion, self.client.chat.completions.create(**request))
