from typing import TYPE_CHECKING, Any

from botocore.client import ClientError
from botocore.exceptions import BotoCoreError, HTTPClientError
from botocore.exceptions import ConnectionError as BotoConnectionError

from ..errors import ApiError, ApiTransientError
from ..logs import capture_content, get_logger
from ..model import Model
from ..tool_registry import Tool, ToolResult, ToolResults
from ..types import (
    ApiType,
    Auto,
    Context,
    Message,
    Named,
    Result,
    StopReason,
    ToolCall,
    ToolChoice,
)

if TYPE_CHECKING:
    from types_boto3_bedrock_runtime import BedrockRuntimeClient
    from types_boto3_bedrock_runtime.type_defs import (
        ConverseResponseTypeDef,
        MessageOutputTypeDef,
    )
else:
    BedrockRuntimeClient = object
    ConverseResponseTypeDef = object
    MessageOutputTypeDef = object
    ToolConfigurationTypeDef = object

logger = get_logger(__name__)

# Transient by HTTP status: server errors, request timeout, throttling / model not ready.
_TRANSIENT_STATUSES = {408, 429}


def _is_transient(error_code: str, status: int | None) -> bool:
    if status is not None and (status >= 500 or status in _TRANSIENT_STATUSES):
        return True
    return error_code in {
        "ThrottlingException",
        "ServiceUnavailableException",
        "ModelErrorException",
        "InternalServerException",
        "ModelNotReadyException",
        "ModelTimeoutException",
    }


class ConverseModel(Model[BedrockRuntimeClient]):
    api_type = ApiType.CONVERSE

    def _to_tool_params(self, tools: list[Tool]) -> list[dict[str, Any]]:
        new_schemas: list[Any] = []
        for tool in tools:
            new_schema: dict[str, Any] = {
                "toolSpec": {
                    "name": tool.name,
                    "description": tool.description or " ",
                    "inputSchema": {"json": tool.schema},
                }
            }
            new_schemas.append(new_schema)
        return new_schemas

    def _get_tool_calls(self, message: MessageOutputTypeDef) -> list[ToolCall]:
        contents = message["content"]
        tools = [content["toolUse"] for content in contents if "toolUse" in content]
        return [
            ToolCall(tool["toolUseId"], tool["name"], tool["input"]) for tool in tools
        ]

    def _get_text_from_response(self, message: MessageOutputTypeDef) -> list[str]:
        contents = message["content"]
        return [
            content["text"]
            for content in contents
            if "text" in content and content["text"] != ""
        ]

    def parse(self, response: ConverseResponseTypeDef) -> Result:
        output: list[Any] = []
        response_output = response["output"]
        if response_output and "message" in response_output:
            message = response_output["message"]
        else:
            raise ApiError(
                "Malformed or incomplete Result",
                code=0,
                request=None,
                response=response,
            )
        text_output = self._get_text_from_response(message)
        tool_calls = self._get_tool_calls(message)
        output.append(message)
        match response["stopReason"]:
            case "content_filtered":
                reason = StopReason.FILTERED
                stop_detail = "Content Filter Error"
            case "tool_use":
                reason = StopReason.TOOL_CALLS
                stop_detail = ""
            case "max_tokens":
                reason = StopReason.TRUNCATED
                stop_detail = "max_output_tokens"
            case (
                "malformed_model_output"
                | "guardrail_intervened"
                | "malformed_tool_use"
                | "model_context_window_exceeded"
            ):
                reason = StopReason.ERROR
                stop_detail = f"Incomplete Output - {response['stopReason']}"
            case "end_turn" | "stop_sequence":
                if not text_output:
                    reason = StopReason.EMPTY
                    stop_detail = "Empty response"
                else:
                    reason = StopReason.DONE
                    stop_detail = ""
            case _ as unknown:
                reason = StopReason.ERROR
                stop_detail = f"Unknown stop reason - {unknown}"
        usage = {
            "total_tokens": response["usage"]["totalTokens"],
            "input_tokens": response["usage"]["inputTokens"],
            "output_tokens": response["usage"]["outputTokens"],
            "cached_tokens": response["usage"].get("cacheReadInputTokens", 0),
        }
        return Result(
            "".join(text_output),
            usage,
            output,
            tool_calls,
            response,
            reason,
            stop_detail,
        )

    def _format_tool_output(self, tool_result: ToolResult) -> dict[str, object]:
        # The loop hands every result over as text; keep the wire shape simple.
        return {
            "toolUseId": tool_result.id,
            "content": [{"text": tool_result.text}],
        }

    def _to_tool_choice(self, tool_choice: ToolChoice) -> dict[str, Any]:
        match tool_choice:
            case Auto():
                return {"auto": {}}
            case Named(name=name):
                return {"tool": {"name": name}}

    def _create_input_from_context(self, context: Context) -> list[Any]:
        # Converse rejects two consecutive messages with the same role, so a
        # user message that follows tool results is folded into that message.
        messages: list[Any] = []
        for item in context.messages:
            if isinstance(item, ToolResults):
                messages.append(
                    {
                        "role": "user",
                        "content": [
                            {"toolResult": self._format_tool_output(result)}
                            for result in item.results
                        ],
                    }
                )
            elif isinstance(item, Message):
                if item.role != "user":
                    continue
                if messages and messages[-1]["role"] == "user":
                    messages[-1]["content"].append({"text": item.content})
                else:
                    messages.append(
                        {
                            "role": item.role,
                            "content": [{"text": item.content}],
                        }
                    )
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
        args: dict[str, Any] = {
            "modelId": self.config.model,
            "messages": self._create_input_from_context(context),
            "inferenceConfig": {"maxTokens": max_call_tokens},
        }
        tool_params = self._to_tool_params(tools)
        if len(tool_params) > 0:
            args["toolConfig"] = {
                "tools": tool_params,
                "toolChoice": self._to_tool_choice(tool_choice),
            }
        if context.get_system_prompts():
            args["system"] = [{"text": context.get_system_prompts()}]
        return args

    def send(self, request: dict[str, Any]) -> ConverseResponseTypeDef:
        if capture_content():
            logger.debug("converse request %s", request)
        try:
            response = self.client.converse(**request)
        except BotoConnectionError as boto_error:
            raise ApiTransientError(
                str(boto_error), code=str(type(boto_error).__name__)
            )
        except ClientError as e:
            error_code = e.response.get("Error", {}).get("Code", "UnknownError")
            error_message = e.response.get("Error", {}).get("Message", "Unknown Error")
            response_meta = e.response.get("ResponseMetadata", {})
            status = response_meta.get("HTTPStatusCode")
            if _is_transient(error_code, status):
                raise ApiTransientError(error_message, code=status or error_code)
            else:
                raise ApiError(
                    error_message,
                    code=status or error_code,
                    response=response_meta,
                    request=request,
                )
        except HTTPClientError as http_error:
            raise ApiTransientError(str(http_error), code=0)
        except BotoCoreError as boto_error:
            raise ApiError(
                str(boto_error),
                code=str(type(boto_error).__name__),
                response=None,
                request=request,
            )
        if capture_content():
            logger.debug("converse response %s", response)
        return response
