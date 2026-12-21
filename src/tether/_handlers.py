import json
from abc import ABC, abstractmethod

from .errors import AgentError, ApiError, ToolError
from .events import Action, CallModelAction, RequestApprovalAction, RunToolAction
from .logs import get_logger
from .tool_registry import TerminalToolConfig, ToolCall, ToolResult
from .types import Result, StopReason

logger = get_logger(__name__)


class Handler[T: Action](ABC):
    action: T

    def __init__(self) -> None:
        pass

    @abstractmethod
    def handle(self, action: T) -> None:
        raise NotImplementedError()


class ModelHandler(Handler[CallModelAction]):
    def __init__(self) -> None:
        pass

    def handle(self, action: CallModelAction) -> None:
        model = action.model
        try:
            action.result = model.call(
                action.request.context,
                action.request.tools,
                action.request.max_tokens,
                action.request.tool_choice,
            )
        except ApiError as api_error:
            # Retries are over (or never applied): the failure is a fact for
            # the log, and derive ends the run on it.
            logger.error("model call failed: %s", api_error, exc_info=True)  # noqa: G201 - the message keeps the error text
            action.result = api_error_result(api_error)


def api_error_result(error: ApiError) -> Result:
    """A model call that failed, as a result with status ERROR. raw holds
    what the log keeps under "api_error": the error type, code, whether a
    later retry could succeed, and the provider's response if it is plain
    JSON. Not the request: ModelCallStarted records it, and its messages
    are derived from the log."""
    cause = error.__cause__ if isinstance(error.__cause__, ApiError) else error
    return Result(
        text=str(error),
        usage={},
        output=[],
        tool_calls=[],
        raw={
            "api_error": {
                "error_type": type(cause).__name__,
                "code": error.code,
                "retryable": error.retryable,
                "response": _plain_json(error.response),
            }
        },
        status=StopReason.ERROR,
        stop_detail=f"model call failed ({error.code})",
    )


def _plain_json(value: object) -> object:
    try:
        json.dumps(value)
    except (TypeError, ValueError):
        return str(value)
    return value


class ToolHandler(Handler[RunToolAction]):
    def _is_terminal_tool_call(
        self, tool: ToolCall, terminal_config: TerminalToolConfig | None
    ) -> bool:
        return terminal_config is not None and tool.name == terminal_config.name

    def handle(self, action: RunToolAction) -> None:
        tool_call = action.tool_call
        try:
            result = action.registry.dispatch(tool_call)
            if not self._is_terminal_tool_call(tool_call, action.terminal_tool):
                try:
                    result = json.dumps(result)
                except TypeError:
                    logger.warning(
                        "tool %s returned a value that is not JSON; sent as text",
                        tool_call.name,
                    )
                    result = str(result)
            action.result = ToolResult(tool_call.id, tool_call.name, result)
        except ToolError as error:
            # Telemetry logs the tool error at WARNING; the traceback is here.
            logger.debug("tool %s raised", tool_call.name, exc_info=True)
            action.result = ToolResult(tool_call.id, tool_call.name, str(error), True)


class RequestApprovalHandler(Handler[RequestApprovalAction]):
    def handle(self, action: RequestApprovalAction):
        tool_call = action.tool_call
        tool_set = action.registry.get_tool_set(tool_call.name)
        if tool_set is None or not tool_set.is_approval_required(tool_call.name):
            # derive asks for approval only for such tools; anything else is a bug.
            raise AgentError(f"Tool {tool_call.name} does not need approval")
        action.approvers = tool_set.raise_approval_request(tool_call) or []
