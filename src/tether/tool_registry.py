import inspect
import json
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Any, Literal, cast

from pydantic import BaseModel, ValidationError, WithJsonSchema, create_model

from .approvals import Group, Person
from .errors import AgentError, ToolError
from .logs import get_logger
from .terminal_tools import (
    INPUT_TOOL_TEMPLATE,
    LAST_TURN_ANSWER_NOTICE_TEMPLATE,
    LAST_TURN_NOTICE_TEMPLATE,
    TERMINAL_TOOL_TEMPLATE,
    AskUser,
    FinalAnswer,
    TerminalTool,
)

logger = get_logger(__name__)


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: Any


@dataclass
class ToolResult:
    id: str
    name: str
    raw: Any

    is_error: bool = False

    @property
    def model(self) -> TerminalTool | None:
        if isinstance(self.raw, TerminalTool):
            return self.raw

    @property
    def text(self) -> str:
        # Serialised exactly once: the loop stores text, adapters send it as is.
        return self.raw if isinstance(self.raw, str) else json.dumps(self.raw)


@dataclass
class ToolResults:
    results: list[ToolResult]


def make_envelope(
    payload_model: type[BaseModel],
    allow_needs_input: bool = True,
    allow_cannot_complete: bool = True,
) -> type[TerminalTool]:
    """The terminal tool's arguments. `needs_input` is offered only when the
    agent cannot ask the user mid-run (no input tool): then it ends the run
    as INPUT_NEEDED; with an input tool the model asks through that instead.
    `cannot_complete` is left out when every task has an answer the payload
    can express (e.g. a "not found" answer), so the model cannot give up."""
    outcomes = ["completed"]
    if allow_cannot_complete:
        outcomes.append("cannot_complete")
    if allow_needs_input:
        outcomes.append("needs_input")
    if len(outcomes) == 3:
        return create_model(
            "SubmitResult",
            __base__=TerminalTool,
            payload=(payload_model | None, None),
        )
    # Always an enum: a one-value Literal becomes "const", which tool-schema
    # dialects accept less widely than "enum".
    outcome_type: Any = Annotated[
        Literal[tuple(outcomes)],  # pyright: ignore[reportInvalidTypeArguments]
        WithJsonSchema({"enum": outcomes, "title": "Outcome", "type": "string"}),
    ]
    return create_model(
        "SubmitResult",
        __base__=TerminalTool,
        payload=(payload_model | None, None),
        outcome=(outcome_type, ...),
    )


def drop_titles(schema: dict[str, Any]) -> dict[str, Any]:
    """The schema without any `title` keyword. Keys of `properties` and `$defs` are
    names, not keywords, so a property called "title" is kept."""

    def walk(node: Any) -> Any:
        if isinstance(node, list):
            return [walk(v) for v in cast(list[Any], node)]
        if not isinstance(node, dict):
            return node
        out: dict[str, Any] = {}
        for key, value in cast(dict[str, Any], node).items():
            if key == "title":
                continue
            if key in ("properties", "$defs") and isinstance(value, dict):
                out[key] = {k: walk(v) for k, v in cast(dict[str, Any], value).items()}
            else:
                out[key] = walk(value)
        return out

    return walk(schema)


LOOKAROUNDS = ("(?=", "(?!", "(?<=", "(?<!")


def strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """A JSON schema rewritten for OpenAI strict function calling, where the model can
    only produce arguments that match it: every object closed with every property
    required (optional ones are already nullable), no defaults, `oneOf` as `anyOf`
    with no `discriminator`, and `const` as a one-value `enum`."""

    def walk(node: Any) -> Any:
        if isinstance(node, list):
            return [walk(v) for v in cast(list[Any], node)]
        if not isinstance(node, dict):
            return node
        out: dict[str, Any] = {}
        for key, value in cast(dict[str, Any], node).items():
            if key in ("default", "discriminator"):
                continue
            if key == "pattern" and any(a in str(value) for a in LOOKAROUNDS):
                continue  # strict mode rejects lookarounds; pydantic still checks the value
            if key == "oneOf":
                out["anyOf"] = walk(value)
            elif key == "const":
                out["enum"] = [value]
            elif key in ("properties", "$defs"):
                out[key] = {k: walk(v) for k, v in cast(dict[str, Any], value).items()}
            else:
                out[key] = walk(value)
        if out.get("type") == "object" and "properties" in out:
            out["required"] = list(out["properties"])
            out["additionalProperties"] = False
        return out

    return walk(schema)


class Tool:
    schema: dict[str, Any]
    model: type[BaseModel]
    # True: providers that support it send this tool in strict mode (OpenAI), with
    # strict_schema(schema), so the model cannot produce arguments that fail it.
    strict: bool = False

    def __init__(
        self,
        *,
        name: str = "",
        description: str = "",
    ) -> None:

        self.name = name or ""
        self.description = description or ""

    def normalize(
        self, name: str, description: str, props: dict[str, Any]
    ) -> dict[str, Any]:
        # Root title/description are the model's, not the tool's; the tool's own
        # description travels separately in every provider's tool schema. Property
        # titles go too: pydantic derives them from the key ("answer" -> "Answer"),
        # they cost tokens on every call, and a model may send them as the keys.
        out = drop_titles(props)
        out.pop("description", None)
        if not out.get("required"):
            out.pop("required", None)
        out["additionalProperties"] = False
        return out

    def invoke(self, args: Any, id: str) -> Any:
        try:
            validated = self.model.model_validate(args)
            return self._run(validated)
        except ValidationError as v_error:
            # Returned to the model as a tool error; telemetry logs it.
            logger.debug("tool %s arguments failed validation", self.name, exc_info=True)
            raise ToolError(str(v_error), name=self.name, id=id) from v_error

    def _run(self, validated: BaseModel) -> Any:
        raise NotImplementedError


class FunctionTool[**P, T](Tool):
    function: Callable[..., T]
    model: type[BaseModel]

    def __init__(
        self,
        fn: Callable[..., T],
        *,
        name: str = "",
        description: str = "",
    ) -> None:

        super().__init__(name=name, description=description)
        self.function = fn
        self.model = self.create_model()
        self.schema = self.normalize(
            self.name, self.description, self.model.model_json_schema()
        )

    def create_model(
        self,
    ) -> type[BaseModel]:

        fn = self.function
        sig = inspect.signature(fn)
        fields: dict[str, Any] = {
            name: (p.annotation, ... if p.default is p.empty else p.default)
            for name, p in sig.parameters.items()
        }
        return create_model(f"{self.name}_Args", **fields)

    def _run(self, validated: BaseModel) -> T:
        try:
            valid_args: dict[str, Any] = validated.model_dump()
            return self.function(**valid_args)
        except Exception as ex:
            raise ToolError(str(ex), name=self.name, id=None) from ex


class ModelTool(Tool):
    model: type[BaseModel]

    def __init__(
        self, *, name: str = "", description: str = "", params_model: type[BaseModel]
    ) -> None:
        super().__init__(name=name, description=description)
        self.model = params_model
        self.schema = self.normalize(
            self.name, self.description, self.model.model_json_schema()
        )

    def _run(self, validated: BaseModel) -> BaseModel:
        return validated


class ExternalTool(Tool):
    """A tool the agent never runs: a person supplies its result
    (`OutcomeResolved`). The built-in input tool is one."""

    def __init__(
        self, *, name: str, description: str, params_model: type[BaseModel]
    ) -> None:
        super().__init__(name=name, description=description)
        self.model = params_model
        self.schema = self.normalize(
            self.name, self.description, self.model.model_json_schema()
        )

    def _run(self, validated: BaseModel) -> Any:
        raise ToolError(
            f"{self.name} is answered by a person, not run by the agent",
            name=self.name,
            id=None,
        )


@dataclass(frozen=True)
class InputToolConfig:
    """Opt-in built-in tool that lets the model ask the user a question and
    suspend until the answer arrives (AgentConfig.input_tool)."""

    name: str = "ask_user"
    description: str = (
        "Ask the user one question and wait for the answer. Use it when you "
        "need information only the user can give."
    )
    instruction_template: str = INPUT_TOOL_TEMPLATE

    @property
    def instruction(self) -> str:
        return self.instruction_template.format(name=self.name).strip()


@dataclass(frozen=True)
class TerminalToolConfig:
    name: str = "submit_result"
    description: str = "Final Answer"
    payload: type[BaseModel] = FinalAnswer
    instruction_template: str = TERMINAL_TOOL_TEMPLATE
    notice_template: str = LAST_TURN_NOTICE_TEMPLATE
    # False: the envelope has no `cannot_complete`, so a run ends with an answer
    # or on a limit, never by the model giving up.
    allow_cannot_complete: bool = True
    # False: no `needs_input` either, even without an input tool. A model denied
    # `cannot_complete` otherwise gives up through `needs_input` instead.
    allow_needs_input: bool = True
    # True: sent in strict mode where the provider supports it (OpenAI), so the model
    # cannot submit arguments that fail the envelope's schema.
    strict: bool = False

    @property
    def instruction(self) -> str:
        return self.instruction_template.format(name=self.name).strip()

    @property
    def notice(self) -> str:
        template = self.notice_template
        if not self.allow_cannot_complete and template == LAST_TURN_NOTICE_TEMPLATE:
            template = LAST_TURN_ANSWER_NOTICE_TEMPLATE  # the default offers giving up
        return template.format(name=self.name).strip()


class Toolset(ABC):
    @abstractmethod
    def add_tool(
        self,
        tool: Tool,
        approval_required: bool = False,
        is_idempotent: bool = False,
        external: bool = False,
    ) -> None:
        raise NotImplementedError()

    @abstractmethod
    def is_approval_required(self, tool_name: str) -> bool:
        raise NotImplementedError()

    @abstractmethod
    def is_idempotent(self, tool_name: str) -> bool:
        raise NotImplementedError()

    @abstractmethod
    def is_external(self, tool_name: str) -> bool:
        """A person supplies the tool's result; the agent never runs it."""
        raise NotImplementedError()

    @abstractmethod
    def raise_approval_request(self, tool_call: ToolCall) -> list[str] | None:
        raise NotImplementedError()

    @abstractmethod
    def get_tools(self) -> list[Tool]:
        raise NotImplementedError()


class DefaultToolset(Toolset):
    tools: dict[str, dict[str, Any]]
    approval_required: bool = False
    approver_group: Group

    def __init__(self, approvers: list[Person] | Group | None = None) -> None:

        if isinstance(approvers, list):
            self.approver_group = Group(name="unknown", approvers=approvers)
        else:
            self.approver_group = approvers or Group(
                name="default", approvers=[Person("default")]
            )
        self.tools = {}

    def add_tool(
        self,
        tool: Tool,
        approval_required: bool = False,
        is_idempotent: bool = False,
        external: bool = False,
    ) -> None:
        if tool.name in self.tools:
            raise AgentError(f"Duplicate Tool addition - {tool.name}")
        if external and approval_required:
            # An external tool never runs here, so there is nothing to approve.
            raise AgentError(f"Tool {tool.name} cannot be both external and need approval")
        if approval_required and not self.approver_group.approvers:
            # Nobody could ever answer; refuse the setup, not the run.
            raise AgentError(f"Tool {tool.name} needs approval but the toolset has no approvers")
        self.tools[tool.name] = {
            "tool": tool,
            "approval_required": approval_required,
            "idempotent": is_idempotent,
            "external": external,
        }

    def get_tools(self) -> list[Tool]:
        return [self.tools[name]["tool"] for name in self.tools]

    def is_approval_required(self, tool_name: str) -> bool:
        return self.tools[tool_name]["approval_required"]

    def is_idempotent(self, tool_name: str) -> bool:
        return self.tools[tool_name]["idempotent"]

    def is_external(self, tool_name: str) -> bool:
        return self.tools[tool_name]["external"]

    def raise_approval_request(self, tool_call: ToolCall) -> list[str] | None:
        if self.tools[tool_call.name]["approval_required"]:
            return [approver.name for approver in self.approver_group.approvers]


class ToolRegistry:
    tools: dict[str, Tool]
    terminal_tool: ModelTool | None
    terminal_config: TerminalToolConfig | None
    input_config: InputToolConfig | None
    tool_sets: dict[str, Toolset]

    def __init__(self) -> None:
        self.tools = {}
        self.terminal_tool = None
        self.terminal_config = None
        self.terminal_allows_needs_input = True
        self.input_config = None
        self.tool_sets = {}

    def add(self, tool: Tool):
        if tool.name in self.tools:
            raise AgentError(f"Duplicate Tool addition - {tool.name}")
        if not tool.description:
            raise AgentError(f"Tool {tool.name} has no description")
        if isinstance(tool, ModelTool):
            if not self.terminal_tool:
                self.terminal_tool = tool
            else:
                raise AgentError(
                    f"Cannot add {tool.name} as already a terminal tool - {self.terminal_tool.name} exists"
                )
        self.tools[tool.name] = tool

    def _create_schema(
        self, name: str, description: str, props: dict[str, Any]
    ) -> dict[str, Any]:
        props.pop("additionalProperties", None)
        props.pop("title", None)
        schema: dict[str, object] = {
            "type": "function",
            "name": name,
            "description": description,
            "parameters": props,
        }
        return schema

    def register_terminal_tool(
        self, config: TerminalToolConfig, allow_needs_input: bool = True
    ):
        # Registering the same config twice is a no-op so one registry can
        # back several agents; a different config still collides in add().
        if (
            config == self.terminal_config
            and allow_needs_input == self.terminal_allows_needs_input
        ):
            return
        envelope = make_envelope(
            config.payload,
            allow_needs_input and config.allow_needs_input,
            config.allow_cannot_complete,
        )
        tool = ModelTool(
            name=config.name, description=config.description, params_model=envelope
        )
        tool.strict = config.strict
        self.add(tool)
        self.terminal_tool = tool
        self.terminal_config = config
        self.terminal_allows_needs_input = allow_needs_input

    def register_input_tool(self, config: InputToolConfig):
        """The built-in tool for asking the user; idempotent for the same config."""
        if config == self.input_config:
            return
        self.add(
            ExternalTool(
                name=config.name, description=config.description, params_model=AskUser
            )
        )
        self.input_config = config

    def get_schema(self, tool: str) -> dict[str, Any]:
        if not tool in self.tools:
            return {}
        return self.tools[tool].schema

    def get_tool(self, tool: str) -> Tool | None:
        if not tool in self.tools:
            return None
        else:
            return self.tools[tool]

    def get_tools(self, tool_names: list[str] | None = None) -> list[Tool]:
        if not tool_names:
            return [self.tools[name] for name in self.tools]
        else:
            return [self.tools[name] for name in self.tools if name in tool_names]

    def get_schemas(self) -> list[dict[str, Any]]:
        schemas: list[dict[str, Any]] = []
        for tool in self.tools:
            schemas.append(self.tools[tool].schema)
        return schemas

    def fingerprint(self) -> list[dict[str, Any]]:
        """What a run depends on from its tools, hashed into RunStarted: each
        tool's name, description and argument schema, in name order.
        Approval and idempotency settings are left out on purpose: a resumed
        run follows the current policy (docs/decisions.md)."""
        return [
            {"name": tool.name, "description": tool.description, "parameters": tool.schema}
            for tool in sorted(self.tools.values(), key=lambda tool: tool.name)
        ]

    def dispatch(self, tool_call: ToolCall) -> Any:
        tool = self.get_tool(tool_call.name)
        if not tool:
            raise ToolError(
                "invalid tool or tool name", name=tool_call.name, id=tool_call.id
            )
        return tool.invoke(tool_call.arguments, tool_call.id)

    def add_toolset(self, tool_set: Toolset):
        for tool in tool_set.get_tools():
            logger.debug("registering %s from a toolset", tool.name)
            self.add(tool)
            self.tool_sets[tool.name] = tool_set

    def get_tool_set(self, tool_name: str) -> Toolset | None:
        if self.tool_sets.get(tool_name, ""):
            return self.tool_sets[tool_name]

    def is_approval_required(self, tool_name: str) -> bool:
        if tool_name not in self.tool_sets:
            return False
        tool_set = self.tool_sets[tool_name]
        return tool_set.is_approval_required(tool_name)

    def is_tool_idempotent(self, tool_name: str) -> bool:
        if tool_name not in self.tool_sets:
            return True
        tool_set = self.tool_sets[tool_name]
        return tool_set.is_idempotent(tool_name)

    def is_external(self, tool_name: str) -> bool:
        """A person supplies the result: the built-in input tool, or a tool a
        toolset marked external."""
        if self.input_config and tool_name == self.input_config.name:
            return True
        if tool_name not in self.tool_sets:
            return False
        return self.tool_sets[tool_name].is_external(tool_name)

    def __str__(self) -> str:
        s = ""
        for tool in self.tools:
            s += self.tools[tool].name
        if not s:
            return "{}"
        return s


def add_tool[**P, T](fn: Callable[..., T]) -> FunctionTool[..., T]:
    name = fn.__name__
    description = fn.__doc__ or ""
    tool = FunctionTool(name=name, description=description, fn=fn)
    return tool
