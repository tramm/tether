import pytest
from builders import (
    make_agent,
    make_agent_config,
    make_registry_with_toolset,
    make_result_only_client,
    make_tool_call,
    make_toolset_with_approval_and_idempotency,
)
from pydantic import BaseModel, Field, ValidationError
from tools import add_tool as addition_tool
from tools import (
    get_account_balance_permanent_error,
    get_horoscope,
    get_weather,
    no_args,
)

from tether import TerminalToolConfig, ToolCall, ToolRegistry
from tether.errors import AgentError, ToolError
from tether.events import RunToolAction
from tether.approvals import Group, Person
from tether.tool_registry import DefaultToolset, FunctionTool, ModelTool


@pytest.fixture
def basic_registry():
    reg = ToolRegistry()
    reg.add(addition_tool)
    reg.add(get_account_balance_permanent_error)
    return reg


@pytest.fixture
def ok_tool_call() -> ToolCall:
    return make_tool_call(name="add_tool", arguments={"num": 4})


@pytest.fixture
def invalid_tool_name_call() -> ToolCall:
    return make_tool_call(name="not_ok_tool", arguments={"num": 4})


@pytest.fixture
def error_tool_call() -> ToolCall:
    return make_tool_call(
        name="get_account_balance_permanent_error", arguments={"name": "a.b"}
    )


def test_registry_dispatch(basic_registry: ToolRegistry, ok_tool_call: ToolCall):
    # _ = basic_registry.dispatch(ok_tool_call)
    assert basic_registry.dispatch(ok_tool_call) == 5


def test_invalid_tool_name(
    basic_registry: ToolRegistry, invalid_tool_name_call: ToolCall
):

    with pytest.raises(ToolError) as exc_info:
        _ = basic_registry.dispatch(invalid_tool_name_call)
    assert exc_info.value.id == invalid_tool_name_call.id
    assert "invalid tool" in str(exc_info.value)


def test_agent_execute_tool_raise(
    basic_registry: ToolRegistry, error_tool_call: ToolCall
):
    agent = make_agent(registry=basic_registry)
    action = RunToolAction(error_tool_call, basic_registry)
    handler = agent.driver.handlers[RunToolAction]
    handler.handle(action)
    if action.result:
        result = action.result
        assert result.id == error_tool_call.id
        assert "Name should not have special characters" in result.raw
        assert result.is_error


def test_agent_execute_invalid_tool(
    basic_registry: ToolRegistry, invalid_tool_name_call: ToolCall
):
    agent = make_agent(registry=basic_registry)
    action = RunToolAction(invalid_tool_name_call, basic_registry)
    handler = agent.driver.handlers[RunToolAction]
    handler.handle(action)
    if action.result:
        result = action.result
        assert result.id == invalid_tool_name_call.id
        assert result.is_error
    else:
        assert False


def test_agent_execute_invalid_args(basic_registry: ToolRegistry):
    call = make_tool_call(name="add_tool", arguments={"boom": 4})
    agent = make_agent(registry=basic_registry)
    action = RunToolAction(call, basic_registry)
    handler = agent.driver.handlers[RunToolAction]
    handler.handle(action)

    if action.result:
        result = action.result
        assert result.id == call.id
        assert result.is_error
        assert "validation error" in str(result.raw).lower()
    else:
        assert False


def test_registry_name_collision():
    reg = ToolRegistry()
    with pytest.raises(AgentError) as exc_info:
        reg.add(addition_tool)
        reg.add(addition_tool)
    assert "Duplicate" in str(exc_info.value)
    assert len(reg.tools) == 1


def test_no_args_tool():
    reg = ToolRegistry()
    reg.add(no_args)

    call = make_tool_call(name="no_args", arguments={})
    agent = make_agent(registry=reg)
    action = RunToolAction(call, reg)
    handler = agent.driver.handlers[RunToolAction]
    handler.handle(action)
    if action.result:
        result = action.result
        assert "No args" in result.raw
        assert reg.get_schema("no_args") == {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        }
    else:
        assert False


# --- terminal tool registration ---------------------------------------------


class Payload(BaseModel):
    answer: str


def test_terminal_registration_is_idempotent_for_the_same_config():
    reg = ToolRegistry()
    reg.register_terminal_tool(TerminalToolConfig())
    reg.register_terminal_tool(TerminalToolConfig())
    assert list(reg.tools) == ["submit_result"]


def test_two_agents_can_share_a_registry():
    reg = ToolRegistry()
    make_agent(registry=reg, client=make_result_only_client([]))
    make_agent(registry=reg, client=make_result_only_client([]))
    assert list(reg.tools) == ["submit_result"]


def test_terminal_collides_with_an_existing_tool_name():
    reg = ToolRegistry()
    reg.add(addition_tool)
    with pytest.raises(AgentError, match="Duplicate"):
        reg.register_terminal_tool(TerminalToolConfig(name="add_tool"))


def test_second_terminal_with_a_different_config_raises():
    reg = ToolRegistry()
    reg.register_terminal_tool(TerminalToolConfig())
    with pytest.raises(AgentError):
        reg.register_terminal_tool(TerminalToolConfig(name="finish"))
    with pytest.raises(AgentError):
        reg.register_terminal_tool(TerminalToolConfig(payload=Payload))
    assert reg.terminal_tool is not None and reg.terminal_tool.name == "submit_result"


def test_agent_with_terminal_none_registers_nothing():
    reg = ToolRegistry()
    make_agent(
        registry=reg,
        client=make_result_only_client([]),
        config=make_agent_config(terminal_tool=None),
    )
    assert reg.tools == {}


# --- schema normaliser -------------------------------------------------------


class Documented(BaseModel):
    """A documented model"""

    num: int = Field(description="a number")


def documented(num: int) -> int:
    """A documented function"""
    return num


def test_both_schema_paths_agree():
    from_model = ModelTool(name="x", description="d", params_model=Documented).schema
    from_function = FunctionTool(documented, name="x", description="d").schema
    # The function path cannot see field descriptions; compare shape.
    assert from_model["properties"]["num"]["type"] == "integer"
    assert {k: v for k, v in from_model.items() if k != "properties"} == {
        k: v for k, v in from_function.items() if k != "properties"
    }
    for schema in (from_model, from_function):
        assert "title" not in schema and "description" not in schema
        assert schema["required"] == ["num"]
        assert schema["additionalProperties"] is False


def test_approval_set_in_registry():
    tool_set = make_toolset_with_approval_and_idempotency(
        tools=[get_horoscope, get_weather],
        is_idempotent=True,
        approval_required=True,
    )
    registry = make_registry_with_toolset(tool_set)
    assert registry.is_approval_required("get_weather") == True


# --- toolsets: approval and idempotency -------------------------------------


def test_tool_outside_a_toolset_needs_no_approval_and_is_idempotent():
    registry = ToolRegistry()
    registry.add(get_weather)
    assert registry.is_approval_required("get_weather") is False
    assert registry.is_tool_idempotent("get_weather") is True
    assert registry.get_tool_set("get_weather") is None


@pytest.mark.parametrize("approval_required", [True, False])
@pytest.mark.parametrize("is_idempotent", [True, False])
def test_toolset_flags_reach_the_registry(approval_required: bool, is_idempotent: bool):
    tool_set = make_toolset_with_approval_and_idempotency(
        tools=[get_weather],
        approval_required=approval_required,
        is_idempotent=is_idempotent,
    )
    registry = make_registry_with_toolset(tool_set)
    assert registry.is_approval_required("get_weather") is approval_required
    assert registry.is_tool_idempotent("get_weather") is is_idempotent
    assert registry.get_tool_set("get_weather") is tool_set
    assert registry.get_tool("get_weather") is get_weather


def weather_call() -> ToolCall:
    return ToolCall("call_w", "get_weather", {"city": "Chennai"})


@pytest.mark.parametrize(
    "approvers,names",
    [
        (None, ["default"]),
        ([Person("ram"), Person("sam")], ["ram", "sam"]),
        (Group("ops", [Person("ram")]), ["ram"]),
    ],
    ids=["default", "people", "group"],
)
def test_approval_request_names_the_approvers(approvers, names: list[str]):
    tool_set = DefaultToolset(approvers)
    tool_set.add_tool(get_weather, approval_required=True)
    assert tool_set.raise_approval_request(weather_call()) == names


def test_no_approval_request_when_not_required():
    tool_set = DefaultToolset()
    tool_set.add_tool(get_weather)
    assert tool_set.raise_approval_request(weather_call()) is None


def test_toolset_rejects_a_duplicate_tool():
    tool_set = DefaultToolset()
    tool_set.add_tool(get_weather)
    with pytest.raises(AgentError):
        tool_set.add_tool(get_weather)


def outcomes(reg: ToolRegistry) -> list[str]:
    tool = reg.terminal_tool
    assert tool is not None
    return tool.schema["properties"]["outcome"]["enum"]


def test_the_envelope_offers_every_outcome_by_default():
    reg = ToolRegistry()
    reg.register_terminal_tool(TerminalToolConfig(payload=Payload))
    assert outcomes(reg) == ["completed", "cannot_complete", "needs_input"]
    assert "cannot_complete" in TerminalToolConfig().notice


def test_without_cannot_complete_the_model_cannot_give_up():
    config = TerminalToolConfig(payload=Payload, allow_cannot_complete=False)
    reg = ToolRegistry()
    reg.register_terminal_tool(config)
    assert outcomes(reg) == ["completed", "needs_input"]
    assert reg.terminal_tool is not None
    envelope = reg.terminal_tool.model
    with pytest.raises(ValidationError):
        envelope.model_validate({"outcome": "cannot_complete", "reason": "no"})
    done = envelope.model_validate({"outcome": "completed", "payload": {"answer": "x"}})
    assert done.outcome == "completed"  # pyright: ignore[reportAttributeAccessIssue]
    # The last-turn notice no longer offers giving up.
    assert "cannot_complete" not in config.notice and "submit_result" in config.notice


def test_without_cannot_complete_or_needs_input_only_completed_is_left():
    reg = ToolRegistry()
    config = TerminalToolConfig(payload=Payload, allow_cannot_complete=False)
    reg.register_terminal_tool(config, allow_needs_input=False)
    assert outcomes(reg) == ["completed"]


def test_the_config_can_leave_needs_input_out_without_an_input_tool():
    reg = ToolRegistry()
    config = TerminalToolConfig(
        payload=Payload, allow_cannot_complete=False, allow_needs_input=False
    )
    reg.register_terminal_tool(config, allow_needs_input=True)  # agent has no input tool
    assert outcomes(reg) == ["completed"]


def test_a_custom_notice_is_kept_without_cannot_complete():
    config = TerminalToolConfig(allow_cannot_complete=False, notice_template="Last: {name}")
    assert config.notice == "Last: submit_result"


def test_strict_schema_closes_and_requires_every_object():
    from tether.tool_registry import strict_schema

    schema = {
        "type": "object",
        "properties": {
            "a": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None},
            "b": {
                "oneOf": [{"const": "x"}, {"const": "y"}],
                "discriminator": {"propertyName": "k"},
            },
        },
        "$defs": {"D": {"type": "object", "properties": {"z": {"type": "integer"}}}},
    }
    schema["properties"]["p"] = {"type": "string", "pattern": "^(?!x)[0-9]+$"}
    schema["properties"]["q"] = {"type": "string", "pattern": "^[0-9]+$"}
    out = strict_schema(schema)
    assert "pattern" not in out["properties"]["p"]  # lookaround: unsupported in strict mode
    assert out["properties"]["q"]["pattern"] == "^[0-9]+$"
    assert out["required"] == ["a", "b", "p", "q"] and out["additionalProperties"] is False
    assert "default" not in out["properties"]["a"]
    assert out["properties"]["b"] == {"anyOf": [{"enum": ["x"]}, {"enum": ["y"]}]}
    assert out["$defs"]["D"]["required"] == ["z"]
    assert out["$defs"]["D"]["additionalProperties"] is False


def test_a_strict_terminal_tool_is_marked_strict():
    reg = ToolRegistry()
    reg.register_terminal_tool(TerminalToolConfig(payload=Payload, strict=True))
    assert reg.terminal_tool is not None and reg.terminal_tool.strict
    plain = ToolRegistry()
    plain.register_terminal_tool(TerminalToolConfig(payload=Payload))
    assert plain.terminal_tool is not None and not plain.terminal_tool.strict


class Book(BaseModel):
    title: str  # a property named "title" is a name, not the keyword
    pages: int


def test_tool_schemas_carry_no_title_keywords():
    import json

    reg = ToolRegistry()
    reg.register_terminal_tool(TerminalToolConfig(payload=Book))
    schema = reg.terminal_tool.schema  # type: ignore[union-attr]
    book = schema["$defs"]["Book"]
    assert set(book["properties"]) == {"title", "pages"}
    assert "title" not in book and "title" not in book["properties"]["pages"]
    assert '"title":' not in json.dumps(schema).replace('"title": {"type"', "")
