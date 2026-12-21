"""Spans written by the agent loop, captured with the SDK's in-memory exporter."""

from typing import Any

import pytest
from builders import (
    make_agent,
    make_agent_config,
    make_done_result,
    make_registry,
    make_registry_with_toolset,
    make_result_only_client,
    make_terminal_call,
    make_tool_call,
    make_tool_call_result,
    make_toolset_with_approval_and_idempotency,
    make_usage,
)
from fake_client import FakeResultModel
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from tools import add_tool, get_account_balance_permanent_error, get_weather

from tether.errors import ApiError
from tether.tool_registry import TerminalToolConfig
from tether.types import AgentOutcome

EXPORTER = InMemorySpanExporter()
_provider = TracerProvider()
_provider.add_span_processor(SimpleSpanProcessor(EXPORTER))
# The global provider can be set once per process; the library's tracer is a
# proxy that starts delegating to it from here on.
trace.set_tracer_provider(_provider)


@pytest.fixture(autouse=True)
def spans():
    EXPORTER.clear()
    yield EXPORTER
    EXPORTER.clear()


def finished() -> list[ReadableSpan]:
    return list(EXPORTER.get_finished_spans())


def by_name(name: str) -> list[ReadableSpan]:
    return [span for span in finished() if span.name == name]


def run(results, registry=None, config=None, client=None):
    agent = make_agent(
        registry=registry or make_registry([add_tool]),
        client=client or make_result_only_client(results),
        config=config or make_agent_config(),
    )
    return agent.execute(goal="Goal"), agent


def test_run_span_wraps_one_span_per_action():
    call = make_tool_call(name="add_tool", arguments={"num": 1})
    response, _ = run(
        [
            make_tool_call_result(call, usage=make_usage(10, 4)),
            make_done_result(usage=make_usage(20, 2)),
        ]
    )
    [root] = by_name("agent.run")
    children = [span for span in finished() if span is not root]
    assert [span.name for span in children] == [
        "chat FakeResultModel",
        "execute_tool add_tool",
        "chat FakeResultModel",
    ]
    assert all(span.parent.span_id == root.context.span_id for span in children)
    assert all(span.attributes["agent.run.id"] == response.id for span in finished())
    assert root.attributes["agent.run.resumed"] is False
    assert root.attributes["agent.run.state"] == "Done"


def test_model_span_records_usage_and_finish_reason():
    call = make_tool_call(name="add_tool", arguments={"num": 1})
    run([make_tool_call_result(call, usage=make_usage(10, 4)), make_done_result()])
    first = by_name("chat FakeResultModel")[0]
    assert first.attributes["gen_ai.operation.name"] == "chat"
    assert first.attributes["gen_ai.usage.input_tokens"] == 10
    assert first.attributes["gen_ai.usage.output_tokens"] == 4
    assert first.attributes["gen_ai.response.finish_reasons"] == ("TOOL_CALLS",)
    assert first.attributes["agent.model.tool_calls"] == 1
    assert first.attributes["agent.request.tool_choice"] == "auto"
    assert first.attributes["gen_ai.request.max_tokens"] == 250


def test_tool_span_names_the_call():
    call = make_tool_call(name="add_tool", arguments={"num": 1})
    run([make_tool_call_result(call), make_done_result()])
    [span] = by_name("execute_tool add_tool")
    assert span.attributes["gen_ai.tool.name"] == "add_tool"
    assert span.attributes["gen_ai.tool.call.id"] == call.id
    assert span.attributes["agent.tool.is_error"] is False
    assert span.status.status_code == StatusCode.UNSET


def test_tool_error_marks_the_tool_span():
    bad = make_tool_call(
        name="get_account_balance_permanent_error", arguments={"name": "a.b"}
    )
    run(
        [make_tool_call_result(bad), make_done_result()],
        registry=make_registry([get_account_balance_permanent_error]),
    )
    [span] = by_name("execute_tool get_account_balance_permanent_error")
    assert span.attributes["error.type"] == "tool_error"
    assert span.status.status_code == StatusCode.ERROR
    # The run itself carries on: a tool error is data for the model.
    [root] = by_name("agent.run")
    assert root.attributes["agent.run.state"] == "Done"


class RaisingModel(FakeResultModel):
    def call(self, *args: Any, **kwargs: Any) -> Any:
        raise ApiError("boom", code=500, request=None, response=None)


def test_model_api_error_marks_the_model_and_run_spans():
    response, _ = run([], client=RaisingModel([]))
    assert response.outcome == AgentOutcome.FAILED
    [chat] = by_name("chat RaisingModel")
    assert chat.status.status_code == StatusCode.ERROR
    assert chat.attributes["error.type"] == "ApiError"
    assert chat.attributes["gen_ai.response.finish_reasons"] == ("ERROR",)
    [root] = by_name("agent.run")
    assert root.attributes["agent.run.state"] == "Failed"
    assert root.status.status_code == StatusCode.ERROR


def test_budget_exit_names_the_budget():
    call = make_tool_call(name="add_tool", arguments={"num": 1})
    run(
        [make_tool_call_result(call), make_done_result()],
        config=make_agent_config(max_turns=1),
    )
    [root] = by_name("agent.run")
    assert root.attributes["agent.run.state"] == "BudgetExceeded"
    assert root.attributes["agent.run.budget_kind"] == "TURNS"


def test_last_turn_records_the_forced_tool_choice():
    call = make_tool_call(name="add_tool", arguments={"num": 1})
    terminal = make_terminal_call({"outcome": "completed", "payload": {"answer": "x"}})
    run(
        [make_tool_call_result(call), make_tool_call_result(terminal)],
        config=make_agent_config(terminal_tool=TerminalToolConfig(), max_turns=2),
    )
    choices = [s.attributes["agent.request.tool_choice"] for s in by_name("chat FakeResultModel")]
    assert choices == ["auto", "submit_result"]


def test_approval_stall_and_resume_are_two_run_spans_for_one_run():
    registry = make_registry_with_toolset(
        make_toolset_with_approval_and_idempotency(
            tools=[get_weather], approval_required=True, is_idempotent=True
        )
    )
    call = make_tool_call(name="get_weather", arguments={"city": "Chennai"})
    response, _agent = run([make_tool_call_result(call)], registry=registry)
    assert response.outcome == AgentOutcome.WAITING

    [request] = by_name("request_approval get_weather")
    assert request.attributes["agent.approval.approvers"] == ("default",)

    resumer = make_agent(
        registry=registry,
        client=make_result_only_client([]),
        config=make_agent_config(),
    )
    resumer.resume(response.id)
    first, second = by_name("agent.run")
    assert first.attributes["agent.run.state"] == "AwaitingApproval"
    assert second.attributes["agent.run.resumed"] is True
    assert second.attributes["agent.run.id"] == first.attributes["agent.run.id"] == response.id
    assert second.context.trace_id != first.context.trace_id
