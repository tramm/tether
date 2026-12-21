"""Metrics recorded by the agent loop, read with the SDK's in-memory reader."""

from pathlib import Path
from typing import Any

import pytest
from builders import (
    make_agent,
    make_agent_config,
    make_done_result,
    make_registry,
    make_registry_with_toolset,
    make_result_only_client,
    make_tool_call,
    make_tool_call_result,
    make_toolset_with_approval_and_idempotency,
    make_usage,
)
from fake_client import FakeResultModel
from opentelemetry import metrics
from opentelemetry.sdk.metrics import Counter, Histogram, MeterProvider
from opentelemetry.sdk.metrics.export import (
    AggregationTemporality,
    InMemoryMetricReader,
)
from tools import add_tool, get_weather

from tether import telemetry
from tether.approval_service import ApprovalService, ApproveAction
from tether.errors import ApiError
from tether.event_repo import FileEventRepository

READER = InMemoryMetricReader(
    preferred_temporality={
        Counter: AggregationTemporality.DELTA,
        Histogram: AggregationTemporality.DELTA,
    }
)
# The global provider can be set once per process; the library's meter is a
# proxy that starts delegating to it from here on.
metrics.set_meter_provider(MeterProvider(metric_readers=[READER]))


@pytest.fixture(autouse=True)
def drain():
    READER.get_metrics_data()  # delta: start each test from zero
    yield


def collect() -> dict[str, list[tuple[dict[str, Any], Any]]]:
    """name -> [(attributes, point)] recorded since the last collect."""
    found: dict[str, list[tuple[dict[str, Any], Any]]] = {}
    data = READER.get_metrics_data()
    if data is None:
        return found
    for resource in data.resource_metrics:
        for scope in resource.scope_metrics:
            for metric in scope.metrics:
                for point in metric.data.data_points:
                    attributes: dict[str, Any] = dict(point.attributes or {})
                    found.setdefault(metric.name, []).append((attributes, point))
    return found


def run(results, registry=None, config=None, client=None):
    agent = make_agent(
        registry=registry or make_registry([add_tool]),
        client=client or make_result_only_client(results),
        config=config or make_agent_config(),
    )
    return agent.execute(goal="Goal")


def test_token_usage_by_type():
    call = make_tool_call(name="add_tool", arguments={"num": 1})
    run([make_tool_call_result(call, usage=make_usage(10, 4)), make_done_result(usage=make_usage(20, 2))])
    totals: dict[str, tuple[int, int]] = {}
    for attrs, point in collect()["gen_ai.client.token.usage"]:
        total, count = totals.get(attrs["gen_ai.token.type"], (0, 0))
        totals[attrs["gen_ai.token.type"]] = (total + point.sum, count + point.count)
    assert totals == {"input": (30, 2), "output": (6, 2)}


def test_model_call_duration_has_no_run_id():
    run([make_done_result()])
    [(attrs, point)] = collect()["gen_ai.client.operation.duration"]
    assert point.count == 1
    assert attrs["gen_ai.request.model"] == "FakeResultModel"
    assert attrs["gen_ai.response.finish_reasons"] == ("DONE",)
    assert not any("run" in key for key in attrs)


class RaisingModel(FakeResultModel):
    def call(self, *args: Any, **kwargs: Any) -> Any:
        raise ApiError("boom", code=500, request=None, response=None)


def test_model_call_error_is_recorded_with_its_type():
    run([], client=RaisingModel([]))
    [(attrs, point)] = collect()["gen_ai.client.operation.duration"]
    assert attrs["error.type"] == "ApiError" and point.count == 1


def test_tool_duration_marks_tool_errors():
    good = make_tool_call(name="get_weather", arguments={"city": "Chennai"})
    bad = make_tool_call(name="get_weather", arguments={})
    run(
        [make_tool_call_result(good, bad), make_done_result()],
        registry=make_registry([get_weather]),
    )
    points = collect()["agent.tool.duration"]
    by_error = {attrs.get("error.type"): point.count for attrs, point in points}
    assert by_error == {None: 1, "tool_error": 1}


def test_runs_counted_by_end_state_and_budget():
    run([make_done_result()])
    call = make_tool_call(name="add_tool", arguments={"num": 1})
    run([make_tool_call_result(call), make_done_result()], config=make_agent_config(max_turns=1))
    counted = {
        (attrs["agent.run.state"], attrs.get("agent.run.budget_kind")): point.value
        for attrs, point in collect()["agent.runs"]
    }
    assert counted == {("Done", None): 1, ("BudgetExceeded", "TURNS"): 1}


def test_turns_per_run():
    call = make_tool_call(name="add_tool", arguments={"num": 1})
    run([make_tool_call_result(call), make_done_result()])
    [(_, point)] = collect()["agent.run.turns"]
    assert (point.sum, point.count) == (2, 1)


def test_derive_is_timed_and_its_log_size_recorded():
    call = make_tool_call(name="add_tool", arguments={"num": 1})
    run([make_tool_call_result(call), make_done_result()])
    found = collect()
    [(_, durations)] = found["agent.derive.duration"]
    [(_, sizes)] = found["agent.log.events"]
    assert durations.count == sizes.count == 4  # one derive per loop step
    assert sizes.max == 7  # the final derive replays the whole run


def test_approval_decision_and_wait_time(run_dir: Path):
    registry = make_registry_with_toolset(
        make_toolset_with_approval_and_idempotency(tools=[get_weather], approval_required=True)
    )
    call = make_tool_call(name="get_weather", arguments={"city": "Chennai"})
    response = run([make_tool_call_result(call)], registry=registry)
    collect()
    ApprovalService(FileEventRepository(str(run_dir))).approve_action(
        ApproveAction("ok", approved=True, id=response.id, approver="default", tool_call_id=call.id)
    )
    found = collect()
    [(attrs, decisions)] = found["agent.approval.decisions"]
    assert attrs == {"agent.approval.decision": "granted"} and decisions.value == 1
    [(_, waited)] = found["agent.approval.wait_time"]
    assert waited.count == 1 and waited.min >= 0


def test_worker_counters():
    telemetry.record_worker_resumed()
    telemetry.record_worker_lock_busy()
    found = collect()
    assert found["agent.worker.resumed"][0][1].value == 1
    assert found["agent.worker.lock_busy"][0][1].value == 1
