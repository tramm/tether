# Telemetry

_Written 2026-11-10. Tracing, metrics, logging and log-line timestamps are in. Measured in an eval run and a benchmark on 2026-11-30 (section "Measured")._

The library only **emits**; the application **configures**. Tracing and
metrics use the OpenTelemetry API, logging uses standard `logging` under
`agents.*` with a `NullHandler`. With nothing configured, all three are
silent and cost almost nothing.

## Turning it on (application side)

The application needs `opentelemetry-sdk` and an exporter; the library itself
depends only on `opentelemetry-api`.

```python
import logging

from opentelemetry import metrics, trace
from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

from tether import telemetry
from tether.logs import RunIdFilter

resource = Resource.create({"service.name": "agents"})

tracer_provider = TracerProvider(resource=resource)
tracer_provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
trace.set_tracer_provider(tracer_provider)

reader = PeriodicExportingMetricReader(OTLPMetricExporter())
metrics.set_meter_provider(MeterProvider(resource=resource, metric_readers=[reader]))

handler = logging.StreamHandler()
handler.addFilter(RunIdFilter())  # every record gets agent_run_id ("-" outside a run)
handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s run=%(agent_run_id)s %(message)s"))
logging.getLogger("tether").addHandler(handler)
logging.getLogger("tether").setLevel(logging.INFO)

telemetry.configure(capture_content=False)  # the default; True adds prompts, tool arguments and results
```

The OTLP exporters read `OTEL_EXPORTER_OTLP_ENDPOINT`. For JSON logs, put any
JSON formatter on the handler; `agent_run_id` is a record attribute like any
other. Trace and span ids on log records come from the OpenTelemetry logging
instrumentation, if the application enables it.

## Content

Prompts, model output, tool arguments and tool results stay out of spans and
logs unless `telemetry.configure(capture_content=True)`. Then:

- tool spans get `gen_ai.tool.call.arguments` and `gen_ai.tool.call.result`,
  model spans get `agent.model.output_text`;
- DEBUG logs include tool arguments and results, and the providers log full
  requests and responses (`tether.converse.api`, `tether.openai.api`).

`OpenAIProvider(log_http=True)` separately logs raw HTTP request bodies at
DEBUG on `tether.openai.http`.

## Spans

| Span | When | Attributes |
|---|---|---|
| `agent.run` | each `Agent.execute` or `Agent.resume` | `agent.run.id`, `agent.run.resumed`; at the end `agent.run.state`, and `agent.run.reason` / `agent.run.budget_kind` when relevant |
| `chat <model>` | each model call | `gen_ai.operation.name=chat`, `gen_ai.request.model`, `gen_ai.request.max_tokens`, `agent.request.tool_choice` (`auto` or the forced tool), `agent.request.tools`; after: `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `gen_ai.response.finish_reasons`, `agent.model.tool_calls` |
| `execute_tool <tool>` | each tool call | `gen_ai.operation.name=execute_tool`, `gen_ai.tool.name`, `gen_ai.tool.call.id`; after: `agent.tool.is_error`, and `error.type=tool_error` with an error status on a tool error |
| `request_approval <tool>` | each approval request | `gen_ai.tool.name`, `gen_ai.tool.call.id`; after: `agent.approval.approvers` |

Every span carries `agent.run.id`. Model and tool attributes follow the
OpenTelemetry GenAI conventions so standard GenAI dashboards pick them up.

Errors: a model API error is recorded as a result with status `ERROR`, and
the model span is marked as an error with `error.type`; an exception in a
handler is recorded on the action span and marks it as an error; a `Failed`
end marks the run span.
A handler that left no result raises `AgentError`, which marks the action span like any other exception.

## Metrics

No metric carries the run id: one series per run would be unbounded. Spans
and logs carry it.

| Metric | Type | Attributes | Recorded in |
|---|---|---|---|
| `gen_ai.client.token.usage` | histogram | `gen_ai.request.model`, `gen_ai.token.type` (input/output), finish reason | `Driver.execute` |
| `gen_ai.client.operation.duration` | histogram (s) | model, finish reason, `error.type` | `Driver.execute` |
| `agent.tool.duration` | histogram (s) | `gen_ai.tool.name`, `error.type` (`tool_error`, or the exception class) | `Driver.execute` |
| `agent.runs` | counter | `agent.run.state`, `agent.run.budget_kind` | end of each run segment |
| `agent.run.turns` | histogram | `agent.run.state` | end of each run segment |
| `agent.approval.decisions` | counter | `agent.approval.decision` (granted/denied) | `ApprovalService.approve_action` |
| `agent.approval.wait_time` | histogram (s) | `agent.approval.decision` | `ApprovalService.approve_action`, from the log-line timestamps |
| `agent.derive.duration` | histogram (s) | — | `Agent.derive` |
| `agent.log.events` | histogram | — | `Agent.derive`: events replayed, shows what full replay costs |
| `agent.worker.resumed` | counter | — | worker pass |
| `agent.worker.lock_busy` | counter | — | worker pass (runs skipped: another process holds the run's lease) |

`error.type` on model calls is the error type recorded with the failed result
(e.g. `ApiError`, or `ApiTransientError` when retries ran out).

## Logging

Loggers are `agents.<module>`. Every record emitted from the library carries
`agent_run_id`, read from a context variable set while a run is active, so no
call site passes it.

| Level | What |
|---|---|
| INFO | run started / resumed; run ended (Done, Refused) or suspended; approval granted / denied / ignored; worker resuming a run |
| DEBUG | each action started and finished; derived state each step; tracebacks of tool errors; content, when captured |
| WARNING | tool returned an error; tool result not JSON; retries; run ended on a budget |
| ERROR | model call failed (with traceback); run ended Failed |

## Log-line timestamps

The event repository stamps every line it appends with `seq` (0, 1, 2, …
within the run) and `at` (UTC, milliseconds, ISO 8601), under an exclusive
file lock so two writers to the same run cannot take the same `seq`:

```json
{"seq": 7, "at": "2026-11-10T10:42:13.120+00:00", "name": "ToolCallFinished", "content": {...}}
```

- Stamps are on the line, not the event: events, their equality and `derive`
  are unchanged. `restore` returns events; `restore_entries` returns
  `LoggedEvent(seq, at, event)`; `RunRecord.entries` holds the same beside
  `RunRecord.log`.
- `at` is when the line was written. A fact that arrives late with its own
  time would carry that time as a field of its event.
- `derive` never reads `seq` or `at`; time-based behaviour is written as its
  own fact (e.g. `WaitExpired`, written by the worker, which reads `at`).
- Lines written before stamping read back with `seq` and `at` as None.
- Each process uses its own clock: `seq` orders, `at` measures.

## Runs that stop and resume

A run that waits for approval and is resumed later, possibly by the worker in
another process, gets one `agent.run` span per segment, each its own trace.
Find all segments of a run by `agent.run.id`. Keeping them in one trace would
mean storing trace context in the log; that is a state of the telemetry, not
a fact of the run, so it stays out (docs/state_machine.md, rule 6).

## Measured (30 Nov)

**What the runtime costs.** Measured in the eval harness with telemetry on: one QA
run on `gpt-5.6-luna` (51 questions), where the runtime's own time, a run's span minus
its model, tool and approval spans, was 6.1 ms per run at the median and 17.0 ms at
worst, 0.10% of a 5.55 s run; `derive` averaged 0.103 ms on logs of 1 to 41 events.
Measured on macOS, where `fsync` is not Linux's durable one, so not portable. How the
harness installs the SDK, the full table and the files: [agent-evals](https://github.com/tramm/agent-evals), `docs/telemetry_in_the_evals.md`.

**When the runtime's bookkeeping stops being cheap.** The threshold: the
runtime's own work per step under 1% of a median model call, about 13 ms on Luna
(about 1.3 s per call). A step is one `derive` (replay the whole log) and two
appends (the action's Started and Finished facts). An append is not constant:
`FileEventRepository._append` re-reads the whole file to count its lines for
`seq`, then writes and fsyncs. `scripts/bench_derive.py` times each on logs of
whole turns (a model call asking for one tool, then that tool call, with a 2 KB
result):

| Events | Turns | `derive` | append | per step | `restore` |
|---|---|---|---|---|---|
| 9 | 2 | 0.005 ms | 0.079 ms | 0.162 ms | 0.263 ms |
| 997 | 249 | 0.380 ms | 0.401 ms | 1.183 ms | 3.382 ms |
| 9,997 | 2,499 | 3.970 ms | 2.518 ms | 9.005 ms | 47.335 ms |
| 19,997 | 4,999 | 8.043 ms | 5.001 ms | 18.046 ms | 106.328 ms |
| 39,997 | 9,999 | 16.227 ms | 10.178 ms | 36.583 ms | 214.108 ms |

Both grow linearly, and the appends cost about as much as the replay. Per step
reaches 13 ms at about 14,400 events (about 3,600 turns): some 350 times the
longest QA run measured in the harness. (The replay alone would reach it at about 33,000 events;
that earlier figure left the appends out.) `restore`, which a resume pays once,
is several times a step. Full table: `docs/telemetry/bench_derive_2026-11-30.md`.

Neither cost is what limits a run's length. A run of thousands of turns
overflows the model's context window long before its bookkeeping matters, and
this runtime does no context management (`docs/parked.md`). Reading only the
last line for `seq`, instead of counting every line, is parked with the trigger
"the per-step total passes the threshold".

**What a killed process leaves.** The `agent.run` span of a segment killed by
`SIGKILL` is never exported: it ends only when the segment ends. With the
batching processor nothing of the killed segment
survives; with one that exports each span as it ends, the child spans that had
finished survive and the one in flight does not. The resumed segment is a new
trace. The run's log, not its telemetry, records what happened
(measured with the harness's fault scripts: [agent-evals](https://github.com/tramm/agent-evals), `scripts/faults/killed_telemetry.sh`, [agent-evals](https://github.com/tramm/agent-evals), `docs/telemetry/killed_process_2026-11-30.txt`).

## Decisions taken

Made with the plan's suggested defaults; revisit if they do not fit:

- **Content capture** is off by default, opt-in with
  `telemetry.configure(capture_content=True)` (process-wide, not in
  `AgentConfig`, so it does not change the config hash that resume checks).
- **Worker and API**: metrics and logs only (approval decisions and wait
  time, worker resumes and lock contention); no spans for worker passes or
  approval answers (`POST /runs/{id}/approvals`) yet.
- **Log format** is the application's; the setup above shows a plain format
  with `RunIdFilter`.

## Still to do

- [ ] Spans for worker passes and approval answers (`POST /runs/{id}/approvals`).
- [ ] Metric exemplars linking metric points to traces (SDK-side setting).
- [x] Concurrent writers (docs/state_machine.md, section 9): appends that decide on a read are conditional on the
  `seq` read (`AppendConflict`); `agent.worker.lock_busy` now counts runs a
  worker skipped because another process holds the run's lease.
