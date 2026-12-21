# tether

An agent runtime built as an event-sourced state machine. Every run is an
append-only log of facts, and the run's state is always derived from that log, so a
run can stop, wait for a person, be inspected, cancelled, or resumed later by another
process.

This is a personal project, built to learn what an agent runtime decides on a
developer's behalf before adopting one. It is not a maintained product: there are no
releases, and interfaces change without notice.

## The loop

In outline (the real code is `Agent.derive`, `Agent.step` and the driver in
`src/tether/agent.py`):

```python
while True:
    facts = repo.restore(run_id)          # the run's log, nothing else
    state = derive(facts)                 # pure: where the run is
    if state is final or waiting:         # done, failed, or a person must act
        return state
    for action in step(state):            # the next model call, tool call or approval request
        repo.append(run_id, started(action), seq)    # compare-and-append: one writer wins
        repo.append(run_id, finished(execute(action)), seq + 1)
```

A fact is written before a tool starts. So after a crash the log says whether the
process died before the tool, or during it. Before it, the tool runs. During it, a
non-idempotent tool waits for a person to say what happened.

## What it does

| Capability | What it does | Design |
|---|---|---|
| Models | Bedrock Converse, OpenAI Responses and Chat Completions, and Anthropic Messages behind one `Model` interface (render, send, parse); transient errors retried; a forced tool choice is sent unforced to models that reject it, and the log says so | [decisions](docs/decisions.md), [Anthropic adapter](docs/anthropic_adapter.md) |
| Tools | Typed Python functions (`@add_tool`) with argument validation; tool errors go back to the model as data | [state machine](docs/state_machine.md) §11.4 |
| Typed results | A terminal tool (`submit_result`) with a pydantic payload ends the run: `completed`, `cannot_complete` or `needs_input`; with a terminal tool, a text reply is a failure (the text kept) | §7 |
| Budgets | Input and output token budgets, a minimum viable call, a turn cap; the last turn asks for the terminal tool | §6 |
| Resumable runs | One JSONL log per run; any run resumes from its log; interrupted steps are redone only if safe | §8, §9 |
| Approvals | Tools that need an approver's yes before they run; a denial goes back to the model | §10.1 |
| Asking the user | Opt-in `ask_user` tool and `external` tools: the run waits until a person answers | §10.2 |
| Interrupted tools | A non-idempotent tool cut off mid-call waits for a person to say what happened: its result (`is_error` if it failed), or "it did not run, run it now", which reruns the same approved call | §10.3 |
| Cancel and expiry | Cancel any run; requests nobody answers expire after the app's limits | §10.4, §10.5 |
| Applications | Named agents in an `AgentApp`; a worker and an HTTP API (with an approvals page) take that one object | §11.6–§11.9 |
| Concurrency | Compare-and-append and a lease per run: answers, cancels, expiries and workers never contradict each other | §9 |
| Telemetry | OpenTelemetry spans and metrics (`gen_ai.*`, `agent.*`), timestamped log lines, standard logging | [telemetry](docs/telemetry.md) |

## An approval and a resume

A tool that sends something needs a person's yes. The run stops at the request, the
answer is written to the run's log, and any process can resume the run from there.

```python
from tether import Agent, AgentApp, AgentConfig, AgentOutcome, ClientConfig, OpenAIProvider, ResponsesModel, ToolRegistry, add_tool
from tether.approval_service import ApprovalService, ApproveAction
from tether.approvals import Person
from tether.event_repo import FileEventRepository
from tether.tool_registry import DefaultToolset

@add_tool
def send_notice(to: str, text: str) -> str:
    """Send a notice to a customer."""
    return f"sent to {to}"

toolset = DefaultToolset(approvers=[Person("ram")])
toolset.add_tool(send_notice, approval_required=True)
registry = ToolRegistry()
registry.add_toolset(toolset)

repo = FileEventRepository("./runs")
model_config = ClientConfig(model="gpt-5.6")
config = AgentConfig(max_turns=3, input_token_budget=20_000, output_token_budget=2_000)
agent = Agent(ResponsesModel(model_config, OpenAIProvider(model_config)), registry, config, name="notices")
app = AgentApp([agent], repo)

response = app.execute("notices", goal="Tell ACME their order shipped.")
assert response.outcome == AgentOutcome.WAITING      # the log ends with the approval request
print(response.waiting)                              # the call to answer: send_notice, and its id

# Later, in any process: a person approves, and the run resumes from its log.
ApprovalService(repo).approve_action(ApproveAction(
    "ok", approved=True, id=response.id, approver="ram",
    tool_call_id=response.waiting.tool_call_id,
))
final = app.resume(response.id)                      # the notice is sent once; the model finishes
print(final.outcome, final.raw)                      # COMPLETED, the terminal tool's payload
```

The same steps run offline in the test suite with a scripted model
(`tests/state_machine/test_approval.py`). In an application, the HTTP API's approvals
page records the answer, and the worker resumes the run.

## Quickstart

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run pytest -m "not slow"          # offline; no network, no sleeps
```

Credentials, for the examples and the live tests:
- **OpenAI models:** `OPENAI_API_KEY`.
- **Anthropic models:** `ANTHROPIC_API_KEY`.
- **Bedrock:** standard AWS credentials; the region comes from `ClientConfig` (default `ap-south-1`).

**Run an example** (on OpenAI):

```sh
uv run python -m examples.horoscope.main
uv run python -m examples.reminders.main
```

**Serve the HTTP API and the approvals page:**

```sh
APPROVER_TOKENS="ram:<token>" uv run uvicorn main:api --factory
# http://127.0.0.1:8000/ui/approvals
```

**Run the worker**, which resumes answered, cancelled and expired runs:

```sh
uv run python -m tether.event_worker examples.horoscope.main:build_app
```

Run logs go to `./runs/` (git-ignored); finished runs move to `./runs/done/`.

**Other checks:**

```sh
uv run pytest tests/e2e -k CONVERSE                    # live, on Bedrock (marked slow)
uv run pyright src                                     # 8 errors, all "not accessed" on FastAPI route handlers
PYTHONPATH=src:tests uv run python scripts/bench_derive.py   # derive and append time against log length
```

## Layout

```
src/tether/            the library
  agent.py             Agent: derive, step, the loop, Driver
  state.py events.py   states; facts (events) and actions
  _handlers.py         model, tool and approval handlers
  event_repo.py        run logs (JSONL), compare-and-append, leases
  app.py               AgentApp, WaitLimits, run status
  approval_service.py  approval requests and answers
  event_worker.py      the worker
  api/                 HTTP API and approvals page
  tool_registry.py     tools, toolsets, terminal and input tools
  anthropic/ converse/ openai/    model adapters
  telemetry.py         OpenTelemetry spans, metrics, logging
examples/              horoscope, reminders (not part of the installed package)
tests/                 state_machine/, agent/, unit/, e2e/ (live)
main.py                API factory for the horoscope example (uvicorn main:api --factory)
```

## Documentation

| Doc | What it is |
|---|---|
| [state_machine.md](docs/state_machine.md) | The design as built: facts, states, transitions, components, failure handling, examples |
| [decisions.md](docs/decisions.md) | Every design decision, with its reasons and what would make us revisit it |
| [telemetry.md](docs/telemetry.md) | Spans, metrics, logging, log-line timestamps, and what the bookkeeping costs |
| [anthropic_adapter.md](docs/anthropic_adapter.md) | The Anthropic Messages adapter: rendering, stop reasons, usage, errors |
| [anthropic_probe_2026-11-30.md](docs/anthropic_probe_2026-11-30.md) | What Claude Haiku 5.5 and Sonnet 5.5 accept, checked live |
| [design.md](docs/design.md) | Coding rules |
| [parked.md](docs/parked.md) | Open items: features not built, cleanup, ideas |

## What is not built

Tool run context, retrying failed runs, notifying approvers, MCP tools, a database
repository, context management for long runs. See [parked](docs/parked.md).

## Evidence

What this runtime does under the same workload as two other runtimes, and when a run
is killed mid-tool, is measured in a separate eval harness: [agent-evals](https://github.com/tramm/agent-evals).

## Licence

MIT; see [LICENSE](LICENSE).
