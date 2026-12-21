# Agent loop as a state machine

_Design of the loop as built, on `main` after PR #3 (2026-11-11). Open items
and ideas are in `docs/parked.md`; each design decision is recorded with its
reasons and "revisit when" in `docs/decisions.md` (summarised in section 13);
telemetry is in `docs/telemetry.md`._

## 1. Purpose, goals, non-goals

The first loop decided the next step implicitly and executed it in the same
place, so every new branch (approval, retry, resume) added complexity to one
function. The state machine separates working out where a run is from doing
the next thing, and records every step as a fact, so a run can stop, be
inspected, answered, cancelled and continued later, by another process.

Goals
1. Decouple deciding the run's state from executing a step.
2. Tool execution with an approval workflow.
3. Idempotent tools can be retried; a non-idempotent tool interrupted mid-run
   is not re-run blindly: the run waits for a person to say what happened.
4. Record, suspend and resume a run.
5. People in the loop: approve, answer, cancel; requests nobody answers expire.

Non-goals
1. Async execution or an async loop.
2. Custom (user-defined) events.
3. Concurrent tool execution.

## 2. The loop and its rules

```
loop until a terminal state:
    derive(log) -> state          # replay the whole log
    step(state) -> [action]       # dumb mapping, no decisions
    execute(action)               # appends <X>Started, does the work, appends <X>Finished
```

Rules
1. **The log is the source of truth.** Nothing about the run is kept between
   iterations; `derive` rebuilds everything from the log each time.
2. **Context is derived, never stored.** The conversation sent to the model is
   rebuilt from the facts on every iteration; the log records what each
   model call was made with, not a copy of its messages.
3. **Actions are fine-grained**: one model call, one tool call or one approval
   request per action.
4. **Tools run strictly in the order the model returned them**, one per
   action. A call that needs approval blocks every call after it until it
   finishes.
5. **`step` makes no decisions.** Every branch lives in `derive`, budgets and
   the last turn included.
6. **The log holds facts, never states.** Events record what happened (a call
   started, a call failed, an approval was granted, a person cancelled); no
   event records an outcome such as `Done` or `Failed`. Every state, final ones
   included, is derived, so a change to the rules in `derive` applies to old
   logs too.
7. **`derive` never reads the clock.** Time-based behaviour (expiry) is
   written as its own fact by the worker, which does read the clock.

## 3. Vocabulary

An **event** (fact) is something that happened (`ToolCallFinished`); an
**action** is an order (`CallModel`); a **state** is a condition of the run,
derived from the facts. States that act next end in `Pending`; states waiting
on a person start with `Awaiting`. The successful final state is `Done`.

### 3.1 Facts (events, `src/tether/events.py`)

Pydantic models discriminated on `event_name`, so a log line validates back
into its class. Grouped by who writes them.

| Fact | Fields | Written by | Means |
|---|---|---|---|
| `RunStarted` | `goal`, `system_prompt`, `config_hash`, `registry_hash`, `agent_name` | `Agent.execute` | a run began, under this agent and these hashes |
| `ModelCallStarted` | `context_hash`, `message_count`, `tools`, `forced_tool`, `max_tokens`, `notice` | the `Driver`, before a model call | a model call was sent, with these settings |
| `ModelCallFinished` | `response: Result` | the `Driver`, after it | the model answered; or, with status `ERROR`, the call failed after retries |
| `ToolCallStarted` | `tool_call` | the `Driver` | a tool began running |
| `ToolCallFinished` | `result: ToolResult`, `is_terminal` | the `Driver` | a tool finished (an error result if it raised) |
| `ApprovalRequestStarted` | `tool_call` | the `Driver` | approvers are being asked |
| `ApprovalRequestFinished` | `tool_call`, `approvers` | the `Driver` | these approvers were asked |
| `ApprovalGranted` | `tool_call`, `approvers`, `comment` | `ApprovalService` (HTTP) | an approver on the request said yes |
| `ApprovalDenied` | `tool_call`, `approvers`, `comment` | `ApprovalService` (HTTP); the `Driver` when a request finds no approvers | the call may not run |
| `OutcomeResolved` | `tool_result`, `approver` | `AgentApp.provide_tool_result` (HTTP) | a person supplied a call's result: an answer to an external tool, or what an interrupted tool did |
| `ToolCallNotRun` | `tool_call`, `stated_by`, `comment` | `AgentApp.resolve_not_run` (HTTP) | a person stated an interrupted call did not act; it runs again, still approved (10.3.1) |
| `RunCancelled` | `by`, `reason` | `AgentApp.cancel` (HTTP) | a person asked the run to stop |
| `WaitExpired` | `tool_call`, `waited_for`, `limit_seconds` | the worker (`AgentApp.expire_waiting`) | nobody answered a request within the app's limit |
| `Failure` | `error` | nothing (legacy) | older logs only; ignored |

### 3.2 States (`src/tether/state.py`)

| State | Kind | Means | Next |
|---|---|---|---|
| `ModelCallPending(context, tool_choice, notice)` | active | the model is to be called with this context | `CallModel` |
| `ToolCallPending(calls)` | active | this tool call is to run | `RunTool` |
| `ApprovalPending(tool_call)` | active | approvers are to be asked about this call | `RequestApproval` |
| `AwaitingApproval(tool_call)` | suspended | waiting for an approver's answer | returns `WAITING` (approval) |
| `AwaitingInput(tool_call)` | suspended | waiting for a person to supply an external tool's result | returns `WAITING` (input) |
| `AwaitingResolution(tool_call)` | suspended | waiting for a person to say what an interrupted non-idempotent tool did | returns `WAITING` (resolution) |
| `Done(raw)` | final | finished with an answer | returns `COMPLETED` |
| `Failed(reason, error_info)` | final | could not finish | returns `FAILED` |
| `Refused(reason)` | final | the model refused | returns `REFUSED` |
| `BudgetExceeded(reason, kind)` | final | a budget was spent before the next model call | returns `TOKEN_`/`TURN_BUDGET_EXCEEDED` |
| `InputNeeded(question)` | final | the terminal tool said it needs input (agents without an input tool) | returns `INPUT_NEEDED` |
| `Cancelled(by, reason)` | final | a person cancelled | returns `CANCELLED` |

Aliases: `Final` = the final states (nothing resumes them); `Suspended` = the
three `Awaiting` states; `Terminal = Final | Suspended` is where the loop
returns.

### 3.3 Actions (`src/tether/events.py`)

| Action | Produced from | Handler | Facts |
|---|---|---|---|
| `CallModelAction(request, model)` | `ModelCallPending` (one) | `ModelHandler` | `ModelCallStarted` → `ModelCallFinished` |
| `RunToolAction(tool_call, registry, terminal_tool)` | `ToolCallPending` (one per call) | `ToolHandler` | `ToolCallStarted` → `ToolCallFinished` |
| `RequestApprovalAction(tool_call, registry)` | `ApprovalPending` (one) | `RequestApprovalHandler` | `ApprovalRequestStarted` → `ApprovalRequestFinished`, or `ApprovalDenied` when there are no approvers |

Terminal states produce no action: the loop returns.

### 3.4 Outcomes (`src/tether/types.py`)

`Agent.get_agent_response(state, id)` turns a terminal state into
`AgentResponse(raw, outcome, error_info, id, waiting)`:

| State | `outcome` | `raw` | Other fields |
|---|---|---|---|
| `Done` | `COMPLETED` | text, or the terminal tool's payload | |
| `Failed` | `FAILED` | the reason | `error_info` for model API errors (`error_type`, `code`, `retryable`, `response`) and expired resolutions |
| `Refused` | `REFUSED` | the reason | |
| `BudgetExceeded` | `TOKEN_BUDGET_EXCEEDED` or `TURN_BUDGET_EXCEEDED` | the reason | |
| `InputNeeded` | `INPUT_NEEDED` | the question | |
| `Cancelled` | `CANCELLED` | the reason | `error_info = {"cancelled_by": …}` |
| `Awaiting…` | `WAITING` | the question (input), else `""` | `waiting = Waiting(kind, tool_call_id, tool_name)`, `kind` ∈ `approval`, `input`, `resolution` |

`STALLED` is defined but nothing produces it.

## 4. Run state transitions

The run moves between states only when a fact is appended (or, for budgets,
when `derive` reaches the next model call). "Next" below means: the state of
the next pending tool call (section 5.2), or after the last one the next model
call, which is `ModelCallPending`, or `BudgetExceeded` if a budget is spent.

```mermaid
stateDiagram-v2
    [*] --> ModelCallPending: RunStarted
    ModelCallPending --> ToolCallPending: ModelCallFinished (tool calls)
    ModelCallPending --> ApprovalPending: ModelCallFinished (call needs approval)
    ModelCallPending --> AwaitingInput: ModelCallFinished (external tool)
    ModelCallPending --> Done: ModelCallFinished (DONE)
    ModelCallPending --> Failed: ModelCallFinished (ERROR, EMPTY, …)
    ModelCallPending --> Refused: ModelCallFinished (REFUSAL)
    ModelCallPending --> BudgetExceeded: budget spent
    ToolCallPending --> ModelCallPending: ToolCallFinished (last call)
    ToolCallPending --> Done: ToolCallFinished (terminal, completed)
    ToolCallPending --> Failed: ToolCallFinished (terminal, cannot_complete)
    ToolCallPending --> InputNeeded: ToolCallFinished (terminal, needs_input)
    ToolCallPending --> AwaitingResolution: ToolCallStarted, never finished (not idempotent)
    ApprovalPending --> AwaitingApproval: ApprovalRequestFinished
    AwaitingApproval --> ToolCallPending: ApprovalGranted
    AwaitingApproval --> ModelCallPending: ApprovalDenied / WaitExpired
    AwaitingInput --> ModelCallPending: OutcomeResolved / WaitExpired
    AwaitingResolution --> ModelCallPending: OutcomeResolved
    AwaitingResolution --> ToolCallPending: ToolCallNotRun
    AwaitingResolution --> Failed: WaitExpired
    ModelCallPending --> Cancelled: RunCancelled
    AwaitingApproval --> Cancelled: RunCancelled
    AwaitingInput --> Cancelled: RunCancelled
    AwaitingResolution --> Cancelled: RunCancelled
```

(The diagram shows the common paths; arrows to `ModelCallPending` go to
"next" when more calls are pending, and `RunCancelled` ends every non-final
state.)

| From | Fact appended | Written by | To |
|---|---|---|---|
| — | `RunStarted` | `Agent.execute` | `ModelCallPending` |
| `ModelCallPending` | `ModelCallStarted` | `Driver` | `ModelCallPending` (call in flight; made again if the process stops here) |
| `ModelCallPending` | `ModelCallFinished`, tool calls | `Driver` | the first call's state: `ToolCallPending`, `ApprovalPending` or `AwaitingInput`; `Failed` if the terminal tool is called alongside other calls |
| `ModelCallPending` | `ModelCallFinished`, `DONE` | `Driver` | `Done(text)` with no terminal tool; with one, `Failed("replied with text instead of calling …", {"text": …})` |
| `ModelCallPending` | `ModelCallFinished`, `REFUSAL` | `Driver` | `Refused` |
| `ModelCallPending` | `ModelCallFinished`, `ERROR` / `FILTERED` / `TRUNCATED` / `EMPTY` / no calls | `Driver` | `Failed` |
| `ModelCallPending` | — (a budget is spent; no fact) | — | `BudgetExceeded` |
| `ToolCallPending` | `ToolCallStarted` | `Driver` | `ToolCallPending` if the tool is idempotent (run again if interrupted), else `AwaitingResolution` if interrupted |
| `ToolCallPending` | `ToolCallFinished`, ordinary tool | `Driver` | next |
| `ToolCallPending` | `ToolCallFinished`, terminal, valid envelope | `Driver` | `Done(payload)` / `Failed(reason)` / `InputNeeded(reason)` by `outcome` |
| `ToolCallPending` | `ToolCallFinished`, terminal, invalid arguments | `Driver` | next (the model sees the error) |
| `ApprovalPending` | `ApprovalRequestStarted` | `Driver` | `ApprovalPending` (asked again if the process stops here) |
| `ApprovalPending` | `ApprovalRequestFinished` | `Driver` | `AwaitingApproval` |
| `ApprovalPending` | `ApprovalDenied` (no approvers) | `Driver` | next (error result) |
| `AwaitingApproval` | `ApprovalGranted` | API | `ToolCallPending` (the call stays approved if interrupted later) |
| `AwaitingApproval` | `ApprovalDenied` | API | next (error result "Approval denied by …") |
| `AwaitingApproval` | `WaitExpired(approval)` | worker | next (error result "No approval within …") |
| `AwaitingInput` | `OutcomeResolved` | API | next (the answer is the call's result) |
| `AwaitingInput` | `WaitExpired(input)` | worker | next (error result "No answer within …") |
| `AwaitingResolution` | `OutcomeResolved` | API | next (the supplied result; the tool is not run again) |
| `AwaitingResolution` | `ToolCallNotRun` | API | `ToolCallPending` (the same call runs again; no new approval) |
| `AwaitingResolution` | `WaitExpired(resolution)` | worker | `Failed` |
| any non-final state | `RunCancelled` | API | `Cancelled` |
| any final state | anything | — | unchanged: a cancel is refused, an answer is refused, a resume appends nothing |

### 4.1 State to action (`step`)

| State | Actions | Notes |
|---|---|---|
| `ModelCallPending(context, tool_choice, notice)` | one `CallModelAction` | request = context (+ the notice as a user message, on a copy), all registry tools, `max_output_tokens_per_call`, `tool_choice` |
| `ToolCallPending(calls)` | one `RunToolAction` per call | `derive` gives one call at a time |
| `ApprovalPending(tool_call)` | one `RequestApprovalAction` | |
| terminal | none | the loop returns |

## 5. Deriving the state

`derive(run)` runs in two passes: `accumulate_log` replays every fact into a
`RunContext`, then `_derive` picks the state from it.

### 5.1 Pass 1: what each fact contributes

`RunContext` holds `context`, `usage`, `calls` (finished model calls),
`pending_tool_calls` (the latest response's calls, each with a status and an
`approved` flag), `status` (the latest stop reason), `result_txt`, and the
facts that end a run: `cancelled`, `unresolved` (an expired resolution) and
`error_info` (a failed model call's details).

| Fact | Effect on `RunContext` |
|---|---|
| `RunStarted` | one system message (system prompt, then the input-tool and terminal-tool instructions), then the goal as a user message |
| `ModelCallStarted` | `status = None` (a model call is in flight) |
| `ModelCallFinished` | append `AssistantTurn(output)` (not for a failed call); `calls += 1`; add usage; `result_txt` = text or stop detail; `pending_tool_calls` = the response's calls, all `new`; `status` = stop reason; for an API error keep its details as `error_info` |
| `ToolCallStarted` | that call → `started` |
| `ToolCallFinished` | append the result to the trailing `ToolResults` (or start one); that call → `finished`; a terminal result is validated back into the terminal envelope (it reads back as a dict) |
| `ApprovalRequestStarted` | that call → `approval_request_started` |
| `ApprovalRequestFinished` | that call → `approval_requested` |
| `ApprovalGranted` | that call → `approval_granted`, `approved = True` (survives a later `ToolCallStarted`) |
| `ApprovalDenied` | error result "Approval denied by <approvers>: <comment>" into the context like a tool result; that call → `finished` |
| `OutcomeResolved` | the supplied result into the context like a tool result; that call → `finished` |
| `ToolCallNotRun` | that call → `new`; `approved` unchanged |
| `RunCancelled` | `cancelled` = the first one; later ones change nothing |
| `WaitExpired`, approval or input | error result ("No approval within 1h: the approval request expired", "No answer within …: the question expired"); that call → `finished` |
| `WaitExpired`, resolution | `unresolved` = it |
| `Failure` | nothing |

### 5.2 Pass 2: choosing the state

Rules in order; the first that applies wins.

1. `cancelled` → `Cancelled(by, reason)`.
2. `unresolved` → `Failed("tool call X was interrupted and not resolved
   within …")`.
3. `status is None` (no model call yet, or one in flight when the process
   stopped) → the next model call (section 6).
4. Pending tool calls: a terminal-tool call alongside other calls →
   `Failed`, before any of them runs. Otherwise walk the calls in order:

   | Pending call | State |
   |---|---|
   | `new` or `started`, external tool | `AwaitingInput(call)` (never run by the agent) |
   | `new` or `started`, needs approval, not `approved` | `ApprovalPending(call)` |
   | `new` | `ToolCallPending([call])` |
   | `started`, idempotent | `ToolCallPending([call])` (run again) |
   | `started`, not idempotent | `AwaitingResolution(call)` |
   | `approval_request_started` | `ApprovalPending(call)` (ask again) |
   | `approval_requested` | `AwaitingApproval(call)` |
   | `approval_granted` | `ToolCallPending([call])` |
   | `finished`, terminal, valid envelope | `completed` → `Done(payload)`; `cannot_complete` → `Failed(reason)`; `needs_input` → `InputNeeded(reason)` |
   | `finished`, anything else | the next call; after the last one, the next model call |

   Tools outside a toolset count as idempotent and never need approval.

5. No tool calls: by stop reason —

   | Stop reason | State |
   |---|---|
   | `DONE` | `Done(result_txt)` |
   | `REFUSAL` | `Refused` |
   | `ERROR` | `Failed(result_txt, error_info)` |
   | `FILTERED`, `TRUNCATED` | `Failed(result_txt)` |
   | `EMPTY` | `Failed("Empty Response")` |
   | `TOOL_CALLS` with no calls | `Failed("Empty Tool Calls from Model")` |

### 5.3 Tool-call lifecycle

The status of one pending call, as facts arrive.

```mermaid
stateDiagram-v2
    [*] --> new: ModelCallFinished
    new --> started: ToolCallStarted
    new --> approval_request_started: ApprovalRequestStarted
    new --> finished: OutcomeResolved / WaitExpired (external tool)
    approval_request_started --> approval_requested: ApprovalRequestFinished
    approval_request_started --> finished: ApprovalDenied (no approvers)
    approval_requested --> approval_granted: ApprovalGranted
    approval_requested --> finished: ApprovalDenied / WaitExpired (error result)
    approval_granted --> started: ToolCallStarted
    started --> finished: ToolCallFinished
    started --> finished: OutcomeResolved (resolution)
    started --> new: ToolCallNotRun (approved kept)
    finished --> [*]
```

## 6. Budgets and the last turn

Budgets are checked only when the next step would be a model call
(`Agent._next_model_call`), using usage and calls replayed from the log, so
pending tool calls (the terminal tool included) and approval requests always
go ahead. In order, each giving `BudgetExceeded(kind)` instead of the call:

| Check | `kind` |
|---|---|
| input tokens used > `input_token_budget` | `INPUT_TOKENS` |
| output tokens used > `output_token_budget` | `OUTPUT_TOKENS` |
| remaining output tokens < `min_viable_call` | `MINIMUM_VIABLE_TOKENS` |
| finished model calls ≥ `max_turns` | `TURNS` |

**Last turn.** With a terminal tool configured and one model call left,
`derive` returns `ModelCallPending(context, Named(terminal), notice)`. The
decision is data: `step` adds the notice as a user message to a copy of the
context for that request only. Otherwise the choice is `AUTO`, no notice.

### 6.1 The last turn when the terminal call is only requested (30 Nov)

On a model that rejects a forced tool choice, the Anthropic adapter sends
`auto` for `Named(terminal)` and the notice is still sent
(`docs/anthropic_adapter.md`). With forcing, the last reply had one outcome; now
it has four. Traced through `derive`, with a terminal tool and `max_turns=2`,
after one turn that called `add_tool` (`tests/state_machine/test_derive.py`,
"the last turn when the terminal call is requested"):

| Last reply | Log after the reply | Derived state | Run outcome |
|---|---|---|---|
| The terminal tool call | `ModelCallFinished(TOOL_CALLS: submit_result)`, its `ToolCallFinished` | `Done(payload)` | COMPLETED with the typed answer, as under forcing |
| Plain text, no tool call | `ModelCallFinished(DONE, text)` | `Failed("replied with text instead of calling `submit_result`", {"text": …})` | FAILED, the text kept |
| A different tool call | `ModelCallFinished(TOOL_CALLS: add_tool)` | `ToolCallPending([add_tool])`: the tool runs; then `BudgetExceeded(TURNS)` | BUDGET_EXCEEDED, "Number of turns in the loop - 2 exhausted" |
| Empty | `ModelCallFinished(EMPTY)` | `Failed("Empty Response")` | FAILED |

No row loops.

**Row 2 (text) was a bug, fixed 30 Nov, on every turn.**
- **Before the fix:** a text reply with a terminal tool configured derived `Done(raw=<the text>)`. The run reported COMPLETED although the terminal tool was never called, and `raw` was a string where callers expect the typed payload.
- **The eval harness showed the cost.** The real `ask()`, given a scripted text reply on its first turn, raised `ValidationError` on that string, which would lose the trial and end a full run.
- **Not only on the last turn:** the same branch applied on every turn. It came from a fallback written down at the start ("models forget"), and a recorded Nova run did end in text. The OpenAI models never did.
- **Now:** with a terminal tool, a text reply is `Failed`, the text kept in `error_info`, on any turn. With `terminal_tool=None` a text reply is still how a run completes (`docs/decisions.md`, "Terminal tool (submit_result) for run completion").

**Row 3 (another tool):** accurate, no change proposed. The tool runs although no model call will read its result, because tool calls go ahead whatever the budgets. The run then stops on its turn limit, which is true. An approval-gated or non-idempotent tool would still ask for approval or run on the last turn; under forcing it could not be called there. That is rare: no QA run has reached its last turn (0 of 51 on Luna). Noted rather than changed.

## 7. Ending a run: the terminal tool and asking the user

**Terminal tool.** `TerminalToolConfig(name="submit_result", description,
payload=FinalAnswer, …)` (the default on `AgentConfig`) registers a tool whose
arguments are an envelope: `outcome` (`completed`, `cannot_complete`,
`needs_input`), `payload` (the typed answer) and `reason` (required unless
`completed`). Its instruction goes last in the system prompt.
`allow_cannot_complete=False` leaves `cannot_complete` out (and from the
default last-turn notice), for tasks whose payload can always express the
answer, such as a "not found" kind. `allow_needs_input=False` leaves
`needs_input` out as well, even for an agent without an input tool; with both
off, the run ends with an answer or on a limit, never by the model giving up.
(Leaving out only `cannot_complete` is not enough: on the QA suite the model
then gave up through `needs_input`.)

**Asking the user.** `AgentConfig(input_tool=InputToolConfig())` registers the
built-in `ask_user(question)` tool and adds its instruction to the system
prompt. A toolset can mark any tool `external=True` (not together with
`approval_required`). External tools are never run by the agent; the run
waits in `AwaitingInput` until a person supplies the result. The terminal
tool offers `needs_input` only when the agent has no input tool (then the run
ends as `INPUT_NEEDED`); with one, there is one way to ask, through
`ask_user`, and on the forced last turn the model can only finish or give up.

## 8. Persistence

- **Run id**: `1.0_<uuid4>`; `1.0` is the log format version.
- **Line format**: one JSONL file per run; each line is `{"seq", "at", "name":
  <event class>, "content": <event JSON>}`. `seq` and `at` are stamped by the
  repository under the file's lock (docs/telemetry.md, "Log-line
  timestamps"); `derive` never reads them. Every append is flushed and
  `fsync`ed.
- **Restore**: a missing run raises `RepositoryError`; a last line without a
  newline or a line that is not JSON raises `RepositoryError("Corrupt run
  log")`.
- **Filing**: a run that reaches a final state is moved to `done/` by the
  agent (through `execute`, `resume` or the worker); a waiting run stays.
  Reads try the run folder, then `done/`, opening rather than checking first.
- **What a model call was sent**: `ModelCallStarted` holds the settings and a
  sha256 `context_hash` of the messages sent (notice included). The messages
  are rebuilt by deriving the log before the call (`messages_sent`) and
  checked against the hash. Older logs with copied `messages` still read.

## 9. Starting, resuming and concurrency

- **Start**: `Agent.execute(goal, system_prompt)` (or `AgentApp.execute(name,
  goal=…)`) writes `RunStarted` with the agent's name, `config_hash`
  (`AgentConfig.as_dict` minus `terminal_tool`) and `registry_hash`
  (`ToolRegistry.fingerprint()`: each tool's name, description and argument
  schema; approval, idempotency and external settings left out), then loops.
- **Resume**: `AgentApp.resume(id)` picks the agent by
  `RunStarted.agent_name`; `Agent.resume(id)` takes the run's lease, checks
  that the first fact is `RunStarted` and both hashes match (else
  `AgentError`), then loops. A finished run derives its final state and
  appends nothing. A run without an agent name can only be resumed through
  `Agent.resume`.
- **Interrupted steps** are redone only if safe: a model call is made again,
  an idempotent tool runs again, a non-idempotent tool waits for resolution,
  an approval request is asked again; an approved call is not asked again.
- **Compare-and-append**: a writer that decided from a read appends only if
  the log is still the length it read (`expected_seq`, checked under the
  file's lock), else `AppendConflict` and nothing is written. Answers,
  cancels and expiries decide again or report "not waiting"; the agent's
  started append reloads and derives again; its finished append is
  unconditional (the work happened). Two answers at once record exactly one.
- **One runner per run**: `Agent.resume` holds `<path>/.leases/<run_id>.lock`
  (non-blocking) while it runs; a second resume raises `RunBusy`. Leases are
  per run, so workers resume different runs in parallel.
- **Final re-read**: before returning a final state, `iter` re-reads the log;
  if anything was appended during the last step (a cancel), it derives again,
  so the caller is told what the log says.

## 10. People in the loop

All of these write facts through the `AgentApp`; the HTTP API (section 11.7)
is a thin layer over it and identifies people by bearer token.

### 10.1 Approvals

A tool needs approval when added to a toolset with `approval_required=True`.
`DefaultToolset` takes `Person`s or a `Group`; with none it uses one approver
named `default`. Adding an approval-required tool to a toolset with no
approvers raises `AgentError`; if a request still finds none, `ApprovalDenied`
("no approvers configured") is recorded.

```mermaid
sequenceDiagram
    participant A as Agent
    participant R as Run log (JSONL)
    participant H as HTTP API
    participant W as Worker
    A->>R: ApprovalRequestStarted / ApprovalRequestFinished(approvers)
    A-->>A: derive → AwaitingApproval, return WAITING
    H->>R: GET /approvals?approver → requests naming them
    H->>R: POST /runs/{id}/approvals (token; tool_call_id, approved, comment) → ApprovalGranted / ApprovalDenied, or 401/403/404/409
    W->>R: each pass: resume runs whose last fact is an answer (under the run's lease)
    W->>A: resume
    A->>R: ToolCallStarted / ToolCallFinished … (loop continues)
    A->>R: move to done/ once final
```

### 10.2 Questions

The model calls `ask_user` (or an external tool) → `AwaitingInput`, run
returns `WAITING` (kind `input`, question in `raw`). `GET /runs/awaiting-input`
lists it (`waiting_for: "input"`; the approvals page shows it). A person
posts `{tool_call_id, result}` to `POST /runs/{id}/tool-results` (any valid
token) → `OutcomeResolved`. The worker resumes the run; the model gets the
answer as the call's result.

### 10.3 Resolving an interrupted tool

A non-idempotent tool with `ToolCallStarted` and no `ToolCallFinished` may or
may not have run → `AwaitingResolution` (`waiting_for: "resolution"` in the
listing). A person who checked posts the result to the same endpoint →
`OutcomeResolved`; the tool is not run again.

#### 10.3.1 "It did not run, run it now" (built 30 Nov)

Before this, a person could only supply a result. When the process died before
the tool acted, the person reported "not sent" (an error result), the model
asked again under a new call id, and that call needed a new approval: three
person actions for one notice ([agent-evals](https://github.com/tramm/agent-evals), `docs/fault_injection.md`, case 3e). This is a
second kind of resolution, a person stating that the call did not run. The
same call is reopened, still approved; no model call, no new approval.

**The new fact:** `ToolCallNotRun(tool_call, stated_by, comment)`. It says what
a person stated, not what to do; `derive` decides the consequence.

**In the tool-call lifecycle (5.3)** it adds one transition, from `started` back
to `new`, with the call's `approved` mark kept:

```mermaid
stateDiagram-v2
    started --> new: ToolCallNotRun (approved kept)
```

After it, the existing rules apply unchanged: an approved call is not asked
about again ("an approved call stays approved"), and a `new` call is run.

**Derived state, by log prefix for one call** (gated, non-idempotent tool; every
prefix also starts `RunStarted … ModelCallFinished(TOOL_CALLS: A)`):

| Log prefix for call A | Derived state | Action |
|---|---|---|
| approval requested, `ApprovalGranted`, `ToolCallStarted` | `AwaitingResolution(A)` (as today) | returns `WAITING` (resolution) |
| … `ToolCallStarted`, `ToolCallNotRun` | `ToolCallPending([A])`, same call id, no approval asked | `RunTool(A)` |
| … `ToolCallNotRun`, `ToolCallStarted` (interrupted again) | `AwaitingResolution(A)` again | returns `WAITING` (resolution) |
| … `ToolCallNotRun`, `ToolCallStarted`, `ToolCallFinished` | `ModelCallPending` (continue) | `CallModel` |
| … `ToolCallStarted`, `OutcomeResolved(result)` (as today) | `ModelCallPending` with that result | `CallModel` |
| ungated tool: `ToolCallStarted`, `ToolCallNotRun` | `ToolCallPending([A])` | `RunTool(A)` |
| … `ToolCallNotRun`, `RunCancelled` | `Cancelled` (a cancel is decided first) | returns `CANCELLED` |

**Refused, nothing appended:** a "did not run" for a call the run is not
awaiting a resolution on: an `ask_user` or external call (`AwaitingInput`), a
call that finished, another call, or a run that moved on since the read
(compare-and-append). Over HTTP these are 409, as for results.

**Interface:**
- `AgentApp.resolve_not_run(run_id, tool_call_id, stated_by, comment=None) -> ResolutionResult`,
  a sibling of `provide_tool_result` sharing its checked append (`_resolve`),
  with the same refusals; it accepts only a resolution wait.
- `POST /runs/{id}/tool-results` takes either `result` (with `is_error`) or
  `"did_not_run": true` (with an optional `comment`); both, neither, or
  `is_error` with `did_not_run` is a 422.
- The worker resumes a run whose last fact is `ToolCallNotRun` (11.9).
- The approvals page offers "It did not run: run it now" beside "Send answer"
  for a run waiting on a resolution, after a confirmation.

**Unchanged:** `derive` stays a pure function of the log; the resume hash
covers config and tools, not facts, so it is unaffected. Tests: one per row
above (`tests/state_machine/test_interrupted.py`), and every prefix from the
statement on resumes to the same run (`test_resume.py`).

### 10.4 Cancelling

`POST /runs/{id}/cancel` `{reason?}` or `AgentApp.cancel(run_id, by, reason)`:
any valid token, any non-final run. Written with compare-and-append, deciding
again if the run moved on (up to 3 tries). A waiting run ends at once (the
worker resumes it so it is filed); a running run finishes its current step
and stops before the next.

### 10.5 Expiry

`AgentApp(..., wait_limits=WaitLimits(approval, input, resolution))`, each a
`timedelta` or `None` (wait forever). Each worker pass calls
`expire_waiting(now)`: a run waits from its last line's `at`; past the limit
the worker appends `WaitExpired` (compare-and-append, so an earlier answer or
cancel wins) and resumes the run. Approval and input expiry give the model an
error result; resolution expiry fails the run.

### 10.6 Parked, not built: recording a refused answer (30 Nov)

_Parked 30 Nov (`docs/parked.md`): an audit feature, not needed for the
measurements, and it changes how four readers find a run's last fact. Today a
refused answer is written only to the application log. The design below is
kept for when it is needed._

**Why.** When two approval answers race ([agent-evals](https://github.com/tramm/agent-evals), `docs/fault_injection.md`, case 6),
the first is recorded and the second is refused (`not_waiting`). The rule
stays. But the refused answer leaves only an application log line, and a
denial that arrived just after an approval is something an auditor wants to
see in the run's own record.

**The fact:** `AnswerRefused(tool_call_id, answered_by, answer, comment,
reason)`:
- `tool_call_id`: the call the answer named, as given (for `wrong_request` it
  need not be a call the run has);
- `answered_by`: the authenticated person;
- `answer`: `"approve"` or `"deny"`;
- `comment`: as sent;
- `reason`: `not_waiting` or `wrong_request` (the `ApprovalResult` value).

The name and the `answer` field leave room for resolutions later (`"result"`,
`"did_not_run"`); this proposal covers approval answers only, as the work plan
asks.

**It is an annotation, not a step.** `derive` ignores it, and so must
everything that reads "the run's last fact". Those readers today:

| Reader | Uses | With an annotation last, without the rule |
|---|---|---|
| `FileEventRepository.get_logs(last_event)` (the worker, `pending_for`) | type of the last event | the worker would not resume a run whose winning answer is followed by a refused one: case 6 would stall |
| `ApprovalService.approve_action` | `entries[-1]` must be the open request | a refused answer for another call (`wrong_request`) would make every later answer `not_waiting` |
| `AgentApp.expire_waiting` | `entries[-1].at` is when the wait began | a refused answer would restart the wait clock |
| approval wait time (telemetry) | `entries[-1].at` of the request | wrong wait time |

The rule: **an annotation never changes what a run is doing.** It is skipped
by `derive` and by one repository helper, "the last entry that is not an
annotation", which every reader above uses instead of `[-1]`.

**How it is written.**
- `ApprovalService` appends it for `not_waiting` and `wrong_request`, not for an
  unknown run (no log) and not for `not_an_approver` (see the open point below).
- The append is unconditional (no `expected_seq`): it records an attempt, and
  must land whatever else landed. It goes to the run's file wherever that is,
  `runs/` or `runs/done/`, under the same file lock, because the winner may have
  finished the run before the loser writes. That is new: today nothing appends
  to a filed run. A repository method, `annotate(run_id, event)`, does both.
- A run that is mid-step when the annotation lands sees an `AppendConflict` on
  its next conditional append and derives again, as for any other writer
  (`test_agent_derives_again_after_a_conflict_and_finishes`). The annotation
  changes nothing, so the re-derived step is the same.

**Tests (when built).** The losing answer of a race is in the log; the run's
outcome, the worker's pick-up, `pending_for`, the expiry clock and the wait
time are unchanged by an annotation appended at any point. That last one is
checked by inserting an annotation into every prefix of the existing
any-prefix scenarios. Plus an annotation appended to a run already in
`done/`.

**Open points, to decide when it is built.**
1. **In the run's log, as above, or beside it.** A sibling file per run
   (`<id>.refused.jsonl`, filed with the run) would need no reader changes, but
   the run's log would no longer be its whole record. Recommended: in the log.
2. **`not_an_approver` too?** An authenticated person answering a request
   that does not name them is also something an auditor would want. It is
   the same mechanism. Recommended: include it.
3. **Resolutions too?** Two people resolving the same call race the same way
   (`provide_tool_result` / `resolve_not_run` return `not_waiting`).
   Recommended: not now; the field allows it later.

## 11. Components

### 11.1 `Agent` (`src/tether/agent.py`)

- **Responsibility**: one configured agent: model, tool registry, config,
  name. Runs and resumes runs; derives state; maps states to actions.
- **Interface**: `Agent(model, registry, config=None, *, name=None,
  repo=None)`; `execute(goal, system_prompt="") -> AgentResponse`;
  `resume(run_id) -> Terminal`; `derive(run) -> RunContext` (with `.state`);
  `step(state) -> list[Action]`; `get_agent_response(state, id)`;
  `messages_sent(run, index)`; `use_repository(repo)`.
- **Invariants**: `derive` is a pure function of the log and the agent's
  config and registry (no clock, no I/O); `step` decides nothing; a final run
  is filed; `iter` returns only on a terminal state derived from the current
  log.

### 11.2 `Driver` (`src/tether/agent.py`)

- **Responsibility**: execute one action: append its started fact, run its
  handler, append its finished fact, inside a telemetry span.
- **Invariants**: the started append is conditional on the log the action
  was derived from (`AppendConflict` before anything runs); the finished
  append is unconditional; a missing result raises (`finished()`), never
  writes an ignored fact.

### 11.3 Handlers (`src/tether/_handlers.py`)

| Handler | Does | On error |
|---|---|---|
| `ModelHandler` | `model.call(context, tools, max_tokens, tool_choice)` | `ApiError` (after `@retry`) → a `Result` with status `ERROR` and `raw["api_error"]` |
| `ToolHandler` | `registry.dispatch(call)`; JSON-encodes non-terminal results (str fallback) | `ToolError` → an error `ToolResult` |
| `RequestApprovalHandler` | asks the toolset for its approvers | a tool with no toolset or no approval needed → `AgentError` (a bug) |

### 11.4 Tool registry (`src/tether/tool_registry.py`)

- **Responsibility**: the tools an agent offers, their schemas and policy.
- **Pieces**: `add_tool` (decorator building a `Tool` from a function and its
  annotated arguments); `Toolset`/`DefaultToolset` (approvers, and per tool
  `approval_required`, `is_idempotent`, `external`); `ToolRegistry`
  (`add_toolset`, `dispatch`, `get_tools`, `fingerprint`,
  `register_terminal_tool`, `register_input_tool`, `is_approval_required`,
  `is_tool_idempotent`, `is_external`).
- **Invariants**: arguments are validated before the call (a validation
  error is a `ToolError`, fed back to the model); a tool cannot be both
  external and approval-required; an approval-required tool needs approvers.

### 11.5 Event repository (`src/tether/event_repo.py`)

- **Responsibility**: storage only: create, append, restore, list, file, lease.
- **Interface** (`EventRepository`): `create_run_record(run_started)`,
  `get_run_record(id)`, `restore(id)`, `save_event(event, run, check=True)`,
  `save_event_with_run_id(event, run_id, expected_seq=None)`,
  `get_logs(last_event_type)`, `get_running_logs()`, `move_to_done(id)`,
  `lease(id)`. `FileEventRepository(path="./runs")` implements it with JSONL
  files, a per-file lock and lease files.
- **Invariants**: lines are never interleaved; `seq` is unique per run; a
  conditional append writes nothing on conflict; a corrupt line is an error.

### 11.6 `AgentApp` (`src/tether/app.py`)

- **Responsibility**: the application's agents (by name), one shared
  repository and its wait limits; the one object the worker, API and CLIs
  take.
- **Interface**: `execute(name, *, goal, system_prompt)`, `resume(run_id)`,
  `agent_for_run`, `run_status(run_id) -> RunStatus`, `waiting_on`,
  `waiting_for_input() -> list[WaitingCall]`, `provide_tool_result(run_id,
  tool_call_id, result, provided_by, *, is_error=False) -> ResolutionResult`,
  `resolve_not_run(run_id, tool_call_id, stated_by, comment=None) ->
  ResolutionResult`, `cancel(run_id, by,
  reason) -> CancelResult`, `expire_waiting(now) -> list[str]`,
  `messages_sent(run_id, call)`; `load_app("module:attribute")` loads an
  `AgentApp` or a function returning one.
- **Invariants**: agent names are unique and required; every write it makes
  is compare-and-append; results are enums mapped to HTTP codes by the API.

**Library and application.** The `AgentApp` class is library code; an `app =
AgentApp(...)` instance is application code, as FastAPI is to `app =
FastAPI()`. Rules: imports point one way (application → library, enforced by
`tests/unit/test_boundary.py`); the library has types, not choices (no model
names, tool functions, prompts, approvers or paths); importing the library
has no side effects; the worker, API and CLI are generic.

```python
# application module
def build_app() -> AgentApp:
    agent = Agent(model, registry, AgentConfig(max_turns=3), name="contract_extraction")
    return AgentApp([agent], FileEventRepository("./runs"),
                    wait_limits=WaitLimits(approval=timedelta(hours=4)))
# python -m tether.event_worker examples.horoscope.main:build_app
```

### 11.7 HTTP API (`src/tether/api/http.py`)

`create_api(app, approver_tokens={token: approver})` returns a FastAPI app over
the `AgentApp`. Writes need `Authorization: Bearer <token>`; the token names
the person; with no tokens, every write is refused.

| Endpoint | Does | Refusals |
|---|---|---|
| `GET /` | health | |
| `GET /ui/approvals` | the approvals page: approvals, questions, cancel buttons | |
| `GET /approvals?approver=` | `PendingApproval{run_id, tool_call_id, tool_name, arguments, approvers, requested_at}` naming the approver | |
| `POST /runs/{id}/approvals` | `{tool_call_id, approved, comment}` → `ApprovalGranted` / `ApprovalDenied` | 401 token, 403 not an approver, 404, 409 not waiting or another call |
| `GET /runs/awaiting-input` | `{run_id, tool_call_id, tool_name, arguments, waiting_for}` | |
| `POST /runs/{id}/tool-results` | `{tool_call_id, result, is_error?}` → `OutcomeResolved`; `{tool_call_id, did_not_run: true, comment?}` → `ToolCallNotRun` | 401, 404, 409, 422 both or neither |
| `POST /runs/{id}/cancel` | `{reason?}` → `RunCancelled` | 401, 404, 409 already final |
| `GET /runs/{id}` | `RunStatus{run_id, agent_name, state, kind, detail, log}` derived by the run's own agent | 404 |

### 11.8 `ApprovalService` (`src/tether/approval_service.py`)

- **Responsibility**: list open approval requests for an approver; record an
  answer.
- **Interface**: `pending_for(approver) -> list[PendingApproval]`,
  `approve_action(ApproveAction) -> ApprovalResult` (`GRANTED`, `DENIED`,
  `UNKNOWN_RUN`, `NOT_WAITING`, `WRONG_REQUEST`, `NOT_AN_APPROVER`).
- **Invariants**: appends only for the open request (the run's last fact is
  its `ApprovalRequestFinished`), from an approver named on it, with
  compare-and-append; the comment is kept on the fact.

### 11.9 Worker (`src/tether/event_worker.py`)

- **Responsibility**: move waiting runs forward without a caller.
- **Interface**: `process_once(app, now=None) -> list[run_id]`,
  `run_worker(app, poll_seconds=5)`, `python -m tether.event_worker
  module:attribute [--poll-seconds N]`.
- **Each pass**: `expire_waiting(now)`; then resume every run whose last fact
  is `ApprovalGranted`, `ApprovalDenied`, `OutcomeResolved`, `ToolCallNotRun`,
  `RunCancelled` or `WaitExpired`. A run held elsewhere (`RunBusy`) is skipped; a run whose
  resume raises `AgentError` is logged and left; the pass carries on.
  Several workers can share a folder.

### 11.10 Telemetry (`src/tether/telemetry.py`)

OpenTelemetry API only (the application installs a provider): a span per run
and per action with `gen_ai.*` and `agent.*` attributes, run and action
metrics, approval wait time from log-line stamps, and log records. Details in
docs/telemetry.md.

## 12. Failure handling

| What fails | Fact recorded | Result |
|---|---|---|
| Tool raises | `ToolCallFinished` with an error result | the model sees the error; the run continues |
| Model API error after retries | `ModelCallFinished` with status `ERROR`; `raw["api_error"]` = `error_type`, `code`, `retryable`, provider response if plain JSON (not the request) | `Failed(reason, error_info)`; no automatic retry |
| Approval request with no approvers | `ApprovalDenied` ("no approvers configured"); refused at setup when known | the model is told; the run continues |
| Handler left no result (a bug) | nothing after the started fact | `AgentError`; the worker logs it and moves on |
| Process stopped mid-step | a started fact without its finished one | redone if safe (section 9) |
| Corrupt log line | — | `RepositoryError` on restore |
| Resume under a changed agent | — | `AgentError` (hash mismatch) |

## 13. Design decisions

Each is recorded in `docs/decisions.md` with its reasoning and "revisit when".

| Decision | Why |
|---|---|
| The run log is the source of truth; state and context are derived | a resumed run and a running run take the same path; old logs follow new rules |
| The log holds facts, never states | no `RunEnded`: a stored outcome could disagree with the rules that derive it |
| Every decision lives in `derive`; `step` is a mapping | one place to read and test; budgets and the last turn are visible in the log |
| Budgets gate model calls only | a spent budget never blocks the terminal tool or a pending tool call |
| The last-turn notice is data on the state, applied by `step` to a copy | `derive` stays pure; the derived context never holds the notice |
| Tools run one per action, in the model's order | simple to derive and resume; concurrency is a non-goal |
| Resume checks config and registry hashes | a run never continues under different rules or tools |
| Approval, idempotency and external settings are read live, not hashed | a policy change does not strand runs in flight |
| An interrupted step is redone only if safe; otherwise a person resolves it | a non-idempotent tool is never run twice blindly |
| An approved call stays approved | an approved tool interrupted mid-call is not asked about again |
| A denied approval is an error result; the run continues | the model can finish without the tool |
| Asking the user is an opt-in tool (`ask_user`) plus `external` toolset tools | one way to ask; `needs_input` only for agents without it |
| People are identified by bearer token; approvers must be named on the request | identity from authentication, not a parameter |
| Model API errors are recorded and fail the run; no automatic retry | the log agrees with the caller; `retryable` is kept for an explicit retry |
| A handler with no result raises; no ignored failure event | a bug fails once instead of looping |
| Corrupt log lines are rejected | skipping a line would derive a different run |
| `ModelCallStarted` records settings and a hash, not messages | linear log; messages are derived and checkable |
| Concurrent writers: compare-and-append plus a per-run lease | answers, cancels, expiries and runs never contradict each other |
| A waiting run is `WAITING`, not `STALLED` | callers tell waiting from failing without reading `error_info` |
| The agent files finished runs | runs finished through `execute` do not stay in the scans |
| Named agents in an `AgentApp`; library and application separate | the worker and API are generic; the library has no app choices |
| An approval nobody can give is refused at setup, denied at run time | misconfiguration fails at start, not mid-run |
| Cancelling is a fact, decided first, open to any approver | a cancel ends any run; the step under way still finishes |
| Waiting limits are app policy; expiry is a fact the worker writes | changing a limit never leaves runs stuck; `derive` never reads the clock |

## 14. Worked examples

### A: no tools (and no terminal tool)

| Fact appended | State derived | Action |
|---|---|---|
| `RunStarted(goal)` | `ModelCallPending` | `CallModel` |
| `ModelCallStarted` | (inside the action) | |
| `ModelCallFinished(DONE, text)` | `Done(text)` (with a terminal tool: `Failed`, the text kept) | loop returns; run filed |

Replaying any prefix reaches the same state: cut after `ModelCallStarted` and
the model is called again.

### B: one tool call, then the terminal tool

| Fact appended | State derived | Action |
|---|---|---|
| `RunStarted` | `ModelCallPending` | `CallModel` |
| `ModelCallStarted`, `ModelCallFinished(TOOL_CALLS: A)` | `ToolCallPending([A])` | `RunTool(A)` |
| `ToolCallStarted(A)`, `ToolCallFinished(A)` | `ModelCallPending` | `CallModel` |
| `ModelCallStarted`, `ModelCallFinished(TOOL_CALLS: submit_result)` | `ToolCallPending([submit_result])` | `RunTool` |
| `ToolCallStarted`, `ToolCallFinished(terminal, completed)` | `Done(payload)` | loop returns |

### C: two tools, one needs approval, process stops, run resumes

A is idempotent with no approval; B needs approval.

| Fact appended | State derived | Action |
|---|---|---|
| `ModelCallFinished(TOOL_CALLS: A, B)` | `ToolCallPending([A])` | `RunTool(A)` |
| `ToolCallStarted(A)` — process stops | | |
| _resume:_ | A `started`, idempotent → `ToolCallPending([A])` | `RunTool(A)` |
| `ToolCallStarted(A)`, `ToolCallFinished(A)` | B `new`, needs approval → `ApprovalPending(B)` | `RequestApproval(B)` |
| `ApprovalRequestStarted(B)`, `ApprovalRequestFinished(B)` | `AwaitingApproval(B)` | returns `WAITING` |
| `ApprovalGranted(B)` (API) | worker resumes; `ToolCallPending([B])` | `RunTool(B)` |
| `ToolCallStarted(B)`, `ToolCallFinished(B)` | `ModelCallPending` | `CallModel` |

`tests/state_machine/test_approval.py` runs this end to end.

### D: a question nobody answers

| Fact appended | State derived | Action |
|---|---|---|
| `ModelCallFinished(TOOL_CALLS: ask_user)` | `AwaitingInput(ask_user)` | returns `WAITING` (input) |
| `WaitExpired(ask_user, input, 3600)` (worker) | `ModelCallPending` with error result "No answer within 1h: the question expired" | `CallModel` |
| `ModelCallStarted`, `ModelCallFinished(DONE, text)` | `Done(text)` with no terminal tool (with one: `Failed`, the text kept) | loop returns; run filed |

### E: cancelled during a tool call

| Fact appended | State derived | Action |
|---|---|---|
| `ToolCallStarted(A)` | (tool running) | |
| `RunCancelled(ram)` (API, meanwhile) | | |
| `ToolCallFinished(A)` (unconditional) | `Cancelled(ram)` | returns `CANCELLED`; run filed |
