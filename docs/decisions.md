# Decisions

Format: decision / why / revisit when

---

## Context is one append-only list, not messages + tool results
Two lists lose positional ordering and require clearing after each turn.
Adjacency in a single list gives Converse's tool-result grouping for free.
Revisit when: trimming arrives (Phase C) — dropping middle turns needs
reasoning items to stay adjacent to their function calls.

## Context holds three kinds: Message, ToolResult, AssistantTurn
AssistantTurn wraps the provider's raw output verbatim (list[Any]); it is
built from `Result.output`, the assistant items of one call (one message on
Converse and Chat, several items on Responses). The conversation history is
the Context, never a field on a Result.
The wrapper declares the kind without claiming to know the contents.
Renderers match on kind; unknown kinds raise.

## History items are opaque — carry, don't inspect
Reasoning items are encrypted; phase must be replayed or the model
terminates early; new item types ship without notice. Any normalization
is lossy in ways that degrade silently rather than erroring.

## Exceptions vs Result
Exception = no usable response (transport, 4xx, retries exhausted).
Result = a response you don't like (incomplete, refusal, empty).
If you were billed and have usage, it's a Result.

## StopReason and AgentOutcome are separate vocabularies
StopReason = why one API call stopped generating.
AgentOutcome = why the run ended (includes budget, stall, input needed —
none of which any API reports).
Each layer translates rather than passing the lower vocabulary upward.

## Refusal takes precedence over tool calls
If any content part is a refusal, StopReason is REFUSED and tool calls
are not executed. Safety signal outranks everything else.
Refusal maps to AgentOutcome.REFUSED, not FAILED — a refusal is
deterministic and must not be retried.

## Terminal tool (submit_result) for run completion
DONE-with-text is ambiguous: finished, asked a question, or gave up all
look identical on the wire. The terminal tool makes completion a positive
declaration with a validatable payload.
With a terminal tool configured, a text reply is `Failed("replied with text
instead of calling `submit_result`")`, the text kept in `error_info`, on any
turn. With `terminal_tool=None`, a text reply is how a run completes.
Changed 30 Nov (a bug fix): until then, a text reply with a terminal tool also
derived `Done(text)`, under the line "Fallback for DONE-without-terminal is
still required — models forget". Models do forget: a recorded Nova run ended
in text. But calling that COMPLETED handed callers a string where they expect
the typed answer, and the eval harness raised on it. The fallback now reports
the failure instead of hiding it.
Revisit when: an application wants one more chance before failing; then send
the model back once with the instruction to call the terminal tool, as a
decision in `derive`.

## Model is an ABC: render -> send -> parse; Provider is the SDK seam
`Model` (ConverseModel, ResponsesModel, CompletionsModel) is one model
behind one provider API, built from `(ClientConfig, Provider)` only. It
holds no registry: the loop passes `registry.get_tools()` on every call, so
the model carries no mutable state the loop can change behind it and a
per-turn tool subset is a loop-side change. A call is three steps:
`render(context, tools, max_tokens, tool_choice) -> request kwargs` (pure),
`send(request) -> raw response` (maps SDK exceptions to ApiError /
ApiTransientError), `parse(raw) -> Result`. `call` and `@retry` live once in
the base class. `Provider` is a one-property ABC that owns the SDK client,
so a Model never constructs its SDK. Tests call `render` directly for
rendering, `parse` directly for stop reasons, and inject a Provider whose
client is a SimpleNamespace shaped like the SDK path for round trips.
Revisit when: a provider needs more than a client (auth refresh,
streaming), which would grow the Provider interface.

## Tool output crosses the seam as text, encoded once
`execute_tool` JSON-encodes a tool's return value into `ToolResult.raw`;
models send `ToolResult.text` verbatim. Encoding in the model as well
double-quoted every result on OpenAI. One owner, one encoding.

## Terminal registration is idempotent for the same config
`Agent.__init__` registers the terminal tool on the caller's registry.
Registering an equal TerminalToolConfig again is a no-op so one registry
can back several agents; a different config still raises.

## Last turn: notice + forced terminal call
When one turn remains and a terminal tool is configured, the loop appends a
user notice and calls with `Named(terminal)`. On Converse the notice is
folded into the preceding tool-result message, since consecutive user
messages are rejected. The DONE-with-text fallback still applies if the
model ignores the forcing.

## Stop-reason table
StopReason is the Model's vocabulary; the loop maps it to an outcome.

| StopReason | Converse `stopReason` | Responses `status` / `incomplete_details.reason` | Chat `finish_reason` | Loop |
|---|---|---|---|---|
| DONE | `end_turn`, `stop_sequence` with text | `completed`, no tool calls, text | `stop` with content | COMPLETED; FAILED when a terminal tool is configured (text instead of the typed answer) |
| EMPTY | `end_turn`, `stop_sequence` without text | `completed`, no tool calls, no text | `stop` without content | FAILED |
| TOOL_CALLS | `tool_use` | `completed` with `function_call` items | `tool_calls` | dispatch |
| TRUNCATED | `max_tokens` | `incomplete` / `max_output_tokens` | `length` | FAILED |
| FILTERED | `content_filtered` | `incomplete` / `content_filter` | `content_filter` | FAILED |
| REFUSAL | — (no analogue; Converse uses guardrails) | refusal content part | `message.refusal` | REFUSED |
| ERROR | `guardrail_intervened`, `malformed_model_output`, `malformed_tool_use`, `model_context_window_exceeded`, unknown | `incomplete` without reason, `failed`, `cancelled`, `queued`, `in_progress` | `function_call`, unknown | FAILED |

No OpenAI analogue: `guardrail_intervened`, `malformed_tool_use`,
`model_context_window_exceeded` (OpenAI rejects an oversized request with a
4xx before generating, which is an ApiError, not a Result).
`stop_sequence` is a normal completion on Converse, so it follows `end_turn`.
`tool_use` with no `toolUse` blocks parses to TOOL_CALLS with zero calls;
the loop fails the run ("Empty Tool calls from model").
Revisit when: a Converse model returns refusals as text under `end_turn`
(Nova does today) and a refusal detector is wanted; that is a Phase B
classifier, not a stop reason.

## Budget check runs before the call, using post-call-N-1 numbers
Overshoot by one call is unavoidable — cost is only known after the call.
Revisit when: overshoot matters — fix is deriving max_output_tokens
from remaining budget, not reordering the loop.

## Tool errors return as data, not exceptions
A tool failure becomes a ToolResult the model can recover from.
Only infrastructure failure raises.
Revisit when: MCP/network tools arrive — will need transient vs permanent
split, because retrying a transient failure is correct and must not
count toward stall detection.

## Multiple text parts: concatenate without separator
Parts are fragments of one utterance split for annotation purposes.
Multiple message items: concatenate with newline (separate utterances).
Log a warning on two final_answer messages — unverified whether it occurs.

## Not using response.output_text
It concatenates across message items, so a commentary preamble gets glued
onto the final answer. Partition manually instead.

## TypedDict vs dataclass vs Pydantic
TypedDict: data that must stay a plain dict and flows unchanged (wire).
Dataclass: internally constructed, past a validated boundary.
Pydantic: from an untrusted source (LLM tool arguments, HTTP, config).
## Run log is the source of truth; state and context are derived
Every iteration replays the whole log (`accumulate_log`) and picks the state
from the result (`_derive`). Nothing about the run is kept between
iterations, so a resumed run and a running run take the same path.
Revisit when: the runtime's work per step (one `derive` and two appends) passes
1% of a median model call (13 ms on `gpt-5.6-luna`) — then cache a derived prefix
keyed by event count, without storing state, and read only the last line for
`seq` (both parked). Measured 30 Nov (docs/telemetry.md, "Measured"): `derive`
and the append both grow linearly, at about the same cost, and a step reaches
13 ms at about 14,400 events (about 3,600 turns; Apple M4 Pro, macOS, whose
`fsync` is not the durable Linux one). The longest QA run is 41 events, and the
runtime's whole overhead is 6.1 ms per run at the median, 0.10% of the run.
Neither cost limits run length in practice: thousands of turns overflow the
model's context window first, and this runtime does no context management.

## A run record holds the log; events are Pydantic
`RunRecord(id, log)` is the unit the repository loads and appends to.
Events are Pydantic models discriminated on `event_name`, so a JSONL line
validates back into its class. The id is `<format version>_<uuid4>`.
Revisit when: the repository moves to a database.

## Tools run one per action, in the model's order
A call that needs approval blocks the calls after it. Simpler to derive and
to resume than partial parallel execution; concurrency is a non-goal.
Revisit when: independent calls without approval should run together —
`ToolCallPending` already takes a list.

## Resume checks config and registry hashes, not the objects
`RunStarted` stores a hash of `AgentConfig` (minus the terminal tool) and of
the registry's fingerprint: each tool's name, description and argument
schema, in name order (`ToolRegistry.fingerprint()`). A resumed run with
different values fails with `AgentError` instead of continuing under
different rules.
Revisit when: a config change should be allowed mid-run (for example a
larger budget to finish a stalled run).

## A resumed run follows the current approval and idempotency policy
Toolset settings (approval required, idempotent) are read from the live
registry when `derive` runs, and are deliberately left out of the registry
hash. Hashing them would turn every policy change into "resume refused" and
strand runs waiting on approval; reading them live means tightening policy
applies to runs in flight (a call not yet started asks for approval on
resume). A call already waiting on approval stays waiting either way, since
its log records the request.
Revisit when: a run must be held to the policy it started under (audit or
compliance) — then record the settings in `RunStarted`, not the hash.

## A started-but-unfinished step is redone only if safe
A model call in flight when the process stopped is made again. An
idempotent tool runs again. A non-idempotent one suspends
(`AwaitingResolution`) until a person supplies its result through the same
endpoint as answers, since only someone outside the run can check whether it
ran. An approval already granted still holds. Tools outside a toolset count
as idempotent.
Revisit when: tools can report their own outcome (an idempotency key or a
status lookup) — then the agent could resolve the call itself.
Measured in the fault cases ([agent-evals](https://github.com/tramm/agent-evals), `docs/fault_injection.md`, 29 Nov): the rule costs most when the
process died before the tool acted. The run still waits; the person reports
"not sent", the model asks again, and the new call needs a new approval: three
person actions where the two other runtimes in those cases reran the tool safely. Since 30 Nov
the person can state "it did not run" (`ToolCallNotRun`) and the same call runs
again: one person action, no extra model call (case 3; the old path is case 3e).
The run still waits for a person; that part of the rule is unchanged.

## A person's resolution can report an error
`provide_tool_result(..., is_error=True)` and `is_error` on
`POST /runs/{id}/tool-results` record that the person reports a failure, such
as a tool that never acted. The flag is kept on the `OutcomeResolved` fact's
`ToolResult`, so the log says what the person meant, not only what they wrote.
The model receives the text either way; no adapter sends an error flag yet.
Revisit when: an adapter can send it (Converse `status: "error"`, Anthropic
`is_error`; Part 3), or a person needs to answer "it did not run, run it now".

## A forced tool choice is sent unforced to models that reject it, and the log says so
The last turn forces the terminal tool (`Named`). Some models return a 400 for a
forced tool choice (Claude Sonnet 5.5, Opus 5.5, Fable and Mythos 5.1 and later).
For those, the Anthropic adapter sends `auto` instead, and the last-turn notice,
which asks for the terminal tool, is still sent. `derive` and `step` are unchanged:
the runtime still decides "force the terminal tool"; the adapter decides what the
model accepts. The models that reject forcing are listed in the adapter; an unknown
model is assumed to accept it, so a new model that does not fails with a visible
400. `ClientConfig.forced_tool_choice` overrides the list. What was sent is
recorded on the model call's result (`tool_choice_sent`), so the log never claims
a forced call that was not made. The config hash and resume are unaffected.
Cost: on those models the terminal call on the last turn is requested, not
guaranteed. If the model replies in text, the run is FAILED with the text kept; if
it calls another tool, the tool runs and the run stops on its turn limit
(`docs/state_machine.md` 6.1). Measured 30 Nov: with forcing turned off on Haiku
5.5 and 3 turns, 8 of 10 runs reached the last turn and all 8 called the answer
tool ([agent-evals](https://github.com/tramm/agent-evals), records in `src/evals/runs/qa_agent@claude-haiku-5-5+no-forcing+turns3/`).
Revisit when: a model on the OpenAI or Converse adapter rejects forcing (the same
setting there), or runs on those models end on the last turn without the answer.

## Another tool on an unforced last turn runs today; it should not (1 Dec)
When the last turn's request is sent unforced (the entry above) and the model
calls a tool other than the terminal tool, nothing stops it today
(`tests/unit/test_last_turn_other_tool.py`):
- the tool runs, and its result goes to no model turn, because the turn
  limit ends the run next (TURN_BUDGET_EXCEEDED, no answer);
- if the tool needs approval, a person is asked to approve a call whose
  result cannot be used, and the run waits for them first.

So the last call is wasted, any side effect of the tool is real, and the run
ends without an answer. If the tool is not idempotent, that side effect is one
the model never sees and the person was asked about for nothing. It is accepted
for now because it has not been seen: 8 of 8 last turns on Haiku 5.5 called the
answer tool.
What should happen: on the last turn, tool calls without the terminal tool are
not run, and the run is FAILED, naming the tools called instead. That is the
same rule as a text reply on that turn. The calls are already in the log
(`ModelCallFinished`), so nothing is lost. Parked.
Revisit when: a run ends on the last turn with another tool called, or a model
that rejects forcing is used with tools that need approval or have side effects.

## A refused answer is written to the application log only (for now)
_Decided 30 Nov: parked. The design that would record it in the run's log is
below and in docs/state_machine.md §10.6; it is not built._
Today a refused approval answer (`not_waiting`, `wrong_request`,
`not_an_approver`) appends nothing to the run and is written as an `info` line
to the application log. That is enough for the fault-injection measurements:
case 6 shows one answer recorded and the other refused. Recording it in the run
changes how four readers find a run's last fact, for an audit need nobody has
yet. Revisit when: an audit requirement to see refused answers in the run's own
record. Then build it as follows.

The parked design:
A refused approval answer (`not_waiting`, `wrong_request`) is appended as
`AnswerRefused`, so the run's own record shows a denial that lost a race to an
approval. It is an annotation: it never changes what the run is doing. `derive`
ignores it, and every reader of "the run's last fact" (the worker's scan,
`pending_for`, `approve_action`, the expiry clock, the wait time) uses one
helper that skips annotations. It is appended unconditionally, to the run's
file wherever it is, including a run already filed in `done/`.
Rejected: keeping it out of the log (a log line only, as before; or a sibling
file). Simpler, but the run's log would no longer be its whole record.
Cost: a second kind of fact that readers must know about; the helper and a
test that inserts an annotation into every prefix keep that honest. A run
mid-step re-derives once if an annotation lands between its read and its write.
Revisit when: a reader needs the raw last line (none does today), or several
approvers make "refused" ambiguous (one approver's answer may count without
deciding).

## "it did not run" is its own fact
_Agreed 30 Nov; built. Design in docs/state_machine.md §10.3.1._
A person's statement that an interrupted call did not run is a new fact,
`ToolCallNotRun(tool_call, stated_by, comment)`, not a field on
`OutcomeResolved`. `OutcomeResolved` means "here is the call's result" and moves
the call to `finished`; "did not run" has no result and moves the call back to
`new`. One fact with a flag would mean two opposite transitions from one event,
and `OutcomeResolved.tool_result` is already optional, so "no result" would be
ambiguous. The fact records what was stated and by whom; `derive` decides that
the call runs again. A wrong statement is attributable.
Cost: one more event type; logs that use it are refused by an older runtime, as
for any new fact.
Revisit when: a third kind of resolution appears; then one fact with a kind.

## every "did not run" reopens the latest attempt
A call reopened by `ToolCallNotRun` can be interrupted again, and then waits
for a resolution again. A second `ToolCallNotRun` on the same call is allowed
and reopens it again: each statement answers one attempt (the latest
`ToolCallStarted` with no `ToolCallFinished`), and is refused unless the run is
awaiting a resolution on that call. There is no cap: each reopening needs a
person, who sees how many attempts the call has had.
Revisit when: a tool keeps being interrupted; then show the attempt count on the
approvals page, or cap it in app policy like the wait limits.

## "did not run" applies to any interrupted non-idempotent tool
A resolution is about whether a tool acted, which is the same question with or
without an approval gate, so "did not run" is offered for every call in
`AwaitingResolution`. For a gated call the approval stands, as after any
interruption ("an approved call stays approved"); for an ungated call the tool
simply runs again.
Revisit when: an approval should lapse once its call was interrupted.

## any valid token may state "did not run"
As for results today (any valid approver token). For a gated tool this lets
someone who is not one of the call's approvers cause an approved,
non-idempotent action to run again, but supplying a false result already lets
them do the equivalent, and the fact names them.
Revisit when: several approvers are built, or an audit requires that only the
call's approvers resolve it; then check `stated_by` against the request's
approvers, as `ApprovalService` does for answers.

## Concurrent writers: compare-and-append plus a per-run lease
A writer that decides from a read appends only if the log is still the
length it read (`expected_seq`, checked under the run file's lock). Answers
treat a conflict as "not waiting"; the agent derives again before running
anything. The agent's `…Finished` events are appended unconditionally: the
work has happened and losing the fact is worse. One process runs a run at a
time, enforced by a per-run lease rather than a folder-wide lock, so workers
scale across runs and the API never waits on a resume.
Revisit when: the repository moves to a database (unique `(run_id, seq)`
replaces the file lock; leases become rows with an expiry), or runs span
machines (file locks are local to a host).

## An approval nobody can give is refused at setup, denied at run time
A tool that needs approval on a toolset with no approvers is a setup error:
`add_tool` raises, so the app fails at start rather than mid-run. If the
approval request still finds no approvers (they changed after setup, or a
future per-call lookup finds nobody), it is recorded as `ApprovalDenied`
with "no approvers configured": the model is told, as with any denial, and
the run continues. Not `Failed`, since the model may finish without the
tool; not a new event, since a denial already says what happened.
Revisit when: approvers are chosen per call, and a missing approver should
end the run instead.

## Cancelling is a fact, decided first, open to any approver
A person cancels by recording `RunCancelled(by, reason)`; `derive` checks
for it before every other rule, so whatever the run was doing or waiting
on, it is `Cancelled`. A step already under way finishes and is recorded:
the work happened, and stopping mid-call would leave it unknown. Before
returning a final state a run re-reads its log, so a cancel that landed
during the last step is what the caller is told. Any valid approver token
may cancel, as with answers to `ask_user`.
Revisit when: runs belong to someone (an owner or a team) and only they, or
an admin role, should stop them.

## Waiting limits are app policy, and expiry is a fact the worker writes
How long a run may wait on a person (`WaitLimits`, per kind of request) is
set on the `AgentApp`, not in the agent's config: config is hashed into
`RunStarted`, so a limit there would turn every change into "resume
refused", the same reason approval policy is read live. The deadline is
derived from the last log line's `at`, never stored. Expiry is recorded as
`WaitExpired` with compare-and-append, so it and an answer cannot both
land; `derive` reads only the fact, never the clock. An expired approval or
question is an error result (the model may finish without it); an expired
resolution fails the run, since nobody knows whether the tool ran.
Revisit when: agents or tools need different limits (per-agent or per-tool
overrides), or an expired request should notify someone first.

## The log holds facts, never states
Events record what happened (a call started or failed, an approval was
granted, a person cancelled); no event records an outcome such as `Done`,
`Failed` or `RunEnded`. Every state, final ones included, is derived, so a
stored outcome can never disagree with the rules that derive it, and a
change to those rules applies to old logs too.
Revisit when: deriving a final state from a long log is too slow to list
many runs — cache the derived state in an index, still never in the log.

## Every decision lives in derive; step is a mapping
Budgets, the last turn, terminal-tool handling, approval and resolution are
all decided in `derive`. `step` maps a state to actions and decides nothing;
data a step needs (the last-turn notice) is carried on the state and applied
by `step` to a copy of the request, so `derive` stays pure and the derived
context never holds the notice.
Revisit when: a decision needs information only available at execution time.

## Budgets gate model calls only
Budgets are checked when the next step would be a model call. Pending tool
calls, the terminal tool and approval requests always go ahead, so a spent
budget never cuts off a last answer, and a run that ended on its budget
derives `BudgetExceeded` from its log.
Revisit when: a tool call itself must be budgeted (cost per tool).

## An approved call stays approved
`ApprovalGranted` marks the pending call `approved`, and that survives the
later `ToolCallStarted`. An approved tool interrupted mid-call is retried or
resolved, never asked about again.
Revisit when: approvals should expire before the tool runs.

## A denied approval is an error result; the run continues
The model gets an error result for the call ("Approval denied by …: …") and
decides what to do; the denial is derived from the `ApprovalDenied` fact on
replay, with no extra event. Ending the run would waste the work so far when
the model can often finish without the tool.
Revisit when: a denial must stop the run (a policy hard stop).

## Asking the user is an opt-in tool, plus external toolset tools
`AgentConfig(input_tool=InputToolConfig())` adds a built-in `ask_user` tool;
a toolset can mark tools `external=True`. Both suspend the run until a person
supplies the result (`OutcomeResolved`). With an input tool the terminal
tool stops offering `needs_input`, so there is one way to ask in each setup.
Any valid approver token may answer.
Revisit when: questions need to go to specific people, or offer choices.

## People are identified by bearer token; approvers must be named on the request
The HTTP API maps a bearer token to a person (`create_api(app,
approver_tokens)`); identity never comes from a parameter. An approval is
recorded only from an approver named on the open request, for that request's
tool call; with no tokens configured every write is refused.
Revisit when: a real identity provider replaces static tokens.

## Model API errors are recorded and fail the run; no automatic retry
What still fails after `@retry` is recorded as `ModelCallFinished` with status
`ERROR` and `error_type`, `code`, `retryable` (not the request), and the run
derives `Failed`. The caller, `GET /runs/{id}`, the worker and resume then
agree. Permanent errors fail the same way every time and transient ones have
had their retries, so `derive` does not retry.
A spend cap is permanent, not a rate limit (1 Dec). Both arrive as an HTTP 429,
but retrying a spend cap cannot help until access resumes. The adapters tell them
apart:
- Anthropic: `error.details.error_code == "enforced_spend_limit_reached"`.
- OpenAI: `error.code == "insufficient_quota"`.

A spend cap is raised as a permanent `ApiError` with that code, so it is not
retried, and the run records it with `retryable: false`. The eval runners stop
starting trials after the first one (`tether.errors.SPEND_CAP_CODES`). The
Anthropic shape is taken from the API reference; it has not been observed here.
Revisit when: failed runs should be reopened — record a `RetryRequested`
fact (a person or a policy), using `retryable`; or a spend cap is seen live and
its shape differs from the reference.

## A handler that leaves no result raises
Every action's handler sets a result or raises. A missing result is a bug,
so `finished()` raises `AgentError` instead of writing a `Failure` event
that `derive` would ignore (which repeated the step forever). The worker
logs a run whose resume raises and carries on with the others. `Failure`
stays as a type only so old logs read.
Revisit when: never, unless a handler gains a legitimate "nothing happened"
outcome — then that is a fact with its own derive rule.

## Corrupt log lines are rejected, not skipped
A line that is not JSON, or a last line without a newline, raises
`RepositoryError` on restore. Skipping it would derive a different run.
Revisit when: logs need repair tooling — then repair explicitly, never
silently on read.

## ModelCallStarted records the request, not the messages
It holds `context_hash` (sha256 of the messages sent, notice included),
`message_count`, tool names, `forced_tool`, `max_tokens` and `notice`.
Copying every message on every call contradicted "context is derived" and
grew the log quadratically. The messages are rebuilt by deriving the log
before the call and checked against the hash (`messages_sent`). The hash is a
record, not a resume check: a harmless change to how context is built would
otherwise refuse every run in flight.
Revisit when: an audit requires the raw prompt on disk — add an opt-in copy.

## A waiting run is WAITING, not STALLED
A suspended run returns `AgentOutcome.WAITING` with `response.waiting =
Waiting(kind, tool_call_id, tool_name)`; `error_info` carries only errors.
`STALLED` meant "unable to continue", which a run waiting on a person is
not. `Final` names the states nothing resumes; `Terminal` (final or
suspended) keeps its name.
Revisit when: stall detection is built — then `STALLED` gets its real meaning.

## The agent files finished runs
A run that reaches a final state is moved to `done/` by the agent itself,
however it ran (`execute`, `resume`, the worker). Before, only the worker
filed runs, so runs finished through `execute` stayed in every later scan.
Revisit when: the repository is a database (filing becomes a status column).

## Named agents in an AgentApp; library and application kept apart
Agents are code in the application, each with a `name` recorded in
`RunStarted`; the application builds them, their tools and one repository as
an `AgentApp`, and the worker, API and CLIs take that object. The library
holds types, not choices (no models, prompts, tools, approvers or paths),
imports nothing from applications (`tests/unit/test_boundary.py`) and has no
import side effects. Replaced profiles, which mixed library and application.
Revisit when: resources need a lifecycle (MCP sessions, database
connections) — add `AgentApp.start()` / `stop()`.

## Before returning a final state, the run re-reads its log
Finished events are appended unconditionally, so a fact another process
added during the last step (a cancel) may be missing from the running copy.
`iter` re-reads the log before returning a final state and derives again if
it grew, so the caller is told what the log says.
Revisit when: the repository can notify writers of appends.
