# Parking

Mid-session discoveries. Not commitments — evaluate before doing.
_Reviewed 2026-11-11 against the code on main (90c0a74), after the state
machine (PR #3) and the eval harness (PR #2) merged. This file holds every
open item; docs/state_machine.md describes only what is built, and
docs/decisions.md records each decision with its "revisit when"._

## Next up
- [ ] OpenAI e2e tests (`pytest tests/e2e -k "RESPONSES or COMPLETIONS"`)
      have not run since the state machine landed. The spend limit is lifted
      (2026-11-11); the tests read the shell's `OPENAI_API_KEY`, which is
      stale, so clear or update it first.
## State machine features, when there is a need
- [ ] Reject another tool on an unforced last turn (docs/decisions.md, 1 Dec).
      Today, on a model that rejects forced tool choice, a last-turn call to a
      non-terminal tool runs (and may ask for approval), then the run ends
      TURN_BUDGET_EXCEEDED without an answer. Instead, `derive` on the last
      turn (the request carried the notice) returns FAILED, naming the tools
      called, and does not run them. The same rule as a text reply there.
      Open questions:
      - a terminal call alongside other tools in the same reply: run only the
        terminal one?
      - should the outcome be its own (e.g. `LAST_TURN_IGNORED`) rather than
        FAILED?

      Today's behaviour is pinned in
      `tests/unit/test_last_turn_other_tool.py`; those tests flip when this
      is built. Trigger: it is seen in a run, or such a model is used with
      approval-gated or non-idempotent tools.
- [x] Resolve an interrupted tool as "it did not run, run it now": done 30 Nov
      (`ToolCallNotRun`, `AgentApp.resolve_not_run`, `did_not_run` on
      `POST /tool-results`; docs/state_machine.md §10.3.1).
- [ ] The call id as an idempotency key for tools: passed to a tool that asks
      for it, so the external system drops a duplicate and the tool can honestly
      be marked idempotent. The proper answer for most real tools, ahead of a
      person resolving. Trigger: the first tool that calls an external API
      supporting idempotency keys.
- [ ] A status check supplied by the tool author ("did call X happen?"), asked on
      resume before a person is asked. Trigger: a non-idempotent tool whose
      external system can be queried.
- [ ] Record a refused approval answer in the run's log (`AnswerRefused`, an
      annotation `derive` ignores). Today it is an application log line only.
      Designed, not built: docs/state_machine.md §10.6. Every reader of a run's
      last fact (the worker's scan, `pending_for`, `approve_action`, the expiry
      clock, the wait time) must skip it, or case 6 stalls; it must also append
      to runs already in `done/`. Trigger: an audit requirement to see refused
      answers in the run's own record.
- [ ] Withdrawing an approval before the tool starts: a denial after a grant and
      before `ToolCallStarted` could cancel the call. Adds a state. Trigger: an
      approver asks for it.
- [ ] The same "accepts a forced tool choice" setting for the OpenAI and Converse
      adapters. Trigger: a model on either that rejects a forced tool.
- [ ] Converse cached input tokens: the adapter takes `inputTokens` alone as the
      run's input. If Bedrock reports cache reads outside `inputTokens` (as the
      Anthropic API does with `input_tokens`), budgets undercount every cached
      call, silently. Check one cached Converse response and, if so, add
      `cacheReadInputTokens` and `cacheWriteInputTokens` (docs/anthropic_adapter.md
      §3). Trigger: the next Converse run, or any use of Bedrock caching.
- [ ] Send a tool result's error flag to the model: no adapter does (Converse
      `status: "error"`; Anthropic `is_error`; OpenAI has no field). A denial,
      an expiry or a person's error reaches the model as text only. Rendering:
      docs/anthropic_adapter.md section 1.
- [ ] Tool run context: tools receive only their arguments;
      no run id, agent name or access to the app.
- [ ] Retry a failed run: `retryable` is recorded on model API errors, but
      nothing reopens a run. Direction: a `RetryRequested` fact, like cancel.
- [ ] Several approvers: does any one approver decide, or all of them? First
      answer wins ([agent-evals](https://github.com/tramm/agent-evals), `docs/fault_injection.md`, case 6) is right for one approver and
      wrong where agreement is required. The same question applies to who may
      state "did not run" (docs/decisions.md). Trigger: a request that needs more
      than one person's agreement.
- [ ] Notify approvers: `Channel` (approvals.py) exists, nothing calls it.
- [ ] Wake the worker: it notices answers, cancels and expiries only on its
      next poll.
- [ ] Expiry extras: limits per agent or per tool; `expires_at` in the
      listings and on the approvals page.
- [ ] HTTP view of what a model call was sent (`AgentApp.messages_sent`
      exists; no endpoint).
- [ ] `ask_user` with fixed choices.
- [ ] Telemetry: no spans for worker passes, answers, cancels or expiries;
      no exemplars.
- [ ] Run-status index: listings, the worker and expiry parse every open
      run's log on each pass. Matters at scale only (finished runs are
      filed in `done/`).
- [ ] Read only the last line for `seq`: `FileEventRepository._append` counts
      every line of the file under the lock, so an append grows with the log
      (2.5 ms at 10,000 events, docs/telemetry.md "Measured"). Seek to the end
      and read the last line's `seq` instead. Trigger: the runtime's work per
      step (one derive and two appends) passes 1% of a median model call.
- [ ] Database repository (the file repository's lock and leases become
      `(run_id, seq)` uniqueness and lease rows).
- [ ] Run id strategy: `uuid4` today (`FileEventRepository._create_id`);
      decide if ids need ordering or a tenant prefix.
- [ ] MCP tools: planned, not started.
- [ ] `AgentApp.start()` / `stop()`: add with the first resource that needs a
      lifecycle (MCP sessions, database connections), like FastAPI's lifespan.
- [ ] Stall detection: `AgentOutcome.STALLED` exists but nothing produces it
      (a waiting run is `WAITING`). Conditions: DONE with a question or a
      give-up, the same tool call repeated, empty responses before the
      budget runs out.

## Naming (kept on purpose for now)
- [ ] `Done` vs `Completed`; `RunTool` vs `ExecuteTool`; `ActionType` lists
      unused `ApproveRequest` / `DenyRequest`; `STALLED` unused.
- [ ] `ToolResults` vs `ToolResult`, `Result` vs `AgentResponse`, `raw`
      meaning two things — pick names once.

## Design, when triggered
- [ ] `Model.api_type` is an annotated-but-unassigned `ClassVar`, which
      enforces nothing. Enforce with `__init_subclass__` on concrete
      subclasses, or delete it — trigger: something reads it.
- [ ] `OpenAIModel._create` raises `NotImplementedError` instead of being an
      `@abstractmethod`, so a subclass missing it instantiates and fails on
      the first call.
- [ ] Converse drops every non-user `Message`, so a `developer` message
      would vanish — trigger: any second system/developer message.
- [ ] retry decorator reads `self.config` via `getattr` — decouple before a
      Model needs a different retry policy. `MustRetry` is a Protocol with a
      default value, which Protocols do not enforce; folds into this.
- [ ] StopReason as tagged union — trigger: Converse's guardrail assessment
      needs structured payload.
- [ ] AgentOutcome as str/StrEnum — trigger: outcomes hit logs or JSON
      (they now do, in API responses and telemetry).
- [ ] `Result.usage` is `dict[str, Any]` with keys agreed by convention
      across three Models; a small dataclass lets pyright check it.
- [ ] `Message.type` is unused at render time (only `to_dict`/`__str__`) —
      delete?
- [ ] `AgentConfig` defaults (3 turns, 1000 tokens) are test-sized.
- [x] Per-property `title` keys still emitted in tool schemas (only the
      root one is stripped). Extra tokens on every call. Done 2026-11-26:
      `drop_titles` in the runtime. The titles were also what one model sent as
      keys ([agent-evals](https://github.com/tramm/agent-evals), `docs/evals_work_2026-11-26.md`, section 13).

## Cleanup
- [ ] `ruff check` (the project's full rule set) reports 29 style findings across
      src and tests: 15 import-order (I001, auto-fixable), plus SIM117,
      RUF059, RUF015, BLE001, B008, B023, G201, SIM115, SIM102. Only the
      unused-import and undefined-name rules have been kept clean so far.
- [x] Packaging: done 18 Dec by the repository split. The library depends on
      the model SDKs, `pydantic`, `opentelemetry-api` and `fastapi`; dev tools are
      in the dev group; the examples do not ship in the distribution. The
      vendored boto3 stubs wheel is still committed under `vendored/`.
- [ ] Pyright on the tests: 333 errors in `tests/` (unused variables, untyped
      helpers, non-exhaustive matches), carried over from before the split;
      `src` has 8, all FastAPI route handlers. The rule since the split is no
      new errors. Trigger: a cleanup pass, or before turning pyright into CI.
- [ ] Dead code: commented-out `Context.__str__` (the `main.py` demo decorator was removed 18 Dec).
- [ ] `AgentResponse.text` returns "" for a non-string payload, so
      `if response.text` is false on a completed terminal-tool run.
- [ ] `ToolError` from a handler is raised with `id=None`
      (tool_registry.py) and the id is filled in by the caller. One source.
- [ ] Fixtures load from `./tests/fixtures` relative to cwd, so the suite
      only runs from the repo root. Use a path relative to conftest.py.
- [ ] `Tool.__init__` description check fires at import time with a
      surprising message; move it or improve the message.

## Not yet needed
- [ ] Per-turn tool subsets — `registry.get_tools(names)` already supports
      it; `step` passes every tool today.
- [ ] Refusal on Converse — Nova refuses as `end_turn` text, so REFUSAL has
      no Converse source; would need a classifier.
- [ ] Tool timeouts.
- [ ] Hooks around dispatch (audit, policy) — approval gates exist as
      actions; the log and telemetry cover audit today.
- [ ] Async tools + concurrent dispatch — trigger: parallel network tools.
- [ ] Commentary / phase handling (Responses) — not observed yet.
- [ ] Item-level status (Responses) — log only, don't branch.
- [ ] Completions finish_reason varies on non-OpenAI endpoints.
- [ ] None audit across src/ — every `| None`: entered from outside, or
      created here?
- [ ] Deferred from Phase A: `describe()`, Result/AgentResponse unions,
      config split, async loop, provider tag on Context, ModelCapabilities,
      EDGAR calibration.

## Done since the 2026-10-09 review (removed above)
- Fault injection (29 Nov): eight cases on three
  runtimes ([agent-evals](https://github.com/tramm/agent-evals): `scripts/faults/run_smoke.sh`, `docs/fault_injection.md` §4); a
  person's resolution can report an error (`is_error`).
- State machine redesign (PR #3): event log, derive/step/driver, resume,
  approvals, ask-user and external tools, cancel, expiry, HTTP API, worker,
  named agents in an `AgentApp`, compare-and-append and leases, failures as
  facts, request hash instead of copied messages, `WAITING` outcome,
  finished runs filed by the agent. Its "Next up" list (approval denied,
  event repo tests, runner merge, profiles, worker/API, outcome resolved,
  derive and idempotency tests, failed actions in the log, ordered writes)
  is done.
- Live Converse e2e runs on Bedrock (Nova Pro occasionally writes the
  terminal call as text; reruns pass).
- Tool dispatch has one owner: `ToolHandler` turns the registry's value or
  `ToolError` into a `ToolResult`; `Agent.execute_tool` is gone.
- System prompt stored once in `Context` (messages only).
- Unused `MAX_INPUT_TOKEN_BUDGET` / `MAX_OUTPUT_TOKEN_BUDGET` removed.
- `src/app/converse.py` and `src/app/terminal_tool_sample.py` removed.
