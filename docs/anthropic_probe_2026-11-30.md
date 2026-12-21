# Claude probe, 30 Nov 2026

A small live check before the Claude run (work plan Part 3, step 4), on
`claude-haiku-5-5` and `claude-sonnet-5-5`. The question: do these models reply
with text, or with `<thinking>` tags or tool-call markup in text, where the
terminal tool call was expected, as Bedrock Nova does? Run after the `derive`
fix (a text reply with a terminal tool configured is now FAILED, so such a reply
would be counted, not crash the eval).

## A. What the models accept (`scripts/probe_anthropic.py`)

Six requests, one tool, `max_tokens` 300, through the SDK directly:

| Request | Result |
|---|---|
| Haiku 5.5, forced tool, thinking `disabled` | accepted; `tool_use` |
| Haiku 5.5, forced tool, thinking default (on) | accepted; `tool_use` |
| Haiku 5.5, `auto`, thinking `disabled` | accepted; `tool_use` |
| Sonnet 5.5, forced tool, thinking default | **400**: `tool_choice: type "tool" and "any" are not supported for this model.` |
| Sonnet 5.5, `auto`, thinking `disabled` | **400**: `To turn thinking off on this model, send "thinking": {"type": "between_tools"} instead of {"type": "disabled"}. …` |
| Sonnet 5.5, `auto`, thinking `between_tools` | accepted; `text` + `tool_use` |

So on Haiku 5.5 a forced tool works with thinking on as well as off. That
corrects the plan's "forcing a tool is rejected when thinking is on" for this
model.

## B. The QA agent on 10 dev questions

This runtime's agent only; questions `qa-001, qa-002, qa-009` (trap),
`qa-004` (amendment), `qa-011` (definition), `qa-031, qa-034` (lookup), `qa-041`
(list), `qa-046` (negative), `qa-050` (no such contract); 1 trial each.

Run with the eval harness's QA runner ([agent-evals](https://github.com/tramm/agent-evals): `EVAL_PROVIDER=anthropic EVAL_MODEL=<model> EVAL_THINKING=<setting> uv run python -m evals.qa.run --system agent --ids <the ten> --trials 1`).

| Configuration | Correct | Text-only replies | Tags or call markup in any reply's text | Replies with text and a tool call | Last turn reached | Thinking blocks | Model calls |
|---|---|---|---|---|---|---|---|
| Haiku 5.5, thinking `disabled` | 10 / 10 | 0 | 0 | 34 of 35 | 0 | 0 | 35 |
| Haiku 5.5, thinking default | 10 / 10 | 0 | 0 | 5 of 43 | 1 | 23 | 43 |
| Sonnet 5.5, thinking default | 10 / 10 | 0 | 0 | 7 of 46 | 0 | 10 | 46 |
| Sonnet 5.5, `between_tools` | 9 / 10 | 0 | 0 | 38 of 48 | 1 | 2 | 48 |

Records, in the harness ([agent-evals](https://github.com/tramm/agent-evals)): `src/evals/runs/qa_agent@claude-haiku-5-5/1796042366-39026.jsonl` (disabled), `…/1796042380-39056.jsonl` (default), `src/evals/runs/qa_agent@claude-sonnet-5-5/1796042407-39119.jsonl` (default), `…/1796042436-39181.jsonl` (`between_tools`).
Counted from the run logs with the records' run ids.

**What it shows:**
- **The Nova failure mode did not appear.** There was no reply that was text instead of a tool call, and no `<thinking>` tags or call markup in any reply's text, in 40 runs and 172 model calls, with thinking on or off.
- **Claude writes a short note next to its tool calls.** With thinking off (Haiku `disabled`, Sonnet `between_tools`), almost every tool call comes with a sentence of text; with thinking on, the reasoning goes into thinking blocks instead. The note goes to `Result.text`, but the reply has tool calls, so the loop dispatches them; nothing breaks.
- **The last turn, twice:**
  - On Haiku (thinking on) the forced `submit_answer` was sent and the model called it.
  - On Sonnet (`between_tools`) the adapter sent `auto` (the downgrade, recorded as `tool_choice_sent: {"type": "auto"}`), and the model still called `submit_answer`.
  - Both runs completed.
- **Stored assistant turns replay unchanged.** Thinking blocks were sent back as returned in multi-call runs (23 on Haiku, 10 and 2 on Sonnet) with no request rejected. This confirms the replay point of step 4.
- **Caching works.** Haiku with thinking off: 21,703 tokens per run, of which 13,405 cached and 7,689 written to the cache. Sonnet (default thinking): 32,347 per run, 21,982 cached, 9,705 written.
- **Not settled here:** how a spend-cap 429 is told from a rate-limit 429 (none occurred).

At ten questions and one trial, the accuracy column is not a result; the
counts of reply shapes are what this probe is for.
