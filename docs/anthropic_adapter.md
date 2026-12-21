# Anthropic Messages adapter: design tables

_Written 30 Nov 2026 as the adapter's design, table first, before the code; kept as
the reference for what it renders, how it reads stop reasons and usage, and how it
maps errors. Choices that outlived the review are entries in `docs/decisions.md`._

The adapter is a fourth `Model` (`render`, `send`, `parse`) and a `Provider`, in
`src/tether/anthropic/`, beside `openai/` and `converse/`. Installed SDK:
`anthropic` 0.120.2. Sources: the Claude API reference (cached 3 Nov 2026) and the
installed SDK.

Checked live on 30 Nov: Claude Haiku 5.5 accepts a forced tool choice with thinking
disabled or on; Sonnet 5.5 rejects a forced tool choice and `thinking: disabled`
(400s) and accepts `between_tools`; stored assistant turns, thinking blocks
included, replay unchanged.

- **Forced tool choice.** Claude Haiku 5.5 accepts it; Sonnet 5.5 and Opus 5.5
  return a 400. For models that reject it, the adapter sends `auto` instead and
  records what it sent (`tool_choice_sent`); `docs/decisions.md`.
- **Spend cap.** A spend-cap 429 is told from a rate-limit 429 by
  `error.details.error_code == "enforced_spend_limit_reached"` in the body (the API
  reference; §4). Not observed live.

## 1. Rendering

| Runtime item | Messages API | Notes |
|---|---|---|
| System prompt (first `Message`, role `system`) | top-level `system`, as text blocks | Not in `messages`. |
| User `Message` | `{"role": "user", "content": text}` | |
| `AssistantTurn` (opaque history) | `{"role": "assistant", "content": <the response's content blocks, unchanged>}` | Stored as the dicts the API returned (`model_dump`), replayed byte for byte. This already satisfies "history items are opaque": thinking blocks, if thinking is ever on, go back untouched. |
| `ToolResults` | **one** user message: a `tool_result` block per result, in call order: `{"type": "tool_result", "tool_use_id", "content": text, "is_error": bool}` | All results of a turn in one message: splitting them is legal but discourages parallel calls. |
| Tool result error flag | `"is_error": true` when `ToolResult.is_error` | The Messages API has the field, so a failed result reaches the model flagged, not only as text. Covers denials, expiries, tool errors, and a person's `is_error` resolution. |
| Last-turn notice | a `text` block **after** the `tool_result` blocks, in the same user message | Tool results must come first in their message. The adapter merges the notice into the results message itself, rather than relying on the API to merge two consecutive user messages. |
| Tool definitions | `{"name", "description", "input_schema"}` from the tool's schema | No `strict`: the strict-mode switch is OpenAI-only and stays off. |
| `tool_choice` `Auto` | `{"type": "auto"}` | |
| `tool_choice` `Named(name)` (the forced last turn) | `{"type": "tool", "name": name}` | Needs thinking disabled (§0). |
| Thinking | `{"type": "disabled"}` | §0. Not configurable in this part (not in scope: extended thinking). |
| Per-call output cap | `max_tokens` | Required by the API. |
| Sampling (`temperature`, …) | not sent | Rejected on current models. |
| Parallel tool calls | left on (default) | As for the other adapters. Tools still run one per action, in the model's order. |

## 2. Stop reasons

Against the runtime's stop-reason table (`docs/decisions.md`, "Stop-reason table"):

| `stop_reason` | Content | `StopReason` | Loop |
|---|---|---|---|
| `end_turn` | text | DONE | COMPLETED |
| `end_turn` | no text | EMPTY | FAILED |
| `stop_sequence` | as `end_turn` | DONE / EMPTY | as `end_turn` (no stop sequences are sent) |
| `tool_use` | `tool_use` blocks | TOOL_CALLS | dispatch; no blocks → zero calls, the loop fails the run as for Converse |
| `max_tokens` | any | TRUNCATED | FAILED |
| `refusal` | any | REFUSAL; `stop_details.category` and `.explanation` into `stop_detail` | REFUSED |
| `model_context_window_exceeded` | any | ERROR | FAILED (as on Converse) |
| `pause_turn` | any | ERROR ("unexpected pause_turn") | FAILED. Only server tools pause a turn, and none are sent. |
| anything else | any | ERROR ("unknown stop reason") | FAILED |

Text is the concatenation of `text` blocks without a separator (existing
decision). `thinking` blocks are kept in the `AssistantTurn` and never read as
text.

## 3. Usage

| API field | Runtime `usage` key | Notes |
|---|---|---|
| `input_tokens` + `cache_read_input_tokens` + `cache_creation_input_tokens` | `input_tokens` | **`input_tokens` alone excludes cached tokens.** Budgets read `input_tokens`, so wiring the field alone would undercount every cached call, silently. |
| `cache_read_input_tokens` | `cached_tokens` | As the other adapters, so the cost table's cached share works. |
| `cache_creation_input_tokens` | `cache_write_tokens` (new, optional key) | Written tokens cost 1.25× input (5-minute cache); the cost table needs them to total correctly. |
| `output_tokens` | `output_tokens` | |

**Caching:** a top-level `cache_control: {"type": "ephemeral"}` (automatic
caching: the last cacheable block is the breakpoint), sent on every request.
- Haiku 5.5 caches prefixes of 512 tokens or more; a system prompt plus tool definitions is already well over that.
- Checked: a non-zero cached share, and totals that match one raw response checked by hand.

**Possibly the same trap on Converse (to check, not in this part):** our Converse
adapter takes `inputTokens` alone. If Bedrock also reports cache reads outside
`inputTokens`, Converse budgets undercount cached calls today. Parked for a
separate check.

## 4. Errors and retries

| SDK exception (HTTP) | Runtime | Retried by `src/tether/retry.py` |
|---|---|---|
| `RateLimitError` (429) | `ApiTransientError` (`ApiRateLimitError`) | yes, **except a spend-cap 429**: body `error.details.error_code == "enforced_spend_limit_reached"` (no `retry-after` header; retrying cannot help until access resumes). That is a permanent `ApiError` with that code; the eval runners stop on it. Built 1 Dec from the API reference; not observed live. |
| `OverloadedError` (529), `ServiceUnavailableError` (503), `InternalServerError` (500 and other 5xx), `DeadlineExceededError` | `ApiTransientError` | yes |
| `APIConnectionError`, `APITimeoutError` | `ApiTransientError` | yes |
| `BadRequestError` (400), `AuthenticationError` (401), `PermissionDeniedError` (403), `NotFoundError` (404), 402, 413 | `ApiError`, permanent | no |

**SDK retries off.** The client is built with `max_retries=0`, as the OpenAI
provider does (`src/tether/openai/openai_provider.py:20`). Otherwise the SDK's two
retries would multiply ours (3 × 3 attempts), and retries would happen where the
runtime cannot see or record them. A spend-cap 429 is told apart by the body's
`error.details.error_code` (above; the OpenAI adapter does the same for
`insufficient_quota`).

## 5. Points for review

1. **The notice merged into the tool-results message** by the adapter, rather than sent as a separate user message (§1)? _Agreed 30 Nov._
2. **A new usage key, `cache_write_tokens`** (§3), shown in the cost table? _Agreed 30 Nov._
3. **Caching on by default** in this adapter, rather than as an option? _Agreed 30 Nov._
4. The Converse usage check is parked, not done here (§3)? _Agreed 30 Nov: parked._
