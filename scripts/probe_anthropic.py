"""What Claude models accept, checked live (work plan Part 3, step 4).

    uv run python scripts/probe_anthropic.py

Six small requests (max_tokens 300), one tool, through the SDK directly:
forced tool choice with thinking off and on, and the thinking settings, on
claude-haiku-5-5 and claude-sonnet-5-5. Prints one line per request: accepted
(with the stop reason and the blocks returned) or the API's error. Costs well
under a cent. Reads ANTHROPIC_API_KEY from the repository's .env, which overrides
the shell.
"""

import os
from pathlib import Path
from typing import Any

import anthropic

ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


def load_env(path: Path = ENV_FILE) -> None:
    """KEY=VALUE lines of the git-ignored .env into the environment."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ[key.strip().removeprefix("export ").strip()] = value.strip().strip("\"'")

TOOL = {
    "name": "submit_result",
    "description": "Submit the final answer.",
    "input_schema": {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]},
}
MESSAGES = [{"role": "user", "content": "What is 2 + 2? Submit the answer with the tool."}]
FORCED = {"type": "tool", "name": "submit_result"}
AUTO = {"type": "auto"}

CASES: list[tuple[str, str, dict[str, Any], dict[str, Any] | None]] = [
    ("haiku: forced tool, thinking disabled", "claude-haiku-5-5", FORCED, {"type": "disabled"}),
    ("haiku: forced tool, thinking default", "claude-haiku-5-5", FORCED, None),
    ("haiku: auto, thinking disabled", "claude-haiku-5-5", AUTO, {"type": "disabled"}),
    ("sonnet: forced tool, thinking default", "claude-sonnet-5-5", FORCED, None),
    ("sonnet: auto, thinking disabled", "claude-sonnet-5-5", AUTO, {"type": "disabled"}),
    ("sonnet: auto, thinking between_tools", "claude-sonnet-5-5", AUTO, {"type": "between_tools"}),
]


def main() -> None:
    load_env()
    client = anthropic.Anthropic(max_retries=0)
    for label, model, choice, thinking in CASES:
        request: dict[str, Any] = {"model": model, "max_tokens": 300, "messages": MESSAGES,
                                   "tools": [TOOL], "tool_choice": choice}
        if thinking is not None:
            request["thinking"] = thinking
        create: Any = client.messages.create
        try:
            response: Any = create(**request)
            blocks = [b.type for b in response.content]
            print(f"{label}: accepted; stop_reason={response.stop_reason}; blocks={blocks}")
        except anthropic.APIStatusError as error:
            body: Any = error.body
            message = body.get("error", {}).get("message") if isinstance(body, dict) else str(error)
            print(f"{label}: {error.status_code} {message}")


if __name__ == "__main__":
    main()
