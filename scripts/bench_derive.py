"""What the runtime's own bookkeeping costs per step as a run's log grows
(work plan Part 2, step 4, and its addendum).

    PYTHONPATH=src:tests uv run python scripts/bench_derive.py [--sizes 10,100,1000,10000] [--result-bytes 2000]

Each log is RunStarted, then whole turns: a model call asking for one tool
(ModelCallStarted, ModelCallFinished) and that tool call (ToolCallStarted,
ToolCallFinished, with a result of --result-bytes of text).

Measured per log length:
- `derive`: replays the whole log; once per step.
- append: `FileEventRepository._append`, which re-reads the file to count its
  lines for `seq`, writes one line and fsyncs; twice per step (Started,
  Finished). Each repetition first puts the file back to the same length, untimed.
- per step: one derive plus two appends, against the threshold (1% of a median
  model call; 13 ms for gpt-5.6-luna at about 1.3 s per call, docs/decisions.md
  "replay").
- `restore`: read and parse the file; what a resume pays once.

No model calls.
"""

import argparse
import statistics
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

from builders import make_agent, make_agent_config, make_tool_call
from log_builders import (
    make_run,
    model_call_with_tools,
    run_started,
    tool_call,
    write_run,
)

from tether.event_repo import FileEventRepository
from tether.events import Event, ToolCallStarted

THRESHOLD_S = 0.013  # 1% of a ~1.3 s model call


def build_log(events: int, result_bytes: int) -> list[Event]:
    log: list[Event] = [run_started()]
    text = "x" * result_bytes
    turn = 0
    while len(log) + 4 <= max(events, 5):
        call = make_tool_call(id=f"call_{turn}", name="get_weather", arguments={"city": "Chennai"})
        log += [*model_call_with_tools(call), *tool_call(call, raw=text)]
        turn += 1
    return log


def median_time(
    fn: Callable[[], object], min_reps: int = 5, budget_s: float = 2.0, before: Callable[[], object] | None = None
) -> float:
    """Median of fn's time; `before` runs untimed ahead of each repetition."""
    times: list[float] = []
    started = time.perf_counter()
    while len(times) < min_reps or (time.perf_counter() - started < budget_s and len(times) < 200):
        if before:
            before()
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def ms(seconds: float) -> str:
    return f"{seconds * 1000:.3f} ms"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", default="10,100,1000,10000")
    parser.add_argument("--result-bytes", type=int, default=2000)
    args = parser.parse_args()
    config = make_agent_config(max_turns=10**6, input_token_budget=10**12, output_token_budget=10**12)
    agent = make_agent(config=config)
    appended = ToolCallStarted(tool_call=make_tool_call(id="call_x", name="get_weather", arguments={"city": "Pune"}))

    print(f"Tool results of {args.result_bytes} bytes. Threshold {THRESHOLD_S * 1000:.0f} ms per step "
          "(one derive and two appends).\n")
    print("| Events | Turns | derive, median | append, median | per step | per step / threshold | restore, median |")
    print("|---|---|---|---|---|---|---|")
    with tempfile.TemporaryDirectory() as folder:
        for size in [int(s) for s in args.sizes.split(",")]:
            log = build_log(size, args.result_bytes)
            run = make_run(*log)
            agent.derive(run)  # warm up
            derive_s = median_time(lambda run=run: agent.derive(run))

            run_id = write_run(Path(folder), log, id=f"1.0_bench{size}")
            repo = FileEventRepository(folder)
            file = Path(folder) / f"{run_id}.jsonl"
            original = file.read_bytes()
            append_s = median_time(
                lambda repo=repo, run_id=run_id: repo._append(appended, run_id),  # pyright: ignore[reportPrivateUsage]
                before=lambda file=file, original=original: file.write_bytes(original),
            )
            file.write_bytes(original)
            restore_s = median_time(lambda repo=repo, run_id=run_id: repo.restore(run_id))

            step_s = derive_s + 2 * append_s
            turns = (len(log) - 1) // 4
            print(f"| {len(log):,} | {turns:,} | {ms(derive_s)} | {ms(append_s)} | {ms(step_s)} "
                  f"| {step_s / THRESHOLD_S:.2f} | {ms(restore_s)} |")


if __name__ == "__main__":
    main()
