"""Run the full research graph in-process with MemorySaver and print a per-node timing table.

Usage:
    python scripts/benchmark.py [--topic "..."] [--save]
"""

import argparse
import sys
import time
import uuid
from collections import defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from agent.graph import _timing_sink, build_graph


def format_table(timings: list[tuple[str, float]], wall_seconds: float) -> str:
    by_node: dict[str, list[float]] = defaultdict(list)
    for name, dt in timings:
        by_node[name].append(dt)

    lines = [
        "| Node | Calls | Sum (s) | Avg (s) |",
        "|---|---:|---:|---:|",
    ]
    for name, durations in by_node.items():
        total = sum(durations)
        avg = total / len(durations)
        lines.append(f"| `{name}` | {len(durations)} | {total:.2f} | {avg:.2f} |")
    lines.append(f"\n**Total wall time:** {wall_seconds:.2f}s")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark the research graph.")
    parser.add_argument(
        "--topic",
        default="Impact of AI agents on software engineering jobs",
        help="Research topic to benchmark.",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Append the timing table and date to docs/benchmarks.md.",
    )
    args = parser.parse_args()

    g = build_graph(MemorySaver())
    config = {"configurable": {"thread_id": str(uuid.uuid4())}, "max_concurrency": 10}
    timings: list[tuple[str, float]] = []
    token = _timing_sink.set(timings)
    t0 = time.perf_counter()
    try:
        out = g.invoke({"topic": args.topic}, config)
        while "__interrupt__" in out:
            out = g.invoke(Command(resume={"action": "approve"}), config)
    finally:
        wall = time.perf_counter() - t0
        _timing_sink.reset(token)

    table = format_table(timings, wall)
    print(f"\nTopic: {args.topic}\n")
    print(table)

    if args.save:
        bench_path = ROOT / "docs" / "benchmarks.md"
        bench_path.parent.mkdir(parents=True, exist_ok=True)
        header = f"## {date.today().isoformat()} — {args.topic}\n\n"
        existing = bench_path.read_text() if bench_path.exists() else "# Benchmarks\n\n"
        if "not run yet" in existing.lower():
            existing = "# Benchmarks\n\n"
        bench_path.write_text(existing.rstrip() + "\n\n" + header + table + "\n")
        print(f"\nSaved to {bench_path}")


if __name__ == "__main__":
    main()
