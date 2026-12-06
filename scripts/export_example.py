"""Run one research topic, auto-approve at the human gate, and save to docs/example_report.md.

Requires real OPENAI_API_KEY and TAVILY_API_KEY. Do not run in CI.
Usage:
    python scripts/export_example.py [--topic "..."]
"""

import argparse
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from agent.graph import build_graph


def main() -> None:
    parser = argparse.ArgumentParser(description="Export an example approved research report.")
    parser.add_argument(
        "--topic",
        default="Impact of AI agents on software engineering jobs",
        help="Research topic to run.",
    )
    args = parser.parse_args()

    g = build_graph(MemorySaver())
    config = {"configurable": {"thread_id": str(uuid.uuid4())}, "max_concurrency": 10}
    out = g.invoke({"topic": args.topic}, config)
    while "__interrupt__" in out:
        out = g.invoke(Command(resume={"action": "approve"}), config)

    report = out.get("draft", "")
    dest = ROOT / "docs" / "example_report.md"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(report.rstrip() + "\n")
    print(f"Saved approved report to {dest}")


if __name__ == "__main__":
    main()
