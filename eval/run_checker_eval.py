"""Evaluate fact_checker (check_sections) against hand-written test cases.

Requires a real OPENAI_API_KEY in the environment. Do not run in CI.
Usage:
    python eval/run_checker_eval.py
"""

import json
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.graph import check_sections


def main() -> None:
    cases_path = ROOT / "eval" / "cases.json"
    cases = json.loads(cases_path.read_text())

    tp = fp = fn = tn = 0
    per_type_total: dict[str, int] = defaultdict(int)
    per_type_hit: dict[str, int] = defaultdict(int)

    for case in cases:
        url = "https://example.com/source"
        draft = f"## Section\n{case['report_sentence']}\n\n## References\n[1] {url}"
        sources = [{"subtask": "eval", "url": url, "title": "Eval", "content": case["source_text"]}]
        unchecked: list[str] = []
        issues = check_sections(draft, [url], sources, unchecked)
        if unchecked:
            raise SystemExit("A fact-check call failed; results would be skewed. Re-run the eval.")
        flagged = len(issues) > 0
        expected = case["expected_flag"]

        if expected and flagged:
            tp += 1
        elif not expected and flagged:
            fp += 1
        elif expected and not flagged:
            fn += 1
        else:
            tn += 1

        if expected:
            mtype = case["mismatch_type"]
            per_type_total[mtype] += 1
            if flagged:
                per_type_hit[mtype] += 1

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0

    lines = [
        f"# Fact-Checker Eval Results ({date.today().isoformat()})",
        "",
        f"- **Cases:** {len(cases)} (TP={tp}, FP={fp}, FN={fn}, TN={tn})",
        f"- **Precision:** {precision:.2%}",
        f"- **Recall:** {recall:.2%}",
        "",
        "## Per-Type Recall",
        "",
        "| Mismatch Type | Caught | Total | Recall |",
        "|---|---:|---:|---:|",
    ]
    for mtype, total in sorted(per_type_total.items()):
        hit = per_type_hit[mtype]
        r = hit / total if total else 0.0
        lines.append(f"| `{mtype}` | {hit} | {total} | {r:.2%} |")

    report = "\n".join(lines) + "\n"
    print(report)
    (ROOT / "eval" / "RESULTS.md").write_text(report)


if __name__ == "__main__":
    main()
