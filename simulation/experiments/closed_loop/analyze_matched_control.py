"""Summarize the paired equal-card-count retrieval control after trials complete."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path


CONDITIONS = ("full", "matched_random")
NUMERIC_FIELDS = (
    "replans",
    "invalid_skill_calls",
    "prompt_tokens",
    "total_tokens",
    "planner_latency_seconds",
)


def _truth(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes"}:
        return True
    if normalized in {"0", "false", "no"}:
        return False
    raise ValueError(f"Invalid success value: {value!r}")


def analyze(path: Path) -> dict[str, object]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    selected = [row for row in rows if row.get("condition") in CONDITIONS]
    completed = [row for row in selected if row.get("status") == "completed"]
    by_condition: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in completed:
        by_condition[row["condition"]].append(row)

    summary: dict[str, object] = {
        "source": str(path),
        "planned_rows": {name: sum(row.get("condition") == name for row in selected) for name in CONDITIONS},
        "completed_rows": {name: len(by_condition[name]) for name in CONDITIONS},
        "conditions": {},
    }
    for name in CONDITIONS:
        condition_rows = by_condition[name]
        successes = [_truth(row["success"]) for row in condition_rows]
        metrics = {}
        for field in NUMERIC_FIELDS:
            values = [float(row[field]) for row in condition_rows if row.get(field, "").strip()]
            metrics[field] = {
                "n": len(values),
                "mean": statistics.fmean(values) if values else None,
            }
        summary["conditions"][name] = {
            "n": len(condition_rows),
            "successes": sum(successes),
            "success_rate": sum(successes) / len(successes) if successes else None,
            "metrics": metrics,
        }

    paired: dict[tuple[str, str], dict[str, str]] = {}
    for row in completed:
        paired[(row["task_id"], row["seed"], row["condition"])] = row
    full_only = random_only = both_success = both_failure = 0
    pair_count = 0
    for task_id, seed in sorted({(row["task_id"], row["seed"]) for row in completed}):
        full = paired.get((task_id, seed, "full"))
        random_control = paired.get((task_id, seed, "matched_random"))
        if full is None or random_control is None:
            continue
        pair_count += 1
        left, right = _truth(full["success"]), _truth(random_control["success"])
        both_success += int(left and right)
        both_failure += int(not left and not right)
        full_only += int(left and not right)
        random_only += int(right and not left)
    summary["paired_success_table"] = {
        "n_pairs": pair_count,
        "both_success": both_success,
        "full_only_success": full_only,
        "matched_random_only_success": random_only,
        "both_failure": both_failure,
    }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--schedule",
        type=Path,
        default=Path(__file__).with_name("trial_schedule.csv"),
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = analyze(args.schedule)
    rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
