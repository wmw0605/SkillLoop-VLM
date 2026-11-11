"""Aggregate completed closed-loop trials by planned disturbance type and intensity."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def _truth(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes"}


def analyze(path: Path) -> dict[str, object]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    completed = [row for row in rows if row.get("status") == "completed"]
    groups: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in completed:
        groups[(
            row["condition"],
            row["active_disturbance_type"],
            row["active_disturbance_intensity"],
        )].append(row)
    strata = []
    for (condition, event_type, intensity), group in sorted(groups.items()):
        successes = sum(_truth(row["success"]) for row in group)
        receipts = [row for row in group if row.get("disturbance_triggered", "").strip()]
        strata.append({
            "condition": condition,
            "event_type": event_type,
            "intensity": intensity,
            "n": len(group),
            "successes": successes,
            "success_rate": successes / len(group),
            "trigger_receipts": len(receipts),
            "actually_triggered": sum(_truth(row["disturbance_triggered"]) for row in receipts),
        })
    return {"source": str(path), "completed_rows": len(completed), "strata": strata}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--schedule", type=Path, default=Path(__file__).with_name("trial_schedule.csv")
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rendered = json.dumps(analyze(args.schedule), ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
