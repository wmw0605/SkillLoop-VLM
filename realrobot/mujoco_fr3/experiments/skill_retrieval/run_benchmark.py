"""Run retrieval ablations and the Top-k versus static-prompt planning study."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import pathlib
import platform
import statistics
import subprocess
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Any


ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

from catalog_retrieval import retrieve_entries
import rag_plan_qwen3
from dashscope_client import model_name


DEFAULT_TASKS = pathlib.Path(__file__).with_name("tasks.json")
RECOVERY_CASES = [
    ("R01", "IK求解失败，目标位置不可达", "recover_unreachable_target"),
    ("R02", "机械臂无法到达预接近位姿", "recover_unreachable_target"),
    ("R03", "目标点超出工作空间", "recover_unreachable_target"),
    ("R04", "夹爪闭合后物体滑落", "recover_grasp_failure"),
    ("R05", "目标没有随夹爪抬起", "recover_grasp_failure"),
    ("R06", "抓取后未检测到稳定夹持", "recover_grasp_failure"),
    ("R07", "按钮没有产生状态变化", "recover_no_expected_state_change"),
    ("R08", "推动后物体位移低于阈值", "recover_no_expected_state_change"),
    ("R09", "旋转角度没有达到要求", "recover_no_expected_state_change"),
    ("R10", "Place前没有已夹持目标", "recover_unsatisfied_precondition"),
    ("R11", "执行Push时夹爪仍持有其他物体", "recover_unsatisfied_precondition"),
    ("R12", "动作缺少必要目标参数", "recover_unsatisfied_precondition"),
]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=pathlib.Path, default=DEFAULT_TASKS)
    parser.add_argument("--output-dir", type=pathlib.Path)
    parser.add_argument("--suite", choices=["local", "main", "all"], default="all")
    parser.add_argument("--model", type=str, default="")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=900)
    args = parser.parse_args()
    if args.workers <= 0 or args.repeats <= 0 or args.max_new_tokens <= 0:
        parser.error("workers, repeats, and max-new-tokens must be positive")
    if args.limit < 0:
        parser.error("limit must be non-negative")
    return args


def _read_dataset(path: pathlib.Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if len(payload.get("tasks", [])) != 60:
        raise ValueError("Expected the fixed 60-task dataset")
    return payload


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _normalize_actions(plan: dict[str, Any]) -> list[str]:
    normalized: list[str] = []
    for step in plan.get("steps", []):
        if not isinstance(step, dict):
            continue
        action = str(step.get("action", "")).strip().lower()
        if action == "pick_and_place":
            normalized.extend(["pick", "place"])
        else:
            normalized.append(action)
    return normalized


def _validate_plan(plan: dict[str, Any], targets: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    steps = plan.get("steps")
    if not isinstance(steps, list) or not steps:
        return ["steps must be a non-empty list"]
    labels = {str(item["label"]) for item in targets}
    non_pickup = {"盘子", "红色按钮"}
    held = False
    for index, step in enumerate(steps):
        if not isinstance(step, dict):
            errors.append(f"step {index} is not an object")
            continue
        action = str(step.get("action", "")).strip().lower()
        if action not in {"pick", "place", "push", "press", "pull", "rotate", "pick_and_place"}:
            errors.append(f"step {index} unsupported action {action!r}")
            continue
        if action in {"pick", "push", "pull", "rotate", "pick_and_place"}:
            label = step.get("target_label")
            if label not in labels or label in non_pickup:
                errors.append(f"step {index} invalid target_label {label!r}")
        if action == "pick":
            if held:
                errors.append(f"step {index} pick while holding")
            held = True
        elif action == "place":
            if not held:
                errors.append(f"step {index} place without held object")
            held = False
            if not _finite_vector(step.get("place_xyz"), 3):
                errors.append(f"step {index} invalid place_xyz")
        elif action == "pick_and_place":
            if held:
                errors.append(f"step {index} pick_and_place while holding")
            if not _finite_vector(step.get("place_xyz"), 3):
                errors.append(f"step {index} invalid place_xyz")
        elif action in {"push", "pull"}:
            if held:
                errors.append(f"step {index} {action} while holding")
            if not _finite_vector(step.get("direction"), (2, 3)):
                errors.append(f"step {index} invalid direction")
            if not _positive(step.get("distance")):
                errors.append(f"step {index} invalid distance")
        elif action == "rotate":
            if held:
                errors.append(f"step {index} rotate while holding")
            if not _nonzero(step.get("angle_degrees")):
                errors.append(f"step {index} invalid angle_degrees")
        elif action == "press":
            if held:
                errors.append(f"step {index} press while holding")
            label = step.get("target_label")
            point = step.get("target_point")
            if (label is None) == (point is None):
                errors.append(f"step {index} press needs one target selector")
            if label is not None and label not in labels:
                errors.append(f"step {index} invalid press label")
            if point is not None and not _finite_vector(point, 3):
                errors.append(f"step {index} invalid target_point")
    return errors


def _finite_vector(value: Any, length: int | tuple[int, ...]) -> bool:
    lengths = (length,) if isinstance(length, int) else length
    if not isinstance(value, (list, tuple)) or len(value) not in lengths:
        return False
    try:
        return all(math.isfinite(float(item)) for item in value)
    except (TypeError, ValueError):
        return False


def _positive(value: Any) -> bool:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(number) and number > 0


def _nonzero(value: Any) -> bool:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(number) and abs(number) > 1e-9


def _lcs_length(left: list[str], right: list[str]) -> int:
    table = [[0] * (len(right) + 1) for _ in range(len(left) + 1)]
    for i, lhs in enumerate(left, start=1):
        for j, rhs in enumerate(right, start=1):
            table[i][j] = (
                table[i - 1][j - 1] + 1
                if lhs == rhs
                else max(table[i - 1][j], table[i][j - 1])
            )
    return table[-1][-1]


def _sequence_f1(predicted: list[str], gold: list[str]) -> float:
    match = _lcs_length(predicted, gold)
    if not predicted or not gold:
        return float(predicted == gold)
    precision = match / len(predicted)
    recall = match / len(gold)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def _run_local_retrieval(
    tasks: list[dict[str, Any]], output_dir: pathlib.Path
) -> dict[str, Any]:
    skills = rag_plan_qwen3._read_catalog(rag_plan_qwen3.SKILLS_JSON_PATH)
    recoveries = rag_plan_qwen3._read_catalog(
        rag_plan_qwen3.RECOVERY_TEMPLATES_JSON_PATH
    )
    samples: list[dict[str, Any]] = []
    summary: dict[str, Any] = {"skills": {}, "recoveries": {}}
    for k in (1, 2, 3, 4, 6):
        recalls: list[float] = []
        complete: list[float] = []
        contexts: list[int] = []
        for task in tasks:
            gold = set(task["gold_actions"])
            _, _, report = rag_plan_qwen3._retrieve_catalog_contexts(
                task=task["task"],
                feedback="",
                mode="topk",
                skill_top_k=k,
                recovery_top_k=2,
            )
            selected_actions = [
                item["id"].removeprefix("atomic_")
                for item in report["selected_skills"]
            ]
            selected = set(selected_actions)
            recall = len(selected & gold) / len(gold)
            recalls.append(recall)
            complete.append(float(gold.issubset(selected)))
            contexts.append(report["context_chars"]["total"])
            samples.append(
                {
                    "task_id": task["id"],
                    "category": task["category"],
                    "k": k,
                    "gold_actions": task["gold_actions"],
                    "selected_actions": selected_actions,
                    "scores": [
                        item["score"] for item in report["selected_skills"]
                    ],
                    "recall": recall,
                    "complete_recall": gold.issubset(selected),
                    "context_chars": report["context_chars"]["total"],
                }
            )
        summary["skills"][str(k)] = {
            "mean_recall": statistics.fmean(recalls),
            "complete_recall_rate": statistics.fmean(complete),
            "mean_context_chars": statistics.fmean(contexts),
        }

    for k in (1, 2, 4):
        correct = 0
        for case_id, query, expected in RECOVERY_CASES:
            hits = retrieve_entries(query, recoveries, k)
            selected_ids = [entry["id"] for entry, _ in hits]
            correct += int(expected in selected_ids)
        summary["recoveries"][str(k)] = {
            "recall_at_k": correct / len(RECOVERY_CASES),
            "cases": len(RECOVERY_CASES),
        }

    all_context = rag_plan_qwen3._retrieve_catalog_contexts(
        task="", feedback="", mode="all", skill_top_k=3, recovery_top_k=2
    )[2]["context_chars"]["total"]
    summary["static_context_chars"] = all_context
    (output_dir / "local_retrieval_samples.json").write_text(
        json.dumps(samples, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "local_retrieval_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def _planning_job(
    task: dict[str, Any],
    targets: list[dict[str, Any]],
    config: dict[str, Any],
    repeat: int,
    selected_model: str,
    max_new_tokens: int,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "job_id": f"{config['name']}:{task['id']}:{repeat}",
        "task_id": task["id"],
        "category": task["category"],
        "task": task["task"],
        "gold_actions": task["gold_actions"],
        "config": config["name"],
        "repeat": repeat,
        "model": selected_model,
    }
    try:
        skills_context, recovery_context, retrieval = (
            rag_plan_qwen3._retrieve_catalog_contexts(
                task=task["task"],
                feedback="",
                mode=config["mode"],
                skill_top_k=config["skill_top_k"],
                recovery_top_k=2,
            )
        )
        metadata: dict[str, Any] = {}
        plan = rag_plan_qwen3.llm_plan(
            task=task["task"],
            targets=targets,
            skills_context=skills_context,
            recovery_context=recovery_context,
            model=selected_model,
            max_new_tokens=max_new_tokens,
            metadata_out=metadata,
        )
        predicted = _normalize_actions(plan)
        validation_errors = _validate_plan(plan, targets)
        selected_actions = {
            item["id"].removeprefix("atomic_")
            for item in retrieval["selected_skills"]
        }
        gold_set = set(task["gold_actions"])
        record.update(
            {
                "status": "ok",
                "plan": plan,
                "predicted_actions": predicted,
                "exact_sequence": predicted == task["gold_actions"],
                "sequence_f1": _sequence_f1(predicted, task["gold_actions"]),
                "valid_plan": not validation_errors,
                "validation_errors": validation_errors,
                "retrieval_complete": gold_set.issubset(selected_actions),
                "retrieval": retrieval,
                "generation": metadata,
            }
        )
    except Exception as exc:
        record.update(
            {
                "status": "error",
                "error_type": type(exc).__name__,
                "error": str(exc)[:1000],
                "exact_sequence": False,
                "sequence_f1": 0.0,
                "valid_plan": False,
                "retrieval_complete": False,
            }
        )
    return record


def _read_completed(path: pathlib.Path) -> dict[str, dict[str, Any]]:
    completed: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return completed
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        completed[item["job_id"]] = item
    return completed


def _aggregate_planning(records: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[record["config"]].append(record)
    summary: dict[str, Any] = {}
    for config, items in sorted(grouped.items()):
        successful = [item for item in items if item["status"] == "ok"]
        usages = [item.get("generation", {}).get("usage", {}) for item in successful]
        latencies = [
            float(item.get("generation", {}).get("latency_seconds", 0.0))
            for item in successful
        ]
        context_chars = [
            int(item.get("retrieval", {}).get("context_chars", {}).get("total", 0))
            for item in successful
        ]
        summary[config] = {
            "jobs": len(items),
            "api_success_rate": len(successful) / len(items),
            "exact_sequence_rate": statistics.fmean(
                float(item["exact_sequence"]) for item in items
            ),
            "mean_sequence_f1": statistics.fmean(
                float(item["sequence_f1"]) for item in items
            ),
            "valid_plan_rate": statistics.fmean(
                float(item["valid_plan"]) for item in items
            ),
            "retrieval_complete_rate": statistics.fmean(
                float(item["retrieval_complete"]) for item in items
            ),
            "mean_latency_seconds": statistics.fmean(latencies) if latencies else None,
            "median_latency_seconds": statistics.median(latencies) if latencies else None,
            "mean_context_chars": statistics.fmean(context_chars) if context_chars else None,
            "prompt_tokens": sum(int(usage.get("prompt_tokens", 0)) for usage in usages),
            "completion_tokens": sum(
                int(usage.get("completion_tokens", 0)) for usage in usages
            ),
            "total_tokens": sum(int(usage.get("total_tokens", 0)) for usage in usages),
        }
        category_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in items:
            category_groups[item["category"]].append(item)
        summary[config]["by_category"] = {
            category: {
                "jobs": len(category_items),
                "exact_sequence_rate": statistics.fmean(
                    float(item["exact_sequence"]) for item in category_items
                ),
                "mean_sequence_f1": statistics.fmean(
                    float(item["sequence_f1"]) for item in category_items
                ),
                "valid_plan_rate": statistics.fmean(
                    float(item["valid_plan"]) for item in category_items
                ),
            }
            for category, category_items in sorted(category_groups.items())
        }
    return summary


def _write_summary_csv(summary: dict[str, Any], path: pathlib.Path) -> None:
    fields = [
        "config",
        "jobs",
        "api_success_rate",
        "exact_sequence_rate",
        "mean_sequence_f1",
        "valid_plan_rate",
        "retrieval_complete_rate",
        "mean_latency_seconds",
        "mean_context_chars",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for config, metrics in summary.items():
            writer.writerow({"config": config, **{key: metrics.get(key) for key in fields[1:]}})


def _run_planning(
    tasks: list[dict[str, Any]],
    targets: list[dict[str, Any]],
    output_dir: pathlib.Path,
    selected_model: str,
    workers: int,
    repeats: int,
    max_new_tokens: int,
) -> dict[str, Any]:
    configs = [
        {"name": "topk_k4", "mode": "topk", "skill_top_k": 4},
        {"name": "static_all", "mode": "all", "skill_top_k": 6},
    ]
    path = output_dir / "planning_records.jsonl"
    completed = _read_completed(path)
    jobs = [
        (task, config, repeat)
        for task in tasks
        for repeat in range(repeats)
        for config in configs
        if f"{config['name']}:{task['id']}:{repeat}" not in completed
    ]
    lock = threading.Lock()
    print(
        json.dumps(
            {
                "planning_jobs_total": len(configs) * len(tasks) * repeats,
                "already_complete": len(completed),
                "jobs_to_run": len(jobs),
                "workers": workers,
                "model": selected_model,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(
                _planning_job,
                task,
                targets,
                config,
                repeat,
                selected_model,
                max_new_tokens,
            ): (task["id"], config["name"], repeat)
            for task, config, repeat in jobs
        }
        for finished, future in enumerate(as_completed(futures), start=1):
            record = future.result()
            completed[record["job_id"]] = record
            with lock, path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
            print(
                f"[{finished}/{len(jobs)}] {record['job_id']} "
                f"status={record['status']} exact={record['exact_sequence']} "
                f"valid={record['valid_plan']}",
                flush=True,
            )
    records = list(completed.values())
    summary = _aggregate_planning(records)
    (output_dir / "planning_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _write_summary_csv(summary, output_dir / "planning_summary.csv")
    return summary


def main() -> int:
    args = _parse_args()
    task_path = args.tasks.expanduser().resolve()
    dataset = _read_dataset(task_path)
    tasks = dataset["tasks"][: args.limit or None]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = (
        args.output_dir or pathlib.Path(__file__).with_name("results") / stamp
    ).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_model = model_name(args.model or None)
    manifest = {
        "created_at": datetime.now().astimezone().isoformat(),
        "suite": args.suite,
        "model": selected_model,
        "tasks": len(tasks),
        "repeats": args.repeats,
        "workers": args.workers,
        "max_new_tokens": args.max_new_tokens,
        "dataset": str(task_path),
        "dataset_sha256": _sha256(task_path),
        "git_commit": _git_commit(),
        "python": platform.python_version(),
        "retriever": "character_ngram_tfidf_with_exact_phrase_boost",
        "configs": ["topk_k4", "static_all"],
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    combined: dict[str, Any] = {"manifest": manifest}
    if args.suite in {"local", "all"}:
        combined["local_retrieval"] = _run_local_retrieval(tasks, output_dir)
    if args.suite in {"main", "all"}:
        combined["planning"] = _run_planning(
            tasks=tasks,
            targets=dataset["targets"],
            output_dir=output_dir,
            selected_model=selected_model,
            workers=args.workers,
            repeats=args.repeats,
            max_new_tokens=args.max_new_tokens,
        )
    (output_dir / "experiment_summary.json").write_text(
        json.dumps(combined, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"output_dir": str(output_dir), "complete": True}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
