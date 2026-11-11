"""Create a paired, unrun trial schedule for the six-task closed-loop study.

This script never calls a model or simulates a trial.  The CSV is a protocol
artifact: every row starts as pending until a real run supplies evidence.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
ACTIVE_DISTURBANCE_TYPES = ("pose_shift", "state_break", "occlusion", "contact")
ACTIVE_DISTURBANCE_INTENSITIES = ("mild", "moderate", "severe")
TASKS = (
    (1, "将绿色方块放到黄色方块上。", "ur5e_robotiq_table_five_cubes.xml"),
    (2, "将绿色方块放到距离其最远的方块上。", "ur5e_robotiq_table_five_cubes.xml"),
    (3, "将苹果放到盘子里。", "ur5e_robotiq_table_grasp_robust.xml"),
    (4, "按照红黄蓝绿的顺序将方块堆叠到二维码上。", "ur5e_robotiq_table_five_cubes.xml"),
    (5, "将苹果放到盘子里。", "ur5e_robotiq_table_grasp_robust.xml"),
    (6, "将盘子清空然后将苹果放到盘子里。", "ur5e_robotiq_table_grasp_robust.xml"),
)
CONDITIONS = (
    ("full", "sam2", "topk", "structured", 4, 2, 900, 1),
    ("no_failure_query", "sam2", "topk", "task_only", 4, 2, 900, 1),
    ("matched_random", "sam2", "matched_random", "structured", 4, 2, 900, 1),
    ("bbox_mask", "bbox", "topk", "structured", 4, 2, 900, 1),
    ("static_catalog", "sam2", "all", "structured", 6, 4, 900, 1),
    ("no_feedback", "sam2", "topk", "structured", 4, 2, 900, 0),
)
FIELDS = (
    "trial_id", "task_id", "task", "scene_xml", "seed", "condition",
    "mask_mode", "retrieval_mode", "recovery_query_mode", "skill_top_k",
    "recovery_top_k", "planner_max_new_tokens", "max_replans", "status",
    "active_disturbance_type", "active_disturbance_intensity",
    "run_dir", "success", "replans", "disturbance_triggered", "disturbance_trigger_reason",
    "invalid_skill_calls", "prompt_tokens",
    "total_tokens", "planner_latency_seconds", "failure_reason",
)


def prepare(output: Path, seeds: int) -> int:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for task_id, task, scene in TASKS:
            if not (ROOT / scene).is_file():
                raise FileNotFoundError(ROOT / scene)
            for seed in range(seeds):
                active_disturbance_type = ACTIVE_DISTURBANCE_TYPES[seed % len(ACTIVE_DISTURBANCE_TYPES)]
                active_disturbance_intensity = ACTIVE_DISTURBANCE_INTENSITIES[
                    seed % len(ACTIVE_DISTURBANCE_INTENSITIES)
                ]
                for (condition, mask_mode, retrieval_mode, recovery_query_mode,
                     skill_top_k, recovery_top_k, planner_max_new_tokens,
                     max_replans) in CONDITIONS:
                    trial_key = f"task{task_id:02d}-seed{seed:03d}-{condition}"
                    writer.writerow({
                        "trial_id": hashlib.sha256(trial_key.encode()).hexdigest()[:16],
                        "task_id": task_id, "task": task, "scene_xml": scene,
                        "seed": seed, "condition": condition,
                        "mask_mode": mask_mode, "retrieval_mode": retrieval_mode,
                        "recovery_query_mode": recovery_query_mode,
                        "skill_top_k": skill_top_k,
                        "recovery_top_k": recovery_top_k,
                        "planner_max_new_tokens": planner_max_new_tokens,
                        "max_replans": max_replans, "status": "pending",
                        "active_disturbance_type": active_disturbance_type,
                        "active_disturbance_intensity": active_disturbance_intensity,
                        "run_dir": "", "success": "", "replans": "",
                        "disturbance_triggered": "", "disturbance_trigger_reason": "",
                        "invalid_skill_calls": "", "prompt_tokens": "", "total_tokens": "",
                        "planner_latency_seconds": "", "failure_reason": "",
                    })
    return len(TASKS) * seeds * len(CONDITIONS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=40)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("trial_schedule.csv"))
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    print(f"prepared {prepare(args.output, args.seeds)} pending trial rows: {args.output}")
