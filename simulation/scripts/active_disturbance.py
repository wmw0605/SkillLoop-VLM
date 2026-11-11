"""Seeded, auditable active-disturbance events for closed-loop benchmarks."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np


INTENSITIES = {
    "mild": {"shift_m": 0.05, "yaw_deg": 15.0, "force_n": 0.15, "duration_s": 0.08},
    "moderate": {"shift_m": 0.08, "yaw_deg": 35.0, "force_n": 0.35, "duration_s": 0.10},
    "severe": {"shift_m": 0.12, "yaw_deg": 60.0, "force_n": 0.60, "duration_s": 0.12},
}
EVENT_TYPES = ("none", "pose_shift", "state_break", "occlusion", "contact")


def build_event_plan(event_type: str, intensity: str, seed: int) -> dict[str, Any]:
    if event_type not in EVENT_TYPES:
        raise ValueError(f"Unsupported active disturbance type: {event_type}")
    if intensity not in INTENSITIES:
        raise ValueError(f"Unsupported active disturbance intensity: {intensity}")
    rng = np.random.default_rng(seed ^ 0x5A17)
    direction = rng.normal(size=2)
    direction /= max(float(np.linalg.norm(direction)), 1e-12)
    values = INTENSITIES[intensity]
    return {
        "event_type": event_type,
        "intensity": intensity,
        "seed": int(seed),
        "trigger_after_action": int(rng.integers(0, 3)),
        "direction_xy": [float(direction[0]), float(direction[1])],
        **values,
    }


def _free_joint_addresses(model: mujoco.MjModel, body_name: str) -> tuple[int, int] | None:
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0 or model.body_jntnum[body_id] != 1:
        return None
    joint_id = int(model.body_jntadr[body_id])
    if model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_FREE:
        return None
    return int(model.jnt_qposadr[joint_id]), int(model.jnt_dofadr[joint_id])


@dataclass
class ActiveDisturbanceScheduler:
    robot: Any
    event_type: str
    intensity: str
    seed: int
    report_path: Path
    plan: dict[str, Any] = field(init=False)
    events: list[dict[str, Any]] = field(default_factory=list)
    triggered: bool = False

    def __post_init__(self) -> None:
        self.plan = build_event_plan(self.event_type, self.intensity, self.seed)
        self._write_report()

    def _write_report(self) -> None:
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        self.report_path.write_text(
            json.dumps(
                {"plan": self.plan, "triggered": self.triggered, "events": self.events},
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    def after_action(self, action_index: int, action: str, target_label: str = "") -> None:
        if self.triggered or self.event_type == "none":
            return
        if action_index < int(self.plan["trigger_after_action"]):
            return
        event = self._apply(action_index, action, target_label)
        self.events.append(event)
        self.triggered = bool(event.get("applied"))
        self._write_report()

    def _apply(self, action_index: int, action: str, target_label: str) -> dict[str, Any]:
        base = {
            "event_type": self.event_type,
            "intensity": self.intensity,
            "action_index": int(action_index),
            "action": action,
            "target": target_label,
            "sim_time": float(self.robot.data.time),
        }
        if not target_label:
            return {**base, "applied": False, "reason": "action_has_no_target"}
        body_id = mujoco.mj_name2id(self.robot.model, mujoco.mjtObj.mjOBJ_BODY, target_label)
        if body_id < 0:
            return {**base, "applied": False, "reason": "target_body_not_found"}

        if self.event_type in {"pose_shift", "state_break"}:
            addresses = _free_joint_addresses(self.robot.model, target_label)
            if addresses is None:
                return {**base, "applied": False, "reason": "target_has_no_free_joint"}
            qposadr, dofadr = addresses
            before = self.robot.data.qpos[qposadr:qposadr + 7].copy()
            scale = 1.0 if self.event_type == "pose_shift" else 0.5
            delta = np.asarray(self.plan["direction_xy"]) * float(self.plan["shift_m"]) * scale
            self.robot.data.qpos[qposadr:qposadr + 2] += delta
            yaw = math.radians(float(self.plan["yaw_deg"]) * scale)
            self.robot.data.qpos[qposadr + 3:qposadr + 7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
            self.robot.data.qvel[dofadr:dofadr + 6] = 0
            mujoco.mj_forward(self.robot.model, self.robot.data)
            after = self.robot.data.qpos[qposadr:qposadr + 7].copy()
            return {**base, "applied": True, "before_qpos": before.tolist(), "after_qpos": after.tolist()}

        if self.event_type == "contact":
            direction = np.asarray(self.plan["direction_xy"], dtype=np.float64)
            force = np.array([direction[0], direction[1], 0.0]) * float(self.plan["force_n"])
            self.robot.data.xfrc_applied[body_id, :3] = force
            steps = max(int(float(self.plan["duration_s"]) / self.robot.model.opt.timestep), 1)
            for _ in range(steps):
                self.robot._step()
            self.robot.data.xfrc_applied[body_id, :] = 0
            return {**base, "applied": True, "force_n": force.tolist(), "physics_steps": steps}

        if self.event_type == "occlusion":
            occluder_id = mujoco.mj_name2id(
                self.robot.model, mujoco.mjtObj.mjOBJ_BODY, "task_occluder"
            )
            if occluder_id < 0 or self.robot.model.body_jntnum[occluder_id] != 0:
                return {**base, "applied": False, "reason": "static_occluder_unavailable"}
            target = self.robot.data.body(target_label).xpos.copy()
            position = target.copy()
            position[0] += 0.07
            position[1] += float(self.plan["direction_xy"][1]) * 0.025
            position[2] = max(float(target[2]) + 0.035, 0.81)
            self.robot.model.body_pos[occluder_id] = position
            mujoco.mj_forward(self.robot.model, self.robot.data)
            return {**base, "applied": True, "occluder_position": position.tolist()}

        return {**base, "applied": False, "reason": "no_event"}
