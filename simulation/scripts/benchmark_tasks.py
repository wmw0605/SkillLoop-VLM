"""Seeded six-task scene setup and independent MuJoCo-state success checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np


PLATE_INNER_RADIUS = 0.084
CUBE_SIDE = 0.05
STACK_XY_TOL = 0.032
STACK_Z_TOL = 0.018


def _body(model: mujoco.MjModel, data: mujoco.MjData, name: str) -> np.ndarray:
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) < 0:
        raise ValueError(f"Benchmark body missing: {name}")
    return data.body(name).xpos.copy()


def _move_free(model: mujoco.MjModel, data: mujoco.MjData, name: str, xyz: tuple[float, float, float]) -> None:
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    if body_id < 0 or model.body_jntnum[body_id] != 1:
        raise ValueError(f"Expected one free joint on {name}")
    joint_id = int(model.body_jntadr[body_id])
    if model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError(f"Expected a free joint on {name}")
    qa = int(model.jnt_qposadr[joint_id])
    va = int(model.jnt_dofadr[joint_id])
    data.qpos[qa:qa + 7] = [*xyz, 1, 0, 0, 0]
    data.qvel[va:va + 6] = 0


def _move_static(model: mujoco.MjModel, name: str, xyz: tuple[float, float, float]) -> None:
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    if body_id < 0 or model.body_jntnum[body_id] != 0:
        raise ValueError(f"Expected static body: {name}")
    model.body_pos[body_id] = xyz


def _on_plate(item: np.ndarray, plate: np.ndarray, radius: float = PLATE_INNER_RADIUS) -> bool:
    return (float(np.linalg.norm(item[:2] - plate[:2])) <= radius - 0.018
            and plate[2] + 0.005 <= item[2] <= plate[2] + 0.095)


def _place_controlled_occluder(model: mujoco.MjModel, data: mujoco.MjData,
                               apple: np.ndarray, seed: int) -> dict[str, Any]:
    """Use a segmentation render to select a reproducible 10–30% apple occlusion."""
    geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "apple_body")
    if geom_id < 0:
        raise ValueError("Task 5 requires apple_body geom")
    camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "d435i_global_rgb")
    if camera_id < 0:
        raise ValueError("Task 5 requires global RGB camera")
    camera = data.cam_xpos[camera_id].copy()
    x = float(apple[0] + 0.105)
    line_y = float(apple[1] + (x - apple[0]) * (camera[1] - apple[1]) / (camera[0] - apple[0]))
    _move_static(model, "task_occluder", (1.40, 0, 0.80))
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height=240, width=320)
    try:
        renderer.enable_segmentation_rendering()

        def pixels() -> int:
            renderer.update_scene(data, camera="d435i_global_rgb")
            return int(np.count_nonzero(renderer.render()[:, :, 0] == geom_id))

        baseline = pixels()
        if baseline < 20:
            raise RuntimeError(f"Task 5 apple has too few baseline pixels: {baseline}")
        desired = float(np.random.default_rng(seed).uniform(0.16, 0.24))
        best = None
        for lateral in np.linspace(-0.065, 0.065, 53):
            y = float(line_y + lateral)
            _move_static(model, "task_occluder", (x, y, 0.83))
            mujoco.mj_forward(model, data)
            covered = 1.0 - pixels() / baseline
            if 0.10 <= covered <= 0.30:
                candidate = (abs(covered - desired), y, covered)
                if best is None or candidate < best:
                    best = candidate
        if best is None:
            raise RuntimeError("Could not place task 5 occluder at 10–30% projected coverage")
        _, y, covered = best
        _move_static(model, "task_occluder", (x, y, 0.83))
        mujoco.mj_forward(model, data)
        return {"body": "task_occluder", "pose": [x, y, 0.83],
                "baseline_apple_pixels": baseline, "visible_apple_pixels": pixels(),
                "occlusion_fraction": covered, "camera": "d435i_global_rgb",
                "segmentation_resolution": [320, 240]}
    finally:
        renderer.close()


def setup_task(model: mujoco.MjModel, data: mujoco.MjData, task_id: int, seed: int) -> dict[str, Any]:
    """Apply task-specific initial conditions after any shared scene randomization."""
    if task_id not in range(1, 7):
        raise ValueError("task_id must be 1..6")
    if task_id in (1, 2, 4):
        _body(model, data, "qr_target")
        initial = {name: _body(model, data, name).tolist()
                   for name in ("red_cube", "yellow_cube", "blue_cube", "green_cube", "black_cube")}
        return {"task_id": task_id, "seed": seed, "initial_positions": initial,
                "destination": _body(model, data, "qr_target").tolist()}

    plate = _body(model, data, "plate")
    # Keep the ordinary bread prop outside the plate in every apple task.
    _move_free(model, data, "bread", (0.27, -0.28, 0.805))
    _move_free(model, data, "plate_item", (0.48, -0.42, 0.78))
    _move_static(model, "task_occluder", (1.40, 0, 0.80))
    mujoco.mj_forward(model, data)
    config: dict[str, Any] = {"task_id": task_id, "seed": seed}
    if task_id == 5:
        apple = _body(model, data, "apple")
        config["occlusion"] = _place_controlled_occluder(model, data, apple, seed)
        config["occluder"] = "task_occluder"
    if task_id == 6:
        _move_free(model, data, "plate_item", (float(plate[0]), float(plate[1]), 0.791))
        config["initial_plate_item"] = "plate_item"
    mujoco.mj_forward(model, data)
    config["initial_positions"] = {name: _body(model, data, name).tolist()
                                   for name in ("apple", "plate", "plate_item", "task_occluder")}
    if task_id == 6 and not _on_plate(_body(model, data, "plate_item"), _body(model, data, "plate")):
        raise RuntimeError("Task 6 plate item did not initialize inside the plate")
    return config


@dataclass
class PhysicalTaskMonitor:
    model: mujoco.MjModel
    data: mujoco.MjData
    task_id: int
    setup: dict[str, Any]
    cleared_at: float | None = None
    apple_entered_at: float | None = None
    _clear_since: float | None = None

    def observe(self) -> None:
        if self.task_id != 6:
            return
        plate = _body(self.model, self.data, "plate")
        item = _body(self.model, self.data, "plate_item")
        apple = _body(self.model, self.data, "apple")
        now = float(self.data.time)
        if not _on_plate(item, plate):
            if self._clear_since is None:
                self._clear_since = now
            if self.cleared_at is None and now - self._clear_since >= 0.10:
                self.cleared_at = self._clear_since
        else:
            self._clear_since = None
        if _on_plate(apple, plate) and self.apple_entered_at is None:
            self.apple_entered_at = now

    def result(self) -> dict[str, Any]:
        t = self.task_id
        positions: dict[str, list[float]] = {}
        names = (("red_cube", "yellow_cube", "blue_cube", "green_cube", "black_cube", "qr_target")
                 if t in (1, 2, 4) else ("apple", "plate", "plate_item"))
        for name in names:
            positions[name] = _body(self.model, self.data, name).tolist()
        p = {name: np.asarray(value) for name, value in positions.items()}
        checks: dict[str, bool] = {}
        if t in (1, 2):
            support = "yellow_cube"
            if t == 2:
                initial = self.setup["initial_positions"]
                green = np.asarray(initial["green_cube"])
                support = max(("red_cube", "yellow_cube", "blue_cube", "black_cube"),
                              key=lambda name: float(np.linalg.norm(np.asarray(initial[name])[:2] - green[:2])))
            checks["correct_support"] = support in p
            checks["stack_xy"] = float(np.linalg.norm(p["green_cube"][:2] - p[support][:2])) <= STACK_XY_TOL
            checks["stack_height"] = abs(float(p["green_cube"][2] - p[support][2]) - CUBE_SIDE) <= STACK_Z_TOL
            checks["support_on_table"] = 0.76 <= p[support][2] <= 0.80
        elif t == 4:
            ordered = ("red_cube", "yellow_cube", "blue_cube", "green_cube")
            qr_xy = p["qr_target"][:2]
            checks["on_qr"] = all(float(np.linalg.norm(p[name][:2] - qr_xy)) <= STACK_XY_TOL for name in ordered)
            checks["red_base"] = 0.76 <= p["red_cube"][2] <= 0.80
            checks["ordered_layers"] = all(
                abs(float(p[upper][2] - p[lower][2]) - CUBE_SIDE) <= STACK_Z_TOL
                for lower, upper in zip(ordered, ordered[1:]))
        else:
            checks["apple_in_plate"] = _on_plate(p["apple"], p["plate"])
            if t == 5:
                checks["occluder_initialized"] = self.setup.get("occluder") == "task_occluder"
            if t == 6:
                checks["plate_item_removed"] = not _on_plate(p["plate_item"], p["plate"])
                checks["clear_before_apple"] = (self.cleared_at is not None
                                                 and self.apple_entered_at is not None
                                                 and self.cleared_at < self.apple_entered_at)
        checks = {name: bool(value) for name, value in checks.items()}
        return {"task_id": t, "success": bool(all(checks.values())), "checks": checks,
                "positions": positions, "cleared_at": self.cleared_at,
                "apple_entered_at": self.apple_entered_at,
                "sim_time": float(self.data.time)}
