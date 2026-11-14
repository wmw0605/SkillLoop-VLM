"""Executable atomic manipulation skills for the MuJoCo robot controllers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np


QUAT_DOWN = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)


class RobotController(Protocol):
    @property
    def ee_position(self) -> np.ndarray: ...

    def move_to_ee_position(
        self,
        target_pos: Sequence[float],
        duration: float = 2.0,
        damping: float = 0.01,
        target_quat: Sequence[float] | None = None,
    ) -> None: ...

    def gripper_open(self, width: float | None = None, duration: float = 0.5) -> None: ...

    def gripper_close(self, width: float | None = None, duration: float = 0.5) -> None: ...

    def step_simulation(self, duration: float) -> None: ...


def _vector3(value: Sequence[float], field: str) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{field} must contain three finite numeric values")
    return vector


def _unit_xy(value: Sequence[float], field: str = "direction") -> np.ndarray:
    raw = np.asarray(value, dtype=np.float64)
    if raw.shape not in {(2,), (3,)} or not np.all(np.isfinite(raw)):
        raise ValueError(f"{field} must contain two or three finite numeric values")
    vector = np.array([raw[0], raw[1], 0.0], dtype=np.float64)
    norm = float(np.linalg.norm(vector))
    if norm < 1e-9:
        raise ValueError(f"{field} must have a non-zero XY component")
    return vector / norm


def _positive(value: float, field: str, *, allow_zero: bool = False) -> float:
    number = float(value)
    valid = np.isfinite(number) and (number >= 0.0 if allow_zero else number > 0.0)
    if not valid:
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{field} must be a finite {qualifier} number")
    return number


def _quat_multiply(lhs: Sequence[float], rhs: Sequence[float]) -> np.ndarray:
    """Hamilton product for MuJoCo-style (w, x, y, z) quaternions."""
    w1, x1, y1, z1 = np.asarray(lhs, dtype=np.float64)
    w2, x2, y2, z2 = np.asarray(rhs, dtype=np.float64)
    result = np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )
    return result / np.linalg.norm(result)


@dataclass(frozen=True)
class SkillMotionConfig:
    table_z: float = 0.76
    clearance: float = 0.02
    approach_height: float = 0.12
    retreat_height: float = 0.12
    transport_height: float = 1.02
    contact_backoff: float = 0.04
    move_duration: float = 2.0


class AtomicSkillExecutor:
    """Six atomic skills implemented using the common robot controller API."""

    def __init__(self, robot: RobotController, config: SkillMotionConfig | None = None):
        self.robot = robot
        self.config = config or SkillMotionConfig()
        self.held_target: str | None = None

    def _safe_z(self, xyz: np.ndarray) -> np.ndarray:
        result = xyz.copy()
        if self.config.clearance >= 0.0:
            result[2] = max(float(result[2]), self.config.table_z + self.config.clearance)
        return result

    def _require_free_gripper(self, action: str) -> None:
        if self.held_target is not None:
            raise RuntimeError(
                f"{action} cannot run while {self.held_target!r} is held; place or release it first"
            )

    def _apply_floor(self, z_value: float) -> float:
        if self.config.clearance < 0.0:
            return float(z_value)
        return max(float(z_value), self.config.table_z + self.config.clearance)

    def _move(
        self,
        xyz: Sequence[float],
        *,
        duration: float | None = None,
        quat: Sequence[float] = QUAT_DOWN,
    ) -> None:
        self.robot.move_to_ee_position(
            _vector3(xyz, "xyz"),
            duration=self.config.move_duration if duration is None else float(duration),
            target_quat=np.asarray(quat, dtype=np.float64),
        )

    def pick(
        self,
        target_xyz: Sequence[float],
        *,
        target_label: str = "object",
        grasp_z_offset: float = -0.01,
        lift_height: float | None = None,
    ) -> None:
        self._require_free_gripper("pick")
        target = self._safe_z(_vector3(target_xyz, "target_xyz"))
        grasp = target.copy()
        grasp[2] = self._apply_floor(grasp[2] + float(grasp_z_offset))
        pre = grasp.copy()
        pre[2] = max(pre[2] + self.config.approach_height, self.config.transport_height)

        self.robot.gripper_open(duration=0.3)
        self._move(pre)
        self._move(grasp, duration=max(1.2, self.config.move_duration - 0.5))
        self.robot.gripper_close(duration=1.0)
        self.robot.step_simulation(0.25)

        lift = grasp.copy()
        lift[2] = max(
            self.config.transport_height if lift_height is None else float(lift_height),
            grasp[2] + self.config.retreat_height,
        )
        self._move(lift)
        self.held_target = str(target_label)

    def place(
        self,
        target_xyz: Sequence[float],
        *,
        require_held: bool = True,
    ) -> None:
        if require_held and self.held_target is None:
            raise RuntimeError("place requires a preceding successful pick")
        place = self._safe_z(_vector3(target_xyz, "target_xyz"))
        pre = place.copy()
        pre[2] = max(
            self.config.transport_height,
            place[2] + self.config.approach_height,
        )
        self._move(pre)
        self._move(place, duration=max(1.2, self.config.move_duration - 0.5))
        self.robot.gripper_open(duration=0.8)
        self.robot.step_simulation(0.35)
        retreat = place.copy()
        retreat[2] = max(pre[2], place[2] + self.config.retreat_height)
        self._move(retreat)
        self.held_target = None

    def push(
        self,
        target_xyz: Sequence[float],
        direction: Sequence[float],
        distance: float,
        *,
        contact_z_offset: float = 0.0,
    ) -> None:
        self._require_free_gripper("push")
        target = self._safe_z(_vector3(target_xyz, "target_xyz"))
        direction_xy = _unit_xy(direction)
        distance_m = _positive(distance, "distance")
        contact = target - direction_xy * self.config.contact_backoff
        contact[2] = self._apply_floor(target[2] + float(contact_z_offset))
        pre = contact.copy()
        pre[2] += self.config.approach_height
        end = contact + direction_xy * (distance_m + self.config.contact_backoff)

        self.robot.gripper_close(duration=0.3)
        self._move(pre)
        self._move(contact, duration=1.2)
        self._move(end, duration=max(1.0, distance_m / 0.04))
        retreat = end.copy()
        retreat[2] += self.config.retreat_height
        self._move(retreat, duration=1.2)

    def press(
        self,
        target_xyz: Sequence[float],
        *,
        travel: float = 0.012,
        hold_seconds: float = 0.5,
        force_threshold: float | None = None,
    ) -> None:
        self._require_free_gripper("press")
        target = self._safe_z(_vector3(target_xyz, "target_xyz"))
        travel_m = _positive(travel, "travel")
        hold = _positive(hold_seconds, "hold_seconds", allow_zero=True)
        if force_threshold is not None:
            _positive(force_threshold, "force_threshold", allow_zero=True)
        pre = target.copy()
        pre[2] += self.config.approach_height
        pressed = target.copy()
        pressed[2] = self._apply_floor(target[2] - travel_m)

        self.robot.gripper_close(duration=0.3)
        self._move(pre)
        self._move(pressed, duration=1.2)
        self.robot.step_simulation(hold)
        self._move(pre, duration=1.2)

    def pull(
        self,
        target_xyz: Sequence[float],
        direction: Sequence[float],
        distance: float,
        *,
        target_label: str = "object",
        grasp_z_offset: float = -0.01,
    ) -> None:
        self._require_free_gripper("pull")
        target = self._safe_z(_vector3(target_xyz, "target_xyz"))
        direction_xy = _unit_xy(direction)
        distance_m = _positive(distance, "distance")
        grasp = target.copy()
        grasp[2] = self._apply_floor(grasp[2] + float(grasp_z_offset))
        pre = grasp.copy()
        pre[2] += self.config.approach_height
        end = grasp + direction_xy * distance_m

        self.robot.gripper_open(duration=0.3)
        self._move(pre)
        self._move(grasp, duration=1.2)
        self.robot.gripper_close(duration=0.8)
        self.robot.step_simulation(0.2)
        self.held_target = str(target_label)
        self._move(end, duration=max(1.0, distance_m / 0.04))
        self.robot.gripper_open(duration=0.5)
        self.held_target = None
        retreat = end.copy()
        retreat[2] += self.config.retreat_height
        self._move(retreat, duration=1.2)

    def rotate(
        self,
        target_xyz: Sequence[float],
        angle_degrees: float,
        *,
        target_label: str = "object",
        grasp_z_offset: float = -0.01,
    ) -> None:
        self._require_free_gripper("rotate")
        angle = float(angle_degrees)
        if not np.isfinite(angle) or abs(angle) < 1e-9:
            raise ValueError("angle_degrees must be finite and non-zero")
        target = self._safe_z(_vector3(target_xyz, "target_xyz"))
        grasp = target.copy()
        grasp[2] = self._apply_floor(grasp[2] + float(grasp_z_offset))
        pre = grasp.copy()
        pre[2] += self.config.approach_height
        half = np.deg2rad(angle) / 2.0
        yaw = np.array([np.cos(half), 0.0, 0.0, np.sin(half)], dtype=np.float64)
        rotated_quat = _quat_multiply(yaw, QUAT_DOWN)

        self.robot.gripper_open(duration=0.3)
        self._move(pre)
        self._move(grasp, duration=1.2)
        self.robot.gripper_close(duration=0.8)
        self.robot.step_simulation(0.2)
        self.held_target = str(target_label)
        self._move(grasp, duration=max(1.0, abs(angle) / 45.0), quat=rotated_quat)
        self.robot.gripper_open(duration=0.5)
        self.held_target = None
        retreat = grasp.copy()
        retreat[2] += self.config.retreat_height
        self._move(retreat, duration=1.2, quat=rotated_quat)
