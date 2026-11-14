"""Run each atomic manipulation skill once and record MP4 evidence.

The Place demo uses one unrecorded Pick as scene setup.  The measured Place
action itself is invoked exactly once, as are Pick, Push, Press, Pull, and
Rotate in their respective fresh simulations.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
from datetime import datetime
from typing import Any, Callable

os.environ.setdefault("MUJOCO_GL", "glfw" if os.environ.get("DISPLAY") else "egl")

import cv2
import mujoco
import numpy as np

from fr3_controller import FrankaSimController
from skill_executors import AtomicSkillExecutor, SkillMotionConfig


ROOT = pathlib.Path(__file__).resolve().parents[1]
CUBE_XML = ROOT / "ur5e_robotiq_table_five_cubes.xml"
BUTTON_XML = ROOT / "fr3_table_button_test.xml"
SKILLS = ("pick", "place", "push", "press", "pull", "rotate")


def _cube_setup() -> tuple[FrankaSimController, AtomicSkillExecutor]:
    robot = FrankaSimController(xml_path=CUBE_XML, viewer=False, realtime=False)
    robot.move_to_joint_position(robot.home_joints, duration=0.3)
    robot.step_simulation(0.2)
    executor = AtomicSkillExecutor(
        robot,
        SkillMotionConfig(
            table_z=0.76,
            clearance=0.012,
            approach_height=0.10,
            retreat_height=0.10,
            transport_height=1.0,
            contact_backoff=0.04,
            move_duration=1.0,
        ),
    )
    return robot, executor


def _button_setup() -> tuple[FrankaSimController, AtomicSkillExecutor]:
    robot = FrankaSimController(xml_path=BUTTON_XML, viewer=False, realtime=False)
    robot.move_to_joint_position(robot.home_joints, duration=0.5)
    robot.step_simulation(0.2)
    executor = AtomicSkillExecutor(
        robot,
        SkillMotionConfig(
            table_z=0.76,
            clearance=0.02,
            approach_height=0.10,
            retreat_height=0.10,
            transport_height=1.0,
            move_duration=3.0,
        ),
    )
    return robot, executor


def _yaw(robot: FrankaSimController, body_name: str) -> float:
    matrix = robot.data.body(body_name).xmat.reshape(3, 3)
    return float(np.arctan2(matrix[1, 0], matrix[0, 0]))


def _annotate(frame: np.ndarray, skill: str, passed: bool) -> np.ndarray:
    image = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    overlay = image.copy()
    cv2.rectangle(overlay, (0, 0), (image.shape[1], 58), (18, 18, 18), -1)
    image = cv2.addWeighted(overlay, 0.72, image, 0.28, 0.0)
    status = "PASS" if passed else "FAIL"
    color = (70, 210, 90) if passed else (60, 60, 235)
    cv2.putText(
        image,
        f"Atomic skill: {skill.upper()}",
        (18, 37),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.82,
        (245, 245, 245),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        status,
        (image.shape[1] - 102, 37),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        color,
        2,
        cv2.LINE_AA,
    )
    return image


def _write_video(path: pathlib.Path, frames_bgr: list[np.ndarray], fps: int) -> None:
    if not frames_bgr:
        raise RuntimeError(f"No frames captured for {path.stem}")
    height, width = frames_bgr[0].shape[:2]
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not open MP4 writer for {path}")
    try:
        for frame in frames_bgr:
            if frame.shape[:2] != (height, width):
                frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            writer.write(frame)
    finally:
        writer.release()
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"MP4 writer produced no data: {path}")


def _record(
    robot: FrankaSimController,
    action: Callable[[], dict[str, Any]],
    fps: int,
    width: int,
    height: int,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    robot.start_global_capture(interval=1.0 / fps, width=width, height=height)
    robot.step_simulation(0.5)
    metrics = action()
    robot.step_simulation(0.8)
    captured = robot.stop_global_capture()
    return [item["rgb"] for item in captured], metrics


def _run_skill(
    skill: str, fps: int, width: int, height: int
) -> tuple[list[np.ndarray], dict[str, Any]]:
    if skill == "press":
        robot, executor = _button_setup()
    else:
        robot, executor = _cube_setup()

    try:
        if skill == "pick":
            before = robot.data.body("red_cube").xpos.copy()

            def action() -> dict[str, Any]:
                executor.pick(before, target_label="red_cube", grasp_z_offset=0.005)
                after = robot.data.body("red_cube").xpos.copy()
                delta_z = float(after[2] - before[2])
                return {
                    "before_xyz_m": before.tolist(),
                    "after_xyz_m": after.tolist(),
                    "vertical_displacement_m": delta_z,
                    "passed": delta_z > 0.05,
                    "criterion": "vertical_displacement_m > 0.05",
                }

        elif skill == "place":
            initial = robot.data.body("red_cube").xpos.copy()
            destination = np.array([0.30, -0.10, 0.79], dtype=np.float64)
            executor.pick(initial, target_label="red_cube", grasp_z_offset=0.005)
            setup_position = robot.data.body("red_cube").xpos.copy()

            def action() -> dict[str, Any]:
                executor.place(destination)
                after = robot.data.body("red_cube").xpos.copy()
                error = float(np.linalg.norm(after[:2] - destination[:2]))
                return {
                    "setup": "one unrecorded pick to initialize the held-object precondition",
                    "before_place_xyz_m": setup_position.tolist(),
                    "target_xyz_m": destination.tolist(),
                    "after_xyz_m": after.tolist(),
                    "xy_target_error_m": error,
                    "passed": error < 0.04,
                    "criterion": "xy_target_error_m < 0.04",
                }

        elif skill == "push":
            before = robot.data.body("red_cube").xpos.copy()

            def action() -> dict[str, Any]:
                executor.push(before, [0.0, 1.0], 0.06)
                after = robot.data.body("red_cube").xpos.copy()
                displacement = float(after[1] - before[1])
                return {
                    "before_xyz_m": before.tolist(),
                    "after_xyz_m": after.tolist(),
                    "requested_y_displacement_m": 0.06,
                    "actual_y_displacement_m": displacement,
                    "passed": displacement > 0.035,
                    "criterion": "actual_y_displacement_m > 0.035",
                }

        elif skill == "pull":
            before = robot.data.body("red_cube").xpos.copy()

            def action() -> dict[str, Any]:
                executor.pull(
                    before,
                    [0.0, 1.0],
                    0.06,
                    target_label="red_cube",
                    grasp_z_offset=0.005,
                )
                after = robot.data.body("red_cube").xpos.copy()
                displacement = float(after[1] - before[1])
                return {
                    "before_xyz_m": before.tolist(),
                    "after_xyz_m": after.tolist(),
                    "requested_y_displacement_m": 0.06,
                    "actual_y_displacement_m": displacement,
                    "passed": displacement > 0.035,
                    "criterion": "actual_y_displacement_m > 0.035",
                }

        elif skill == "rotate":
            before_pos = robot.data.body("red_cube").xpos.copy()
            before_yaw = _yaw(robot, "red_cube")

            def action() -> dict[str, Any]:
                executor.rotate(
                    before_pos,
                    30.0,
                    target_label="red_cube",
                    grasp_z_offset=0.005,
                )
                after_pos = robot.data.body("red_cube").xpos.copy()
                after_yaw = _yaw(robot, "red_cube")
                yaw_delta = float(
                    np.arctan2(
                        np.sin(after_yaw - before_yaw), np.cos(after_yaw - before_yaw)
                    )
                )
                yaw_degrees = float(np.degrees(yaw_delta))
                xy_drift = float(np.linalg.norm(after_pos[:2] - before_pos[:2]))
                return {
                    "before_xyz_m": before_pos.tolist(),
                    "after_xyz_m": after_pos.tolist(),
                    "requested_yaw_degrees": 30.0,
                    "actual_yaw_change_degrees": yaw_degrees,
                    "xy_drift_m": xy_drift,
                    "passed": abs(yaw_degrees) > 8.0 and xy_drift < 0.03,
                    "criterion": "abs(actual_yaw_change_degrees) > 8 and xy_drift_m < 0.03",
                }

        elif skill == "press":
            joint_id = mujoco.mj_name2id(
                robot.model, mujoco.mjtObj.mjOBJ_JOINT, "button_slide"
            )
            qpos_address = int(robot.model.jnt_qposadr[joint_id])
            samples: list[float] = []
            original_step = robot._step

            def tracked_step() -> None:
                original_step()
                samples.append(float(robot.data.qpos[qpos_address]))

            robot._step = tracked_step  # type: ignore[method-assign]
            target = robot.data.site("button_top").xpos.copy()

            def action() -> dict[str, Any]:
                executor.press(target, travel=0.012, hold_seconds=0.3)
                peak = max(samples, default=0.0)
                return {
                    "button_target_xyz_m": target.tolist(),
                    "requested_travel_m": 0.012,
                    "peak_button_compression_m": peak,
                    "passed": peak > 0.003,
                    "criterion": "peak_button_compression_m > 0.003",
                }

        else:
            raise ValueError(f"Unknown skill: {skill}")

        return _record(robot, action, fps, width, height)
    finally:
        robot.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=pathlib.Path)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    args = parser.parse_args()
    if args.fps <= 0 or args.width <= 0 or args.height <= 0:
        parser.error("fps, width, and height must be positive")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = (args.output_dir or ROOT / "captures" / "skill_executor_videos" / stamp).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "created_at": datetime.now().astimezone().isoformat(),
        "exactly_once": True,
        "fps": args.fps,
        "resolution": [args.width, args.height],
        "skills": {},
    }
    combined: list[np.ndarray] = []

    for skill in SKILLS:
        print(f"[{skill}] starting one execution", flush=True)
        raw_frames, metrics = _run_skill(skill, args.fps, args.width, args.height)
        passed = bool(metrics["passed"])
        frames = [_annotate(frame, skill, passed) for frame in raw_frames]
        video_path = output_dir / f"{skill}.mp4"
        _write_video(video_path, frames, args.fps)
        report["skills"][skill] = {
            **metrics,
            "action_invocations": 1,
            "frame_count": len(frames),
            "duration_seconds": len(frames) / args.fps,
            "video": video_path.name,
        }
        if combined:
            separator = np.zeros_like(frames[0])
            cv2.putText(
                separator,
                skill.upper(),
                (50, separator.shape[0] // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.8,
                (245, 245, 245),
                3,
                cv2.LINE_AA,
            )
            combined.extend([separator.copy() for _ in range(args.fps)])
        combined.extend(frames)
        print(
            f"[{skill}] {'PASS' if passed else 'FAIL'}; {len(frames)} frames -> {video_path}",
            flush=True,
        )

    combined_path = output_dir / "all_skills.mp4"
    _write_video(combined_path, combined, args.fps)
    report["all_passed"] = all(
        bool(item["passed"]) for item in report["skills"].values()
    )
    report["combined_video"] = combined_path.name
    report["combined_frame_count"] = len(combined)
    report_path = output_dir / "validation_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"report: {report_path}", flush=True)
    print(f"combined: {combined_path}", flush=True)
    print(f"all_passed: {report['all_passed']}", flush=True)
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
