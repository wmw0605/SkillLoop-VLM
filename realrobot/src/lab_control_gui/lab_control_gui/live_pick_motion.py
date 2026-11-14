"""Staged MoveIt execution shared by the live GraspNet UR5 pick entry point."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .sam2_pick import Ur5MoveItClient


def tip_poses(grasp_poses: np.ndarray, depths: np.ndarray) -> np.ndarray:
    """GraspNet virtual fingertip midpoint: translation + depth * approach (+X)."""
    poses = np.asarray(grasp_poses, dtype=np.float64).copy()
    depths = np.asarray(depths, dtype=np.float64)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or depths.shape != (len(poses),):
        raise ValueError("GraspNet 候选位姿与插入深度数量不匹配")
    if not np.all(np.isfinite(poses)) or not np.all(np.isfinite(depths)):
        raise ValueError("GraspNet 指尖位姿包含非有限数值")
    if np.any((depths < 0.005) | (depths > 0.05)):
        raise ValueError("GraspNet 插入深度超出预期的 5–50 mm")
    poses[:, :3, 3] += poses[:, :3, 0] * depths[:, None]
    return poses


def require_confirmation(message: str, token: str) -> bool:
    try:
        return input(message).strip() == token
    except (EOFError, KeyboardInterrupt):
        return False


def execute_motion(args: argparse.Namespace, poses: dict[str, np.ndarray],
                   width: float, report: dict, report_path: Path,
                   capture_time: float) -> None:
    """Full-path planning and explicit operator gates before each real motion stage."""
    import rclpy

    def record(status: str) -> None:
        report["execution_status"] = status
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    rclpy.init()
    client = Ur5MoveItClient(args.base_frame, args.tool_frame, args.camera_frame)
    try:
        client.wait_ready(require_motion=True)
        final_label = "pregrasp" if args.stage == "approach" else (
            "probe" if args.stage == "probe" else "grasp"
        )
        preflight = [poses["pregrasp_tool0"]]
        if final_label != "pregrasp":
            preflight.append(poses[f"{final_label}_tool0"])
        if args.stage == "pick":
            preflight.append(poses["lift_tool0"])
        client.plan_cartesian_poses(preflight)
        report["moveit_collision_checked"] = True
        report["robot_reachability_checked"] = True
        record("planned")
        print(f"[PLAN] MoveIt 完整路径通过；stage={args.stage}，计划夹爪开口 "
              f"{args.gripper_open:.3f} m，候选宽度 {width:.3f} m。")
        if time.monotonic() - capture_time > args.max_capture_age:
            raise RuntimeError("视觉捕获已过期；请重新采图、框选和规划")
        if not require_confirmation(
            "确认目标未移动、路径清空、急停可用后，输入 MOVE 到预抓取位：", "MOVE"
        ):
            record("aborted_before_motion")
            print("[ABORT] 未移动机器人。")
            return
        if time.monotonic() - capture_time > args.max_capture_age:
            raise RuntimeError("等待 MOVE 期间视觉捕获已过期；未发送运动指令，请重新采图")
        first_leg = client.plan_cartesian_poses([poses["pregrasp_tool0"]])
        client.command_gripper(args.gripper_open,
                               args.gripper_speed, args.gripper_force)
        client.execute_trajectory(first_leg, args.speed_fraction)
        record("pregrasp_reached")
        if args.stage == "approach":
            print("[STOP] 到达预抓取位；夹爪保持打开。请测量实际间隙和方向。")
            return
        if not require_confirmation(
            f"确认夹爪方向及间隙后，输入 DESCEND 到 {final_label} 位：", "DESCEND"
        ):
            record("aborted_at_pregrasp")
            print("[STOP] 停在预抓取位；夹爪保持打开。")
            return
        second_leg = client.plan_cartesian_poses([poses[f"{final_label}_tool0"]])
        client.execute_trajectory(second_leg, args.speed_fraction)
        record(f"{final_label}_reached")
        if args.stage in ("probe", "grasp"):
            if args.stage == "grasp":
                print("[STOP] 到达抓取位；夹爪保持打开，未闭合或抬升。请核对实际 TCP 位置。")
            else:
                print("[STOP] 到达探针位；夹爪保持打开。请测量实际间隙。")
            return
        if not require_confirmation("确认接触位置安全后，输入 GRIP 闭合夹爪：", "GRIP"):
            record("aborted_before_grip")
            print("[STOP] 停在抓取位；夹爪仍打开。")
            return
        client.command_gripper(args.gripper_close, args.gripper_speed, args.gripper_force)
        record("gripper_closed")
        if not require_confirmation("确认抬升路径安全后，输入 LIFT 抬升：", "LIFT"):
            record("aborted_before_lift")
            print("[STOP] 夹爪已闭合，尚未抬升。")
            return
        lift_leg = client.plan_cartesian_poses([poses["lift_tool0"]])
        client.execute_trajectory(lift_leg, args.speed_fraction)
        record("pick_complete")
        print("[SUCCESS] 抓取并抬升完成；不会自动移往放置区。")
    except Exception as exc:
        record(f"error:{type(exc).__name__}:{exc}")
        raise
    finally:
        client.close()
        rclpy.shutdown()


def execute_pick_once(args: argparse.Namespace, poses: dict[str, np.ndarray],
                      report: dict, report_path: Path, capture_time: float,
                      *, lift: bool = True) -> None:
    """Execute one validated grasp, optionally lifting after closing the gripper."""
    import rclpy

    def record(status: str) -> None:
        report["execution_status"] = status
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    rclpy.init()
    client = Ur5MoveItClient(args.base_frame, args.tool_frame, args.camera_frame)
    try:
        client.wait_ready(require_motion=True)
        if time.monotonic() - capture_time > args.max_capture_age:
            raise RuntimeError("视觉观测已过期；未发送运动指令")
        route_names = ("pregrasp", "probe", "grasp", "lift") if lift else ("pregrasp", "probe", "grasp")
        route = [poses[f"{name}_tool0"] for name in route_names]
        client.plan_cartesian_poses(route)
        report["moveit_collision_checked"] = True
        report["robot_reachability_checked"] = True
        record("planned")
        client.command_gripper(args.gripper_open, args.gripper_speed, args.gripper_force)
        record("gripper_opened")
        for name in ("pregrasp", "probe", "grasp"):
            if time.monotonic() - capture_time > args.max_capture_age:
                raise RuntimeError("抓取目标观测已过期；停止后续运动")
            leg = client.plan_cartesian_poses([poses[f"{name}_tool0"]])
            client.execute_trajectory(leg, args.speed_fraction)
            record(f"{name}_reached")
        client.command_gripper(args.gripper_close, args.gripper_speed, args.gripper_force)
        record("gripper_closed")
        if lift:
            lift_leg = client.plan_cartesian_poses([poses["lift_tool0"]])
            client.execute_trajectory(lift_leg, args.speed_fraction)
            record("pick_complete")
        else:
            record("grasp_complete")
    except Exception as exc:
        record(f"error:{type(exc).__name__}:{exc}")
        raise
    finally:
        client.close()
        rclpy.shutdown()
