#!/usr/bin/env python3
"""Conservative SAM2 + aligned depth pick helper for the laboratory UR5.

The command is dry-run by default.  It owns the selected RealSense device,
uses a bbox/point prompt for SAM2, transforms the segmented depth centroid to
``base``, and asks MoveIt for straight Cartesian paths.  Robot motion only
happens when ``--execute`` is supplied.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CHECKPOINT = ROOT / "models" / "sam2" / "sam2.1_hiera_tiny.pt"
DEFAULT_OUTPUT = ROOT / "artifacts" / "ur5_sam2_pick"
MIN_DEPTH_COVERAGE = 0.40
JOINT_NAMES = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]


@dataclass(frozen=True)
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float


@dataclass(frozen=True)
class Observation:
    rgb: np.ndarray
    depth_m: np.ndarray
    intrinsics: Intrinsics


def parse_csv_numbers(text: str, count: int, name: str) -> tuple[float, ...]:
    try:
        values = tuple(float(part.strip()) for part in text.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{name} 必须是逗号分隔的数字") from exc
    if len(values) != count or not all(math.isfinite(value) for value in values):
        raise argparse.ArgumentTypeError(f"{name} 必须包含 {count} 个有限数值")
    return values


def parse_bbox(text: str, width: int, height: int) -> tuple[int, int, int, int]:
    values = parse_csv_numbers(text, 4, "bbox")
    x0, y0, x1, y1 = (int(round(value)) for value in values)
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    x0 = int(np.clip(x0, 0, width - 1))
    x1 = int(np.clip(x1, x0 + 1, width))
    y0 = int(np.clip(y0, 0, height - 1))
    y1 = int(np.clip(y1, y0 + 1, height))
    if (x1 - x0) * (y1 - y0) < 64:
        raise ValueError("bbox 太小；请至少框出 64 个像素")
    return x0, y0, x1, y1


def observation_from_frames(aligned: object, depth_scale: float) -> Observation:
    color_frame = aligned.get_color_frame()
    depth_frame = aligned.get_depth_frame()
    if not color_frame or not depth_frame:
        raise RuntimeError("RealSense 缺少对齐后的彩色或深度帧")
    rgb = np.asanyarray(color_frame.get_data()).copy()
    depth_m = np.asanyarray(depth_frame.get_data()).astype(np.float32) * float(depth_scale)
    raw = color_frame.profile.as_video_stream_profile().intrinsics
    intrinsics = Intrinsics(float(raw.fx), float(raw.fy), float(raw.ppx), float(raw.ppy))
    return Observation(rgb=rgb, depth_m=depth_m, intrinsics=intrinsics)


def capture_realsense(
    serial: str, width: int, height: int, fps: int, select_roi: bool = False,
    depth_range: tuple[float, float] | None = None,
    min_roi_depth_coverage: float = 0.05,
) -> tuple[Observation, tuple[int, int, int, int] | None]:
    import pyrealsense2 as rs

    if select_roi and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        raise RuntimeError("--select-roi 需要图形桌面；无显示环境请使用 --bbox x0,y0,x1,y1")
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device(serial)
    config.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
    config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
    profile = pipeline.start(config)
    align = rs.align(rs.stream.color)
    depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
    window_name = "UR5 D435i - SPACE: select ROI, ESC: cancel"
    window_created = False
    try:
        aligned = None
        for _ in range(20):
            aligned = align.process(pipeline.wait_for_frames(5000))
        if aligned is None:
            raise RuntimeError("RealSense 未返回图像")
        if not select_roi:
            return observation_from_frames(aligned, depth_scale), None
        print("[ROI] 实时画面：按空格冻结，鼠标框住目标后按 Enter/空格；Esc 取消。")
        cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
        window_created = True
        while True:
            aligned = align.process(pipeline.wait_for_frames(5000))
            observation = observation_from_frames(aligned, depth_scale)
            bgr = cv2.cvtColor(observation.rgb, cv2.COLOR_RGB2BGR)
            if depth_range is not None:
                lo, hi = depth_range
                valid_depth = np.isfinite(observation.depth_m) & (
                    observation.depth_m >= lo
                ) & (observation.depth_m <= hi)
                coverage = float(valid_depth.mean())
                cv2.putText(
                    bgr, f"Depth {lo:.2f}-{hi:.2f}m valid: {coverage:.1%}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 255, 0) if coverage >= min_roi_depth_coverage else (0, 0, 255), 2,
                )
            cv2.imshow(window_name, bgr)
            key = cv2.waitKey(1) & 0xFF
            if key == 27 or cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                raise RuntimeError("已取消 ROI 选择；未发送运动命令")
            if key != 32:
                continue
            x, y, box_width, box_height = cv2.selectROI(
                window_name, bgr, showCrosshair=True, fromCenter=False
            )
            if box_width == 0 or box_height == 0:
                print("[ROI] 未选中目标，继续实时预览。")
                continue
            try:
                bbox = parse_bbox(
                    f"{x},{y},{x + box_width},{y + box_height}", width, height
                )
            except ValueError as exc:
                print(f"[ROI] {exc}；请重新框选。")
                continue
            if depth_range is not None:
                x0, y0, x1, y1 = bbox
                roi_depth = observation.depth_m[y0:y1, x0:x1]
                lo, hi = depth_range
                valid = np.isfinite(roi_depth) & (roi_depth >= lo) & (roi_depth <= hi)
                coverage = float(valid.mean())
                print(f"[ROI] 有效深度 {int(valid.sum())}/{valid.size} ({coverage:.1%})")
                if coverage < min_roi_depth_coverage:
                    print(
                        f"[ROI] 深度低于 {min_roi_depth_coverage:.0%}，请调整物体/相机"
                        "或深度范围后重新框选；Esc 取消。"
                    )
                    continue
            print(f"[ROI] 已选择 bbox={bbox}，使用冻结瞬间的对齐深度。")
            return observation, bbox
    finally:
        if window_created:
            cv2.destroyWindow(window_name)
        pipeline.stop()


def run_sam2(
    rgb: np.ndarray,
    bbox: tuple[int, int, int, int],
    point: tuple[int, int],
    negative_points: Sequence[tuple[int, int]],
    checkpoint: Path,
    device_name: str,
) -> tuple[np.ndarray, float, str]:
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("请求了 CUDA，但 torch.cuda.is_available() 为 false")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"SAM2 权重不存在：{checkpoint}")

    model = build_sam2(
        "configs/sam2.1/sam2.1_hiera_t.yaml",
        str(checkpoint),
        device=device_name,
    )
    predictor = SAM2ImagePredictor(model)
    predictor.set_image(rgb)
    prompt_points = [point, *negative_points]
    prompt_labels = [1, *([0] * len(negative_points))]
    with torch.inference_mode():
        masks, scores, _ = predictor.predict(
            point_coords=np.asarray(prompt_points, dtype=np.float32),
            point_labels=np.asarray(prompt_labels, dtype=np.int32),
            box=np.asarray(bbox, dtype=np.float32),
            multimask_output=True,
        )
    index = int(np.argmax(scores))
    mask = masks[index].astype(bool)
    x0, y0, x1, y1 = bbox
    box_mask = np.zeros_like(mask)
    box_mask[y0:y1, x0:x1] = True
    mask &= box_mask
    if int(mask.sum()) < 100:
        raise RuntimeError(f"SAM2 掩码过小：{int(mask.sum())} pixels")
    return mask, float(scores[index]), device_name


def masked_point_cloud(
    mask: np.ndarray,
    depth_m: np.ndarray,
    intrinsics: Intrinsics,
    min_depth: float,
    max_depth: float,
) -> np.ndarray:
    if mask.shape != depth_m.shape:
        raise ValueError(f"mask {mask.shape} 与 depth {depth_m.shape} 尺寸不一致")
    eroded = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1).astype(bool)
    valid = eroded & np.isfinite(depth_m) & (depth_m >= min_depth) & (depth_m <= max_depth)
    rows, cols = np.nonzero(valid)
    if rows.size < 50:
        raise RuntimeError(f"目标区域只有 {rows.size} 个有效深度像素")

    z = depth_m[rows, cols].astype(np.float64)
    median = float(np.median(z))
    mad = float(np.median(np.abs(z - median)))
    tolerance = max(0.012, 3.5 * 1.4826 * mad)
    keep = np.abs(z - median) <= tolerance
    rows, cols, z = rows[keep], cols[keep], z[keep]
    if z.size < 50:
        raise RuntimeError("深度离群点过滤后有效像素不足")

    x = (cols.astype(np.float64) - intrinsics.cx) * z / intrinsics.fx
    y = (rows.astype(np.float64) - intrinsics.cy) * z / intrinsics.fy
    return np.column_stack((x, y, z))


def mask_depth_coverage(
    mask: np.ndarray, depth_m: np.ndarray, min_depth: float, max_depth: float
) -> tuple[int, int, float]:
    """Count valid aligned depth pixels within the eroded SAM2 mask."""
    if mask.shape != depth_m.shape:
        raise ValueError(f"mask {mask.shape} 与 depth {depth_m.shape} 尺寸不一致")
    interior = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1).astype(bool)
    valid = interior & np.isfinite(depth_m) & (depth_m >= min_depth) & (depth_m <= max_depth)
    interior_count = int(interior.sum())
    valid_count = int(valid.sum())
    return valid_count, interior_count, valid_count / interior_count if interior_count else 0.0


def transform_points(points: np.ndarray, translation: Sequence[float], quaternion_xyzw: Sequence[float]) -> np.ndarray:
    rotation = Rotation.from_quat(np.asarray(quaternion_xyzw, dtype=np.float64)).as_matrix()
    return points @ rotation.T + np.asarray(translation, dtype=np.float64)


def robust_target_in_base(points_base: np.ndarray) -> np.ndarray:
    """Use robust XY center and upper surface height for a top-down grasp."""
    if points_base.ndim != 2 or points_base.shape[1] != 3 or points_base.shape[0] < 50:
        raise ValueError("需要至少 50 个 base 坐标系三维点")
    center = np.median(points_base, axis=0)
    center[2] = float(np.quantile(points_base[:, 2], 0.85))
    return center


def tool_position_for_tcp(
    tcp_position_base: Sequence[float],
    tool_quaternion_xyzw: Sequence[float],
    tcp_offset_tool: Sequence[float],
) -> np.ndarray:
    rotation = Rotation.from_quat(np.asarray(tool_quaternion_xyzw, dtype=np.float64)).as_matrix()
    return np.asarray(tcp_position_base, dtype=np.float64) - rotation @ np.asarray(tcp_offset_tool, dtype=np.float64)


def save_artifacts(
    output_dir: Path,
    observation: Observation,
    bbox: tuple[int, int, int, int] | None,
    point: tuple[int, int] | None,
    mask: np.ndarray | None = None,
    negative_points: Sequence[tuple[int, int]] = (),
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(observation.rgb).save(output_dir / "rgb.png")
    np.save(output_dir / "depth_m.npy", observation.depth_m)
    preview = cv2.cvtColor(observation.rgb, cv2.COLOR_RGB2BGR)
    if mask is not None:
        overlay = preview.copy()
        overlay[mask] = (0, 255, 255)
        preview = cv2.addWeighted(preview, 0.70, overlay, 0.30, 0.0)
        Image.fromarray((mask.astype(np.uint8) * 255)).save(output_dir / "mask.png")
        np.save(output_dir / "mask.npy", mask)
    if bbox is not None:
        x0, y0, x1, y1 = bbox
        cv2.rectangle(preview, (x0, y0), (x1, y1), (0, 255, 0), 2)
    if point is not None:
        cv2.circle(preview, point, 5, (0, 0, 255), -1)
    for negative_point in negative_points:
        cv2.circle(preview, negative_point, 6, (255, 0, 0), 2)
    cv2.imwrite(str(output_dir / "preview.png"), preview)


class Ur5MoveItClient:
    def __init__(self, base_frame: str, tool_frame: str, camera_frame: str):
        import rclpy
        from control_msgs.action import FollowJointTrajectory
        from moveit_msgs.srv import GetCartesianPath
        from rclpy.action import ActionClient
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import JointState
        from tf2_ros import Buffer, TransformListener
        from ur_msgs.srv import SetSpeedSliderFraction
        from robotiq_2f_gripper_msgs.action import MoveTwoFingerGripper

        self.rclpy = rclpy
        self.FollowJointTrajectory = FollowJointTrajectory
        self.GetCartesianPath = GetCartesianPath
        self.MoveTwoFingerGripper = MoveTwoFingerGripper
        self.SetSpeedSliderFraction = SetSpeedSliderFraction
        self.base_frame = base_frame
        self.tool_frame = tool_frame
        self.camera_frame = camera_frame
        self.node = rclpy.create_node("ur5_sam2_pick")
        self.joint_state = None
        self.node.create_subscription(JointState, "/joint_states", self._joint_cb, qos_profile_sensor_data)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self.node, spin_thread=False)
        self.motion = ActionClient(
            self.node, FollowJointTrajectory,
            "/scaled_joint_trajectory_controller/follow_joint_trajectory",
        )
        self.gripper = ActionClient(self.node, MoveTwoFingerGripper, "/robotiq_2f_gripper_action")
        self.cartesian = self.node.create_client(GetCartesianPath, "/compute_cartesian_path")
        self.speed = self.node.create_client(SetSpeedSliderFraction, "/io_and_status_controller/set_speed_slider")

    def _joint_cb(self, message) -> None:
        self.joint_state = message

    @staticmethod
    def _external_cancel_requested() -> bool:
        marker = os.environ.get("WMW_ROBOT_CANCEL_FILE")
        return bool(marker and Path(marker).exists())

    @classmethod
    def _check_external_cancel(cls) -> None:
        if cls._external_cancel_requested():
            raise RuntimeError("AI 任务已请求取消；未发送后续动作")

    def _cancel_accepted_if_requested(self, handle, label: str, result_future=None) -> None:
        if not self._external_cancel_requested():
            return
        try:
            self._wait_future(handle.cancel_goal_async(), 5.0, f"取消{label}超时")
            self._wait_future(result_future or handle.get_result_async(),
                              10.0, f"等待{label}停止超时")
        except Exception as exc:
            raise RuntimeError(f"已请求取消{label}，但无法确认动作已停止：{exc}") from exc
        raise RuntimeError(f"AI 任务已取消{label}")

    def _wait_action_result(self, handle, future, timeout: float, label: str):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.rclpy.spin_once(self.node, timeout_sec=0.1)
            if future.done():
                result = future.result()
                if result is None:
                    raise RuntimeError(f"{label}执行结果为空")
                return result
            self._cancel_accepted_if_requested(handle, label, future)
        raise RuntimeError(f"{label}执行超时")

    def spin_until(self, predicate, timeout: float, message: str) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.rclpy.spin_once(self.node, timeout_sec=0.05)
            if predicate():
                return
        raise TimeoutError(message)

    def wait_ready(self, require_motion: bool) -> None:
        self.spin_until(lambda: self.joint_state is not None, 8.0, "未收到 /joint_states")
        self.spin_until(
            lambda: self.tf_buffer.can_transform(self.base_frame, self.camera_frame, self.rclpy.time.Time()),
            8.0,
            f"缺少 TF：{self.base_frame} -> {self.camera_frame}；请发布手眼标定结果",
        )
        self.spin_until(
            lambda: self.tf_buffer.can_transform(self.base_frame, self.tool_frame, self.rclpy.time.Time()),
            8.0,
            f"缺少 TF：{self.base_frame} -> {self.tool_frame}",
        )
        if require_motion:
            if not self.cartesian.wait_for_service(timeout_sec=5.0):
                raise RuntimeError("MoveIt /compute_cartesian_path 不可用")
            if not self.motion.wait_for_server(timeout_sec=5.0):
                raise RuntimeError("UR5 轨迹 action 不可用；确认 External Control 已运行")
            if not self.gripper.wait_for_server(timeout_sec=5.0):
                raise RuntimeError("Robotiq action 不可用")
            if not self.speed.wait_for_service(timeout_sec=5.0):
                raise RuntimeError("UR 速度滑块服务不可用")

    def lookup(self, child_frame: str):
        from rclpy.duration import Duration
        from rclpy.time import Time

        return self.tf_buffer.lookup_transform(
            self.base_frame, child_frame, Time(), timeout=Duration(seconds=1.0)
        ).transform

    def canonical_joint_positions(self) -> list[float]:
        values = dict(zip(self.joint_state.name, self.joint_state.position))
        missing = [name for name in JOINT_NAMES if name not in values]
        if missing:
            raise RuntimeError("/joint_states 缺少：" + ", ".join(missing))
        return [float(values[name]) for name in JOINT_NAMES]

    def plan_cartesian(self, tcp_positions: Iterable[Sequence[float]], tcp_offset: Sequence[float]):
        from geometry_msgs.msg import Pose

        tool_tf = self.lookup(self.tool_frame)
        quaternion = [tool_tf.rotation.x, tool_tf.rotation.y, tool_tf.rotation.z, tool_tf.rotation.w]
        request = self.GetCartesianPath.Request()
        request.header.frame_id = self.base_frame
        request.group_name = "ur_manipulator"
        request.link_name = self.tool_frame
        request.start_state.joint_state.name = list(JOINT_NAMES)
        request.start_state.joint_state.position = self.canonical_joint_positions()
        request.start_state.is_diff = True
        for tcp_position in tcp_positions:
            tool_position = tool_position_for_tcp(tcp_position, quaternion, tcp_offset)
            pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = (float(v) for v in tool_position)
            pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = quaternion
            request.waypoints.append(pose)
        request.max_step = 0.005
        request.jump_threshold = 2.0
        request.revolute_jump_threshold = 0.20
        request.avoid_collisions = True
        future = self.cartesian.call_async(request)
        self.rclpy.spin_until_future_complete(self.node, future, timeout_sec=20.0)
        if not future.done() or future.result() is None:
            raise RuntimeError("MoveIt 笛卡尔规划超时")
        response = future.result()
        if response.error_code.val != 1 or response.fraction < 0.999:
            raise RuntimeError(
                f"MoveIt 规划失败：error={response.error_code.val}, fraction={response.fraction:.3f}"
            )
        trajectory = response.solution.joint_trajectory
        if not trajectory.points:
            raise RuntimeError("MoveIt 返回空轨迹")
        self._retime(trajectory, request.start_state.joint_state.position)
        return trajectory

    def plan_cartesian_poses(self, tool_poses_base: Iterable[np.ndarray]):
        """Plan full 6D tool0 waypoints with MoveIt collision checking."""
        from geometry_msgs.msg import Pose

        request = self.GetCartesianPath.Request()
        request.header.frame_id = self.base_frame
        request.group_name = "ur_manipulator"
        request.link_name = self.tool_frame
        request.start_state.joint_state.name = list(JOINT_NAMES)
        request.start_state.joint_state.position = self.canonical_joint_positions()
        request.start_state.is_diff = True
        for matrix in tool_poses_base:
            matrix = np.asarray(matrix, dtype=np.float64)
            if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
                raise ValueError("tool0 位姿矩阵无效")
            quaternion = Rotation.from_matrix(matrix[:3, :3]).as_quat()
            pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = (float(v) for v in matrix[:3, 3])
            pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = (
                float(v) for v in quaternion
            )
            request.waypoints.append(pose)
        if not request.waypoints:
            raise ValueError("缺少 tool0 路径点")
        request.max_step = 0.005
        request.jump_threshold = 2.0
        request.revolute_jump_threshold = 0.20
        request.avoid_collisions = True
        future = self.cartesian.call_async(request)
        self.rclpy.spin_until_future_complete(self.node, future, timeout_sec=20.0)
        if not future.done() or future.result() is None:
            raise RuntimeError("MoveIt 六维路径规划超时")
        response = future.result()
        if response.error_code.val != 1 or response.fraction < 0.999:
            raise RuntimeError(
                f"MoveIt 六维路径不完整：error={response.error_code.val}, "
                f"fraction={response.fraction:.3f}"
            )
        trajectory = response.solution.joint_trajectory
        if not trajectory.points:
            raise RuntimeError("MoveIt 返回空轨迹")
        self._retime(trajectory, request.start_state.joint_state.position)
        return trajectory

    @staticmethod
    def _retime(trajectory, start_positions: Sequence[float]) -> None:
        start_map = dict(zip(JOINT_NAMES, start_positions))
        previous = [start_map[name] for name in trajectory.joint_names]
        elapsed = 0.0
        for point in trajectory.points:
            joint_step = max(abs(float(a) - float(b)) for a, b in zip(point.positions, previous))
            elapsed += max(0.05, joint_step / 0.20)
            point.time_from_start.sec = int(elapsed)
            point.time_from_start.nanosec = int((elapsed - int(elapsed)) * 1_000_000_000)
            point.velocities = []
            point.accelerations = []
            previous = list(point.positions)
        trajectory.points[-1].velocities = [0.0] * len(trajectory.joint_names)

    def _wait_future(self, future, timeout: float, message: str):
        self.rclpy.spin_until_future_complete(self.node, future, timeout_sec=timeout)
        if not future.done() or future.result() is None:
            raise RuntimeError(message)
        return future.result()

    @staticmethod
    def _trajectory_timeout(trajectory, speed_fraction: float) -> float:
        if not trajectory.points or not 0 < speed_fraction <= 1:
            raise ValueError("轨迹或速度比例无效")
        duration = trajectory.points[-1].time_from_start
        nominal_seconds = float(duration.sec) + float(duration.nanosec) * 1e-9
        if not math.isfinite(nominal_seconds) or nominal_seconds <= 0:
            raise ValueError("轨迹时长无效")
        # UR scaled controller applies the speed slider on top of trajectory timing.
        return max(30.0, nominal_seconds / speed_fraction * 1.5 + 20.0)

    def execute_trajectory(self, trajectory, speed_fraction: float) -> None:
        self._check_external_cancel()
        timeout = self._trajectory_timeout(trajectory, speed_fraction)
        speed_request = self.SetSpeedSliderFraction.Request()
        speed_request.speed_slider_fraction = float(speed_fraction)
        response = self._wait_future(self.speed.call_async(speed_request), 5.0, "设置速度超时")
        if not response.success:
            raise RuntimeError("UR 控制器拒绝速度设置")
        self._check_external_cancel()
        goal = self.FollowJointTrajectory.Goal()
        goal.trajectory = trajectory
        handle = self._wait_future(self.motion.send_goal_async(goal), 5.0, "发送轨迹超时")
        if not handle.accepted:
            raise RuntimeError("UR5 拒绝轨迹；检查 External Control、保护性停止及控制器状态")
        self._cancel_accepted_if_requested(handle, "UR5 轨迹")
        print(f"[MOTION] 轨迹已接受；按速度滑块估计最长等待 {timeout:.0f} 秒。")
        result_future = handle.get_result_async()
        try:
            wrapped = self._wait_action_result(handle, result_future, timeout, "轨迹")
        except RuntimeError as exc:
            if str(exc) != "轨迹执行超时":
                raise
            # Never leave an accepted goal running unseen after a local timeout.
            try:
                cancel = self._wait_future(handle.cancel_goal_async(), 5.0, "取消轨迹超时")
                if not cancel.goals_canceling:
                    raise RuntimeError("控制器未确认取消")
                self._wait_future(result_future, 10.0, "等待轨迹取消结果超时")
            except Exception as cancel_exc:
                raise RuntimeError(
                    "轨迹超时且无法确认已停止；请观察机器人状态并使用现场急停，"
                    f"不要继续下发指令：{cancel_exc}"
                ) from exc
            raise RuntimeError("轨迹执行超时，已请求取消；请确认机器人停止后重新规划") from exc
        if wrapped.result.error_code != self.FollowJointTrajectory.Result.SUCCESSFUL:
            raise RuntimeError(f"轨迹执行失败：{wrapped.result.error_string}")

    def command_gripper(self, position: float, speed: float, force: float) -> None:
        self._check_external_cancel()
        goal = self.MoveTwoFingerGripper.Goal()
        goal.target_position = float(position)
        goal.target_speed = float(speed)
        goal.target_force = float(force)
        handle = self._wait_future(self.gripper.send_goal_async(goal), 5.0, "发送夹爪目标超时")
        if not handle.accepted:
            raise RuntimeError(
                "夹爪拒绝目标："
                f"position={position:.3f} m, speed={speed:.3f}, force={force:.3f}；"
                "speed/force 必须是 0–1 比例，并确认夹爪已激活"
            )
        self._cancel_accepted_if_requested(handle, "夹爪动作")
        wrapped = self._wait_action_result(handle, handle.get_result_async(), 20.0, "夹爪")
        if not wrapped.result.success:
            raise RuntimeError("夹爪驱动报告失败")

    def close(self) -> None:
        self.node.destroy_node()


def within_workspace(point: np.ndarray, args: argparse.Namespace) -> bool:
    return (
        args.x_min <= point[0] <= args.x_max
        and args.y_min <= point[1] <= args.y_max
        and args.z_min <= point[2] <= args.z_max
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="UR5 SAM2 RGB-D top-down pick (dry-run by default)")
    parser.add_argument("--bbox", help="SAM2 提示框：x0,y0,x1,y1；省略时只采图")
    parser.add_argument("--select-roi", action="store_true", help="弹出 D435i 实时画面，用鼠标框选目标")
    parser.add_argument("--point", help="SAM2 正点：x,y；默认使用提示框中心")
    parser.add_argument(
        "--negative-point",
        action="append",
        default=[],
        help="SAM2 负点：x,y；可重复使用，用来排除阴影或背景",
    )
    parser.add_argument("--execute", action="store_true", help="兼容选项：等同于 --stage pick")
    parser.add_argument(
        "--stage",
        choices=["dry-run", "approach", "probe", "calibrate-z", "pick"],
        default="dry-run",
        help="执行阶段：仅定位、到预抓取、下降到安全间隙、完整抓取",
    )
    parser.add_argument(
        "--probe-height",
        type=float,
        default=0.08,
        help="probe 阶段夹爪中心停在目标表面上方的距离（米，建议从 0.08 开始）",
    )
    parser.add_argument(
        "--probe-heights",
        default="0.08,0.06,0.04,0.03,0.02",
        help="calibrate-z 连续试探间隙，单位米，必须严格递减",
    )
    parser.add_argument("--tcp-offset", help="tool0 到夹爪抓取中心的 XYZ 偏移（tool0 坐标系，米）")
    parser.add_argument(
        "--tcp-calibrated",
        action="store_true",
        help="确认 TCP 已经尺量并完成分阶段验证；完整 pick 阶段必须提供",
    )
    parser.add_argument("--serial", default="231522070265", help="RealSense 序列号")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--base-frame", default="base")
    parser.add_argument("--tool-frame", default="tool0")
    parser.add_argument("--camera-frame", default="camera_color_optical_frame")
    parser.add_argument("--min-depth", type=float, default=0.15)
    parser.add_argument("--max-depth", type=float, default=1.20)
    parser.add_argument("--approach-height", type=float, default=0.12)
    parser.add_argument("--grasp-clearance", type=float, default=0.015)
    parser.add_argument("--lift-height", type=float, default=0.12)
    parser.add_argument("--max-tool-tilt-deg", type=float, default=35.0)
    parser.add_argument("--speed-fraction", type=float, default=0.05)
    parser.add_argument("--gripper-open", type=float, default=0.14)
    parser.add_argument("--gripper-close", type=float, default=0.0)
    parser.add_argument("--gripper-speed", type=float, default=0.10,
                        help="夹爪速度比例 [0,1]，不是 m/s")
    parser.add_argument("--gripper-force", type=float, default=0.20,
                        help="夹爪力比例 [0,1]，不是牛顿")
    parser.add_argument("--x-min", type=float, default=-0.75)
    parser.add_argument("--x-max", type=float, default=0.75)
    parser.add_argument("--y-min", type=float, default=-0.75)
    parser.add_argument("--y-max", type=float, default=0.35)
    parser.add_argument("--z-min", type=float, default=0.02)
    parser.add_argument("--z-max", type=float, default=0.80)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    stage = "pick" if args.execute else args.stage
    if args.select_roi and args.bbox:
        parser.error("--select-roi 与 --bbox 只能选择一种框选方式")
    if not 0.0 < args.speed_fraction <= 1.0:
        raise ValueError("speed-fraction 必须在 (0, 1.0] 范围内")
    if not 0.0 <= args.gripper_open <= 0.142:
        raise ValueError("gripper-open 必须在 [0, 0.142] m 范围内")
    if not 0.0 <= args.gripper_close <= 0.142:
        raise ValueError("gripper-close 必须在 [0, 0.142] m 范围内")
    if not 0.0 <= args.gripper_speed <= 1.0:
        raise ValueError("gripper-speed 必须是 [0,1] 范围内的比例")
    if not 0.0 <= args.gripper_force <= 1.0:
        raise ValueError("gripper-force 必须是 [0,1] 范围内的比例，不是牛顿")
    tcp_offset: tuple[float, ...] | None = None
    if stage != "dry-run":
        if args.tcp_offset is None:
            parser.error("真机执行必须显式提供 --tcp-offset x,y,z（tool0 到夹爪抓取中心，米）")
        try:
            tcp_offset = parse_csv_numbers(args.tcp_offset, 3, "tcp-offset")
        except argparse.ArgumentTypeError as exc:
            parser.error(
                f"{exc}；X,Y,Z 只是文档占位符，请替换为实测米制数值，"
                "例如 0.000,0.000,0.250"
            )
        if float(np.linalg.norm(tcp_offset)) < 0.05:
            parser.error("tcp-offset 长度小于 0.05 m，疑似未填写真实夹爪 TCP；请先尺量并分阶段验证")
        if stage == "pick" and not args.tcp_calibrated:
            parser.error("完整抓取必须额外提供 --tcp-calibrated，确认 TCP 已完成 approach/probe 验证")
    if not 0.0 <= args.probe_height <= args.approach_height:
        raise ValueError("probe-height 必须在 0 和 approach-height 之间")
    probe_heights = parse_csv_numbers(
        args.probe_heights,
        len([part for part in args.probe_heights.split(",") if part.strip()]),
        "probe-heights",
    )
    if not probe_heights or any(value <= 0.0 or value > args.approach_height for value in probe_heights):
        raise ValueError("probe-heights 必须全部在 (0, approach-height] 范围内")
    if any(left <= right for left, right in zip(probe_heights, probe_heights[1:])):
        raise ValueError("probe-heights 必须严格递减")
    run_dir = args.output_dir / time.strftime("%Y%m%d_%H%M%S")
    print(f"[INFO] capturing D435i serial={args.serial}")
    observation, selected_bbox = capture_realsense(
        args.serial, args.width, args.height, args.fps, args.select_roi
    )
    if not args.bbox and selected_bbox is None:
        save_artifacts(run_dir, observation, None, None)
        print(f"[CAPTURE] 已保存：{run_dir / 'rgb.png'}")
        print("[NEXT] 查看图像后，用 --bbox x0,y0,x1,y1 再运行；默认仍为 dry-run。")
        return

    bbox = selected_bbox or parse_bbox(args.bbox, args.width, args.height)
    if args.point:
        px, py = (int(round(v)) for v in parse_csv_numbers(args.point, 2, "point"))
        point = (int(np.clip(px, bbox[0], bbox[2] - 1)), int(np.clip(py, bbox[1], bbox[3] - 1)))
    else:
        point = ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2)
    negative_points = []
    for text in args.negative_point:
        nx, ny = (int(round(v)) for v in parse_csv_numbers(text, 2, "negative-point"))
        negative_points.append(
            (int(np.clip(nx, 0, args.width - 1)), int(np.clip(ny, 0, args.height - 1)))
        )

    print(f"[SAM2] bbox={bbox} point={point} negative_points={negative_points}")
    mask, score, device = run_sam2(
        observation.rgb, bbox, point, negative_points, args.checkpoint, args.device
    )
    save_artifacts(run_dir, observation, bbox, point, mask, negative_points)
    raw_depth_points, interior_pixels, depth_coverage = mask_depth_coverage(
        mask, observation.depth_m, args.min_depth, args.max_depth
    )
    if depth_coverage < MIN_DEPTH_COVERAGE:
        reason = (
            f"目标掩码内有效深度覆盖率仅 {depth_coverage:.1%} "
            f"({raw_depth_points}/{interior_pixels})，低于 {MIN_DEPTH_COVERAGE:.0%}；"
            "不能可靠反投影，请调整相机距离、光照或物体位置后重拍"
        )
        diagnostic = {
            "status": "invalid_depth",
            "reason": reason,
            "bbox_xyxy": list(bbox),
            "positive_point_xy": list(point),
            "sam2_score": score,
            "mask_pixels": int(mask.sum()),
            "raw_valid_depth_points": raw_depth_points,
            "eroded_mask_pixels": interior_pixels,
            "depth_coverage": depth_coverage,
            "stage": stage,
        }
        (run_dir / "result.json").write_text(
            json.dumps(diagnostic, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if stage == "dry-run":
            print(f"[DRY-RUN] {reason}；结果已保存到 {run_dir / 'result.json'}")
            return
        raise RuntimeError(reason)
    camera_points = masked_point_cloud(mask, observation.depth_m, observation.intrinsics, args.min_depth, args.max_depth)

    import rclpy
    rclpy.init()
    client = Ur5MoveItClient(args.base_frame, args.tool_frame, args.camera_frame)
    try:
        client.wait_ready(require_motion=stage != "dry-run")
        camera_tf = client.lookup(args.camera_frame)
        translation = [camera_tf.translation.x, camera_tf.translation.y, camera_tf.translation.z]
        quaternion = [camera_tf.rotation.x, camera_tf.rotation.y, camera_tf.rotation.z, camera_tf.rotation.w]
        base_points = transform_points(camera_points, translation, quaternion)
        target = robust_target_in_base(base_points)

        tool_tf = client.lookup(args.tool_frame)
        tool_quat = [tool_tf.rotation.x, tool_tf.rotation.y, tool_tf.rotation.z, tool_tf.rotation.w]
        tool_z_in_base = Rotation.from_quat(tool_quat).as_matrix()[:, 2]
        tilt = math.degrees(math.acos(float(np.clip(-tool_z_in_base[2], -1.0, 1.0))))

        grasp_tcp = target.copy()
        grasp_tcp[2] += args.grasp_clearance
        pregrasp_tcp = grasp_tcp.copy()
        pregrasp_tcp[2] += args.approach_height
        lift_tcp = grasp_tcp.copy()
        lift_tcp[2] += args.lift_height
        probe_tcp = target.copy()
        probe_tcp[2] += args.probe_height
        workspace_violations = [
            {"label": label, "position_base_m": position.tolist()}
            for label, position in (
                ("target", target),
                ("grasp", grasp_tcp),
                ("probe", probe_tcp),
                ("pregrasp", pregrasp_tcp),
                ("lift", lift_tcp),
            )
            if not within_workspace(position, args)
        ]

        report = {
            "bbox_xyxy": list(bbox),
            "positive_point_xy": list(point),
            "negative_points_xy": [list(value) for value in negative_points],
            "sam2_score": score,
            "sam2_device": device,
            "mask_pixels": int(mask.sum()),
            "valid_depth_points": int(camera_points.shape[0]),
            "raw_valid_depth_points": raw_depth_points,
            "eroded_mask_pixels": interior_pixels,
            "depth_coverage": depth_coverage,
            "target_base_m": target.tolist(),
            "grasp_tcp_base_m": grasp_tcp.tolist(),
            "pregrasp_tcp_base_m": pregrasp_tcp.tolist(),
            "probe_tcp_base_m": probe_tcp.tolist(),
            "probe_heights_m": list(probe_heights),
            "lift_tcp_base_m": lift_tcp.tolist(),
            "tool_z_base": tool_z_in_base.tolist(),
            "tool_downward_tilt_deg": tilt,
            "workspace_violations": workspace_violations,
            "stage": stage,
        }
        (run_dir / "result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))

        if stage == "dry-run":
            if workspace_violations:
                print("[WARN] 视觉目标超出配置的安全工作空间；禁止执行，请检查掩码、深度和 TF。")
            print(f"[DRY-RUN] 未发送运动命令。检查 {run_dir / 'preview.png'} 和 result.json")
            return
        if workspace_violations:
            details = "; ".join(
                f"{item['label']}={item['position_base_m']}" for item in workspace_violations
            )
            raise RuntimeError(f"规划点超出工作空间：{details}")
        assert tcp_offset is not None
        if tilt > args.max_tool_tilt_deg:
            raise RuntimeError(
                f"当前 tool0 Z 轴不是向下抓取姿态：倾角 {tilt:.1f}° > {args.max_tool_tilt_deg:.1f}°"
            )

        if stage == "calibrate-z":
            approach_trajectory = client.plan_cartesian([pregrasp_tcp], tcp_offset)
            print(
                f"[PLAN] TCP Z 连续试探已准备；target={target.tolist()} "
                f"tcp_offset={list(tcp_offset)} gaps={list(probe_heights)}"
            )
            answer = input("确认现场路径清空、急停可用后，输入 MOVE 到预抓取位：").strip()
            if answer != "MOVE":
                print("[ABORT] 未收到 MOVE，未发送任何运动命令。")
                return
            client.command_gripper(args.gripper_open, args.gripper_speed, args.gripper_force)
            client.execute_trajectory(approach_trajectory, args.speed_fraction)
            for index, gap in enumerate(probe_heights):
                step_tcp = target.copy()
                step_tcp[2] += gap
                step_trajectory = client.plan_cartesian([step_tcp], tcp_offset)
                answer = input(
                    f"第 {index + 1}/{len(probe_heights)} 步将到目标表面上方 {gap * 1000:.0f} mm；"
                    "输入 MOVE 下降，其他输入停止："
                ).strip()
                if answer != "MOVE":
                    print("[STOP] 已停止继续下降；夹爪保持打开。")
                    return
                client.execute_trajectory(step_trajectory, args.speed_fraction)
                print(f"[PROBE] 已到期望间隙 {gap * 1000:.0f} mm，请观察并测量实际间隙。")
            print("[SUCCESS] Z 试探序列完成，夹爪保持打开，未接触目标、未执行抓取。")
            return

        if stage == "approach":
            waypoints = [pregrasp_tcp]
        elif stage == "probe":
            waypoints = [pregrasp_tcp, probe_tcp]
        else:
            waypoints = [pregrasp_tcp, grasp_tcp]
        approach_trajectory = client.plan_cartesian(waypoints, tcp_offset)
        print(
            f"[PLAN] stage={stage} 路径完整；target={target.tolist()} "
            f"tcp_offset={list(tcp_offset)}"
        )
        answer = input("确认现场路径清空、急停可用后，输入 MOVE 执行：").strip()
        if answer != "MOVE":
            print("[ABORT] 未收到 MOVE，未发送任何运动命令。")
            return
        client.command_gripper(args.gripper_open, args.gripper_speed, args.gripper_force)
        client.execute_trajectory(approach_trajectory, args.speed_fraction)
        if stage == "approach":
            print("[SUCCESS] 已到达预抓取位，未下降、未闭合夹爪。")
            return
        if stage == "probe":
            print(
                f"[SUCCESS] 已停在视觉目标表面上方 {args.probe_height * 1000:.0f} mm，"
                "夹爪保持打开；请实测实际间隙后调整 tcp-offset Z。"
            )
            return
        client.command_gripper(args.gripper_close, args.gripper_speed, args.gripper_force)
        lift_trajectory = client.plan_cartesian([lift_tcp], tcp_offset)
        client.execute_trajectory(lift_trajectory, args.speed_fraction)
        print("[SUCCESS] 抓取和抬升完成；程序不会自动移动到放置区。")
    finally:
        client.close()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
