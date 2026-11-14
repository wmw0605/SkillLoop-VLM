"""Stage-gated UR5 pick using live_camera.py's upstream GraspNet inference.

Default is dry-run. Open3D visualization is shown before any robot command.
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from live_camera import capture, capture_once, clouds_from_frame, infer, o3d
from grasp_candidate_check import review_candidate

from lab_control_gui.live_pick_motion import (
    execute_motion,
    execute_pick_once,
    tip_poses,
)
from lab_control_gui.sam2_pick import Ur5MoveItClient


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT.parent / "artifacts" / "graspnet_live_pick"


def tf_matrix(transform):
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = Rotation.from_quat([
        transform.rotation.x, transform.rotation.y,
        transform.rotation.z, transform.rotation.w,
    ]).as_matrix()
    matrix[:3, 3] = [transform.translation.x, transform.translation.y,
                     transform.translation.z]
    return matrix


def selected_grasp_pose(row):
    """Upstream 17-field GraspGroup row -> grasp origin and fingertip midpoint."""
    row = np.asarray(row, dtype=np.float64)
    if row.shape != (17,) or not np.all(np.isfinite(row)):
        raise ValueError("GraspNet 候选应为 17 个有限数值")
    pose = np.eye(4)
    pose[:3, :3] = row[4:13].reshape(3, 3)
    pose[:3, 3] = row[13:16]
    if not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=0.02):
        raise ValueError("GraspNet 候选旋转矩阵无效")
    tip = tip_poses(pose[None], np.array([row[3]]))[0]
    return pose, tip


def bbox_center_at_depth(bbox, intr, depth_m):
    """Back-project the VLM box center at a GraspNet-predicted camera depth."""
    x, y, width, height = bbox
    u, v = x + width / 2.0, y + height / 2.0
    z = float(depth_m)
    if not np.isfinite(z) or z <= 0:
        raise ValueError("GraspNet 预测深度无效，无法计算框中心抓取点")
    return np.array([(u - intr.ppx) * z / intr.fx,
                     (v - intr.ppy) * z / intr.fy, z], dtype=np.float64), [u, v]


def grasp_projects_into_roi(row, depth, intr, bbox, min_depth, max_depth):
    """Reject motion when the selected grasp is not supported by ROI depth."""
    point = np.asarray(row[13:16], dtype=np.float64)
    if point[2] <= 0 or not np.all(np.isfinite(point)):
        return False
    u = int(round(intr.fx * point[0] / point[2] + intr.ppx))
    v = int(round(intr.fy * point[1] / point[2] + intr.ppy))
    x0, y0, bw, bh = bbox
    if not (x0 <= u < x0 + bw and y0 <= v < y0 + bh):
        return False
    patch = depth[max(0, v - 3):v + 4, max(0, u - 3):u + 4]
    valid = patch[np.isfinite(patch) & (patch >= min_depth) & (patch <= max_depth)]
    return len(valid) >= 5 and abs(float(np.median(valid)) - point[2]) <= 0.05


def infer_with_roi_fallback(color, depth, intr, bbox, args):
    """Retry with point-cloud context while keeping grasps on the original target."""
    height, width = depth.shape
    for padding in (0, 15, 30, 55):
        x, y, bw, bh = bbox
        x0, y0 = max(0, x - padding), max(0, y - padding)
        x1, y1 = min(width, x + bw + padding), min(height, y + bh + padding)
        inference_bbox = (x0, y0, x1 - x0, y1 - y0)
        points, scene, cloud = clouds_from_frame(
            color, depth, intr, inference_bbox, args.min_depth, args.max_depth, args.num_point)
        grasps = infer(points, args.checkpoint_path)
        if padding and len(grasps):
            supported = [index for index, row in enumerate(grasps.grasp_group_array)
                         if grasp_projects_into_roi(row, depth, intr, bbox,
                                                    args.min_depth, args.max_depth)]
            grasps = grasps[supported]
        print(f"[GRASP ROI] padding={padding}px, candidates={len(grasps)}", flush=True)
        if len(grasps):
            return grasps, scene, cloud
    raise RuntimeError("GraspNet 对原目标框及扩展点云均未预测到目标抓取候选；未发送运动指令")


def opening_sufficient(opening, candidate_width, margin):
    """Ignore sub-micrometer float32 rounding in upstream predicted widths."""
    return opening + 1e-6 >= float(candidate_width) + margin


def eligible_motion_grasps(grasps, depth, intr, bbox, args, base_from_camera=None):
    """Return valid row indices before AI sees any candidates."""
    eligible = []
    for index, row in enumerate(grasps.grasp_group_array):
        if not grasp_projects_into_roi(row, depth, intr, bbox,
                                       args.min_depth, args.max_depth):
            continue
        if not opening_sufficient(args.gripper_open, row[1], args.open_margin):
            continue
        if args.orientation_mode == "upright" and base_from_camera is not None:
            opening_base = (base_from_camera[:3, :3] @
                            np.asarray(row[4:13]).reshape(3, 3))[:2, 1]
            if np.linalg.norm(opening_base) < 0.15:
                continue
        eligible.append(index)
    return eligible


def select_motion_grasp(grasps, depth, intr, bbox, args, base_from_camera=None):
    """Deterministic selection for non-AI runs."""
    eligible = eligible_motion_grasps(grasps, depth, intr, bbox, args, base_from_camera)
    if not eligible:
        raise ValueError("GraspNet 候选均不满足目标深度、夹爪开口或 upright 水平开合方向；未发送运动指令")
    return eligible[0]


def position_only_poses(base_target_point, base_from_tcp_now, tool0_from_tcp,
                        approach_distance, probe_distance, grasp_clearance,
                        lift_height):
    """Keep the current TCP orientation; move its origin above a target point."""
    point = np.asarray(base_target_point, dtype=np.float64)
    current = np.asarray(base_from_tcp_now, dtype=np.float64)
    mount = np.asarray(tool0_from_tcp, dtype=np.float64)
    if point.shape != (3,) or current.shape != (4, 4) or mount.shape != (4, 4):
        raise ValueError("目标点或 gripper_tcp/tool0 TF 维度不正确")
    if not np.all(np.isfinite(point)) or not np.all(np.isfinite(current)) or not np.all(np.isfinite(mount)):
        raise ValueError("目标点或 gripper_tcp/tool0 TF 含非有限数值")
    if not 0 <= grasp_clearance < probe_distance < approach_distance:
        raise ValueError("要求 0 <= 抓取间隙 < 探针距离 < 预抓取距离")
    tcp_from_tool0 = np.linalg.inv(mount)
    poses = {}
    for name, height in (("pregrasp", approach_distance),
                         ("probe", probe_distance), ("grasp", grasp_clearance)):
        base_from_tcp_goal = current.copy()
        base_from_tcp_goal[:3, 3] = point + np.array([0.0, 0.0, height])
        poses[f"{name}_contact"] = base_from_tcp_goal
        poses[f"{name}_tool0"] = base_from_tcp_goal @ tcp_from_tool0
    lift_tcp = poses["grasp_contact"].copy()
    lift_tcp[2, 3] += lift_height
    poses["lift_contact"] = lift_tcp
    poses["lift_tool0"] = lift_tcp @ tcp_from_tool0
    return poses


def six_dof_poses(base_from_grasp_tip, grasp_from_tcp, tool0_from_tcp,
                  approach_distance, probe_distance, grasp_clearance, lift_height):
    """Use GraspNet 6D orientation, with an explicit model-to-physical-TCP axis map."""
    grasp = np.asarray(base_from_grasp_tip, dtype=np.float64)
    axes = np.asarray(grasp_from_tcp, dtype=np.float64)
    mount = np.asarray(tool0_from_tcp, dtype=np.float64)
    for name, matrix in (("抓取", grasp), ("坐标轴映射", axes), ("TCP 安装", mount)):
        if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
            raise ValueError(f"{name}变换不是有效 4×4 矩阵")
        if not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=0.02) or not np.isclose(
            np.linalg.det(matrix[:3, :3]), 1.0, atol=0.02
        ):
            raise ValueError(f"{name}旋转矩阵无效")
    if not np.allclose(axes[:3, 3], 0.0):
        raise ValueError("grasp-from-tcp 仅描述坐标轴旋转，不可代替已发布的 TCP 平移")
    if not 0 <= grasp_clearance < probe_distance < approach_distance:
        raise ValueError("要求 0 <= 抓取间隙 < 探针距离 < 预抓取距离")
    poses = {}
    for name, retreat in (("pregrasp", approach_distance),
                          ("probe", probe_distance), ("grasp", grasp_clearance)):
        base_from_grasp_goal = grasp.copy()
        base_from_grasp_goal[:3, 3] -= grasp[:3, 0] * retreat
        base_from_tcp_goal = base_from_grasp_goal @ axes
        poses[f"{name}_contact"] = base_from_tcp_goal
        poses[f"{name}_tool0"] = base_from_tcp_goal @ np.linalg.inv(mount)
    lift_tcp = poses["grasp_contact"].copy()
    lift_tcp[2, 3] += lift_height
    poses["lift_contact"] = lift_tcp
    poses["lift_tool0"] = lift_tcp @ np.linalg.inv(mount)
    return poses


def upright_poses(base_from_grasp_tip, base_from_tcp_now, tool0_from_tcp,
                  approach_distance, probe_distance, grasp_clearance, lift_height):
    """Keep TCP +Z vertically down; use model finger-opening projection for yaw."""
    grasp = np.asarray(base_from_grasp_tip, dtype=np.float64)
    current = np.asarray(base_from_tcp_now, dtype=np.float64)
    mount = np.asarray(tool0_from_tcp, dtype=np.float64)
    for name, matrix in (("抓取", grasp), ("当前 TCP", current), ("TCP 安装", mount)):
        if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
            raise ValueError(f"{name}变换不是有效 4×4 矩阵")
        rotation = matrix[:3, :3]
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=0.02) or not np.isclose(
            np.linalg.det(rotation), 1.0, atol=0.02
        ):
            raise ValueError(f"{name}旋转矩阵无效")
    if not 0 <= grasp_clearance < probe_distance < approach_distance:
        raise ValueError("要求 0 <= 抓取间隙 < 探针距离 < 预抓取距离")
    # User-confirmed physical convention: TCP +X opens the fingers, +Z points to tips.
    opening_xy = grasp[:2, 1].copy()
    opening_norm = np.linalg.norm(opening_xy)
    if opening_norm < 0.15:
        raise ValueError("预测的两指开合方向近乎竖直，无法生成可靠的水平抓取角；未规划运动")
    x_axis = np.array([*(opening_xy / opening_norm), 0.0])
    current_x = current[:2, 0]
    if np.linalg.norm(current_x) > 0.15 and np.dot(x_axis[:2], current_x) < 0:
        x_axis *= -1  # A parallel gripper is symmetric under a 180-degree yaw flip.
    z_axis = np.array([0.0, 0.0, -1.0])
    y_axis = np.cross(z_axis, x_axis)
    rotation = np.column_stack((x_axis, y_axis, z_axis))
    result = {}
    tcp_from_tool0 = np.linalg.inv(mount)
    for name, height in (("pregrasp", approach_distance),
                         ("probe", probe_distance), ("grasp", grasp_clearance)):
        tcp_goal = np.eye(4)
        tcp_goal[:3, :3] = rotation
        tcp_goal[:3, 3] = grasp[:3, 3] + np.array([0.0, 0.0, height])
        result[f"{name}_contact"] = tcp_goal
        result[f"{name}_tool0"] = tcp_goal @ tcp_from_tool0
    lift_tcp = result["grasp_contact"].copy()
    lift_tcp[2, 3] += lift_height
    result["lift_contact"] = lift_tcp
    result["lift_tool0"] = lift_tcp @ tcp_from_tool0
    return result


def grasp_from_tcp_axes(text):
    try:
        values = np.asarray([float(part.strip()) for part in text.split(",")], dtype=np.float64)
    except ValueError as exc:
        raise ValueError("--grasp-from-tcp 需要单位四元数 qx,qy,qz,qw") from exc
    if values.shape != (4,) or not np.all(np.isfinite(values)) or not np.isclose(
        np.linalg.norm(values), 1.0, atol=0.02
    ):
        raise ValueError("--grasp-from-tcp 需要单位四元数 qx,qy,qz,qw")
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(values).as_matrix()
    return result


def parser_for_pick():
    parser = argparse.ArgumentParser(
        description="Live D435i -> upstream GraspNet + Open3D -> gated UR5 stages"
    )
    parser.add_argument("--serial", default="231522070265")
    parser.add_argument("--capture-only", action="store_true", help="保存一帧 RGB-D 供外部目标定位，不运行 GraspNet")
    parser.add_argument("--observation-dir", type=Path, help="使用已保存的同一帧 RGB-D")
    parser.add_argument("--base-from-camera-json", type=Path,
                        help="复用初始画面时保存的 base<-camera 变换")
    parser.add_argument("--reuse-initial-observation", action="store_true",
                        help="多物品任务复用初始 RGB-D，不检查采集时间")
    parser.add_argument("--bbox", type=int, nargs=4, metavar=("X", "Y", "W", "H"),
                        help="目标在 observation RGB 图像中的像素框")
    parser.add_argument("--no-visualization", action="store_true")
    parser.add_argument("--review-model", help="视觉检查抓取候选使用的模型")
    parser.add_argument("--skip-grasp-review", action="store_true",
                        help="跳过抓取候选视觉模型复核，使用几何筛选后的最高分候选")
    parser.add_argument("--bbox-center-grasp", action="store_true",
                        help="堆叠专用：VLM 框中心 XY + GraspNet 候选深度；不调用视觉候选评估")
    parser.add_argument("--checkpoint-path", type=Path,
                        default=ROOT / "checkpoints/checkpoint-rs.tar")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--num-point", type=int, default=20000)
    parser.add_argument("--min-depth", type=float, default=0.15)
    parser.add_argument("--max-depth", type=float, default=1.20)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--stage", choices=("perception", "dry-run", "approach", "probe", "grasp", "pick"),
                        default="dry-run")
    parser.add_argument("--auto-pick", action="store_true",
                        help="单次完整抓取；用于结构化工具调用，不使用手动阶段提示")
    parser.add_argument("--auto-grasp-no-lift", action="store_true",
                        help="自动靠近并夹紧目标，停在抓取位，不执行抬升")
    parser.add_argument("--base-frame", default="base")
    parser.add_argument("--tool-frame", default="tool0")
    parser.add_argument("--tcp-frame", default="gripper_tcp",
                        help="已发布的夹爪中心 TF 子坐标系")
    parser.add_argument("--orientation-mode", choices=("upright", "6d", "fixed"), default="upright",
                        help="upright 固定 TCP +Z 竖直向下并用模型预测水平角；6d 保留完整预测旋转；fixed 保持当前姿态")
    parser.add_argument("--grasp-from-tcp", help="6D 模式下 TCP 坐标轴在 GraspNet 抓取系中的旋转，qx,qy,qz,qw；真机必填")
    parser.add_argument("--camera-frame", default="camera_color_optical_frame")
    parser.add_argument("--gripper-open", type=float)
    parser.add_argument("--gripper-close", type=float, default=0.0)
    parser.add_argument("--gripper-speed", type=float, default=0.1)
    parser.add_argument("--gripper-force", type=float, default=0.3)
    parser.add_argument("--open-margin", type=float, default=0.02)
    parser.add_argument("--verified-approach", action="store_true")
    parser.add_argument("--verified-probe", action="store_true")
    parser.add_argument("--approach-distance", type=float, default=0.12)
    parser.add_argument("--probe-distance", type=float, default=0.08)
    parser.add_argument("--grasp-clearance", type=float, default=0.015)
    parser.add_argument("--lift-height", type=float, default=0.12)
    parser.add_argument("--max-capture-age", type=float, default=120.0)
    parser.add_argument("--speed-fraction", type=float, default=0.25)
    return parser


def validate_args(parser, args):
    if args.capture_only:
        return
    if bool(args.observation_dir) != bool(args.bbox):
        parser.error("自动目标模式要求同时提供 --observation-dir 和 --bbox")
    if not args.checkpoint_path.is_file():
        parser.error(f"缺少模型权重 {args.checkpoint_path}")
    if args.num_point < 2048 or not 0 < args.min_depth < args.max_depth:
        parser.error("要求 num-point >= 2048 且深度范围有效")
    if not 0 <= args.grasp_clearance < args.probe_distance < args.approach_distance <= 0.25:
        parser.error("要求 0 <= 抓取间隙 < 探针距离 < 预抓取距离 <= 0.25 m")
    if not 0 < args.lift_height <= 0.25:
        parser.error("lift-height 超出安全范围")
    if not 0 < args.speed_fraction <= 1.0 or args.max_capture_age <= 0:
        parser.error("速度比例或图像有效期无效")
    if args.reuse_initial_observation and (not args.observation_dir or not args.base_from_camera_json):
        parser.error("复用初始观测要求提供观测目录和初始相机变换")
    if not 0 <= args.gripper_close <= 0.142 or not 0 < args.open_margin <= 0.05:
        parser.error("夹爪闭合位置或开口余量无效")
    if not 0 <= args.gripper_speed <= 1 or not 0 <= args.gripper_force <= 1:
        parser.error("夹爪速度/力度应在 [0,1] 范围")
    if args.grasp_from_tcp is not None:
        try:
            grasp_from_tcp_axes(args.grasp_from_tcp)
        except ValueError as exc:
            parser.error(str(exc))
    if args.auto_pick and args.auto_grasp_no_lift:
        parser.error("--auto-pick 与 --auto-grasp-no-lift 不能同时使用")
    if args.bbox_center_grasp and (not args.auto_pick or not args.observation_dir):
        parser.error("--bbox-center-grasp 仅用于已定位目标的自动抓取")
    if (args.auto_pick or args.auto_grasp_no_lift) and (not args.observation_dir or args.stage != "dry-run"):
        parser.error("自动抓取要求已定位观测，且不与手动 --stage 同时使用")
    if args.auto_pick or args.auto_grasp_no_lift or args.stage not in ("perception", "dry-run"):
        if args.orientation_mode == "6d" and args.grasp_from_tcp is None:
            parser.error("真机 6D 抓取必须实测确认坐标轴并提供 --grasp-from-tcp qx,qy,qz,qw")
        if args.gripper_open is None or not 0 < args.gripper_open <= 0.142:
            parser.error("真机阶段必须提供 --gripper-open，单位米")
        if not (args.auto_pick or args.auto_grasp_no_lift) and args.stage in ("probe", "grasp", "pick") and not args.verified_approach:
            parser.error("probe/grasp/pick 需要已实测验证 approach 并提供 --verified-approach")
        if not (args.auto_pick or args.auto_grasp_no_lift) and args.stage in ("grasp", "pick") and not args.verified_probe:
            parser.error("grasp/pick 需要已实测验证 probe 并提供 --verified-probe")


def main(argv=None):
    parser = parser_for_pick()
    args = parser.parse_args(argv)
    validate_args(parser, args)
    if args.reuse_initial_observation:
        args.max_capture_age = float("inf")
    run_dir = args.output_dir / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir.mkdir(parents=True, exist_ok=False)
    try:
        if args.observation_dir:
            source = args.observation_dir.resolve(strict=True)
            color = cv2.imread(str(source / "rgb.png"), cv2.IMREAD_COLOR)
            depth = np.load(source / "depth_m.npy", allow_pickle=False)
            metadata = json.loads((source / "observation.json").read_text(encoding="utf-8"))
            intr = SimpleNamespace(**metadata["intrinsics"])
            bbox = tuple(args.bbox)
            if color is None or depth.shape != color.shape[:2]:
                raise ValueError("观测 RGB-D 缺失或尺寸不匹配")
            x, y, w, h = bbox
            if w < 8 or h < 8 or x < 0 or y < 0 or x + w > color.shape[1] or y + h > color.shape[0]:
                raise ValueError("目标框超出观测图像范围")
            age = time.time() - float(metadata["captured_at_unix"])
            if not args.reuse_initial_observation and (age < 0 or age > args.max_capture_age):
                raise ValueError("观测已过期；请重新采图和定位目标")
            capture_time = time.monotonic() - age
        elif args.capture_only:
            color, depth, intr = capture_once(args.serial, args.width, args.height, args.fps)
            cv2.imwrite(str(run_dir / "rgb.png"), color)
            np.save(run_dir / "depth_m.npy", depth)
            (run_dir / "observation.json").write_text(json.dumps({
                "captured_at_unix": time.time(),
                "image_size": [args.width, args.height],
                "intrinsics": {"fx": intr.fx, "fy": intr.fy, "ppx": intr.ppx, "ppy": intr.ppy},
            }, indent=2), encoding="utf-8")
            print(f"[OBSERVATION] {run_dir}")
            return run_dir
        else:
            color, depth, intr, bbox = capture(args.serial, args.width, args.height, args.fps)
            capture_time = time.monotonic()
    except KeyboardInterrupt:
        print("[CANCEL] 未推理，也未发送运动指令。")
        return
    cv2.imwrite(str(run_dir / "rgb.png"), color)
    np.save(run_dir / "depth_m.npy", depth)
    bbox_preview = color.copy()
    x0, y0, bw, bh = bbox
    cv2.rectangle(bbox_preview, (x0, y0), (x0 + bw, y0 + bh), (0, 0, 255), 3)
    bbox_preview_path = run_dir / "target_bbox.png"
    if not cv2.imwrite(str(bbox_preview_path), bbox_preview):
        raise RuntimeError("保存抓取目标框图片失败")
    grasps, _scene, cloud = infer_with_roi_fallback(color, depth, intr, bbox, args)
    grasps.nms()
    grasps.sort_by_score()
    grasps = grasps[:100]
    print(f"[GRASP CANDIDATES] model={len(grasps)}; GraspNet 碰撞过滤未启用", flush=True)
    selected_rank = 1
    review_records = []
    if args.auto_pick or args.auto_grasp_no_lift or args.stage not in ("perception", "dry-run"):
        selection_transform = None
        if args.base_from_camera_json:
            selection_transform = np.asarray(json.loads(args.base_from_camera_json.read_text()), dtype=float)
            if selection_transform.shape != (4, 4) or not np.all(np.isfinite(selection_transform)):
                raise ValueError("初始相机变换无效")
        if args.bbox_center_grasp:
            eligible = [index for index, candidate in enumerate(grasps.grasp_group_array)
                        if grasp_projects_into_roi(candidate, depth, intr, bbox,
                                                   args.min_depth, args.max_depth)]
            if not eligible:
                raise ValueError("GraspNet 没有目标框内有效深度的候选；未发送运动指令")
            selected_index = eligible[0]
        else:
            eligible = eligible_motion_grasps(grasps, depth, intr, bbox, args, selection_transform)
            if not eligible:
                raise ValueError("GraspNet 候选均不满足目标深度、夹爪开口或 upright 水平开合方向；未发送运动指令")
            if args.skip_grasp_review:
                selected_index = eligible[0]
                print(f"[VISUAL REVIEW] 已关闭；使用几何筛选后的最高分候选 rank {selected_index + 1}", flush=True)
            else:
                selected_index = None
                review_timeouts = 0
                for index in eligible:
                    try:
                        review = review_candidate(color, intr, bbox, grasps.grasp_group_array[index],
                                                  run_dir, index + 1, base_from_camera=selection_transform,
                                                  orientation_mode=args.orientation_mode, model=args.review_model)
                    except TimeoutError:
                        review_timeouts += 1
                        print(f"[VISUAL REVIEW] rank {index + 1}: 视觉复核超时，跳过候选", flush=True)
                        continue
                    review_records.append(review)
                    print(f"GRASP_REVIEW_VIS_PATH={review['preview_path']}", flush=True)
                    print(f"[VISUAL REVIEW] rank {index + 1}: "
                          f"{'合格' if review['acceptable'] else '不合格'}; {review['reason']}", flush=True)
                    if review["acceptable"]:
                        selected_index = index
                        break
                if selected_index is None:
                    if review_timeouts:
                        raise RuntimeError(
                            f"视觉复核有 {review_timeouts} 个候选超时，且没有候选获明确批准；未发送运动指令")
                    raise RuntimeError("视觉模型判定所有可用抓取候选均不合格；未发送运动指令")
        selected_rank = selected_index + 1
        grasps = grasps[[selected_index]]
    row = np.asarray(grasps.grasp_group_array[0], dtype=np.float64)
    camera_from_grasp, camera_from_tip = selected_grasp_pose(row)
    bbox_center_camera = None
    bbox_center_pixel = None
    if args.bbox_center_grasp:
        bbox_center_camera, bbox_center_pixel = bbox_center_at_depth(
            bbox, intr, camera_from_tip[2, 3])
        center_preview = bbox_preview.copy()
        center_px = tuple(int(round(value)) for value in bbox_center_pixel)
        cv2.drawMarker(center_preview, center_px, (0, 255, 255),
                       cv2.MARKER_CROSS, 24, 3)
        center_preview_path = run_dir / "target_bbox_center.png"
        if not cv2.imwrite(str(center_preview_path), center_preview):
            raise RuntimeError("保存堆叠抓取中心图失败")
        print(f"BBOX_VIS_PATH={center_preview_path}", flush=True)
    print(f"[GRASPNET] rank {selected_rank}: score={row[0]:.3f}, width={row[1]:.3f} m; "
          f"运动姿态模式={args.orientation_mode}。")
    if not args.no_visualization:
        o3d.visualization.draw_geometries([cloud, *grasps[:1].to_open3d_geometry_list()])

    report = {
        "stage": "pick" if args.auto_pick else "grasp" if args.auto_grasp_no_lift else args.stage,
        "roi_source": "observation_bbox" if args.observation_dir else "manual",
        "observation_dir": str(args.observation_dir) if args.observation_dir else None,
        "motion_enabled": args.auto_pick or args.auto_grasp_no_lift or args.stage not in ("perception", "dry-run"),
        "checkpoint": str(args.checkpoint_path),
        "bbox_xywh": list(bbox),
        "bbox_visualization_path": str(bbox_preview_path),
        "bbox_center_visualization_path": str(center_preview_path) if args.bbox_center_grasp else None,
        "score": float(row[0]),
        "candidate_rank": selected_rank,
        "visual_review": review_records,
        "grasp_review_enabled": not args.skip_grasp_review and not args.bbox_center_grasp,
        "bbox_center_grasp": args.bbox_center_grasp,
        "bbox_center_pixel": bbox_center_pixel,
        "graspnet_camera_depth_m": float(camera_from_tip[2, 3]) if args.bbox_center_grasp else None,
        "width_m": float(row[1]),
        "required_open_m": float(row[1]) + args.open_margin,
        "requested_open_m": args.gripper_open,
        "depth_m": float(row[3]),
        "tcp_frame": args.tcp_frame,
        "target_source": ("VLM bbox center XY + GraspNet tip camera depth" if args.bbox_center_grasp
                          else "GraspNet tip midpoint = translation + depth * approach (+X)" if args.orientation_mode != "fixed"
                          else "GraspNet translation"),
        "orientation_mode": "fixed_current_tcp" if args.bbox_center_grasp else args.orientation_mode,
        "predicted_grasp_orientation_used_for_motion": args.orientation_mode == "6d" and not args.bbox_center_grasp,
        "predicted_grasp_yaw_used_for_motion": args.orientation_mode == "upright" and not args.bbox_center_grasp,
        "graspnet_collision_filter_applied": False,
        "camera_from_grasp": camera_from_grasp.tolist(),
        "camera_from_tip_preview_only": camera_from_tip.tolist(),
        "execution_status": "not_started",
    }
    report_path = run_dir / "result.json"

    if (args.auto_pick or args.auto_grasp_no_lift or args.stage != "dry-run") and not grasp_projects_into_roi(
        row, depth, intr, bbox, args.min_depth, args.max_depth
    ):
        report["validation_error"] = "最高分候选没有落在 ROI 有效深度附近"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        raise ValueError(report["validation_error"])
    if not args.bbox_center_grasp and (args.auto_pick or args.auto_grasp_no_lift or args.stage not in ("perception", "dry-run")) and not opening_sufficient(
        args.gripper_open, row[1], args.open_margin
    ):
        report["validation_error"] = (
            f"夹爪开口 {args.gripper_open:.4f} m 小于候选宽度 "
            f"{row[1]:.4f} m + 余量 {args.open_margin:.4f} m"
        )
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        raise ValueError(report["validation_error"])

    if args.stage == "perception":
        report["execution_status"] = "perception_complete"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[PERCEPTION] 目标框和 GraspNet 候选已保存：{report_path}；未连接 ROS 或发送运动指令。")
        return report_path

    import rclpy
    from rclpy.duration import Duration
    from rclpy.time import Time

    rclpy.init()
    client = Ur5MoveItClient(args.base_frame, args.tool_frame, args.camera_frame)
    try:
        client.wait_ready(require_motion=False)
        client.spin_until(
            lambda: client.tf_buffer.can_transform(
                args.tool_frame, args.tcp_frame, Time()
            ),
            8.0,
            f"缺少 TF：{args.tool_frame} -> {args.tcp_frame}；请发布夹爪中心变换",
        )
        if args.base_from_camera_json:
            base_from_camera = np.asarray(json.loads(args.base_from_camera_json.read_text()), dtype=float)
            if base_from_camera.shape != (4, 4) or not np.all(np.isfinite(base_from_camera)):
                raise ValueError("初始相机变换无效")
        else:
            base_from_camera = tf_matrix(client.lookup(args.camera_frame))
        base_from_tool0 = tf_matrix(client.lookup(args.tool_frame))
        tool0_from_tcp = tf_matrix(client.tf_buffer.lookup_transform(
            args.tool_frame, args.tcp_frame, Time(),
            timeout=Duration(seconds=1.0),
        ).transform)
    finally:
        client.close()
        rclpy.shutdown()
    base_from_tcp_now = base_from_tool0 @ tool0_from_tcp
    base_from_grasp_tip = base_from_camera @ camera_from_tip
    if args.bbox_center_grasp:
        base_target_point = (base_from_camera @ np.array([*bbox_center_camera, 1.0]))[:3]
        poses = position_only_poses(
            base_target_point, base_from_tcp_now, tool0_from_tcp,
            args.approach_distance, args.probe_distance,
            args.grasp_clearance, args.lift_height)
        report["bbox_center_camera_point_m"] = bbox_center_camera.tolist()
        report["bbox_center_base_point_m"] = base_target_point.tolist()
    elif args.orientation_mode == "6d":
        if args.grasp_from_tcp is None:
            # Preview only: assumes TCP +Z points to fingertips and +Y spans opening.
            grasp_from_tcp = grasp_from_tcp_axes("0,0.7071067811865476,0,0.7071067811865476")
            print("[AXES] 干运行暂按 TCP +Z=GraspNet +X、TCP +Y=GraspNet +Y 预览；真机须实测确认。")
        else:
            grasp_from_tcp = grasp_from_tcp_axes(args.grasp_from_tcp)
        poses = six_dof_poses(
            base_from_grasp_tip, grasp_from_tcp, tool0_from_tcp,
            args.approach_distance, args.probe_distance,
            args.grasp_clearance, args.lift_height,
        )
        report["grasp_from_tcp_axes"] = grasp_from_tcp.tolist()
    elif args.orientation_mode == "upright":
        if args.grasp_from_tcp is not None:
            print("[UPRIGHT] --grasp-from-tcp 仅用于完整 6D 模式；本次竖直抓取忽略该参数。")
        poses = upright_poses(
            base_from_grasp_tip, base_from_tcp_now, tool0_from_tcp,
            args.approach_distance, args.probe_distance,
            args.grasp_clearance, args.lift_height,
        )
        report["tcp_axis_convention"] = "TCP +X finger opening, +Z fingertip direction"
        report["tcp_z_base_goal"] = [0.0, 0.0, -1.0]
    else:
        poses = position_only_poses(
            (base_from_camera @ camera_from_grasp)[:3, 3], base_from_tcp_now,
            tool0_from_tcp, args.approach_distance, args.probe_distance,
            args.grasp_clearance, args.lift_height,
        )
    report["base_from_camera"] = base_from_camera.tolist()
    report["base_from_tcp_at_plan"] = base_from_tcp_now.tolist()
    report["tool0_from_tcp_tf"] = tool0_from_tcp.tolist()
    report["base_target_point_m"] = (base_target_point.tolist() if args.bbox_center_grasp else
                                     base_from_grasp_tip[:3, 3].tolist() if args.orientation_mode != "fixed" else
                                     (base_from_camera @ camera_from_grasp)[:3, 3].tolist())
    report["planned_poses_base"] = {key: value.tolist() for key, value in poses.items()}
    # Reachability remains with MoveIt. The user's TF replaces all hand-entered
    # flange-to-gripper rotations and offsets; this does not model the table.
    report["custom_workspace_check_applied"] = False
    report["moveit_path_check_required_for_motion"] = True
    report["minimum_contact_z_m"] = min(
        float(pose[2, 3]) for name, pose in poses.items() if name.endswith("_contact")
    )
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"[TARGET] TCP grasp target(base)={np.round(poses['grasp_contact'][:3, 3], 4).tolist()}, "
          f"pregrasp tool0(base)={np.round(poses['pregrasp_tool0'][:3, 3], 4).tolist()}, "
          f"orientation={'fixed' if args.bbox_center_grasp else args.orientation_mode}; result={report_path}")
    print(f"[TF] {args.tool_frame}->{args.tcp_frame}="
          f"{np.round(tool0_from_tcp[:3, 3], 4).tolist()} m; "
          "未使用手填法兰旋转/偏移。")
    print(f"[WARNING] 自定义矩形工作区已禁用；最低 TCP 目标高度="
          f"{report['minimum_contact_z_m']:.4f} m。MoveIt 未必包含桌面/夹爪碰撞模型。")
    if args.orientation_mode == "upright" and not args.bbox_center_grasp:
        print("[UPRIGHT] 目标 TCP +Z 竖直向下；TCP +X 沿模型预测的水平两指开合方向。"
              "模型自由空间碰撞过滤仍基于原始 6D 候选，不能保证竖直夹爪避障。")
    for name, pose in poses.items():
        print(f"[POSE] {name}={np.round(pose[:3, 3], 4).tolist()}")
    if args.stage == "dry-run" and not (args.auto_pick or args.auto_grasp_no_lift):
        print("[DRY-RUN] 未规划 MoveIt，也未发送机械臂/夹爪指令。")
        return
    if time.monotonic() - capture_time > args.max_capture_age:
        raise RuntimeError("Open3D 查看过久，图像已过期；请重新采图")
    print(f"[MOUNT] 使用实时 tool0->gripper_tcp TF；姿态模式={report['orientation_mode']}。")
    if args.auto_pick or args.auto_grasp_no_lift:
        execute_pick_once(args, poses, report, report_path, capture_time,
                          lift=not args.auto_grasp_no_lift)
    else:
        execute_motion(args, poses, float(row[1]), report, report_path, capture_time)
    return report_path


if __name__ == "__main__":
    main()
