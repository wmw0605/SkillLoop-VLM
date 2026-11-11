"""Integrated UR5e grasp pipeline.

Pipeline:
  1. Capture wrist RGB-D from MuJoCo simulated D435i.
  2. Call external perception service/script to get 2D detections.
  3. Lift 2D detections into world-frame 3D targets using depth.
  4. Call external planner (RAG) to get action sequence JSON.
  5. Execute action sequence with Ur5eSimController.

This script keeps perception/planning decoupled via command adapters.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import shlex
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import mujoco
import numpy as np
from PIL import Image

from ur5e_controller import Ur5eSimController
from skill_executors import AtomicSkillExecutor, SkillMotionConfig
from benchmark_tasks import PhysicalTaskMonitor, setup_task
from active_disturbance import ActiveDisturbanceScheduler, EVENT_TYPES, INTENSITIES


ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_WORKDIR = ROOT / "captures" / "integration_runs"
DEFAULT_GLOBAL_CAPTURE_DIR = ROOT / "captures" / "global_sequence"
DEFAULT_XML_PATH = ROOT / "ur5e_robotiq_table_five_cubes.xml"
ROBUST_XML_PATH = ROOT / "ur5e_robotiq_table_grasp_robust.xml"
DEFAULT_PERCEPTION_CAMERA = "d435i_depth"
QUAT_DOWN = [0.0, 1.0, 0.0, 0.0]
TABLE_Z = 0.76
GRASP_CLEARANCE = 0.02
PLACE_CLEARANCE = 0.04
DEFAULT_TRANSPORT_HEIGHT = 1.08
DEFAULT_TRANSPORT_LIFT_DISTANCE = 0.20
DEFAULT_PLACE_APPROACH_HEIGHT = 0.16
DEFAULT_STACK_LAYER_HEIGHT = 0.052
DEFAULT_STACK_RELEASE_OFFSET = 0.005
DEFAULT_CLEAR_PLACE_XYZ = np.array([0.24, 0.30, TABLE_Z + PLACE_CLEARANCE], dtype=np.float64)
PRIMARY_OBJECT_BODIES = [
    "lemon",
    "bread",
    "can",
    "knife",
    "apple",
    "red_cube",
    "yellow_cube",
    "blue_cube",
    "green_cube",
    "black_cube",
]
DISTRACTOR_BODIES = ["cereal_box", "milk_carton", "bottle", "cardboard_box"]
PLACE_TARGET_BODIES = ["plate", "qr_target"]
DEFAULT_XML_BODIES = PRIMARY_OBJECT_BODIES + DISTRACTOR_BODIES + PLACE_TARGET_BODIES + ["plate_item"]
SCENE_X_BOUNDS = (0.20, 0.48)
SCENE_Y_BOUNDS = (-0.22, 0.34)
STAR_KEEP_OUT_RADIUS = 0.075
DEFAULT_PERCEPTION_CMD = (
    'python scripts/vlm_perception_qwen3.py '
    '--image "{rgb_path}" --task "{task}" --output "{output_json}"'
)
DEFAULT_PLANNER_CMD = (
    'python scripts/rag_plan_qwen3.py '
    '--task "{task}" --targets-json "{targets_json}" --output "{output_json}" '
    '--retrieval-query "{retrieval_query}" '
    '--feedback "{feedback}" --retrieval-mode "{retrieval_mode}" '
    '--skill-top-k "{skill_top_k}" --recovery-top-k "{recovery_top_k}" '
    '--recovery-query-mode "{recovery_query_mode}" --retrieval-seed "{retrieval_seed}" '
    '--max-new-tokens "{planner_max_new_tokens}"'
)
DEFAULT_SAM2_REPO = pathlib.Path("/home/user/Desktop/Grounded-SAM-2")
DEFAULT_SAM2_CHECKPOINT = DEFAULT_SAM2_REPO / "checkpoints" / "sam2.1_hiera_large.pt"
DEFAULT_SAM2_CONFIG = "sam2.1/sam2.1_hiera_l"
DEFAULT_SAM2_CMD = (
    '/home/user/anaconda3/bin/conda run -n sam2 --no-capture-output python '
    'scripts/sam2_segment_from_prompt.py '
    '--image "{image_path}" --bbox "{bbox}" --point "{point}" '
    '--output-mask "{mask_path}" --output-json "{output_json}" '
    '--repo "{sam2_repo}" --checkpoint "{sam2_checkpoint}" '
    '--config "{sam2_config}" --device "{sam2_device}"'
)
DEFAULT_GRASPNET_CMD = (
    'python scripts/graspnet_predict_from_mask.py '
    '--rgb "{rgb_path}" --depth "{depth_path}" --mask "{mask_path}" --output "{output_json}" '
    '--checkpoint-path "{checkpoint_path}" --fx "{fx}" --fy "{fy}" --cx "{cx}" --cy "{cy}" '
    '--num-view "{num_view}" --num-point "{num_point}" --voxel-size "{voxel_size}" '
    '--collision-thresh "{collision_thresh}" --angle-threshold-deg "{angle_threshold_deg}" '
    '--output-top-k "{output_top_k}" --target-label "{label}" --attempt "{attempt}"'
)


@dataclass
class Detection2D:
    label: str
    point_2d: tuple[int, int] | None
    bbox_2d: tuple[int, int, int, int] | None
    score: float | None = None


@dataclass
class Target3D:
    label: str
    pixel: tuple[int, int]
    world_point: np.ndarray
    depth_m: float
    score: float | None = None
    bbox_2d: tuple[int, int, int, int] | None = None
    inside_container: bool | None = None
    container_label: str | None = None
    container_radius_m: float | None = None


@dataclass(frozen=True)
class SceneBodySpec:
    radius: float
    z: float


@dataclass(frozen=True)
class DisturbanceProfile:
    rgb_sigma: float
    rgb_brightness: float
    depth_sigma: float
    depth_dropout: float
    execution_xy_sigma: float
    impulse_force: float
    impulse_duration: float
    min_object_gap: float


SCENE_BODY_SPECS: dict[str, SceneBodySpec] = {
    "lemon": SceneBodySpec(radius=0.045, z=0.795),
    "bread": SceneBodySpec(radius=0.050, z=0.805),
    "can": SceneBodySpec(radius=0.040, z=0.820),
    "knife": SceneBodySpec(radius=0.080, z=0.764),
    "apple": SceneBodySpec(radius=0.045, z=0.790),
    "cereal_box": SceneBodySpec(radius=0.060, z=0.860),
    "milk_carton": SceneBodySpec(radius=0.052, z=0.845),
    "bottle": SceneBodySpec(radius=0.045, z=0.842),
    "cardboard_box": SceneBodySpec(radius=0.050, z=0.785),
    "red_cube": SceneBodySpec(radius=0.040, z=0.777),
    "yellow_cube": SceneBodySpec(radius=0.040, z=0.777),
    "blue_cube": SceneBodySpec(radius=0.040, z=0.777),
    "green_cube": SceneBodySpec(radius=0.040, z=0.777),
    "black_cube": SceneBodySpec(radius=0.040, z=0.777),
}


DISTURBANCE_PROFILES: dict[str, DisturbanceProfile] = {
    "none": DisturbanceProfile(
        rgb_sigma=0.0,
        rgb_brightness=0.0,
        depth_sigma=0.0,
        depth_dropout=0.0,
        execution_xy_sigma=0.0,
        impulse_force=0.0,
        impulse_duration=0.0,
        min_object_gap=0.045,
    ),
    "light": DisturbanceProfile(
        rgb_sigma=3.0,
        rgb_brightness=0.06,
        depth_sigma=0.0015,
        depth_dropout=0.008,
        execution_xy_sigma=0.002,
        impulse_force=0.15,
        impulse_duration=0.08,
        min_object_gap=0.035,
    ),
    "medium": DisturbanceProfile(
        rgb_sigma=7.0,
        rgb_brightness=0.12,
        depth_sigma=0.004,
        depth_dropout=0.025,
        execution_xy_sigma=0.005,
        impulse_force=0.35,
        impulse_duration=0.10,
        min_object_gap=0.025,
    ),
    "heavy": DisturbanceProfile(
        rgb_sigma=12.0,
        rgb_brightness=0.18,
        depth_sigma=0.008,
        depth_dropout=0.055,
        execution_xy_sigma=0.009,
        impulse_force=0.60,
        impulse_duration=0.12,
        min_object_gap=0.018,
    ),
}


def _is_star_label(label: str) -> bool:
    normalized = label.strip().lower().replace("-", " ").replace("_", " ")
    if "star" in normalized or "五角星" in normalized or "二维码" in normalized or normalized.startswith("qr"):
        return True
    if any(
        marker in normalized
        for marker in ["plate", "盘子", "container", "容器", "tray", "托盘", "碗", "篮子"]
    ):
        return True
    return normalized in {"five star", "five point star"}


def _body_targets_from_sim(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    body_names: list[str],
) -> list[Target3D]:
    targets: list[Target3D] = []
    for body_name in body_names:
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if body_id < 0:
            continue
        body_pos = data.body(body_name).xpos.copy().astype(np.float64)
        # Button bodies are anchored at the base; pressing must target the cap surface.
        if "button" in body_name.lower():
            top_site = f"{body_name}_top"
            if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, top_site) >= 0:
                body_pos = data.site(top_site).xpos.copy().astype(np.float64)
        targets.append(
            Target3D(
                label=body_name,
                pixel=(0, 0),
                world_point=body_pos,
                depth_m=float(body_pos[2]),
                score=None,
                bbox_2d=None,
            )
        )
    return targets


def _xml_body_targets(xml_path: pathlib.Path, body_names: list[str]) -> list[Target3D]:
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return _body_targets_from_sim(model, data, body_names)


def _freejoint_qposadr(model: mujoco.MjModel, body_name: str) -> tuple[int, int] | None:
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0:
        return None

    joint_start = int(model.body_jntadr[body_id])
    joint_count = int(model.body_jntnum[body_id])
    for joint_id in range(joint_start, joint_start + joint_count):
        if model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_FREE:
            return int(model.jnt_qposadr[joint_id]), int(model.jnt_dofadr[joint_id])
    return None


def _set_free_body_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    body_name: str,
    x: float,
    y: float,
    z: float,
    yaw: float,
) -> bool:
    adrs = _freejoint_qposadr(model, body_name)
    if adrs is None:
        return False

    qposadr, dofadr = adrs
    half_yaw = 0.5 * yaw
    data.qpos[qposadr:qposadr + 7] = [
        x,
        y,
        z,
        math.cos(half_yaw),
        0.0,
        0.0,
        math.sin(half_yaw),
    ]
    data.qvel[dofadr:dofadr + 6] = 0.0
    return True


def _randomize_scene_layout(
    robot: Ur5eSimController,
    rng: np.random.Generator,
    disturbance_level: str,
) -> dict[str, Any]:
    profile = DISTURBANCE_PROFILES[disturbance_level]
    candidate_names = PRIMARY_OBJECT_BODIES + DISTRACTOR_BODIES
    present_names = sorted(
        [name for name in candidate_names if _freejoint_qposadr(robot.model, name) is not None],
        key=lambda name: SCENE_BODY_SPECS[name].radius,
        reverse=True,
    )

    requested_gap = profile.min_object_gap
    gap_candidates = [
        requested_gap,
        requested_gap * 0.75,
        requested_gap * 0.50,
        requested_gap * 0.25,
        0.005,
    ]
    placement_xy = np.array([0.36, -0.10], dtype=np.float64)
    last_failed_name = ""

    for effective_gap in gap_candidates:
        placements: dict[str, Any] = {}
        placed: list[tuple[str, np.ndarray, float]] = []
        failed = False

        for body_name in present_names:
            spec = SCENE_BODY_SPECS[body_name]
            xy = None
            for _ in range(1500):
                candidate_xy = np.array(
                    [
                        rng.uniform(SCENE_X_BOUNDS[0], SCENE_X_BOUNDS[1]),
                        rng.uniform(SCENE_Y_BOUNDS[0], SCENE_Y_BOUNDS[1]),
                    ],
                    dtype=np.float64,
                )
                if np.linalg.norm(candidate_xy - placement_xy) < STAR_KEEP_OUT_RADIUS + spec.radius:
                    continue
                if all(
                    np.linalg.norm(candidate_xy - other_xy) >= spec.radius + other_radius + effective_gap
                    for _, other_xy, other_radius in placed
                ):
                    xy = candidate_xy
                    break

            if xy is None:
                failed = True
                last_failed_name = body_name
                break

            yaw = float(rng.uniform(-math.pi, math.pi))
            placed.append((body_name, xy, spec.radius))
            placements[body_name] = {
                "pos": [float(xy[0]), float(xy[1]), float(spec.z)],
                "yaw": yaw,
            }

        if failed:
            continue

        for body_name, placement in placements.items():
            _set_free_body_pose(
                robot.model,
                robot.data,
                body_name,
                placement["pos"][0],
                placement["pos"][1],
                placement["pos"][2],
                placement["yaw"],
            )
        mujoco.mj_forward(robot.model, robot.data)
        return {
            "workspace_x": list(SCENE_X_BOUNDS),
            "workspace_y": list(SCENE_Y_BOUNDS),
            "requested_min_object_gap": requested_gap,
            "effective_min_object_gap": effective_gap,
            "placements": placements,
        }

    raise RuntimeError(
        f"Could not place {last_failed_name}; reduce object count or expand SCENE_X_BOUNDS/SCENE_Y_BOUNDS"
    )


def _apply_sensor_noise(
    rgb: np.ndarray,
    depth: np.ndarray,
    rng: np.random.Generator,
    disturbance_level: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    profile = DISTURBANCE_PROFILES[disturbance_level]
    metadata = {
        "level": disturbance_level,
        "rgb_sigma": profile.rgb_sigma,
        "rgb_brightness": profile.rgb_brightness,
        "depth_sigma": profile.depth_sigma,
        "depth_dropout": profile.depth_dropout,
    }

    if disturbance_level == "none":
        metadata["depth_dropout_pixels"] = 0
        return rgb, depth, metadata

    noisy_rgb = rgb.astype(np.float32)
    if profile.rgb_brightness > 0.0:
        scale = float(rng.uniform(1.0 - profile.rgb_brightness, 1.0 + profile.rgb_brightness))
        offset = float(rng.normal(0.0, profile.rgb_sigma))
        noisy_rgb = noisy_rgb * scale + offset
        metadata["rgb_scale"] = scale
        metadata["rgb_offset"] = offset
    if profile.rgb_sigma > 0.0:
        noisy_rgb += rng.normal(0.0, profile.rgb_sigma, size=noisy_rgb.shape)
    noisy_rgb = np.clip(noisy_rgb, 0, 255).astype(np.uint8)

    noisy_depth = depth.copy().astype(np.float32)
    valid = (noisy_depth > 0.01) & (noisy_depth < 10.0)
    if profile.depth_sigma > 0.0 and np.any(valid):
        noisy_depth[valid] += rng.normal(0.0, profile.depth_sigma, size=int(valid.sum())).astype(np.float32)
    dropout_pixels = 0
    if profile.depth_dropout > 0.0 and np.any(valid):
        dropout_mask = (rng.random(noisy_depth.shape) < profile.depth_dropout) & valid
        dropout_pixels = int(dropout_mask.sum())
        noisy_depth[dropout_mask] = 0.0
    noisy_depth = np.clip(noisy_depth, 0.0, 10.0).astype(np.float32)
    metadata["depth_dropout_pixels"] = dropout_pixels
    return noisy_rgb, noisy_depth, metadata


def _apply_execution_impulse(
    robot: Ur5eSimController,
    body_name: str,
    rng: np.random.Generator,
    disturbance_level: str,
) -> dict[str, Any] | None:
    profile = DISTURBANCE_PROFILES[disturbance_level]
    if profile.impulse_force <= 0.0 or profile.impulse_duration <= 0.0:
        return None

    body_id = mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0:
        return None

    direction = rng.normal(0.0, 1.0, size=2)
    norm = float(np.linalg.norm(direction))
    if norm < 1e-6:
        direction = np.array([1.0, 0.0])
    else:
        direction = direction / norm

    force = np.array(
        [
            profile.impulse_force * direction[0],
            profile.impulse_force * direction[1],
            profile.impulse_force * float(rng.uniform(-0.08, 0.12)),
        ],
        dtype=np.float64,
    )
    robot.data.xfrc_applied[body_id, :3] = force
    robot.data.xfrc_applied[body_id, 3:] = 0.0
    steps = max(int(profile.impulse_duration / robot.model.opt.timestep), 1)
    for _ in range(steps):
        robot._step()
    robot.data.xfrc_applied[body_id, :] = 0.0

    return {
        "body": body_name,
        "force": [float(v) for v in force],
        "duration": profile.impulse_duration,
    }



def _cam_intrinsics(model: mujoco.MjModel, cam_name: str, width: int, height: int) -> tuple[float, float, float, float]:
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    fovy_rad = np.deg2rad(model.cam_fovy[cam_id])
    fy = height / (2.0 * np.tan(fovy_rad / 2.0))
    fx = fy
    cx = width / 2.0
    cy = height / 2.0
    return float(fx), float(fy), float(cx), float(cy)


def _sample_depth(depth: np.ndarray, u: int, v: int, win: int = 2) -> float:
    h, w = depth.shape
    u0 = max(0, u - win)
    u1 = min(w, u + win + 1)
    v0 = max(0, v - win)
    v1 = min(h, v + win + 1)
    patch = depth[v0:v1, u0:u1]
    valid = patch[(patch > 0.01) & (patch < 10.0)]
    if valid.size == 0:
        return 0.0
    return float(np.median(valid))


def _sample_depth_in_bbox(depth: np.ndarray, bbox: tuple[int, int, int, int]) -> tuple[int, int, float] | None:
    xmin, ymin, xmax, ymax = bbox
    h, w = depth.shape
    xmin = int(np.clip(xmin, 0, w - 1))
    xmax = int(np.clip(xmax, 0, w - 1))
    ymin = int(np.clip(ymin, 0, h - 1))
    ymax = int(np.clip(ymax, 0, h - 1))
    if xmax <= xmin or ymax <= ymin:
        return None

    patch = depth[ymin:ymax + 1, xmin:xmax + 1]
    mask = (patch > 0.01) & (patch < 10.0)
    if not np.any(mask):
        return None

    ys, xs = np.where(mask)
    vals = patch[ys, xs]
    mid = int(np.argsort(vals)[len(vals) // 2])
    u = int(xmin + xs[mid])
    v = int(ymin + ys[mid])
    z = float(vals[mid])
    return u, v, z


def _bbox_depth_samples(
    depth: np.ndarray,
    bbox: tuple[int, int, int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    xmin, ymin, xmax, ymax = bbox
    h, w = depth.shape
    xmin = int(np.clip(xmin, 0, w - 1))
    xmax = int(np.clip(xmax, 0, w - 1))
    ymin = int(np.clip(ymin, 0, h - 1))
    ymax = int(np.clip(ymax, 0, h - 1))
    if xmax <= xmin or ymax <= ymin:
        return None

    patch = depth[ymin:ymax + 1, xmin:xmax + 1]
    mask = (patch > 0.01) & (patch < 10.0)
    if not np.any(mask):
        return None

    ys, xs = np.where(mask)
    zs = patch[ys, xs].astype(np.float64)
    us = (xmin + xs).astype(np.float64)
    vs = (ymin + ys).astype(np.float64)
    return us, vs, zs


def _filter_near_depth_samples(
    us: np.ndarray,
    vs: np.ndarray,
    zs: np.ndarray,
    foreground_depth_percentile: float | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if foreground_depth_percentile is None or zs.size == 0:
        return us, vs, zs

    threshold = float(np.percentile(zs, np.clip(foreground_depth_percentile, 0.0, 100.0)))
    foreground = zs <= threshold
    # Keep enough points for a stable estimate; if the percentile is too sparse,
    # fall back to all valid bbox depth rather than dropping the detection.
    if int(foreground.sum()) >= max(16, int(0.02 * zs.size)):
        return us[foreground], vs[foreground], zs[foreground]
    return us, vs, zs


def _depth_samples_to_world_points(
    us: np.ndarray,
    vs: np.ndarray,
    zs: np.ndarray,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_name: str,
    width: int,
    height: int,
) -> np.ndarray:
    fx, fy, cx, cy = _cam_intrinsics(model, cam_name, width, height)
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    t_cv2gl = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    r_gl_world = data.cam_xmat[cam_id].reshape(3, 3)
    t_gl_world = data.cam_xpos[cam_id]

    pts_world = []
    for u, v, z in zip(us, vs, zs):
        x_cv = (u - cx) * z / fx
        y_cv = (v - cy) * z / fy
        p_cv = np.array([x_cv, y_cv, z], dtype=np.float64)
        p_gl = t_cv2gl @ p_cv
        p_world = (r_gl_world @ p_gl + t_gl_world).astype(np.float64)
        pts_world.append(p_world)
    if not pts_world:
        return np.empty((0, 3), dtype=np.float64)
    return np.stack(pts_world, axis=0)


def _bbox_points_world_centroid(
    depth: np.ndarray,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_name: str,
    width: int,
    height: int,
    bbox: tuple[int, int, int, int],
    foreground_depth_percentile: float | None = None,
) -> tuple[np.ndarray, tuple[int, int] | None, float] | None:
    samples = _bbox_depth_samples(depth, bbox)
    if samples is None:
        return None

    us, vs, zs = _filter_near_depth_samples(*samples, foreground_depth_percentile)
    pts_world_arr = _depth_samples_to_world_points(us, vs, zs, model, data, cam_name, width, height)
    if pts_world_arr.size == 0:
        return None

    centroid_world = pts_world_arr.mean(axis=0)
    centroid_uv = (int(round(us.mean())), int(round(vs.mean())))
    centroid_depth = float(np.median(zs))
    return centroid_world, centroid_uv, centroid_depth


def _bbox_points_world_footprint_center(
    depth: np.ndarray,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_name: str,
    width: int,
    height: int,
    bbox: tuple[int, int, int, int],
    foreground_depth_percentile: float = 50.0,
) -> tuple[np.ndarray, tuple[int, int] | None, float] | None:
    """Estimate a box-like object's tabletop footprint center from bbox depth.

    The centroid of visible depth points is biased under an oblique wrist-camera
    view because the camera sees more of the near/top faces.  For cubes, use the
    near-depth object surface to estimate the XY extent, then target the center
    of that extent while keeping Z on the visible top surface.
    """
    samples = _bbox_depth_samples(depth, bbox)
    if samples is None:
        return None

    us, vs, zs = _filter_near_depth_samples(*samples, foreground_depth_percentile)
    pts_world = _depth_samples_to_world_points(us, vs, zs, model, data, cam_name, width, height)
    if pts_world.size == 0:
        return None

    footprint_center_world = np.array(
        [
            0.5 * (float(np.min(pts_world[:, 0])) + float(np.max(pts_world[:, 0]))),
            0.5 * (float(np.min(pts_world[:, 1])) + float(np.max(pts_world[:, 1]))),
            float(np.median(pts_world[:, 2])),
        ],
        dtype=np.float64,
    )

    xmin, ymin, xmax, ymax = bbox
    footprint_uv = (int(round(0.5 * (xmin + xmax))), int(round(0.5 * (ymin + ymax))))
    footprint_depth = float(np.median(zs))
    return footprint_center_world, footprint_uv, footprint_depth


def _is_cube_label(label: str) -> bool:
    normalized = label.strip().lower().replace("-", " ").replace("_", " ")
    return "cube" in normalized or "方块" in normalized


def _point_world_from_local_depth(
    depth: np.ndarray,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_name: str,
    width: int,
    height: int,
    point_2d: tuple[int, int],
    window: int = 3,
) -> tuple[np.ndarray, tuple[int, int], float] | None:
    u, v = point_2d
    h, w = depth.shape
    u0 = max(0, u - window)
    u1 = min(w, u + window + 1)
    v0 = max(0, v - window)
    v1 = min(h, v + window + 1)
    patch = depth[v0:v1, u0:u1]
    valid = patch[(patch > 0.01) & (patch < 10.0)]
    if valid.size == 0:
        return None

    z = float(np.median(valid))
    world_point = _pixel_to_world(
        model=model,
        data=data,
        cam_name=cam_name,
        width=width,
        height=height,
        u=u,
        v=v,
        z=z,
    )
    return world_point, (u, v), z


def _pixel_to_world(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_name: str,
    width: int,
    height: int,
    u: int,
    v: int,
    z: float,
) -> np.ndarray:
    fx, fy, cx, cy = _cam_intrinsics(model, cam_name, width, height)
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)

    x_cv = (u - cx) * z / fx
    y_cv = (v - cy) * z / fy
    p_cv = np.array([x_cv, y_cv, z], dtype=np.float64)

    t_cv2gl = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    p_gl = t_cv2gl @ p_cv

    r_gl_world = data.cam_xmat[cam_id].reshape(3, 3).copy()
    t_gl_world = data.cam_xpos[cam_id].copy()

    return (r_gl_world @ p_gl + t_gl_world).astype(np.float64)


def _parse_detection_item(item: dict[str, Any]) -> Detection2D | None:
    label = str(item.get("label", "object"))
    point = item.get("point_2d")
    bbox = item.get("bbox_2d") or item.get("bbox")
    score = item.get("score")

    point_2d = None
    if isinstance(point, (list, tuple)) and len(point) == 2:
        point_2d = (int(round(point[0])), int(round(point[1])))

    bbox_2d = None
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        # Try to normalize layout to [xmin, ymin, xmax, ymax]
        a0, a1, a2, a3 = [int(round(x)) for x in bbox]
        xmin = min(a0, a2)
        xmax = max(a0, a2)
        ymin = min(a1, a3)
        ymax = max(a1, a3)
        bbox_2d = (xmin, ymin, xmax, ymax)

    if point_2d is None and bbox_2d is None:
        return None
    return Detection2D(label=label, point_2d=point_2d, bbox_2d=bbox_2d, score=float(score) if score is not None else None)


def _load_detections(path: pathlib.Path) -> list[Detection2D]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        raw = payload.get("targets") or payload.get("detections") or []
    elif isinstance(payload, list):
        raw = payload
    else:
        raw = []

    dets: list[Detection2D] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        det = _parse_detection_item(item)
        if det is not None:
            dets.append(det)
    return dets


def _bbox_iou(
    first: tuple[int, int, int, int] | None,
    second: tuple[int, int, int, int] | None,
) -> float:
    if first is None or second is None:
        return 0.0
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if intersection <= 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - intersection
    return float(intersection / union) if union > 0 else 0.0


def _deduplicate_detections(
    detections: list[Detection2D],
    iou_threshold: float = 0.75,
    point_distance_px: float = 10.0,
) -> list[Detection2D]:
    """Remove duplicate VLM boxes for one physical instance while preserving order."""
    kept: list[Detection2D] = []
    for detection in detections:
        duplicate = False
        for existing in kept:
            iou = _bbox_iou(detection.bbox_2d, existing.bbox_2d)
            point_distance = float("inf")
            if detection.point_2d is not None and existing.point_2d is not None:
                point_distance = float(
                    np.linalg.norm(
                        np.asarray(detection.point_2d, dtype=np.float64)
                        - np.asarray(existing.point_2d, dtype=np.float64)
                    )
                )
            if iou >= iou_threshold or (iou >= 0.50 and point_distance <= point_distance_px):
                duplicate = True
                break
        if not duplicate:
            kept.append(detection)
    return kept


def _detections_to_world_targets(
    dets: list[Detection2D],
    depth: np.ndarray,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_name: str,
    width: int,
    height: int,
) -> list[Target3D]:
    targets: list[Target3D] = []
    for det in dets:
        centroid_world = None
        centroid_uv = None
        z = 0.0

        prefer_bbox_footprint = _is_cube_label(det.label) and det.bbox_2d is not None

        if prefer_bbox_footprint:
            centroid = _bbox_points_world_footprint_center(
                depth,
                model,
                data,
                cam_name,
                width,
                height,
                det.bbox_2d,
                foreground_depth_percentile=50.0,
            )
            if centroid is not None:
                centroid_world, centroid_uv, z = centroid

        if centroid_world is None and det.point_2d is not None:
            point_world = _point_world_from_local_depth(depth, model, data, cam_name, width, height, det.point_2d)
            if point_world is not None:
                centroid_world, centroid_uv, z = point_world

        if centroid_world is None and det.bbox_2d is not None:
            centroid = _bbox_points_world_centroid(depth, model, data, cam_name, width, height, det.bbox_2d)
            if centroid is not None:
                centroid_world, centroid_uv, z = centroid

        if centroid_world is None:
            if det.point_2d is not None:
                u, v = det.point_2d
                z = _sample_depth(depth, u, v)
            else:
                assert det.bbox_2d is not None
                u = (det.bbox_2d[0] + det.bbox_2d[2]) // 2
                v = (det.bbox_2d[1] + det.bbox_2d[3]) // 2
                z = _sample_depth(depth, u, v)

            if z <= 0.0 and det.bbox_2d is not None:
                fallback = _sample_depth_in_bbox(depth, det.bbox_2d)
                if fallback is not None:
                    u, v, z = fallback
                    centroid_world = _pixel_to_world(
                        model=model,
                        data=data,
                        cam_name=cam_name,
                        width=width,
                        height=height,
                        u=u,
                        v=v,
                        z=z,
                    )
                    centroid_uv = (u, v)

        if centroid_world is None and z <= 0.0:
            continue

        if centroid_world is None:
            assert det.point_2d is not None or det.bbox_2d is not None
            if det.point_2d is not None:
                u, v = det.point_2d
            else:
                u = (det.bbox_2d[0] + det.bbox_2d[2]) // 2
                v = (det.bbox_2d[1] + det.bbox_2d[3]) // 2
            centroid_world = _pixel_to_world(
                model=model,
                data=data,
                cam_name=cam_name,
                width=width,
                height=height,
                u=u,
                v=v,
                z=z,
            )
            centroid_uv = (u, v)

        targets.append(
            Target3D(
                label=det.label,
                pixel=centroid_uv if centroid_uv is not None else (0, 0),
                world_point=centroid_world,
                depth_m=z,
                score=det.score,
                bbox_2d=det.bbox_2d,
            )
        )
    return targets


def _save_world_targets(path: pathlib.Path, targets: list[Target3D]) -> None:
    data = {
        "targets": [
            {
                "label": t.label,
                "pixel": [int(t.pixel[0]), int(t.pixel[1])],
                "depth_m": float(t.depth_m),
                "world_point": [float(t.world_point[0]), float(t.world_point[1]), float(t.world_point[2])],
                "score": None if t.score is None else float(t.score),
                "bbox_2d": None if t.bbox_2d is None else [int(v) for v in t.bbox_2d],
                "inside_container": t.inside_container,
                "container_label": t.container_label,
                "container_radius_m": t.container_radius_m,
            }
            for t in targets
        ]
    }
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _uniquify_target_labels(targets: list[Target3D]) -> list[Target3D]:
    """Give duplicate VLM labels stable instance suffixes without changing perception semantics."""
    counts: dict[str, int] = {}
    for target in targets:
        counts[target.label] = counts.get(target.label, 0) + 1

    seen: dict[str, int] = {}
    unique_targets: list[Target3D] = []
    for target in targets:
        label = target.label
        if counts[label] > 1:
            instance = seen.get(label, 0) + 1
            seen[label] = instance
            label = f"{label}#{instance}"
        unique_targets.append(
            Target3D(
                label=label,
                pixel=target.pixel,
                world_point=target.world_point.copy(),
                depth_m=target.depth_m,
                score=target.score,
                bbox_2d=target.bbox_2d,
                inside_container=target.inside_container,
                container_label=target.container_label,
                container_radius_m=target.container_radius_m,
            )
        )
    return unique_targets


def _point_inside_bbox_ellipse(
    point: tuple[int, int],
    bbox: tuple[int, int, int, int],
    scale: float = 0.92,
) -> bool:
    x1, y1, x2, y2 = bbox
    rx = max((x2 - x1) * 0.5 * scale, 1.0)
    ry = max((y2 - y1) * 0.5 * scale, 1.0)
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    dx = (point[0] - cx) / rx
    dy = (point[1] - cy) / ry
    return dx * dx + dy * dy <= 1.0


def _bbox_overlap_fraction(
    object_bbox: tuple[int, int, int, int] | None,
    container_bbox: tuple[int, int, int, int],
) -> float:
    if object_bbox is None:
        return 0.0
    ox1, oy1, ox2, oy2 = object_bbox
    cx1, cy1, cx2, cy2 = container_bbox
    ix1, iy1 = max(ox1, cx1), max(oy1, cy1)
    ix2, iy2 = min(ox2, cx2), min(oy2, cy2)
    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    object_area = max(0, ox2 - ox1) * max(0, oy2 - oy1)
    return float(intersection / object_area) if object_area > 0 else 0.0


def _annotate_container_relations(targets: list[Target3D]) -> list[Target3D]:
    """Annotate spatial relations for planning without creating or ordering actions."""
    containers = [
        target
        for target in targets
        if _is_star_label(target.label) and target.bbox_2d is not None
    ]
    for target in targets:
        target.inside_container = False
        target.container_label = None
        if _is_star_label(target.label):
            continue
        for container in containers:
            center_inside = _point_inside_bbox_ellipse(target.pixel, container.bbox_2d)
            overlaps_container = _bbox_overlap_fraction(target.bbox_2d, container.bbox_2d) >= 0.25
            if center_inside or overlaps_container:
                target.inside_container = True
                target.container_label = container.label
                break
    return targets


def _estimate_container_radii(
    targets: list[Target3D],
    model: mujoco.MjModel,
    camera: str,
    width: int,
    height: int,
) -> list[Target3D]:
    fx, fy, _, _ = _cam_intrinsics(model, camera, width, height)
    for target in targets:
        target.container_radius_m = None
        if not _is_star_label(target.label) or target.bbox_2d is None:
            continue
        x1, y1, x2, y2 = target.bbox_2d
        radius_x = 0.5 * max(0, x2 - x1) * target.depth_m / max(fx, 1e-9)
        radius_y = 0.5 * max(0, y2 - y1) * target.depth_m / max(fy, 1e-9)
        target.container_radius_m = float(max(radius_x, radius_y))
    return targets


def _run_command(template: str, tokens: dict[str, str], cwd: pathlib.Path | None = None) -> None:
    cmd = template
    for k, v in tokens.items():
        cmd = cmd.replace("{" + k + "}", str(v))

    result = subprocess.run(
        cmd,
        shell=True,
        cwd=str(cwd) if cwd else None,
        text=True,
        capture_output=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            "External command failed.\n"
            f"command: {cmd}\n"
            f"stdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}"
        )


def _looks_like_shell_command(value: str) -> bool:
    lowered = value.strip().lower()
    if not lowered:
        return False
    return any(marker in lowered for marker in ["python", "/", ".py", "bash", "sh ", "conda", "uv "])


def _resolve_command(user_value: str | None, default_value: str) -> str:
    if not user_value:
        return default_value
    if not _looks_like_shell_command(user_value):
        return default_value
    return user_value


def _attempt_prefix(attempt: int) -> str:
    return "" if attempt == 0 else f"attempt_{attempt:02d}_"


def _next_global_capture_cycle_dir(root: pathlib.Path) -> pathlib.Path:
    root.mkdir(parents=True, exist_ok=True)
    cycle_idx = 0
    while (root / f"cycle_{cycle_idx:03d}").exists():
        cycle_idx += 1
    return root / f"cycle_{cycle_idx:03d}"


def _safe_artifact_label(label: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in label.strip())
    return cleaned or "object"


def _target_prompt_bbox(target: Target3D, width: int, height: int, fallback_size: int) -> tuple[int, int, int, int]:
    if target.bbox_2d is not None:
        x1, y1, x2, y2 = target.bbox_2d
    else:
        half = max(4, int(fallback_size) // 2)
        x, y = target.pixel
        x1, y1, x2, y2 = x - half, y - half, x + half, y + half

    lo_x = int(np.clip(min(x1, x2), 0, width - 1))
    hi_x = int(np.clip(max(x1, x2), lo_x + 1, width))
    lo_y = int(np.clip(min(y1, y2), 0, height - 1))
    hi_y = int(np.clip(max(y1, y2), lo_y + 1, height))
    return lo_x, lo_y, hi_x, hi_y


def _csv_ints(values: tuple[int, ...]) -> str:
    return ",".join(str(int(v)) for v in values)


def _grasp_cam_to_world(
    grasp_r_cam: np.ndarray,
    grasp_t_cam: np.ndarray,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_name: str = "d435i_depth",
    camera_pose_world: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    t_cv2gl = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    if camera_pose_world is None:
        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        if cam_id < 0:
            raise ValueError(f"Unknown MuJoCo camera: {cam_name}")
        r_gl_world = data.cam_xmat[cam_id].reshape(3, 3).copy()
        t_gl_world = data.cam_xpos[cam_id].copy()
    else:
        try:
            r_gl_world = np.asarray(
                camera_pose_world["rotation_matrix"],
                dtype=np.float64,
            ).reshape(3, 3)
            t_gl_world = np.asarray(
                camera_pose_world["position"],
                dtype=np.float64,
            ).reshape(3)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Invalid captured camera pose metadata") from exc
    grasp_t_gl = t_cv2gl @ grasp_t_cam
    grasp_r_gl = t_cv2gl @ grasp_r_cam
    return r_gl_world @ grasp_r_gl, r_gl_world @ grasp_t_gl + t_gl_world


def _graspnet_quat_from_world_rotation(grasp_r_world: np.ndarray) -> np.ndarray:
    approach_w = grasp_r_world[:, 0]
    opening_w = grasp_r_world[:, 1]
    z_target = approach_w / max(np.linalg.norm(approach_w), 1e-9)
    y_target = opening_w - np.dot(opening_w, z_target) * z_target
    if np.linalg.norm(y_target) < 1e-6:
        y_target = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    y_target = y_target / max(np.linalg.norm(y_target), 1e-9)
    x_target = np.cross(y_target, z_target)
    x_target = x_target / max(np.linalg.norm(x_target), 1e-9)
    r_target = np.column_stack([x_target, y_target, z_target])
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, r_target.flatten())
    return _normalize_quat(quat)


def _normalize_quat(quat: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat, dtype=np.float64).reshape(4)
    norm = np.linalg.norm(quat)
    if norm < 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return quat / norm


def _rotation_matrix_to_quat(rotation: np.ndarray) -> np.ndarray:
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, np.asarray(rotation, dtype=np.float64).reshape(3, 3).flatten())
    return _normalize_quat(quat)


def _quat_angular_distance(q0: np.ndarray, q1: np.ndarray) -> float:
    q0 = _normalize_quat(q0)
    q1 = _normalize_quat(q1)
    dot = float(abs(np.dot(q0, q1)))
    return float(2.0 * math.acos(np.clip(dot, -1.0, 1.0)))


def _graspnet_equivalent_rotations(grasp_r_world: np.ndarray) -> list[tuple[str, np.ndarray]]:
    rotations = [("as_predicted", np.asarray(grasp_r_world, dtype=np.float64).reshape(3, 3))]
    roll_180 = rotations[0][1].copy()
    roll_180[:, 1] *= -1.0
    roll_180[:, 2] *= -1.0
    rotations.append(("roll_180", roll_180))
    return rotations


def _graspnet_candidate_payloads(grasp_payload: dict[str, Any]) -> list[dict[str, Any]]:
    candidates = grasp_payload.get("candidate_grasps")
    if isinstance(candidates, list) and candidates:
        return [c for c in candidates if isinstance(c, dict)]
    return [
        {
            "rank": int(grasp_payload.get("rank", 0)),
            "score": float(grasp_payload.get("score", 0.0)),
            "width": grasp_payload.get("width"),
            "height": grasp_payload.get("height"),
            "depth": grasp_payload.get("depth"),
            "object_id": grasp_payload.get("object_id"),
            "translation_cam": grasp_payload.get("translation_cam"),
            "rotation_matrix_cam": grasp_payload.get("rotation_matrix_cam"),
        }
    ]


def _select_graspnet_execution_pose(
    grasp_payload: dict[str, Any],
    robot: Ur5eSimController,
    args: argparse.Namespace,
    camera: str,
    camera_pose_world: dict[str, Any] | None = None,
) -> dict[str, Any]:
    current_quat = _rotation_matrix_to_quat(robot.ee_orientation)
    best: dict[str, Any] | None = None
    evaluated: list[dict[str, Any]] = []

    for candidate in _graspnet_candidate_payloads(grasp_payload):
        try:
            rank = int(candidate.get("rank", 0))
            score = float(candidate.get("score", 0.0))
            r_cam = np.asarray(candidate["rotation_matrix_cam"], dtype=np.float64).reshape(3, 3)
            t_cam = np.asarray(candidate["translation_cam"], dtype=np.float64).reshape(3)
        except (KeyError, TypeError, ValueError):
            continue

        r_world, t_world = _grasp_cam_to_world(
            r_cam,
            t_cam,
            robot.model,
            robot.data,
            cam_name=camera,
            camera_pose_world=camera_pose_world,
        )
        cam_variants = dict(_graspnet_equivalent_rotations(r_cam))
        for variant_name, variant_r_world in _graspnet_equivalent_rotations(r_world):
            approach_w = np.asarray(variant_r_world[:, 0], dtype=np.float64)
            approach_norm = np.linalg.norm(approach_w)
            if approach_norm < 1e-9:
                continue
            approach_w = approach_w / approach_norm

            grasp_quat = _graspnet_quat_from_world_rotation(variant_r_world)
            rotation_cost = _quat_angular_distance(current_quat, grasp_quat)
            pre_raw = t_world - args.graspnet_pregrasp_distance * approach_w
            pre_below_clearance_m = max(0.0, (TABLE_Z + 0.08) - float(pre_raw[2]))
            bad_pregrasp = float(pre_raw[2] < t_world[2] - 0.01)
            combined_score = (
                score
                - args.graspnet_rotation_score_weight * (rotation_cost / math.pi)
                - args.graspnet_bad_pregrasp_penalty * bad_pregrasp
                - 4.0 * pre_below_clearance_m
            )
            summary = {
                "rank": rank,
                "variant": variant_name,
                "score": score,
                "rotation_cost_rad": rotation_cost,
                "pregrasp_z_raw": float(pre_raw[2]),
                "bad_pregrasp": bool(bad_pregrasp),
                "combined_score": float(combined_score),
            }
            evaluated.append(summary)
            if best is None or combined_score > float(best["combined_score"]):
                best = {
                    **summary,
                    "candidate": candidate,
                    "r_cam": np.asarray(cam_variants[variant_name], dtype=np.float64),
                    "source_r_cam": r_cam,
                    "t_cam": t_cam,
                    "r_world": variant_r_world,
                    "t_world": t_world,
                    "approach_world": approach_w,
                    "quat": grasp_quat,
                }

    if best is None:
        raise RuntimeError("GraspNet returned no executable candidate grasps")

    best["evaluated_candidates"] = evaluated
    return best


def _record_graspnet_execution_choice(
    target: Target3D,
    grasp_payload: dict[str, Any],
    selected: dict[str, Any],
    grasp_pos: np.ndarray,
    pre: np.ndarray,
) -> dict[str, Any]:
    selection = {
        "target_label": target.label,
        "selected_rank": int(selected["rank"]),
        "selected_variant": str(selected["variant"]),
        "selection_policy": "graspnet_score_minus_wrist_rotation_and_bad_pregrasp_penalty",
        "score": float(selected["score"]),
        "combined_score": float(selected["combined_score"]),
        "rotation_cost_rad": float(selected["rotation_cost_rad"]),
        "rotation_cost_deg": float(math.degrees(float(selected["rotation_cost_rad"]))),
        "pregrasp_z_raw": float(selected["pregrasp_z_raw"]),
        "bad_pregrasp": bool(selected["bad_pregrasp"]),
        "translation_cam": np.asarray(selected["t_cam"], dtype=float).tolist(),
        "rotation_matrix_cam": np.asarray(selected["r_cam"], dtype=float).tolist(),
        "world_grasp": np.asarray(grasp_pos, dtype=float).tolist(),
        "world_pregrasp": np.asarray(pre, dtype=float).tolist(),
        "approach_world": np.asarray(selected["approach_world"], dtype=float).tolist(),
        "target_quat": np.asarray(selected["quat"], dtype=float).tolist(),
        "evaluated_candidates": selected.get("evaluated_candidates", []),
    }

    output_json_path = grasp_payload.get("output_json_path")
    if isinstance(output_json_path, str) and output_json_path:
        grasp_payload["execution_selected_grasp"] = selection
        pathlib.Path(output_json_path).write_text(
            json.dumps(grasp_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return selection


def _run_sam2_mask(
    args: argparse.Namespace,
    run_dir: pathlib.Path,
    attempt: int,
    target: Target3D,
    rgb_path: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path]:
    prefix = _attempt_prefix(attempt)
    label = _safe_artifact_label(target.label)
    mask_path = run_dir / f"{prefix}{label}_sam2_mask.npy"
    output_json = run_dir / f"{prefix}{label}_sam2_mask.json"
    bbox = _target_prompt_bbox(target, args.width, args.height, args.sam2_fallback_box_size)
    point = (
        int(np.clip(target.pixel[0], 0, args.width - 1)),
        int(np.clip(target.pixel[1], 0, args.height - 1)),
    )
    if getattr(args, "mask_mode", "sam2") == "bbox":
        mask = np.zeros((args.height, args.width), dtype=np.uint8)
        x0, y0, x1, y1 = bbox
        mask[max(0, y0):min(args.height, y1), max(0, x0):min(args.width, x1)] = 1
        np.save(mask_path, mask)
        output_json.write_text(
            json.dumps({"mode": "bbox", "bbox": list(bbox), "target_label": target.label},
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return mask_path, output_json
    cmd = _resolve_command(args.sam2_cmd, DEFAULT_SAM2_CMD)
    print(f"[SAM2] segmenting {target.label!r}")
    draft_started = time.monotonic()
    _run_command(
        template=cmd,
        tokens={
            "image_path": str(rgb_path),
            "bbox": _csv_ints(bbox),
            "point": _csv_ints(point),
            "mask_path": str(mask_path),
            "output_json": str(output_json),
            "sam2_repo": str(args.sam2_repo),
            "sam2_checkpoint": str(args.sam2_checkpoint),
            "sam2_config": str(args.sam2_config),
            "sam2_device": str(args.sam2_device),
            "label": target.label,
            "attempt": str(attempt),
        },
        cwd=ROOT,
    )
    print(f"[SAM2] segmentation completed in {time.monotonic() - draft_started:.1f}s")
    if not mask_path.exists():
        raise FileNotFoundError(f"SAM2 mask output missing: {mask_path}")
    mask = np.load(mask_path)
    if mask.shape != (args.height, args.width):
        raise ValueError(f"SAM2 mask shape {mask.shape} does not match image {(args.height, args.width)}")
    if int(mask.astype(bool).sum()) < args.sam2_min_mask_pixels:
        raise RuntimeError(f"SAM2 mask for {target.label!r} is too small: {int(mask.astype(bool).sum())} pixels")
    return mask_path, output_json


def _run_graspnet_prediction(
    args: argparse.Namespace,
    run_dir: pathlib.Path,
    attempt: int,
    target: Target3D,
    rgb_path: pathlib.Path,
    depth_path: pathlib.Path,
    mask_path: pathlib.Path,
    robot: Ur5eSimController,
    camera: str,
) -> dict[str, Any]:
    prefix = _attempt_prefix(attempt)
    label = _safe_artifact_label(target.label)
    output_json = run_dir / f"{prefix}{label}_graspnet_grasp.json"
    fx, fy, cx, cy = _cam_intrinsics(robot.model, camera, args.width, args.height)
    cmd = _resolve_command(args.graspnet_cmd, DEFAULT_GRASPNET_CMD)
    _run_command(
        template=cmd,
        tokens={
            "rgb_path": str(rgb_path),
            "depth_path": str(depth_path),
            "mask_path": str(mask_path),
            "output_json": str(output_json),
            "checkpoint_path": str(args.graspnet_checkpoint_path),
            "fx": f"{fx:.10g}",
            "fy": f"{fy:.10g}",
            "cx": f"{cx:.10g}",
            "cy": f"{cy:.10g}",
            "num_view": str(args.graspnet_num_view),
            "num_point": str(args.graspnet_num_point),
            "voxel_size": str(args.graspnet_voxel_size),
            "collision_thresh": str(args.graspnet_collision_thresh),
            "angle_threshold_deg": str(args.graspnet_angle_threshold_deg),
            "output_top_k": str(args.graspnet_output_top_k),
            "label": target.label,
            "attempt": str(attempt),
        },
        cwd=ROOT,
    )
    if not output_json.exists():
        raise FileNotFoundError(f"GraspNet output missing: {output_json}")
    payload = json.loads(output_json.read_text(encoding="utf-8"))
    if not payload.get("success", False):
        raise RuntimeError(f"GraspNet failed for {target.label!r}: {payload.get('reason', payload)}")
    payload["output_json_path"] = str(output_json)
    return payload


def _capture_perception_observation(
    robot: Ur5eSimController,
    run_dir: pathlib.Path,
    attempt: int,
    width: int,
    height: int,
    camera: str,
    rng: np.random.Generator,
    disturbance_level: str,
) -> tuple[pathlib.Path, pathlib.Path, np.ndarray, dict[str, Any], dict[str, Any]]:
    cam_id = mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
    if cam_id < 0:
        raise ValueError(f"Unknown MuJoCo perception camera: {camera}")
    mujoco.mj_forward(robot.model, robot.data)
    camera_pose_world = {
        "position": robot.data.cam_xpos[cam_id].astype(float).tolist(),
        "rotation_matrix": robot.data.cam_xmat[cam_id].reshape(3, 3).astype(float).tolist(),
        "sim_time": float(robot.data.time),
    }
    images = robot.get_camera_images(
        width=width,
        height=height,
        rgb_camera=camera,
        depth_camera=camera,
    )
    rgb, depth, sensor_noise = _apply_sensor_noise(
        images["rgb"],
        images["depth"],
        rng,
        disturbance_level,
    )

    prefix = _attempt_prefix(attempt)
    rgb_path = run_dir / f"{prefix}perception_rgb.png"
    depth_path = run_dir / f"{prefix}perception_depth.npy"
    Image.fromarray(rgb).save(rgb_path)
    np.save(depth_path, depth)
    print(f"[INFO] saved {rgb_path.name} and {depth_path.name} camera={camera}")
    return rgb_path, depth_path, depth, sensor_noise, camera_pose_world


def _collect_targets_for_attempt(
    robot: Ur5eSimController,
    args: argparse.Namespace,
    run_dir: pathlib.Path,
    rng: np.random.Generator,
    attempt: int,
) -> tuple[list[Target3D], pathlib.Path, pathlib.Path, dict[str, Any]]:
    rgb_path, depth_path, depth, sensor_noise, camera_pose_world = _capture_perception_observation(
        robot=robot,
        run_dir=run_dir,
        attempt=attempt,
        width=args.width,
        height=args.height,
        camera=args.perception_camera,
        rng=rng,
        disturbance_level=args.disturbance_level,
    )

    prefix = _attempt_prefix(attempt)
    raw_detection_json = run_dir / f"{prefix}detections_raw.json"
    detection_json = run_dir / f"{prefix}detections.json"
    targets_json = run_dir / f"{prefix}world_targets.json"

    if args.use_xml_targets:
        print("[INFO] Using simulation ground-truth targets for planning")
        targets = _body_targets_from_sim(robot.model, robot.data, args.xml_bodies)
        if not targets:
            raise RuntimeError("No XML bodies could be read from the active simulation")
        detection_json.write_text(
            json.dumps(
                {
                    "image_path": str(rgb_path),
                    "targets": [
                        {
                            "label": t.label,
                            "world_point": t.world_point.tolist(),
                        }
                        for t in targets
                    ],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        _save_world_targets(targets_json, targets)
        print(f"[INFO] world_targets={len(targets)} (sim)")
        return targets, targets_json, detection_json, {
            "sensor_noise": sensor_noise,
            "rgb_path": str(rgb_path),
            "depth_path": str(depth_path),
            "camera": args.perception_camera,
            "camera_pose_world": camera_pose_world,
        }

    perception_cmd = _resolve_command(args.perception_cmd, DEFAULT_PERCEPTION_CMD)
    perception_task = (
        f"{args.task}\n"
        "视觉感知约束：请定位完成任务所必需的容器、容器内物体以及任务明确提到的物体。"
        "label 必须使用可识别物体的语义类别名称，并尽量匹配任务中的称呼；"
        "不要把可识别的苹果、面包等仅命名为颜色或几何形状。"
        "每个物理实例只能输出一次；同类多实例必须使用互不相同的 label。"
    )
    _run_command(
        template=perception_cmd,
        tokens={
            "rgb_path": str(rgb_path),
            "depth_path": str(depth_path),
            "task": perception_task,
            "output_json": str(raw_detection_json),
            "attempt": str(attempt),
        },
        cwd=ROOT,
    )
    if not raw_detection_json.exists():
        raise FileNotFoundError(f"Perception output missing: {raw_detection_json}")
    raw_dets = _load_detections(raw_detection_json)
    dets = _deduplicate_detections(raw_dets)
    if not dets:
        raise RuntimeError("No valid detections returned by perception module")
    detection_json.write_text(
        json.dumps(
            {
                "image_path": str(rgb_path),
                "camera": args.perception_camera,
                "raw_detection_count": len(raw_dets),
                "deduplicated_count": len(dets),
                "targets": [
                    {
                        "label": det.label,
                        "point_2d": None if det.point_2d is None else list(det.point_2d),
                        "bbox_2d": None if det.bbox_2d is None else list(det.bbox_2d),
                        "score": det.score,
                    }
                    for det in dets
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[INFO] detections raw={len(raw_dets)} deduplicated={len(dets)}")

    if args.sam2_refine_perception:
        refined_dets: list[Detection2D] = []
        for det in dets:
            point = det.point_2d or (
                ((det.bbox_2d[0] + det.bbox_2d[2]) // 2,
                 (det.bbox_2d[1] + det.bbox_2d[3]) // 2)
                if det.bbox_2d is not None else (0, 0)
            )
            prompt_target = Target3D(
                label=det.label, pixel=point, world_point=np.zeros(3), depth_m=0.0,
                bbox_2d=det.bbox_2d,
            )
            mask_path, _ = _run_sam2_mask(args, run_dir, attempt, prompt_target, rgb_path)
            mask = np.load(mask_path).astype(bool)
            valid = mask & (depth > 0.01) & (depth < 10.0)
            if not valid.any():
                raise RuntimeError(f"SAM2 mask for {det.label!r} has no valid depth")
            median_depth = float(np.median(depth[valid]))
            foreground = valid & (np.abs(depth - median_depth) < 0.04)
            ys, xs = np.nonzero(foreground if foreground.any() else valid)
            mask_ys, mask_xs = np.nonzero(mask)
            refined_dets.append(Detection2D(
                label=det.label,
                point_2d=(int(np.median(xs)), int(np.median(ys))),
                bbox_2d=(int(mask_xs.min()), int(mask_ys.min()),
                         int(mask_xs.max()) + 1, int(mask_ys.max()) + 1),
                score=det.score,
            ))
        dets = refined_dets

    targets = _detections_to_world_targets(
        dets=dets,
        depth=depth,
        model=robot.model,
        data=robot.data,
        cam_name=args.perception_camera,
        width=args.width,
        height=args.height,
    )
    if not targets:
        raise RuntimeError("Failed to convert detections to 3D targets")

    targets = _uniquify_target_labels(targets)
    targets = _estimate_container_radii(
        targets,
        model=robot.model,
        camera=args.perception_camera,
        width=args.width,
        height=args.height,
    )
    targets = _annotate_container_relations(targets)
    _save_world_targets(targets_json, targets)
    print(f"[INFO] world_targets={len(targets)}")
    return targets, targets_json, detection_json, {
        "sensor_noise": sensor_noise,
        "rgb_path": str(rgb_path),
        "depth_path": str(depth_path),
        "camera": args.perception_camera,
        "camera_pose_world": camera_pose_world,
        "raw_detections_path": str(raw_detection_json),
    }


def _plan_for_attempt(
    args: argparse.Namespace,
    run_dir: pathlib.Path,
    attempt: int,
    targets_json: pathlib.Path,
    pickup_targets: list[Target3D],
    home_joints: np.ndarray,
    feedback: str,
) -> tuple[dict[str, Any], pathlib.Path, pathlib.Path, pathlib.Path]:
    prefix = _attempt_prefix(attempt)
    draft_plan_json = run_dir / f"{prefix}plan_draft.json"
    raw_plan_json = run_dir / f"{prefix}plan_raw.json"
    plan_json = run_dir / f"{prefix}plan.json"
    provenance_json = run_dir / f"{prefix}plan_provenance.json"
    planner_task = (
        f"{args.task}\n"
        "规划约束：模型输出是动作序列、目标选择、动作顺序和语义放置目标的唯一来源。"
        "每个 pick_and_place 必须使用 targets-json 中完全一致且唯一的 target_label，并提供 place_xyz。"
        "place_xyz 必须是严格三个有限数字 [x,y,z]，通常取目标容器的 world_point；"
        "不得输出四个坐标值或把 x 复制到 y、z。"
        "place_xyz 可以是容器表面或目标物体的语义坐标；执行器会单独处理夹爪安全高度。"
        "对于“清空/移出某容器”的任务，只移动当前空间位置位于该容器内部的物体，"
        "把它们放到容器外的桌面空闲区域；不要移动容器本身，也不要移动仅仅靠近容器的外部物体。"
        "对于包含“然后/并且/再”的复合任务，必须按语义先后生成完整步骤；"
        "若指定物体当前 inside_container=false，应在清空后最后放入；"
        "若指定物体当前 inside_container=true，则它已满足最终状态，必须保留原位。"
        "除非任务明确要求重复搬运，否则同一个 target_label 不得重复出现。"
        f"可用桌面 XY 范围约为 x={SCENE_X_BOUNDS}, y={SCENE_Y_BOUNDS}。"
    )
    if "旁边" in args.task and any(name in args.task for name in ("绿色方块", "绿块")):
        planner_task += (
            "相邻放置约束：若要求放到绿色方块旁边，place_xyz 的 XY 与绿色方块中心"
            "距离须在 0.07–0.10 米之间，放置点不能与绿色方块重叠，"
            "且必须位于可用桌面范围内。请根据目标表的实际坐标计算。"
        )
    if feedback.strip():
        planner_task = (
            f"{planner_task} | Previous image-only VLM evaluation said the task is not complete: "
            f"{feedback.strip()} | Replan corrective actions based on the current targets."
        )
    planner_cmd = _resolve_command(args.planner_cmd, DEFAULT_PLANNER_CMD)
    planner_source = _planner_source_metadata(planner_cmd)
    if not planner_source["llm_generation_verified"] and not args.allow_unverified_planner:
        raise RuntimeError(
            "Planner command could not be verified as an LLM generator. "
            "Use the default Qwen3-VL RAG planner, or pass --allow-unverified-planner "
            "only when you have independently verified the custom planner."
        )

    review_passes = max(0, int(args.planner_review_passes))
    initial_output_json = raw_plan_json if review_passes == 0 else draft_plan_json
    targets_payload = json.loads(targets_json.read_text(encoding="utf-8"))
    target_records = targets_payload.get("targets", []) if isinstance(targets_payload, dict) else []
    feasibility_errors = _task_target_feasibility_errors(target_records, args.task)
    if feasibility_errors:
        raise ValueError(
            "Current perception cannot satisfy the task; refusing to call the planner:\n- "
            + "\n- ".join(feasibility_errors)
        )

    print(f"[MODEL] generating plan draft with {planner_source['generation_backend']}")
    draft_started = time.monotonic()
    _run_command(
        template=planner_cmd,
        tokens={
            "task": planner_task,
            "targets_json": str(targets_json),
            "output_json": str(initial_output_json),
            "feedback": feedback,
            "attempt": str(attempt),
            "retrieval_query": args.task,
            "retrieval_mode": args.retrieval_mode,
            "skill_top_k": str(args.skill_top_k),
            "recovery_top_k": str(args.recovery_top_k),
            "recovery_query_mode": args.recovery_query_mode,
            "retrieval_seed": str(args.seed),
            "planner_max_new_tokens": str(args.planner_max_new_tokens),
        },
        cwd=ROOT,
    )
    print(f"[MODEL] plan draft completed in {time.monotonic() - draft_started:.1f}s")
    if not initial_output_json.exists():
        raise FileNotFoundError(f"Planner output missing: {initial_output_json}")
    candidate_plan = json.loads(initial_output_json.read_text(encoding="utf-8"))
    candidate_errors = _task_semantic_errors(candidate_plan, target_records, args.task)
    try:
        _validate_model_plan(candidate_plan, pickup_targets, home_joints)
    except (ValueError, KeyError, TypeError) as exc:
        candidate_errors.append(f"计划结构或参数错误：{exc}")

    review_artifacts: list[str] = []
    for review_index in range(1, review_passes + 1):
        if not candidate_errors:
            print("[MODEL] plan draft passed semantic validation; skipping remaining review calls")
            break
        review_output_json = (
            raw_plan_json
            if review_index == review_passes
            else run_dir / f"{prefix}plan_review_{review_index:02d}.json"
        )
        review_task = (
            f"{planner_task}\n"
            "现在请作为第二阶段计划审查模型，检查下面的候选计划并输出修正后的完整最终计划。"
            "必须重新推理，而不是照抄。重点检查："
            "只清空 inside_container=true 的物体；容器外物体不能被当作盘内物体；"
            "清空放置点的 XY 到容器中心距离必须大于 container_radius_m 加 0.05 米；"
            "优先使 x 或 y 至少一个轴与容器中心相差 container_radius_m 加 0.08 米；"
            "任务点名的苹果必须选择真正对应苹果的唯一实例；"
            "如果任务点名的最终物体当前 inside_container=true，说明它已经处于最终容器内，"
            "必须保留原位并删除对它的搬运动作，只清理其他盘内物体；"
            "避免重复检测导致的重复动作；只有指定物体当前在容器外时，"
            "最后一步才需要把它放入容器。"
            "如果候选计划有误，直接修正步骤、顺序、目标和 place_xyz。"
            "程序对候选计划发现的问题如下：\n"
            f"{_semantic_errors_for_prompt(candidate_errors)}\n"
            "候选计划如下：\n"
            f"{_plan_summary_for_prompt(candidate_plan)}"
        )
        print(f"[MODEL] reviewing plan pass={review_index}/{review_passes}")
        review_started = time.monotonic()
        _run_command(
            template=planner_cmd,
            tokens={
                "task": review_task,
                "targets_json": str(targets_json),
                "output_json": str(review_output_json),
                "feedback": feedback,
                "attempt": str(attempt),
                "retrieval_query": args.task,
                "retrieval_mode": args.retrieval_mode,
                "skill_top_k": str(args.skill_top_k),
                "recovery_top_k": str(args.recovery_top_k),
                "recovery_query_mode": args.recovery_query_mode,
                "retrieval_seed": str(args.seed),
                "planner_max_new_tokens": str(args.planner_max_new_tokens),
            },
            cwd=ROOT,
        )
        print(
            f"[MODEL] plan review pass={review_index}/{review_passes} "
            f"completed in {time.monotonic() - review_started:.1f}s"
        )
        if not review_output_json.exists():
            raise FileNotFoundError(f"Planner review output missing: {review_output_json}")
        candidate_plan = json.loads(review_output_json.read_text(encoding="utf-8"))
        candidate_errors = _task_semantic_errors(candidate_plan, target_records, args.task)
        try:
            _validate_model_plan(candidate_plan, pickup_targets, home_joints)
        except (ValueError, KeyError, TypeError) as exc:
            candidate_errors.append(f"计划结构或参数错误：{exc}")
        review_artifacts.append(str(review_output_json))

    raw_plan = candidate_plan
    raw_plan_json.write_text(
        json.dumps(raw_plan, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    _validate_model_plan(
        plan=raw_plan,
        pickup_targets=pickup_targets,
        home_joints=home_joints,
    )
    semantic_errors = _task_semantic_errors(raw_plan, target_records, args.task)
    if semantic_errors:
        raise ValueError(
            "LLM plan failed pre-execution semantic validation:\n- "
            + "\n- ".join(semantic_errors)
        )
    plan = raw_plan
    print(
        f"[INFO] plan_mode={args.plan_mode} validation-only; "
        f"preserving {len(plan.get('steps', []))} model-authored steps"
    )

    plan_json.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    raw_steps_sha256 = _json_sha256(raw_plan.get("steps"))
    execution_steps_sha256 = _json_sha256(plan.get("steps"))
    sequence_preserved = raw_steps_sha256 == execution_steps_sha256
    if not sequence_preserved:
        raise RuntimeError("Internal error: execution steps differ from the model-authored steps.")
    provenance = {
        "source": "external_llm_planner",
        "planner_command": planner_cmd,
        "planner_source": planner_source,
        "draft_plan_json": str(draft_plan_json) if review_passes > 0 else "",
        "planner_review_passes": review_passes,
        "review_artifacts": review_artifacts,
        "raw_plan_json": str(raw_plan_json),
        "execution_plan_json": str(plan_json),
        "raw_steps_sha256": raw_steps_sha256,
        "execution_steps_sha256": execution_steps_sha256,
        "sequence_preserved": sequence_preserved,
        "code_generated_steps": 0,
        "code_reordered_steps": False,
        "code_generated_destinations": 0,
        "validation_only": True,
        "execution_safety_policy": {
            "semantic_destination_preserved_in_plan": True,
            "preserve_model_xy": True,
            "minimum_release_z": TABLE_Z + PLACE_CLEARANCE,
        },
    }
    provenance_json.write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[INFO] saved raw plan: {raw_plan_json.name}")
    print(f"[INFO] saved exec plan: {plan_json.name}")
    print(f"[INFO] saved plan provenance: {provenance_json.name}")
    return plan, raw_plan_json, plan_json, provenance_json


def _capture_eval_image(
    robot: Ur5eSimController,
    path: pathlib.Path,
    width: int,
    height: int,
    camera: str,
) -> None:
    renderer = mujoco.Renderer(robot.model, height, width)
    try:
        mujoco.mj_forward(robot.model, robot.data)
        renderer.update_scene(robot.data, camera=camera)
        rgb = renderer.render().copy()
    finally:
        renderer.close()
    Image.fromarray(rgb).save(path)


def _vlm_eval_success(payload: Any) -> bool:
    if isinstance(payload, bool):
        return payload
    if not isinstance(payload, dict):
        return False

    for key in ["success", "task_complete", "completed", "complete", "ok", "pass"]:
        value = payload.get(key)
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        if isinstance(value, str):
            return value.strip().lower() in {"true", "yes", "1", "pass", "passed", "success", "completed"}

    status = payload.get("status") or payload.get("result")
    if isinstance(status, str):
        return status.strip().lower() in {"success", "complete", "completed", "pass", "passed", "ok"}
    return False


def _vlm_eval_feedback(payload: Any) -> str:
    if not isinstance(payload, dict):
        return ""
    for key in ["feedback", "reason", "message", "explanation"]:
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _evaluate_task_from_image(
    args: argparse.Namespace,
    run_dir: pathlib.Path,
    robot: Ur5eSimController,
    attempt: int,
) -> tuple[bool, pathlib.Path, pathlib.Path, dict[str, Any]]:
    eval_cmd = args.vlm_eval_cmd.strip()
    if not eval_cmd:
        return True, pathlib.Path(), pathlib.Path(), {"success": True, "skipped": True}

    prefix = _attempt_prefix(attempt)
    image_path = run_dir / f"{prefix}vlm_eval.png"
    output_json = run_dir / f"{prefix}vlm_eval.json"
    _capture_eval_image(
        robot=robot,
        path=image_path,
        width=args.eval_width,
        height=args.eval_height,
        camera=args.eval_camera,
    )

    # Deliberately image-only: do not pass world_targets, XML poses, or plan JSON
    # to the VLM evaluator. It should judge from the rendered image and task text.
    _run_command(
        template=eval_cmd,
        tokens={
            "image_path": str(image_path),
            "task": args.task,
            "output_json": str(output_json),
            "attempt": str(attempt),
        },
        cwd=ROOT,
    )
    if not output_json.exists():
        raise FileNotFoundError(f"VLM evaluation output missing: {output_json}")

    payload = json.loads(output_json.read_text(encoding="utf-8"))
    success = _vlm_eval_success(payload)
    print(f"[EVAL] attempt={attempt} success={success} image={image_path.name}")
    return success, image_path, output_json, payload


def _encode_mp4(frames: list[dict[str, Any]], output_path: pathlib.Path, fps: float) -> None:
    """Encode actual MuJoCo RGB frames; never synthesize task completion frames."""
    if not frames:
        return
    first = np.asarray(frames[0]["rgb"])
    height, width = first.shape[:2]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
        "-video_size", f"{width}x{height}", "-framerate", str(fps), "-i", "-",
        "-an", "-c:v", "mpeg4", "-q:v", "4", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(output_path),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        assert process.stdin is not None
        for frame in frames:
            rgb = np.asarray(frame["rgb"])
            if rgb.shape != (height, width, 3):
                raise ValueError("Video frames must have a consistent RGB shape")
            process.stdin.write(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())
        process.stdin.close()
        process.wait(timeout=120)
        if process.returncode:
            assert process.stderr is not None
            raise RuntimeError(f"ffmpeg failed: {process.stderr.read().decode(errors='replace')[:1000]}")
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        if process.stderr is not None:
            process.stderr.close()


def _execute_pick_and_place(
    robot: Ur5eSimController,
    target_label: str,
    target_xyz: np.ndarray,
    place_xyz: np.ndarray,
    pregrasp_offset: float,
    grasp_z_offset: float,
    min_grasp_clearance: float,
    move_duration: float,
    disturbance_level: str,
    rng: np.random.Generator,
    target: Target3D | None = None,
    args: argparse.Namespace | None = None,
    run_dir: pathlib.Path | None = None,
    attempt: int = 0,
    observation_meta: dict[str, Any] | None = None,
) -> None:
    if args is not None and args.grasp_backend == "graspnet_sam2":
        if target is None:
            target = Target3D(
                label=target_label,
                pixel=(0, 0),
                world_point=np.array(target_xyz, dtype=np.float64),
                depth_m=float(target_xyz[2]),
            )
        try:
            _execute_graspnet_sam2_pick_and_place(
                robot=robot,
                target=target,
                place_xyz=place_xyz,
                move_duration=move_duration,
                args=args,
                run_dir=run_dir,
                attempt=attempt,
                observation_meta=observation_meta,
            )
            return
        except Exception as exc:
            if not args.graspnet_fallback_to_point:
                raise
            print(f"[WARN] GraspNet+SAM2 grasp failed; falling back to point grasp: {exc}")

    profile = DISTURBANCE_PROFILES[disturbance_level]
    target_cmd = np.array(target_xyz, dtype=np.float64).copy()
    if profile.execution_xy_sigma > 0.0:
        target_cmd[:2] += rng.normal(0.0, profile.execution_xy_sigma, size=2)

    pre = target_cmd.copy()
    pre[2] = max(pre[2] + pregrasp_offset, TABLE_Z + 0.12)
    grasp = target_cmd.copy()
    grasp[2] = grasp[2] + grasp_z_offset
    if min_grasp_clearance >= 0.0:
        grasp[2] = max(grasp[2], TABLE_Z + min_grasp_clearance)

    release_xyz = np.array(place_xyz, dtype=np.float64)
    release_xyz[2] = max(release_xyz[2], TABLE_Z + PLACE_CLEARANCE)
    if not np.array_equal(release_xyz, np.asarray(place_xyz, dtype=np.float64)):
        print(
            "[SAFETY] preserving model destination XY and raising release Z: "
            f"model={np.asarray(place_xyz).tolist()} execution={release_xyz.tolist()}"
        )
    print(
        f"[EXEC] target={target_cmd.tolist()} pre={pre.tolist()} grasp={grasp.tolist()} "
        f"model_place={place_xyz.tolist()} release={release_xyz.tolist()}"
    )
    robot.gripper_open(duration=0.3)
    robot.move_to_ee_position(pre, duration=move_duration, target_quat=QUAT_DOWN)
    robot.move_to_ee_position(grasp, duration=max(1.5, move_duration - 1.0), target_quat=QUAT_DOWN)
    robot.gripper_close(duration=1.2)
    robot.step_simulation(0.35)
    impulse = _apply_execution_impulse(robot, target_label, rng, disturbance_level)
    if impulse is not None:
        print(f"[DISTURB] impulse={impulse}")

    transport_lift_distance = float(
        getattr(args, "transport_lift_distance", DEFAULT_TRANSPORT_LIFT_DISTANCE)
    )
    place_approach_height = float(
        getattr(args, "place_approach_height", DEFAULT_PLACE_APPROACH_HEIGHT)
    )
    transport_height = float(getattr(args, "transport_height", DEFAULT_TRANSPORT_HEIGHT))
    transit_z = max(
        float(robot.ee_position[2]) + transport_lift_distance,
        float(release_xyz[2]) + place_approach_height,
        transport_height,
    )
    lift = robot.ee_position.copy()
    lift[2] = transit_z
    robot.move_to_ee_position(lift, duration=2.2, target_quat=QUAT_DOWN)

    place_pre = release_xyz.copy()
    place_pre[2] = transit_z
    place = release_xyz
    robot.move_to_ee_position(place_pre, duration=move_duration, target_quat=QUAT_DOWN)
    robot.move_to_ee_position(place, duration=2.0, target_quat=QUAT_DOWN)
    robot.gripper_open(duration=0.8)
    robot.step_simulation(0.5)

    retreat = robot.ee_position.copy()
    retreat[2] = transit_z
    robot.move_to_ee_position(retreat, duration=1.8, target_quat=QUAT_DOWN)


def _execute_graspnet_sam2_pick_and_place(
    robot: Ur5eSimController,
    target: Target3D,
    place_xyz: np.ndarray,
    move_duration: float,
    args: argparse.Namespace,
    run_dir: pathlib.Path | None,
    attempt: int,
    observation_meta: dict[str, Any] | None,
) -> None:
    if run_dir is None or observation_meta is None:
        raise ValueError("GraspNet+SAM2 backend requires run_dir and observation metadata")
    rgb_raw = observation_meta.get("rgb_path")
    depth_raw = observation_meta.get("depth_path")
    if not isinstance(rgb_raw, str) or not isinstance(depth_raw, str):
        raise ValueError("GraspNet+SAM2 backend requires rgb_path and depth_path in observation metadata")

    rgb_path = pathlib.Path(rgb_raw)
    depth_path = pathlib.Path(depth_raw)
    camera = str(observation_meta.get("camera", args.perception_camera))
    captured_camera_pose = observation_meta.get("camera_pose_world")
    if captured_camera_pose is not None and not isinstance(captured_camera_pose, dict):
        raise ValueError("camera_pose_world in observation metadata must be an object")
    print(f"[GRASPNET] segmenting {target.label!r} with SAM2")
    mask_path, mask_json = _run_sam2_mask(
        args=args,
        run_dir=run_dir,
        attempt=attempt,
        target=target,
        rgb_path=rgb_path,
    )
    print(f"[GRASPNET] SAM2 mask={mask_path.name} meta={mask_json.name}")

    grasp_payload = _run_graspnet_prediction(
        args=args,
        run_dir=run_dir,
        attempt=attempt,
        target=target,
        rgb_path=rgb_path,
        depth_path=depth_path,
        mask_path=mask_path,
        robot=robot,
        camera=camera,
    )
    selected = _select_graspnet_execution_pose(
        grasp_payload,
        robot,
        args,
        camera,
        camera_pose_world=captured_camera_pose,
    )
    t_cam = np.asarray(selected["t_cam"], dtype=np.float64)
    t_world = np.asarray(selected["t_world"], dtype=np.float64)
    grasp_pos = t_world.copy()
    grasp_pos[2] += args.graspnet_grasp_z_offset
    grasp_pos[2] = max(grasp_pos[2], TABLE_Z + args.graspnet_min_clearance)
    approach_w = np.asarray(selected["approach_world"], dtype=np.float64)
    grasp_quat = np.asarray(selected["quat"], dtype=np.float64)

    pre = grasp_pos - args.graspnet_pregrasp_distance * approach_w
    pre[2] = max(pre[2], TABLE_Z + 0.12)
    transport_lift_distance = max(
        float(args.graspnet_lift_distance),
        float(args.transport_lift_distance),
    )
    release_xyz = np.array(place_xyz, dtype=np.float64)
    release_xyz[2] = max(release_xyz[2], TABLE_Z + PLACE_CLEARANCE)
    if not np.array_equal(release_xyz, np.asarray(place_xyz, dtype=np.float64)):
        print(
            "[SAFETY] preserving model destination XY and raising release Z: "
            f"model={np.asarray(place_xyz).tolist()} execution={release_xyz.tolist()}"
        )
    transit_z = max(
        float(grasp_pos[2]) + transport_lift_distance,
        float(release_xyz[2]) + float(args.place_approach_height),
        float(args.transport_height),
    )
    lift = grasp_pos.copy()
    lift[2] = transit_z

    place_pre = release_xyz.copy()
    place_pre[2] = transit_z
    place = release_xyz
    _record_graspnet_execution_choice(
        target=target,
        grasp_payload=grasp_payload,
        selected=selected,
        grasp_pos=grasp_pos,
        pre=pre,
    )

    print(
        "[GRASPNET] "
        f"rank={int(selected['rank'])} variant={selected['variant']} "
        f"score={float(selected['score']):.4f} "
        f"rot={math.degrees(float(selected['rotation_cost_rad'])):.1f}deg "
        f"cam_t={t_cam.tolist()} world_grasp={grasp_pos.tolist()} pre={pre.tolist()} place={place.tolist()}"
    )
    robot.gripper_open(duration=0.3)
    robot.move_to_ee_position(pre, duration=max(1.5, move_duration), target_quat=grasp_quat)
    robot.move_to_ee_position(grasp_pos, duration=max(1.5, move_duration - 1.0), target_quat=grasp_quat)
    robot.gripper_close(duration=1.2)
    robot.step_simulation(0.35)
    robot.move_to_ee_position(lift, duration=2.2, target_quat=grasp_quat)
    robot.move_to_ee_position(place_pre, duration=move_duration, target_quat=grasp_quat)
    robot.move_to_ee_position(place, duration=2.0, target_quat=grasp_quat)
    robot.gripper_open(duration=0.8)
    robot.step_simulation(0.5)

    retreat = robot.ee_position.copy()
    retreat[2] = transit_z
    robot.move_to_ee_position(retreat, duration=1.8, target_quat=grasp_quat)


def _json_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _planner_source_metadata(planner_cmd: str) -> dict[str, Any]:
    source_path: pathlib.Path | None = None
    try:
        for token in shlex.split(planner_cmd):
            if token.endswith(".py"):
                candidate = pathlib.Path(token).expanduser()
                if not candidate.is_absolute():
                    candidate = ROOT / candidate
                if candidate.is_file():
                    source_path = candidate.resolve()
                    break
    except ValueError:
        source_path = None

    source_text = ""
    if source_path is not None:
        source_text = source_path.read_text(encoding="utf-8")
    local_markers = [
        "AutoModelForImageTextToText",
        "model.generate(",
        "llm_plan(",
    ]
    cloud_markers = [
        "from dashscope_client import",
        "chat_completion(",
        "llm_plan(",
    ]
    local_verified = bool(source_text) and all(marker in source_text for marker in local_markers)
    cloud_verified = bool(source_text) and all(marker in source_text for marker in cloud_markers)
    return {
        "path": "" if source_path is None else str(source_path),
        "sha256": "" if not source_text else hashlib.sha256(source_text.encode("utf-8")).hexdigest(),
        "generation_backend": (
            "dashscope_openai_compatible"
            if cloud_verified
            else "local_transformers"
            if local_verified
            else "unverified"
        ),
        "required_llm_markers": cloud_markers if cloud_verified else local_markers,
        "llm_generation_verified": local_verified or cloud_verified,
    }


def _plan_summary_for_prompt(plan: Any) -> str:
    if not isinstance(plan, dict) or not isinstance(plan.get("steps"), list):
        return "候选计划格式无效，请从任务和 targets-json 重新生成。"
    lines: list[str] = []
    for index, step in enumerate(plan["steps"], start=1):
        if not isinstance(step, dict):
            lines.append(f"{index}. 非对象步骤，必须修正")
            continue
        action = str(step.get("action", "")).replace('"', "'")
        label = str(step.get("target_label", "")).replace('"', "'")
        place = step.get("place_xyz")
        lines.append(f"{index}. action={action}; target_label={label}; place_xyz={place}")
    return "\n".join(lines)


def _semantic_errors_for_prompt(errors: list[str]) -> str:
    if not errors:
        return "未发现确定性错误；仍需独立复核全部步骤。"
    return "\n".join(f"- {error}" for error in errors)


def _task_requests_container_clear(task: str) -> bool:
    normalized = task.lower()
    if any(marker in normalized for marker in ["清空", "移出", "拿出", "取出", "empty", "clear", "remove"]):
        return True
    mentions_container_contents = any(
        marker in normalized for marker in ["盘子里的", "容器里的", "碗里的", "托盘里的"]
    )
    requests_move = any(marker in normalized for marker in ["移到", "搬到", "move"])
    return mentions_container_contents and requests_move


def _task_requests_put_into_container(task: str) -> bool:
    normalized = task.lower()
    explicit_container_action = any(
        marker in normalized for marker in ["放入", "放进", "put into", "place into", "put in"]
    )
    mentions_container = any(
        marker in normalized
        for marker in [
            "盘子",
            "容器",
            "碗",
            "托盘",
            "篮子",
            "盒子",
            "箱子",
            "plate",
            "container",
            "bowl",
            "tray",
            "basket",
            "box",
        ]
    )
    generic_place_action = any(
        marker in normalized for marker in ["放到", "放在", "置于", "place on", "place onto"]
    )
    return explicit_container_action or (generic_place_action and mentions_container)


def _target_label_mentioned_in_task(label: str, task: str) -> bool:
    base = label.split("#", 1)[0].strip().lower()
    normalized_task = task.lower()
    if base and base in normalized_task:
        return True
    aliases = {
        "apple": ["苹果"],
        "苹果": ["apple"],
        "lemon": ["柠檬"],
        "柠檬": ["lemon"],
        "bread": ["面包"],
        "面包": ["bread"],
        "knife": ["刀"],
        "刀": ["knife"],
        "can": ["罐头", "罐", "易拉罐"],
        "罐头": ["can", "罐", "易拉罐"],
        "罐": ["can", "罐头", "易拉罐"],
        "bottle": ["瓶子", "瓶", "绿瓶", "绿瓶子", "绿色瓶子", "绿色瓶", "green bottle"],
        "瓶子": ["bottle", "瓶", "绿瓶", "绿瓶子", "绿色瓶子", "绿色瓶", "green bottle"],
        "瓶": ["bottle", "瓶子", "绿瓶", "绿瓶子", "绿色瓶子", "绿色瓶", "green bottle"],
    }
    return any(alias in normalized_task for alias in aliases.get(base, []))


def _clean_task_argument(task: str) -> str:
    """Tolerate accidentally passing '--task ...' as the task value itself."""
    cleaned = str(task).strip().strip('"').strip("'").strip()
    for prefix in ("--task", "-t"):
        if cleaned.startswith(prefix):
            remainder = cleaned[len(prefix):].strip().strip('"').strip("'").strip()
            if remainder:
                return remainder
    return cleaned


def _task_target_feasibility_errors(
    target_records: list[Any],
    task: str,
) -> list[str]:
    if not _task_requests_put_into_container(task):
        return []
    matching_records = [
        item
        for item in target_records
        if isinstance(item, dict)
        and item.get("label")
        and not _is_star_label(str(item["label"]))
        and _target_label_mentioned_in_task(str(item["label"]), task)
    ]
    if matching_records:
        return []
    return [
        "没有检测到任务点名、需要放入容器的物体。请重新感知或调整相机，"
        "不要让规划模型用其他物体代替。"
    ]


def _adjacent_cube_place_errors(
    plan: dict[str, Any],
    target_records: list[Any],
    task: str,
) -> list[str]:
    """Check the spatial destination for a green-cube 'beside' instruction."""
    normalized = task.lower().replace(" ", "")
    if not any(word in normalized for word in ("旁边", "旁", "beside", "nextto")):
        return []
    if not any(word in normalized for word in ("绿色方块", "绿块", "green_cube", "greencube")):
        return []

    green = next(
        (
            item for item in target_records
            if isinstance(item, dict)
            and str(item.get("label", "")).lower() in {"green_cube", "绿色方块", "绿块"}
        ),
        None,
    )
    if green is None or not isinstance(green.get("world_point"), (list, tuple)):
        return ["任务要求放到绿色方块旁边，但目标表中缺少绿色方块的坐标"]

    place_steps = [
        step for step in plan["steps"]
        if isinstance(step, dict) and step.get("action") in {"place", "pick_and_place"}
    ]
    if not place_steps:
        return ["任务要求放到绿色方块旁边，但计划缺少放置动作"]
    destination = place_steps[-1].get("place_xyz")
    if not isinstance(destination, (list, tuple)) or len(destination) != 3:
        return []  # The structural validator reports malformed coordinates.
    try:
        place = np.asarray(destination, dtype=np.float64)
        center = np.asarray(green["world_point"], dtype=np.float64)
    except (TypeError, ValueError):
        return []
    if not np.all(np.isfinite(place)) or center.shape != (3,) or not np.all(np.isfinite(center)):
        return []

    distance = float(np.linalg.norm(place[:2] - center[:2]))
    # Leave margin for drift between the commanded release and settled position.
    if not (0.06 <= distance <= 0.105):
        return [
            f"放置点与绿色方块中心的 XY 距离为 {distance:.3f}m；"
            "“旁边”要求规划中心距在 0.06–0.105m，给执行落点偏差留出余量"
        ]
    if not (SCENE_X_BOUNDS[0] <= place[0] <= SCENE_X_BOUNDS[1]
            and SCENE_Y_BOUNDS[0] <= place[1] <= SCENE_Y_BOUNDS[1]):
        return ["放置点不在可用桌面 XY 范围内"]
    return []


def _task_semantic_errors(
    plan: Any,
    target_records: list[Any],
    task: str,
) -> list[str]:
    if not isinstance(plan, dict) or not isinstance(plan.get("steps"), list):
        return ["候选计划缺少 steps 列表"]
    errors = _adjacent_cube_place_errors(plan, target_records, task)
    for index, step in enumerate(plan["steps"], start=1):
        if not isinstance(step, dict) or step.get("action") not in {"place", "pick_and_place"}:
            continue
        place = step.get("place_xyz")
        if not isinstance(place, (list, tuple)) or len(place) != 3:
            continue
        try:
            xyz = np.asarray(place, dtype=np.float64)
        except (TypeError, ValueError):
            continue
        # A visible floor marker can lie a few millimetres below the table's
        # nominal top.  The executor raises the release point separately.
        if np.all(np.isfinite(xyz)) and xyz[2] < TABLE_Z - 0.01:
            errors.append(f"步骤 {index} 的放置高度低于桌面：z={xyz[2]:.3f}m")
    if _task_requests_put_into_container(task) and not _task_requests_container_clear(task):
        records = {str(item.get("label")): item for item in target_records
                   if isinstance(item, dict) and item.get("label")}
        containers = [item for label, item in records.items() if _is_star_label(label)]
        desired = {label for label in records if not _is_star_label(label)
                   and _target_label_mentioned_in_task(label, task)}
        selected: list[dict[str, Any]] = []
        held = None
        for step in plan["steps"]:
            if not isinstance(step, dict):
                continue
            if step.get("action") == "pick_and_place":
                selected.append(step)
            elif step.get("action") == "pick":
                held = str(step.get("target_label", ""))
            elif step.get("action") == "place" and held:
                selected.append({"target_label": held, "place_xyz": step.get("place_xyz")})
                held = None
        selected_labels = [str(step.get("target_label", "")) for step in selected]
        for label in selected_labels:
            if label not in desired:
                errors.append(f"任务未要求移动 {label}，应只操作点名目标 {sorted(desired)}")
        if not desired.intersection(selected_labels):
            errors.append(f"计划缺少任务要求放入容器的目标：{sorted(desired)}")
        if containers:
            center = containers[0].get("world_point")
            radius = containers[0].get("container_radius_m")
            if isinstance(center, list) and len(center) == 3 and isinstance(radius, (int, float)):
                for step in selected:
                    if str(step.get("target_label", "")) not in desired:
                        continue
                    xyz = step.get("place_xyz")
                    if isinstance(xyz, (list, tuple)) and len(xyz) == 3:
                        xy_distance = float(np.linalg.norm(np.asarray(xyz[:2], dtype=float)
                                                           - np.asarray(center[:2], dtype=float)))
                        if xy_distance > float(radius) - 0.01:
                            errors.append(f"目标放置点距容器中心 {xy_distance:.3f}m，超出可用半径")
    if not _task_requests_container_clear(task):
        return errors

    records = {
        str(item.get("label")): item
        for item in target_records
        if isinstance(item, dict) and item.get("label")
    }
    containers = {
        label: item
        for label, item in records.items()
        if _is_star_label(label)
    }
    pick_steps: list[dict[str, Any]] = []
    pending_pick_label: str | None = None
    for step in plan["steps"]:
        if not isinstance(step, dict):
            continue
        action = step.get("action")
        if action == "pick_and_place":
            pick_steps.append(step)
        elif action == "pick":
            pending_pick_label = str(step.get("target_label", ""))
        elif action == "place" and pending_pick_label:
            pick_steps.append(
                {
                    "action": "pick_and_place",
                    "target_label": pending_pick_label,
                    "place_xyz": step.get("place_xyz"),
                }
            )
            pending_pick_label = None
        elif action in {"push", "pull"}:
            label = str(step.get("target_label", ""))
            record = records.get(label)
            direction = step.get("direction")
            distance = step.get("distance")
            if (
                record is not None
                and isinstance(record.get("world_point"), list)
                and isinstance(direction, (list, tuple))
                and len(direction) in {2, 3}
                and isinstance(distance, (int, float))
            ):
                direction_xy = np.asarray(direction[:2], dtype=np.float64)
                norm = float(np.linalg.norm(direction_xy))
                if norm > 1e-9:
                    destination = np.asarray(record["world_point"], dtype=np.float64).copy()
                    destination[:2] += direction_xy / norm * float(distance)
                    pick_steps.append(
                        {
                            "action": "pick_and_place",
                            "target_label": label,
                            "place_xyz": destination.tolist(),
                        }
                    )
    seen_labels: set[str] = set()
    planned_inside_labels: set[str] = set()
    mentioned_outside_labels: set[str] = set()
    designated_inside_labels = {
        label
        for label, record in records.items()
        if not _is_star_label(label)
        if record.get("inside_container") is True
        and _target_label_mentioned_in_task(label, task)
    }
    designated_outside_labels = {
        label
        for label, record in records.items()
        if not _is_star_label(label)
        if record.get("inside_container") is False
        and _target_label_mentioned_in_task(label, task)
    }

    for index, step in enumerate(pick_steps, start=1):
        label = str(step.get("target_label", ""))
        record = records.get(label)
        if record is None:
            continue
        if label in seen_labels:
            errors.append(f"步骤 {index} 重复搬运目标 {label}")
        seen_labels.add(label)

        inside = record.get("inside_container")
        if inside is True:
            if label in designated_inside_labels:
                errors.append(
                    f"步骤 {index} 不应搬运 {label}：该任务点名物体当前已在目标容器内，"
                    "应保留原位，只清理其他盘内物体"
                )
                continue
            planned_inside_labels.add(label)
            container_label = str(record.get("container_label") or "")
            container = containers.get(container_label)
            if container is None:
                errors.append(f"盘内目标 {label} 缺少有效 container_label")
                continue
            radius = container.get("container_radius_m")
            center = container.get("world_point")
            place = step.get("place_xyz")
            if not isinstance(radius, (int, float)) or not isinstance(center, list):
                errors.append(f"容器 {container_label} 缺少 container_radius_m 或 world_point")
                continue
            if not isinstance(place, (list, tuple)) or len(place) != 3:
                continue
            distance = float(np.linalg.norm(
                np.asarray(place[:2], dtype=np.float64)
                - np.asarray(center[:2], dtype=np.float64)
            ))
            required = float(radius) + 0.05
            if distance <= required:
                errors.append(
                    f"步骤 {index} 清空 {label} 的放置点仍过于靠近 {container_label}："
                    f"容器中心 XY={center[:2]}，当前距离 {distance:.3f}m，必须大于 {required:.3f}m；"
                    f"请让 x 或 y 至少一个轴与中心相差超过 {required:.3f}m"
                )
            continue

        if inside is False:
            if _target_label_mentioned_in_task(label, task):
                mentioned_outside_labels.add(label)
            else:
                errors.append(f"步骤 {index} 错误移动容器外且任务未点名的目标 {label}")

    expected_inside_labels = {
        label for label, record in records.items()
        if record.get("inside_container") is True
        and label not in designated_inside_labels
    }
    missing_inside = sorted(expected_inside_labels - planned_inside_labels)
    if missing_inside:
        errors.append(f"清空计划遗漏盘内目标：{', '.join(missing_inside)}")

    if _task_requests_put_into_container(task):
        if designated_inside_labels and not designated_outside_labels:
            # The final requested object is already in the container. A
            # corrective plan should preserve it and clear only other items.
            return errors
        if not mentioned_outside_labels:
            errors.append("任务要求放入容器的点名物体没有出现在计划中")
        elif pick_steps:
            final_step = pick_steps[-1]
            final_label = str(final_step.get("target_label", ""))
            if final_label not in mentioned_outside_labels:
                errors.append(f"最后一个搬运目标应是任务点名的容器外物体，而不是 {final_label}")
            else:
                final_place = final_step.get("place_xyz")
                if isinstance(final_place, (list, tuple)) and len(final_place) == 3 and containers:
                    inside_any_container = False
                    for container in containers.values():
                        center = container.get("world_point")
                        radius = container.get("container_radius_m")
                        if not isinstance(center, list) or not isinstance(radius, (int, float)):
                            continue
                        distance = float(np.linalg.norm(
                            np.asarray(final_place[:2], dtype=np.float64)
                            - np.asarray(center[:2], dtype=np.float64)
                        ))
                        if distance <= float(radius):
                            inside_any_container = True
                            break
                    if not inside_any_container:
                        errors.append(f"最后一步 {final_label} 的放置点不在任何目标容器内")
    return errors


def _require_finite_vector(value: Any, length: int, field: str, step_index: int) -> None:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f"Planner step {step_index} requires {field} with {length} numeric values.")
    try:
        vector = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Planner step {step_index} has non-numeric {field}.") from exc
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"Planner step {step_index} has non-finite {field}.")


def _validate_optional_nonnegative_number(step: dict[str, Any], field: str, step_index: int) -> None:
    if field not in step:
        return
    try:
        value = float(step[field])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Planner step {step_index} has invalid {field}.") from exc
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"Planner step {step_index} requires non-negative finite {field}.")


def _validate_optional_finite_number(step: dict[str, Any], field: str, step_index: int) -> None:
    if field not in step:
        return
    try:
        value = float(step[field])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Planner step {step_index} has invalid {field}.") from exc
    if not math.isfinite(value):
        raise ValueError(f"Planner step {step_index} requires finite {field}.")


def _validate_direction(value: Any, field: str, step_index: int) -> None:
    if not isinstance(value, (list, tuple)) or len(value) not in {2, 3}:
        raise ValueError(f"Planner step {step_index} requires {field} with 2 or 3 numeric values.")
    try:
        vector = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Planner step {step_index} has non-numeric {field}.") from exc
    if not np.all(np.isfinite(vector)) or float(np.linalg.norm(vector[:2])) < 1e-9:
        raise ValueError(f"Planner step {step_index} requires finite {field} with a non-zero XY component.")


def _validate_model_plan(
    plan: dict[str, Any],
    pickup_targets: list[Target3D],
    home_joints: np.ndarray,
) -> None:
    """Validate an LLM plan without adding, deleting, reordering, or rewriting steps."""
    if not isinstance(plan, dict):
        raise ValueError("Planner output must be a JSON object.")
    steps = plan.get("steps", [])
    if not isinstance(steps, list) or not steps:
        raise ValueError("Planner output must contain a non-empty list field 'steps'.")

    pickup_label_list = [target.label for target in pickup_targets]
    pickup_labels = set(pickup_label_list)
    if len(pickup_labels) != len(pickup_label_list):
        raise ValueError(
            "Perception targets contain duplicate labels. Each physical instance must have a unique "
            "label before an LLM-authored sequence can be executed safely."
        )
    allowed_actions = {
        "pick",
        "place",
        "push",
        "press",
        "pull",
        "rotate",
        "pick_and_place",
        "open_gripper",
        "close_gripper",
        "move_to_ee",
        "move_joints",
        "home",
        "sleep",
        "vertical_press",
    }
    held_target: str | None = None
    for index, step in enumerate(steps):
        if not isinstance(step, dict):
            raise ValueError(f"Planner step {index} must be a JSON object.")
        action = step.get("action")
        if not isinstance(action, str) or action not in allowed_actions:
            raise ValueError(
                f"Planner step {index} has unsupported/non-canonical action {action!r}; "
                f"allowed actions are {sorted(allowed_actions)}."
            )

        if held_target is not None and action in {
            "push", "press", "pull", "rotate", "vertical_press", "pick_and_place"
        }:
            raise ValueError(
                f"Planner step {index} cannot execute {action!r} while {held_target!r} is held; "
                "place or open the gripper first."
            )

        if action in {"pick", "push", "pull", "rotate", "pick_and_place"}:
            label = step.get("target_label")
            if not isinstance(label, str) or label not in pickup_labels:
                raise ValueError(
                    f"Planner step {index} target_label must exactly match a graspable perceived target; "
                    f"got {label!r}, available={sorted(pickup_labels)}."
                )
            if action == "pick_and_place":
                _require_finite_vector(step.get("place_xyz"), 3, "place_xyz", index)
                continue
            if action == "pick":
                if held_target is not None:
                    raise ValueError(
                        f"Planner step {index} cannot pick {label!r} while {held_target!r} is still held."
                    )
                _validate_optional_finite_number(step, "grasp_z_offset", index)
                _validate_optional_nonnegative_number(step, "lift_height", index)
                held_target = label
                continue
            if action in {"push", "pull"}:
                _validate_direction(step.get("direction"), "direction", index)
                if action == "push":
                    _validate_optional_finite_number(step, "contact_z_offset", index)
                else:
                    _validate_optional_finite_number(step, "grasp_z_offset", index)
                try:
                    distance = float(step.get("distance"))
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Planner step {index} has invalid distance.") from exc
                if not math.isfinite(distance) or distance <= 0.0:
                    raise ValueError(f"Planner step {index} requires positive finite distance.")
                continue
            if action == "rotate":
                try:
                    angle = float(step.get("angle_degrees"))
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Planner step {index} has invalid angle_degrees.") from exc
                if not math.isfinite(angle) or abs(angle) < 1e-9:
                    raise ValueError(f"Planner step {index} requires finite non-zero angle_degrees.")
                continue

        if action == "place":
            _require_finite_vector(step.get("place_xyz"), 3, "place_xyz", index)
            if held_target is None:
                raise ValueError(f"Planner step {index} place requires a preceding pick action.")
            held_target = None
            continue

        if action == "press":
            label = step.get("target_label")
            point = step.get("target_point")
            if (label is None) == (point is None):
                raise ValueError(
                    f"Planner step {index} press requires exactly one of target_label or target_point."
                )
            if label is not None and (not isinstance(label, str) or label not in pickup_labels):
                raise ValueError(
                    f"Planner step {index} target_label must exactly match a perceived target; "
                    f"got {label!r}, available={sorted(pickup_labels)}."
                )
            if point is not None:
                _require_finite_vector(point, 3, "target_point", index)
            if "travel" in step:
                try:
                    travel = float(step["travel"])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Planner step {index} has invalid travel.") from exc
                if not math.isfinite(travel) or travel <= 0.0:
                    raise ValueError(f"Planner step {index} requires positive finite travel.")
            for field in ("hold_seconds", "force_threshold"):
                _validate_optional_nonnegative_number(step, field, index)
            continue

        if action in {"open_gripper", "close_gripper"}:
            _validate_optional_nonnegative_number(step, "width", index)
            _validate_optional_nonnegative_number(step, "duration", index)
            if action == "open_gripper":
                held_target = None
            continue

        if action == "move_to_ee":
            _require_finite_vector(step.get("xyz"), 3, "xyz", index)
            if "quat" in step:
                _require_finite_vector(step["quat"], 4, "quat", index)
            _validate_optional_nonnegative_number(step, "duration", index)
            continue

        if action == "move_joints":
            _require_finite_vector(step.get("joints"), len(home_joints), "joints", index)
            _validate_optional_nonnegative_number(step, "duration", index)
            continue

        if action == "sleep":
            _validate_optional_nonnegative_number(step, "seconds", index)
            continue

        if action == "vertical_press":
            _require_finite_vector(step.get("target_point"), 3, "target_point", index)
            _validate_optional_nonnegative_number(step, "press_duration", index)


def _execute_plan(
    robot: Ur5eSimController,
    plan: dict[str, Any],
    target_map: dict[str, Target3D],
    home_joints: np.ndarray,
    pregrasp_offset: float,
    grasp_z_offset: float,
    min_grasp_clearance: float,
    move_duration: float,
    disturbance_level: str,
    rng: np.random.Generator,
    args: argparse.Namespace | None = None,
    run_dir: pathlib.Path | None = None,
    attempt: int = 0,
    observation_meta: dict[str, Any] | None = None,
    active_disturbance: ActiveDisturbanceScheduler | None = None,
) -> None:
    steps = plan.get("steps", [])
    if not isinstance(steps, list):
        raise ValueError("Plan JSON must contain list field 'steps'.")

    skill_executor = AtomicSkillExecutor(
        robot,
        SkillMotionConfig(
            table_z=TABLE_Z,
            clearance=min_grasp_clearance,
            approach_height=max(0.02, pregrasp_offset),
            retreat_height=max(0.08, pregrasp_offset),
            transport_height=float(
                getattr(args, "transport_height", DEFAULT_TRANSPORT_HEIGHT)
            ),
            move_duration=move_duration,
        ),
    )

    for i, step in enumerate(steps):
        if not isinstance(step, dict):
            continue
        action = str(step.get("action", "")).strip().lower()
        print(f"[EXEC] step={i} action={action}")

        if action == "pick":
            label = str(step["target_label"])
            skill_executor.pick(
                target_map[label].world_point,
                target_label=label,
                grasp_z_offset=float(step.get("grasp_z_offset", grasp_z_offset)),
                lift_height=step.get("lift_height"),
            )
            if active_disturbance is not None:
                active_disturbance.after_action(i, action, label)
            continue

        if action == "place":
            placed_label = skill_executor.held_target
            skill_executor.place(step["place_xyz"])
            if placed_label in target_map:
                target_map[placed_label].world_point = np.asarray(
                    step["place_xyz"], dtype=np.float64
                ).copy()
            if active_disturbance is not None:
                active_disturbance.after_action(i, action, placed_label or "")
            continue

        if action == "push":
            label = str(step["target_label"])
            skill_executor.push(
                target_map[label].world_point,
                step["direction"],
                float(step["distance"]),
                contact_z_offset=float(step.get("contact_z_offset", 0.0)),
            )
            direction = np.asarray(step["direction"], dtype=np.float64)[:2]
            direction /= np.linalg.norm(direction)
            target_map[label].world_point[:2] += direction * float(step["distance"])
            if active_disturbance is not None:
                active_disturbance.after_action(i, action, label)
            continue

        if action == "press":
            if "target_point" in step:
                press_target = step["target_point"]
            else:
                press_target = target_map[str(step["target_label"])].world_point
            skill_executor.press(
                press_target,
                travel=float(step.get("travel", 0.012)),
                hold_seconds=float(step.get("hold_seconds", 0.5)),
                force_threshold=step.get("force_threshold"),
            )
            if active_disturbance is not None:
                active_disturbance.after_action(i, action, str(step.get("target_label", "")))
            continue

        if action == "pull":
            label = str(step["target_label"])
            skill_executor.pull(
                target_map[label].world_point,
                step["direction"],
                float(step["distance"]),
                target_label=label,
                grasp_z_offset=float(step.get("grasp_z_offset", grasp_z_offset)),
            )
            direction = np.asarray(step["direction"], dtype=np.float64)[:2]
            direction /= np.linalg.norm(direction)
            target_map[label].world_point[:2] += direction * float(step["distance"])
            if active_disturbance is not None:
                active_disturbance.after_action(i, action, label)
            continue

        if action == "rotate":
            label = str(step["target_label"])
            skill_executor.rotate(
                target_map[label].world_point,
                float(step["angle_degrees"]),
                target_label=label,
                grasp_z_offset=float(step.get("grasp_z_offset", grasp_z_offset)),
            )
            if active_disturbance is not None:
                active_disturbance.after_action(i, action, label)
            continue

        if action == "pick_and_place":
            label = str(step.get("target_label", ""))
            if label not in target_map:
                raise KeyError(f"Unknown target_label in plan: {label}")
            raw_place = step.get("place_xyz")
            if not isinstance(raw_place, (list, tuple)) or len(raw_place) != 3:
                raise ValueError(
                    f"Model-authored pick_and_place step {i} must provide place_xyz; "
                    "the executor does not synthesize destinations."
                )
            place_xyz = np.asarray(raw_place, dtype=np.float64)
            _execute_pick_and_place(
                robot=robot,
                target_label=label,
                target_xyz=target_map[label].world_point,
                place_xyz=place_xyz,
                pregrasp_offset=pregrasp_offset,
                grasp_z_offset=grasp_z_offset,
                min_grasp_clearance=min_grasp_clearance,
                move_duration=move_duration,
                disturbance_level=disturbance_level,
                rng=rng,
                target=target_map[label],
                args=args,
                run_dir=run_dir,
                attempt=attempt,
                observation_meta=observation_meta,
            )
            if active_disturbance is not None:
                active_disturbance.after_action(i, action, label)
            continue

        if action in {"open_gripper", "gripper_open"}:
            duration = float(step.get("duration", 0.5))
            if "width" in step:
                robot.gripper_open(width=float(step["width"]), duration=duration)
            else:
                robot.gripper_open(duration=duration)
            skill_executor.held_target = None
            continue

        if action in {"close_gripper", "gripper_close", "grasp"}:
            duration = float(step.get("duration", 0.5))
            if "width" in step:
                robot.gripper_close(width=float(step["width"]), duration=duration)
            else:
                robot.gripper_close(duration=duration)
            continue

        if action in {"move_to_ee", "move_tcp", "move_to_ee_position"}:
            xyz = np.asarray(step["xyz"], dtype=np.float64)
            duration = float(step.get("duration", move_duration))
            quat = step.get("quat")
            robot.move_to_ee_position(xyz, duration=duration, target_quat=quat)
            continue

        if action in {"move_joints", "move_to_joint_position"}:
            q = np.asarray(step["joints"], dtype=np.float64)
            duration = float(step.get("duration", move_duration))
            robot.move_to_joint_position(q, duration=duration)
            continue

        if action in {"home", "go_home", "reset_home"}:
            robot.move_to_joint_position(home_joints, duration=2.5)
            continue

        if action in {"sleep", "wait"}:
            time.sleep(float(step.get("seconds", 0.2)))
            continue

        if action in {"vertical_press", "press", "press_button"}:
            raw_target = step.get("target_point")
            if not isinstance(raw_target, (list, tuple)) or len(raw_target) != 3:
                raise ValueError("vertical_press requires target_point=[x,y,z]")
            target = np.asarray(raw_target, dtype=np.float64)
            hold_sec = float(step.get("press_duration", 0.5))

            # Approach and press with a vertical motion in end-effector frame.
            pre = target.copy()
            pre[2] = max(pre[2] + 0.09, TABLE_Z + 0.14)
            press = target.copy()
            press[2] = max(press[2] - 0.012, TABLE_Z + 0.02)

            robot.gripper_close(duration=0.3)
            robot.move_to_ee_position(pre, duration=max(1.5, move_duration - 0.5), target_quat=QUAT_DOWN)
            robot.move_to_ee_position(press, duration=1.2, target_quat=QUAT_DOWN)
            time.sleep(max(0.0, hold_sec))
            robot.move_to_ee_position(pre, duration=1.2, target_quat=QUAT_DOWN)
            continue

        raise ValueError(f"Unsupported action: {action}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Integrated UR5e grasp pipeline")
    parser.add_argument("--task", type=str, required=True, help="Task text for perception/planning")
    parser.add_argument("--xml", type=pathlib.Path, default=DEFAULT_XML_PATH,
                        help=f"MuJoCo XML scene path for simulation. Robust scene: {ROBUST_XML_PATH.name}")
    parser.add_argument("--use-xml-targets", action="store_true",
                        help="Bypass 2D perception and use XML body poses as targets (planner still runs)")
    parser.add_argument("--xml-path", type=pathlib.Path, default=DEFAULT_XML_PATH,
                        help="MuJoCo XML path for ground-truth target extraction")
    parser.add_argument("--xml-bodies", nargs="*", default=DEFAULT_XML_BODIES,
                        help="Body names to extract from XML when --use-xml-targets is enabled")
    parser.add_argument("--perception-cmd", type=str, default="",
                        help="External perception command template. Tokens: {rgb_path} {depth_path} {task} {output_json}")
    parser.add_argument(
        "--perception-camera",
        type=str,
        default=DEFAULT_PERCEPTION_CAMERA,
        help=(
            "Aligned RGB/depth camera used for task perception and 3D lifting. "
            "Defaults to the wider-FOV eye-in-hand wrist depth optical frame; "
            "both color and depth are rendered from it for pixel alignment."
        ),
    )
    parser.add_argument(
        "--planner-cmd",
        type=str,
        default="",
        help=(
            "External planner command template. Tokens: {task} {targets_json} "
            "{output_json} {feedback} {attempt} {retrieval_query} {retrieval_mode} {skill_top_k} "
            "{recovery_top_k} {recovery_query_mode} {retrieval_seed} {planner_max_new_tokens}"
        ),
    )
    parser.add_argument(
        "--retrieval-mode",
        choices=["topk", "matched_random", "all"],
        default="topk",
        help=(
            "topk retrieves relevant cards; matched_random is the equal-card-count, "
            "query-independent control; all is the full static-prompt baseline."
        ),
    )
    parser.add_argument("--skill-top-k", type=int, default=4)
    parser.add_argument("--recovery-top-k", type=int, default=2)
    parser.add_argument("--planner-max-new-tokens", type=int, default=900)
    parser.add_argument(
        "--recovery-query-mode",
        choices=["structured", "task_only"],
        default="structured",
        help=(
            "Use task plus failure feedback for recovery retrieval, or task only for the "
            "failure-query ablation. Planner feedback and replanning remain enabled in both modes."
        ),
    )
    parser.add_argument(
        "--planner-review-passes",
        type=int,
        default=1,
        help="Number of additional LLM review/correction passes before execution.",
    )
    parser.add_argument(
        "--plan-mode",
        type=str,
        choices=["sanitize", "raw"],
        default="sanitize",
        help=(
            "Compatibility option. Both modes now execute the exact model-authored sequence "
            "after validation only; no step synthesis or reordering is performed."
        ),
    )
    parser.add_argument(
        "--allow-unverified-planner",
        action="store_true",
        help=(
            "Allow a custom planner whose source cannot be verified to contain an LLM generation path. "
            "The default Qwen3-VL RAG planner does not require this flag."
        ),
    )
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="Only run perception+planning and save plans; skip robot execution.",
    )
    parser.add_argument(
        "--grasp-backend",
        choices=["point", "graspnet_sam2"],
        default="point",
        help="Execution backend for pick_and_place: point uses fixed top-down target points; graspnet_sam2 uses SAM2 masks and GraspNet 6D grasps.",
    )
    parser.add_argument(
        "--mask-mode", choices=["sam2", "bbox"], default="sam2",
        help="SAM2 segmentation or the same VLM bounding box as a binary mask; GraspNet remains fixed.",
    )
    parser.add_argument("--sam2-refine-perception", action="store_true",
                        help="Refine VLM target masks and depth centroids with SAM2 before planning.")
    parser.add_argument(
        "--sam2-cmd",
        type=str,
        default="",
        help=(
            "External SAM2 segmentation command template. Tokens: {image_path} {bbox} {point} "
            "{mask_path} {output_json} {sam2_repo} {sam2_checkpoint} {sam2_config} {sam2_device}."
        ),
    )
    parser.add_argument("--sam2-repo", type=pathlib.Path, default=DEFAULT_SAM2_REPO)
    parser.add_argument("--sam2-checkpoint", type=pathlib.Path, default=DEFAULT_SAM2_CHECKPOINT)
    parser.add_argument("--sam2-config", type=str, default=DEFAULT_SAM2_CONFIG)
    parser.add_argument("--sam2-device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--sam2-fallback-box-size", type=int, default=96)
    parser.add_argument("--sam2-min-mask-pixels", type=int, default=25)
    parser.add_argument(
        "--graspnet-cmd",
        type=str,
        default="",
        help=(
            "External GraspNet command template. Tokens: {rgb_path} {depth_path} {mask_path} {output_json} "
            "{checkpoint_path} {fx} {fy} {cx} {cy} {num_view} {num_point} {voxel_size} "
            "{collision_thresh} {angle_threshold_deg} {output_top_k} {label} {attempt}."
        ),
    )
    parser.add_argument(
        "--graspnet-checkpoint-path",
        type=pathlib.Path,
        default=ROOT / "external" / "graspnet" / "checkpoints" / "checkpoint-rs.tar",
    )
    parser.add_argument("--graspnet-num-view", type=int, default=300)
    parser.add_argument("--graspnet-num-point", type=int, default=20000)
    parser.add_argument("--graspnet-voxel-size", type=float, default=0.01)
    parser.add_argument("--graspnet-collision-thresh", type=float, default=0.01)
    parser.add_argument("--graspnet-angle-threshold-deg", type=float, default=120.0)
    parser.add_argument("--graspnet-output-top-k", type=int, default=8)
    parser.add_argument(
        "--graspnet-rotation-score-weight",
        type=float,
        default=0.20,
        help="Penalty weight for wrist rotation when selecting among GraspNet candidates.",
    )
    parser.add_argument(
        "--graspnet-bad-pregrasp-penalty",
        type=float,
        default=0.75,
        help="Penalty when a candidate's raw pregrasp would move lower than the grasp point.",
    )
    parser.add_argument("--graspnet-pregrasp-distance", type=float, default=0.10)
    parser.add_argument("--graspnet-lift-distance", type=float, default=0.12)
    parser.add_argument("--graspnet-grasp-z-offset", type=float, default=-0.02)
    parser.add_argument("--graspnet-min-clearance", type=float, default=0.005)
    parser.add_argument(
        "--graspnet-fallback-to-point",
        action="store_true",
        help="Fall back to the fixed point grasp if SAM2 or GraspNet fails.",
    )
    parser.add_argument(
        "--vlm-eval-cmd",
        type=str,
        default="",
        help=(
            "External image-only VLM evaluator command. Tokens: {image_path} {task} "
            "{output_json} {attempt}. Do not pass world coordinates to this command."
        ),
    )
    parser.add_argument("--max-replans", type=int, default=1,
                        help="Maximum corrective replanning attempts after a failed VLM image evaluation.")
    parser.add_argument("--eval-camera", type=str, default="d435i_global_rgb",
                        help="Camera used for image-only VLM task evaluation.")
    parser.add_argument("--eval-width", type=int, default=640)
    parser.add_argument("--eval-height", type=int, default=480)
    parser.add_argument("--workdir", type=pathlib.Path, default=DEFAULT_WORKDIR)
    parser.add_argument(
        "--global-capture-fps",
        type=float,
        default=0.0,
        help="Capture d435i_global_rgb during execution at this FPS; <=0 disables capture.",
    )
    parser.add_argument(
        "--global-capture-dir",
        type=pathlib.Path,
        default=DEFAULT_GLOBAL_CAPTURE_DIR,
        help="Root directory for automatically numbered cycle_NNN capture folders.",
    )
    parser.add_argument("--global-capture-width", type=int, default=640)
    parser.add_argument("--global-capture-height", type=int, default=480)
    parser.add_argument("--save-mp4", action="store_true",
                        help="Save task.mp4 from actual global-camera frames in the run directory.")
    parser.add_argument("--viewer", action="store_true", help="Enable MuJoCo viewer")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for scene, sensor, and execution disturbances")
    parser.add_argument("--benchmark-task-id", type=int, choices=range(1, 7),
                        help="Initialize one of the six paper tasks and score its final MuJoCo state.")
    parser.add_argument("--randomize-scene", action="store_true",
                        help="Randomize freejoint object/distractor poses before perception")
    parser.add_argument(
        "--disturbance-level",
        type=str,
        choices=sorted(DISTURBANCE_PROFILES.keys()),
        default="none",
        help="Apply sensor noise, grasp target jitter, object spacing density, and post-grasp impulse.",
    )
    parser.add_argument(
        "--active-disturbance-type",
        choices=EVENT_TYPES,
        default="none",
        help="Seeded active event applied once after an atomic action.",
    )
    parser.add_argument(
        "--active-disturbance-intensity",
        choices=sorted(INTENSITIES),
        default="moderate",
    )
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--star-x", type=float, default=0.38)
    parser.add_argument("--star-y", type=float, default=-0.22)
    parser.add_argument("--star-z", type=float, default=0.80)
    parser.add_argument("--clear-place-x", type=float, default=float(DEFAULT_CLEAR_PLACE_XYZ[0]))
    parser.add_argument("--clear-place-y", type=float, default=float(DEFAULT_CLEAR_PLACE_XYZ[1]))
    parser.add_argument("--clear-place-z", type=float, default=float(DEFAULT_CLEAR_PLACE_XYZ[2]))
    parser.add_argument("--transport-height", type=float, default=DEFAULT_TRANSPORT_HEIGHT)
    parser.add_argument("--transport-lift-distance", type=float, default=DEFAULT_TRANSPORT_LIFT_DISTANCE)
    parser.add_argument("--place-approach-height", type=float, default=DEFAULT_PLACE_APPROACH_HEIGHT)
    parser.add_argument("--stack-layer-height", type=float, default=DEFAULT_STACK_LAYER_HEIGHT)
    parser.add_argument("--stack-release-offset", type=float, default=DEFAULT_STACK_RELEASE_OFFSET)
    parser.add_argument("--pregrasp-offset", type=float, default=0.12)
    parser.add_argument("--grasp-z-offset", type=float, default=-0.01)
    parser.add_argument(
        "--min-grasp-clearance",
        type=float,
        default=GRASP_CLEARANCE,
        help="Minimum grasp Z above table in meters. Set <0 to disable floor clamp.",
    )
    parser.add_argument("--move-duration", type=float, default=3.0)
    args = parser.parse_args()
    if args.skill_top_k <= 0 or args.recovery_top_k <= 0 or args.planner_max_new_tokens <= 0:
        parser.error("skill-top-k, recovery-top-k, and planner-max-new-tokens must be positive")
    args.task = _clean_task_argument(args.task)
    return args


def main() -> None:
    args = _parse_args()
    if args.save_mp4 and args.global_capture_fps <= 0:
        args.global_capture_fps = 5.0
    seed = args.seed if args.seed is not None else int(time.time_ns() % (2**32))
    args.seed = seed
    rng = np.random.default_rng(seed)
    run_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = args.workdir / run_tag
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] run_dir={run_dir}")
    print(f"[INFO] seed={seed} disturbance_level={args.disturbance_level}")
    print("[INFO] Initializing robot...")
    robot = Ur5eSimController(xml_path=args.xml, viewer=args.viewer, realtime=True)
    home_joints = robot.home_joints.copy()
    video_frames: list[dict[str, Any]] = []

    try:
        robot.move_to_joint_position(home_joints, duration=1.5)
        robot.gripper_open(duration=0.3)
        mujoco.mj_forward(robot.model, robot.data)

        scene_randomization: dict[str, Any] | None = None
        if args.randomize_scene:
            scene_randomization = _randomize_scene_layout(
                robot=robot,
                rng=rng,
                disturbance_level=args.disturbance_level,
            )
            print(f"[INFO] randomized_scene bodies={len(scene_randomization['placements'])}")

        benchmark_setup = None
        physical_monitor = None
        if args.benchmark_task_id is not None:
            benchmark_setup = setup_task(robot.model, robot.data, args.benchmark_task_id, seed)
            if args.benchmark_task_id == 4:
                args.star_x, args.star_y = benchmark_setup["destination"][:2]
                args.star_z = TABLE_Z + PLACE_CLEARANCE
            physical_monitor = PhysicalTaskMonitor(
                robot.model, robot.data, args.benchmark_task_id, benchmark_setup
            )
            physical_monitor.observe()
            robot.step_observers.append(physical_monitor.observe)

        scene_config = {
            "seed": seed,
            "benchmark_task": benchmark_setup,
            "xml": str(args.xml),
            "robust_xml": str(ROBUST_XML_PATH),
            "randomize_scene": bool(args.randomize_scene),
            "disturbance_level": args.disturbance_level,
            "robot_name": robot.robot_name,
            "home_joints": [float(v) for v in home_joints],
            "scene_randomization": scene_randomization,
            "planning": {
                "source": "external_llm_planner",
                "review_passes": max(0, int(args.planner_review_passes)),
                "retrieval_mode": args.retrieval_mode,
                "skill_top_k": int(args.skill_top_k),
                "recovery_top_k": int(args.recovery_top_k),
                "recovery_query_mode": args.recovery_query_mode,
                "retrieval_seed": seed,
                "planner_max_new_tokens": int(args.planner_max_new_tokens),
                "validation_only": True,
                "code_generated_steps": 0,
                "code_reordered_steps": False,
                "code_generated_destinations": 0,
            },
            "perception": {
                "camera": args.perception_camera,
                "sam2_refine_perception": args.sam2_refine_perception,
                "deduplicate_detections": True,
                "annotate_container_relations": True,
                "simulator_truth_target_override": False,
            },
            "grasp_execution": {
                "backend": args.grasp_backend,
                "mask_mode": args.mask_mode,
                "transport_height": float(args.transport_height),
                "transport_lift_distance": float(args.transport_lift_distance),
                "place_approach_height": float(args.place_approach_height),
                "sam2_repo": str(args.sam2_repo),
                "sam2_checkpoint": str(args.sam2_checkpoint),
                "sam2_config": str(args.sam2_config),
                "sam2_device": args.sam2_device,
                "graspnet_checkpoint_path": str(args.graspnet_checkpoint_path),
                "graspnet_num_view": args.graspnet_num_view,
                "graspnet_num_point": args.graspnet_num_point,
                "graspnet_output_top_k": args.graspnet_output_top_k,
                "graspnet_rotation_score_weight": args.graspnet_rotation_score_weight,
                "graspnet_bad_pregrasp_penalty": args.graspnet_bad_pregrasp_penalty,
                "graspnet_fallback_to_point": bool(args.graspnet_fallback_to_point),
            },
            "vlm_evaluation": {
                "enabled": bool(args.vlm_eval_cmd.strip()),
                "image_only": True,
                "camera": args.eval_camera,
                "max_replans": max(0, int(args.max_replans)),
                "allowed_tokens": ["image_path", "task", "output_json", "attempt"],
                "forbidden_inputs": ["world_targets", "xml_body_poses", "plan_json"],
            },
            "global_capture": {
                "enabled": bool(args.global_capture_fps > 0.0),
                "fps": float(args.global_capture_fps),
                "camera": "d435i_global_rgb",
                "root_dir": str(args.global_capture_dir),
                "width": int(args.global_capture_width),
                "height": int(args.global_capture_height),
            },
            "execution_disturbance": {
                "execution_xy_sigma": DISTURBANCE_PROFILES[args.disturbance_level].execution_xy_sigma,
                "impulse_force": DISTURBANCE_PROFILES[args.disturbance_level].impulse_force,
                "impulse_duration": DISTURBANCE_PROFILES[args.disturbance_level].impulse_duration,
                "active_type": args.active_disturbance_type,
                "active_intensity": args.active_disturbance_intensity,
                "active_report": str(run_dir / "active_disturbance.json"),
            },
        }
        (run_dir / "scene_config.json").write_text(
            json.dumps(scene_config, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        max_replans = max(0, int(args.max_replans))
        feedback = ""
        closed_loop_records: list[dict[str, Any]] = []
        active_disturbance = ActiveDisturbanceScheduler(
            robot=robot,
            event_type=args.active_disturbance_type,
            intensity=args.active_disturbance_intensity,
            seed=seed,
            report_path=run_dir / "active_disturbance.json",
        )

        for attempt in range(max_replans + 1):
            print(f"[INFO] closed-loop attempt={attempt}/{max_replans}")
            if attempt > 0:
                robot.move_to_joint_position(home_joints, duration=2.0)
                robot.gripper_open(duration=0.3)
                mujoco.mj_forward(robot.model, robot.data)

            targets, targets_json, detection_json, observation_meta = _collect_targets_for_attempt(
                robot=robot,
                args=args,
                run_dir=run_dir,
                rng=rng,
                attempt=attempt,
            )

            pickup_targets = [
                t
                for t in targets
                if not _is_star_label(t.label)
            ]
            if not pickup_targets:
                raise RuntimeError("No non-star pickup targets found")

            plan, raw_plan_json, plan_json, provenance_json = _plan_for_attempt(
                args=args,
                run_dir=run_dir,
                attempt=attempt,
                targets_json=targets_json,
                pickup_targets=pickup_targets,
                home_joints=home_joints,
                feedback=feedback,
            )

            if args.plan_only:
                print("[INFO] plan-only mode enabled, skipping execution")
                print(f"[INFO] Artifacts saved in: {run_dir}")
                return

            target_map = {t.label: t for t in pickup_targets}
            global_capture_started = False
            global_capture_dir: pathlib.Path | None = None
            global_capture_frame_count = 0
            if args.global_capture_fps > 0.0:
                global_capture_dir = _next_global_capture_cycle_dir(args.global_capture_dir)
                interval = 1.0 / args.global_capture_fps
                robot.start_global_capture(
                    interval=interval,
                    width=args.global_capture_width,
                    height=args.global_capture_height,
                )
                global_capture_started = True
                print(
                    f"[CAPTURE] started camera=d435i_global_rgb fps={args.global_capture_fps:g} "
                    f"output={global_capture_dir}"
                )

            try:
                _execute_plan(
                    robot=robot,
                    plan=plan,
                    target_map=target_map,
                    home_joints=home_joints,
                    pregrasp_offset=args.pregrasp_offset,
                    grasp_z_offset=args.grasp_z_offset,
                    min_grasp_clearance=args.min_grasp_clearance,
                    move_duration=args.move_duration,
                    disturbance_level=args.disturbance_level,
                    rng=rng,
                    args=args,
                    run_dir=run_dir,
                    attempt=attempt,
                    observation_meta=observation_meta,
                    active_disturbance=active_disturbance,
                )
            finally:
                if global_capture_started and global_capture_dir is not None:
                    frames = robot.stop_global_capture()
                    if args.save_mp4:
                        video_frames.extend(frames)
                    else:
                        robot.save_global_captures(output_dir=global_capture_dir)
                    global_capture_frame_count = len(frames)
                    print(f"[CAPTURE] saved frames={global_capture_frame_count} output={global_capture_dir}")

            success, eval_image, eval_json, eval_payload = _evaluate_task_from_image(
                args=args,
                run_dir=run_dir,
                robot=robot,
                attempt=attempt,
            )
            physical_result = physical_monitor.result() if physical_monitor is not None else None
            if physical_result is not None:
                (run_dir / f"{_attempt_prefix(attempt)}physical_result.json").write_text(
                    json.dumps(physical_result, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                success = bool(physical_result["success"])
            feedback = _vlm_eval_feedback(eval_payload)
            eval_skipped = isinstance(eval_payload, dict) and bool(eval_payload.get("skipped"))
            closed_loop_records.append(
                {
                    "attempt": attempt,
                    "success": success,
                    "physical_result": physical_result,
                    "detections_json": str(detection_json),
                    "targets_json": str(targets_json),
                    "raw_plan_json": str(raw_plan_json),
                    "plan_json": str(plan_json),
                    "plan_provenance_json": str(provenance_json),
                    "vlm_eval_image": "" if eval_skipped else str(eval_image),
                    "vlm_eval_json": "" if eval_skipped else str(eval_json),
                    "vlm_feedback": feedback,
                    "observation": observation_meta,
                    "global_capture_dir": str(global_capture_dir) if global_capture_dir is not None else "",
                    "global_capture_frames": global_capture_frame_count,
                    "active_disturbance_report": str(run_dir / "active_disturbance.json"),
                }
            )
            (run_dir / "closed_loop_report.json").write_text(
                json.dumps({"attempts": closed_loop_records}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            if success:
                print("[INFO] Pipeline finished successfully")
                print(f"[INFO] Artifacts saved in: {run_dir}")
                return

            if attempt >= max_replans:
                break
            if not feedback:
                feedback = "The image-only VLM evaluator judged that the task is incomplete or incorrect."
            print(f"[WARN] VLM image evaluation failed; replanning with feedback: {feedback}")

        raise RuntimeError(
            f"Task still failed image-only VLM evaluation after {max_replans + 1} attempt(s). "
            f"Artifacts saved in: {run_dir}"
        )
    finally:
        if args.save_mp4 and video_frames:
            video_path = run_dir / "task.mp4"
            _encode_mp4(video_frames, video_path, args.global_capture_fps)
            print(f"[VIDEO] saved {len(video_frames)} frames to {video_path}")
        robot.close()


if __name__ == "__main__":
    main()
