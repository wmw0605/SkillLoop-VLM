"""Structured UR5 observation, Qwen localization, pick and place tools."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .sam2_pick import JOINT_NAMES, Ur5MoveItClient


TOOL_SCHEMAS = [
    {"name": "observe", "description": "Capture one local aligned RGB-D frame for target localization.",
     "parameters": {"type": "object", "properties": {}, "additionalProperties": False}},
    {"name": "locate_target", "description": "Send the observation RGB image to Qwen and return the named target's pixel bounding box.",
     "parameters": {"type": "object", "properties": {
         "observation_dir": {"type": "string"}, "target_label": {"type": "string"}},
      "required": ["observation_dir", "target_label"], "additionalProperties": False}},
    {"name": "pick_target", "description": "Observe, locate one named target with Qwen, predict its grasp and execute one complete UR5 pick.",
     "parameters": {"type": "object", "properties": {
         "target_label": {"type": "string"},
         "gripper_open": {"type": "number"}, "gripper_close": {"type": "number"},
         "approach_distance": {"type": "number"}, "probe_distance": {"type": "number"},
         "grasp_clearance": {"type": "number"}, "lift_height": {"type": "number"},
         "speed_fraction": {"type": "number"}},
      "required": ["target_label"], "additionalProperties": False}},
    {"name": "place_target", "description": "Locate a named placement surface with Qwen and RGB-D, then place the object from a completed pick.",
     "parameters": {"type": "object", "properties": {
         "target_label": {"type": "string"}},
      "required": ["target_label"], "additionalProperties": False}},
    {"name": "pick_and_place_target", "description": "Pick one named object and place it at one named destination in a single task.",
     "parameters": {"type": "object", "properties": {
         "pick_label": {"type": "string"}, "place_label": {"type": "string"}},
      "required": ["pick_label", "place_label"], "additionalProperties": False}},
    {"name": "stack_target", "description": "Pick one cube, place it on the stack, then return to home. Call once per added cube. base_label is always the bottom cube; layer_index=1 for the first added cube, 2 for the next, etc. Each later call captures a fresh image and uses the previous cube as support.",
     "parameters": {"type": "object", "properties": {
         "pick_label": {"type": "string"}, "base_label": {"type": "string"},
         "layer_index": {"type": "integer", "minimum": 1}},
      "required": ["pick_label", "base_label", "layer_index"], "additionalProperties": False}},
    {"name": "rotate", "description": "Rotate wrist_3_joint by a signed number of degrees while holding the current object.",
     "parameters": {"type": "object", "properties": {
         "angle_deg": {"type": "number", "description": "Signed relative joint rotation in degrees."}},
      "required": ["angle_deg"], "additionalProperties": False}},
    {"name": "rotate_target", "description": "Locate and grasp a named table object without lifting, then rotate wrist_3_joint.",
     "parameters": {"type": "object", "properties": {
         "target_label": {"type": "string"},
         "angle_deg": {"type": "number", "description": "Signed relative joint rotation in degrees."}},
      "required": ["target_label", "angle_deg"], "additionalProperties": False}},
    {"name": "press_target", "description": "Locate a named target, close the gripper, press vertically with the gripper TCP, then retreat.",
     "parameters": {"type": "object", "properties": {
         "target_label": {"type": "string"}},
      "required": ["target_label"], "additionalProperties": False}},
    {"name": "push", "description": "Push a named target horizontally away from the base origin at base z=0 with a closed gripper; uses an RGB target box, not GraspNet.",
     "parameters": {"type": "object", "properties": {
         "target_label": {"type": "string"}},
      "required": ["target_label"], "additionalProperties": False}},
    {"name": "pull", "description": "Move a named target horizontally toward the base origin at base z=0 with a closed gripper; uses an RGB target box, not GraspNet.",
     "parameters": {"type": "object", "properties": {
         "target_label": {"type": "string"}},
      "required": ["target_label"], "additionalProperties": False}},
    {"name": "pick", "description": "Use an observed target bounding box and paired depth frame for GraspNet and one complete UR5 pick.",
     "parameters": {"type": "object", "properties": {
         "observation_dir": {"type": "string"},
         "bbox_xywh": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4},
         "gripper_open": {"type": "number"}, "gripper_close": {"type": "number"},
         "approach_distance": {"type": "number"}, "probe_distance": {"type": "number"},
         "grasp_clearance": {"type": "number"}, "lift_height": {"type": "number"},
         "speed_fraction": {"type": "number"}},
      "required": ["observation_dir", "bbox_xywh"], "additionalProperties": False}},
    {"name": "place", "description": "Move a held object to a base-frame TCP release pose and open the gripper.",
     "parameters": {"type": "object", "properties": {
         "pick_result": {"type": "string"},
         "tcp_xyz_base": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
         "tcp_quat_xyzw_base": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
         "approach_height": {"type": "number"}, "retreat_height": {"type": "number"},
         "gripper_open": {"type": "number"}, "speed_fraction": {"type": "number"}},
         "required": ["pick_result", "tcp_xyz_base", "tcp_quat_xyzw_base"],
         "additionalProperties": False}},
]


def observe(*, output_dir=None, quiet=False):
    """Capture locally. The caller may inspect rgb.png; this sends no image externally."""
    workspace = Path(__file__).resolve().parents[3]
    root = Path(output_dir) if output_dir else workspace / "artifacts" / "robot_skills"
    root.mkdir(parents=True, exist_ok=True)
    before = set(root.glob("*/observation.json"))
    subprocess.run([sys.executable, str(workspace / "graspnet-baseline" / "live_ur5_pick.py"),
                    "--capture-only", "--output-dir", str(root)], check=True,
                   stdout=subprocess.DEVNULL if quiet else None)
    created = set(root.glob("*/observation.json")) - before
    if len(created) != 1:
        raise RuntimeError("无法唯一确定本次观测")
    path = created.pop().parent
    return {"observation_dir": str(path), "rgb_path": str(path / "rgb.png"),
            "depth_path": str(path / "depth_m.npy")}


def _match_target_candidates(label, candidates):
    """Match a named object after removing its location phrase."""
    requested = str(label).strip().casefold()
    exact = [item for item in candidates
             if str(item.get("label", "")).strip().casefold() == requested]
    if exact:
        return exact
    core = re.sub(r"^.*?(?:里|上|下|旁|附近)的", "", requested).strip()
    if len(core) < 2:
        return []
    exact_core = [item for item in candidates
                  if str(item.get("label", "")).strip().casefold() == core]
    if exact_core:
        return exact_core
    return [item for item in candidates
            if len(name := str(item.get("label", "")).strip().casefold()) >= 2
            and (core in name or name in core)]


def locate_target(*, observation_dir, target_label, purpose="抓取", artifact_stem="target",
                  allow_initial_observation=False):
    """Ground one named target with Qwen using the observation's RGB frame."""
    label = str(target_label).strip()
    if not label or len(label) > 80:
        raise ValueError("目标名称必须为 1–80 个字符")
    observation = Path(observation_dir).resolve(strict=True)
    rgb = observation / "rgb.png"
    metadata_path = observation / "observation.json"
    if not rgb.is_file() or not metadata_path.is_file():
        raise ValueError("观测缺少 RGB 图像或相机元数据")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    width, height = metadata["image_size"]
    if not allow_initial_observation and time.time() - float(metadata["captured_at_unix"]) > 120:
        raise ValueError("观测已过期；请重新采图")
    workspace = Path(__file__).resolve().parents[3]
    script = workspace / "mujoco_fr3" / "scripts" / "vlm_perception_qwen3.py"
    if not re.fullmatch(r"target|pick_target|place_target|pick_target_\d+|place_target_\d+", artifact_stem):
        raise ValueError("未知目标记录名称")
    output = observation / f"{artifact_stem}_qwen_detections.json"
    subprocess.run([sys.executable, str(script), "--image", str(rgb),
                    "--task", f"只定位要{purpose}的目标：{label}。只返回这个目标；label 请原样填写“{label}”。",
                    "--output", str(output)], check=True)
    payload = json.loads(output.read_text(encoding="utf-8"))
    candidates = [item for item in payload.get("targets", [])
                  if item.get("bbox_2d") is not None]
    matches = _match_target_candidates(label, candidates)
    if len(matches) != 1:
        returned = [item.get("label") for item in candidates]
        raise ValueError(f"Qwen 无法唯一定位 {label!r}；返回标签：{returned}")
    x0, y0, x1, y1 = (int(v) for v in matches[0]["bbox_2d"])
    bbox = [x0, y0, x1 - x0, y1 - y0]
    if bbox[2] < 8 or bbox[3] < 8 or x0 < 0 or y0 < 0 or x1 > width or y1 > height:
        raise ValueError("Qwen 目标框无效；未执行动作")
    import cv2

    frame = cv2.imread(str(rgb), cv2.IMREAD_COLOR)
    if frame is None or frame.shape[:2] != (height, width):
        raise ValueError("观测 RGB 与元数据尺寸不一致")
    preview = frame.copy()
    cv2.rectangle(preview, (x0, y0), (x1, y1), (0, 0, 255), 3)
    cv2.putText(preview, f"bbox {x0},{y0},{x1},{y1}",
                (max(4, min(x0, width - 250)), max(20, y0 + 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
    preview_path = observation / f"{artifact_stem}_bbox.png"
    if not cv2.imwrite(str(preview_path), preview):
        raise RuntimeError("保存目标框可视化失败")
    (observation / f"{artifact_stem}_bbox.json").write_text(json.dumps({
        "target_label": label, "bbox_xywh": bbox, "source_rgb": str(rgb),
        "visualization_path": str(preview_path),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"BBOX_VIS_PATH={preview_path}", flush=True)
    return {"observation_dir": str(observation), "target_label": label,
            "detected_label": matches[0].get("label"),
            "bbox_xywh": bbox, "detections_path": str(output),
            "bbox_visualization_path": str(preview_path),
            "provider": payload.get("provider"), "model": payload.get("model")}


def pick(*, observation_dir, bbox_xywh, gripper_open=0.12, gripper_close=0.0,
         approach_distance=0.12, probe_distance=0.08, grasp_clearance=0.015,
         lift_height=0.12, speed_fraction=0.2, output_dir=None, lift=True,
         base_from_camera_json=None, reuse_initial_observation=False,
         review_model=None, bbox_center_grasp=False, grasp_review=True):
    """Invoke the one-shot live GraspNet pick execution path."""
    if not 0 <= grasp_clearance < probe_distance < approach_distance <= 0.25:
        raise ValueError("要求 0 <= grasp_clearance < probe_distance < approach_distance <= 0.25")
    if not 0 < lift_height <= 0.25 or not 0 < speed_fraction <= 1.0:
        raise ValueError("抬升高度或速度比例超出范围")
    if not 0 < gripper_open <= 0.142 or not 0 <= gripper_close <= 0.142:
        raise ValueError("夹爪开合宽度超出范围")
    if len(bbox_xywh) != 4 or any(not isinstance(v, int) for v in bbox_xywh):
        raise ValueError("bbox_xywh 必须为四个像素整数")
    workspace = Path(__file__).resolve().parents[3]
    script = workspace / "graspnet-baseline" / "live_ur5_pick.py"
    root = Path(output_dir) if output_dir else workspace / "artifacts" / "robot_skills"
    root.mkdir(parents=True, exist_ok=True)
    before = set(root.glob("*/result.json"))
    command = [sys.executable, str(script), "--auto-pick" if lift else "--auto-grasp-no-lift",
               "--output-dir", str(root),
               "--observation-dir", str(observation_dir), "--bbox", *(str(v) for v in bbox_xywh),
               "--no-visualization",
               "--gripper-open", str(gripper_open),
               "--gripper-close", str(gripper_close),
               "--approach-distance", str(approach_distance),
               "--probe-distance", str(probe_distance),
               "--grasp-clearance", str(grasp_clearance),
               "--lift-height", str(lift_height), "--speed-fraction", str(speed_fraction)]
    if reuse_initial_observation:
        if not base_from_camera_json:
            raise ValueError("复用初始观测需要初始相机变换")
        command += ["--reuse-initial-observation", "--base-from-camera-json", str(base_from_camera_json)]
    if review_model:
        command += ["--review-model", str(review_model)]
    if not isinstance(grasp_review, bool):
        raise ValueError("grasp_review 必须为布尔值")
    if not grasp_review:
        command += ["--skip-grasp-review"]
    if bbox_center_grasp:
        command += ["--bbox-center-grasp"]
    subprocess.run(command, check=True)
    created = set(root.glob("*/result.json")) - before
    if len(created) != 1:
        raise RuntimeError("无法唯一确定本次 pick 运行记录")
    path = created.pop()
    return {"result_path": str(path), **json.loads(path.read_text(encoding="utf-8"))}


def pick_target(*, target_label, gripper_open=0.12, gripper_close=0.0,
                approach_distance=0.12, probe_distance=0.08, grasp_clearance=0.015,
                lift_height=0.12, speed_fraction=0.2, review_model=None,
                grasp_review=True):
    """One model-facing operation: live observation -> Qwen -> GraspNet -> UR5 pick."""
    observation = observe()
    target = locate_target(observation_dir=observation["observation_dir"],
                           target_label=target_label)
    result = pick(observation_dir=target["observation_dir"],
                  bbox_xywh=target["bbox_xywh"],
                  gripper_open=gripper_open, gripper_close=gripper_close,
                  approach_distance=approach_distance, probe_distance=probe_distance,
                  grasp_clearance=grasp_clearance, lift_height=lift_height,
                  speed_fraction=speed_fraction, review_model=review_model,
                  grasp_review=grasp_review)
    if result["execution_status"] == "pick_complete":
        (Path(result["result_path"]).parent / "pick_intent.json").write_text(
            json.dumps({"target_label": target_label}, ensure_ascii=False, indent=2),
            encoding="utf-8")
    return {"target": target, "pick": result}


def _placement_point(observation_dir, bbox_xywh, *, allow_missing_depth=False):
    """Back-project the center of a detected destination using aligned depth."""
    source = Path(observation_dir)
    meta = json.loads((source / "observation.json").read_text(encoding="utf-8"))
    depth = np.load(source / "depth_m.npy", allow_pickle=False)
    height, width = depth.shape
    if [width, height] != meta["image_size"]:
        raise ValueError("放置观测的深度尺寸与相机元数据不一致")
    x, y, bw, bh = bbox_xywh
    u, v = int(x + bw / 2), int(y + bh / 2)
    valid = np.isfinite(depth) & (depth >= 0.15) & (depth <= 1.20)
    samples = np.empty(0, dtype=float)
    for radius in (5, 12, 24):
        patch = depth[max(0, v-radius):min(height, v+radius+1),
                      max(0, u-radius):min(width, u+radius+1)]
        mask = valid[max(0, v-radius):min(height, v+radius+1),
                     max(0, u-radius):min(width, u+radius+1)]
        samples = patch[mask]
        if len(samples) >= 5:
            break
    if len(samples) < 5:
        samples = depth[y:y+bh, x:x+bw][valid[y:y+bh, x:x+bw]]
    if len(samples) == 0:
        if allow_missing_depth:
            return None, (u, v), None
        raise ValueError("放置目标框内没有有效深度，无法计算三维放置点")
    z = float(np.median(samples))
    intr = meta["intrinsics"]
    return np.array([(u-intr["ppx"])*z/intr["fx"],
                     (v-intr["ppy"])*z/intr["fy"], z], dtype=float), (u, v), z


def place_target(*, target_label, pick_result, release_height=0.08,
                 gripper_open=0.12, speed_fraction=0.2):
    """Ground a named destination, derive a TCP release pose, then place."""
    _read_pick_result(pick_result)
    observation = observe()
    target = locate_target(observation_dir=observation["observation_dir"],
                           target_label=target_label, purpose="放置到")
    geometry = _place_geometry(target, fallback_pick_result=pick_result)
    return _execute_place_target(target, geometry, pick_result, release_height,
                                 gripper_open, speed_fraction)


def _camera_transform_base():
    """Read base-from-camera while the arm is still at the observation pose."""
    import rclpy

    rclpy.init()
    client = Ur5MoveItClient("base", "tool0", "camera_color_optical_frame")
    try:
        client.wait_ready(require_motion=False)
        camera_tf = client.lookup("camera_color_optical_frame")
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_quat([
            camera_tf.rotation.x, camera_tf.rotation.y,
            camera_tf.rotation.z, camera_tf.rotation.w]).as_matrix()
        transform[:3, 3] = [camera_tf.translation.x,
                            camera_tf.translation.y, camera_tf.translation.z]
        return transform
    finally:
        client.close()
        rclpy.shutdown()


def _place_geometry(target, *, fallback_pick_result=None, camera_transform_base=None):
    """Locate destination in base; use the pick height when its depth is absent."""
    point_camera, pixel, depth_m = _placement_point(
        target["observation_dir"], target["bbox_xywh"],
        allow_missing_depth=fallback_pick_result is not None)
    metadata = json.loads((Path(target["observation_dir"]) / "observation.json").read_text(encoding="utf-8"))
    if camera_transform_base is None and time.time() - float(metadata["captured_at_unix"]) > 120:
        raise ValueError("放置观测已过期；请重新观测")
    transform = (np.asarray(camera_transform_base, dtype=float)
                 if camera_transform_base is not None else _camera_transform_base())
    if point_camera is None:
        _, pick_report, _ = _read_pick_result(fallback_pick_result)
        height_base = float(pick_report["base_target_point_m"][2])
        intr = metadata["intrinsics"]
        u, v = pixel
        ray_camera = np.array([(u - intr["ppx"]) / intr["fx"],
                               (v - intr["ppy"]) / intr["fy"], 1.0])
        ray_base = transform[:3, :3] @ ray_camera
        distance = (height_base - transform[2, 3]) / ray_base[2]
        if not np.isfinite(distance) or distance <= 0:
            raise ValueError("抓取高度与盘子中心像素无法确定放置点")
        point_camera = ray_camera * distance
        depth_m = None
        depth_source = "pick_height_fallback"
    else:
        depth_source = "destination_depth"
    point_base = transform[:3, :3] @ point_camera + transform[:3, 3]
    return {"target_pixel": list(pixel), "target_depth_m": depth_m,
            "target_point_camera_m": point_camera.tolist(),
            "target_point_base_m": point_base.tolist(),
            "depth_source": depth_source}


def _empty_table_geometry(source, transform, pick_bbox, near_bbox=None):
    """Choose a clear tabletop patch from the current RGB-D frame."""
    import cv2

    source = Path(source)
    meta = json.loads((source / "observation.json").read_text(encoding="utf-8"))
    depth = np.load(source / "depth_m.npy", allow_pickle=False)
    height, width = depth.shape
    if meta["image_size"] != [width, height]:
        raise ValueError("桌面观测的深度尺寸与相机元数据不一致")
    transform = np.asarray(transform, dtype=float)
    if transform.shape != (4, 4) or not np.all(np.isfinite(transform)):
        raise ValueError("相机到 base 的变换无效")
    intr = meta["intrinsics"]
    yy, xx = np.indices(depth.shape)
    valid = np.isfinite(depth) & (depth >= 0.15) & (depth <= 1.20)
    base_z = (transform[2, 0] * (xx - intr["ppx"]) * depth / intr["fx"]
              + transform[2, 1] * (yy - intr["ppy"]) * depth / intr["fy"]
              + transform[2, 2] * depth + transform[2, 3])
    sampled = base_z[::4, ::4][valid[::4, ::4]]
    if len(sampled) < 100:
        raise ValueError("桌面有效深度不足，无法选择空白放置点")
    counts, edges = np.histogram(sampled, bins=np.arange(
        np.floor(sampled.min() / .005) * .005,
        np.ceil(sampled.max() / .005) * .005 + .01, .005))
    peak = int(np.argmax(counts))
    table_z = float(np.median(sampled[(sampled >= edges[peak]) &
                                       (sampled < edges[peak + 1])]))
    table_mask = (valid & (np.abs(base_z - table_z) <= .008)).astype(np.uint8)
    margin = max(35, int(round(min(width, height) * .08)))
    table_mask[:margin] = 0
    table_mask[-margin:] = 0
    table_mask[:, :margin] = 0
    table_mask[:, -margin:] = 0
    x, y, bw, bh = pick_bbox
    table_mask[max(0, y - margin):min(height, y + bh + margin),
               max(0, x - margin):min(width, x + bw + margin)] = 0
    if near_bbox is not None:
        nx, ny, nw, nh = near_bbox
        center_x, center_y = nx + nw / 2, ny + nh / 2
        neighborhood = ((xx - center_x) ** 2 + (yy - center_y) ** 2) <= 220 ** 2
        table_mask[~neighborhood] = 0
        near_margin = 12
        table_mask[max(0, ny - near_margin):min(height, ny + nh + near_margin),
                   max(0, nx - near_margin):min(width, nx + nw + near_margin)] = 0
    clearance = cv2.distanceTransform(table_mask, cv2.DIST_L2, 5)
    _, radius, _, (u, v) = cv2.minMaxLoc(clearance)
    depth_source = "empty_table_plane"
    required_clearance = max(margin, min(80.0, min(bw, bh) / 2.0))
    if radius < required_clearance:
        color = cv2.imread(str(source / "rgb.png"), cv2.IMREAD_COLOR)
        if color is None or color.shape[:2] != depth.shape:
            raise ValueError("RGB 图像与深度图不匹配，无法选择桌面空位")
        lab = cv2.cvtColor(color, cv2.COLOR_BGR2LAB).astype(np.float32)
        corner = max(20, min(70, min(width, height) // 8))
        background = np.concatenate([
            lab[10:corner, 10:corner].reshape(-1, 3),
            lab[10:corner, width-corner:width-10].reshape(-1, 3),
            lab[height-corner:height-10, 10:corner].reshape(-1, 3)])
        table_color = np.median(background, axis=0)
        color_distance = np.linalg.norm(lab - table_color, axis=2)
        table_mask = (color_distance < 25).astype(np.uint8)
        table_mask[:margin] = 0
        table_mask[-margin:] = 0
        table_mask[:, :margin] = 0
        table_mask[:, -margin:] = 0
        table_mask[max(0, y - margin):min(height, y + bh + margin),
                   max(0, x - margin):min(width, x + bw + margin)] = 0
        if near_bbox is not None:
            table_mask[~neighborhood] = 0
            table_mask[max(0, ny - near_margin):min(height, ny + nh + near_margin),
                       max(0, nx - near_margin):min(width, nx + nw + near_margin)] = 0
        clearance = cv2.distanceTransform(table_mask, cv2.DIST_L2, 5)
        _, radius, _, (u, v) = cv2.minMaxLoc(clearance)
        depth_source = "empty_table_plane_rgb_clearance"
    if radius < required_clearance:
        raise ValueError("画面中没有足够空的桌面区域，未执行抓取或放置")
    ray = np.array([(u - intr["ppx"]) / intr["fx"],
                    (v - intr["ppy"]) / intr["fy"], 1.0])
    ray_base = transform[:3, :3] @ ray
    distance = (table_z - transform[2, 3]) / ray_base[2]
    if not np.isfinite(distance) or distance <= 0:
        raise ValueError("桌面空位无法投影到桌面高度")
    camera_point = ray * distance
    point_base = transform[:3, :3] @ camera_point + transform[:3, 3]
    point_base[2] = table_z
    box_radius = min(20, int(radius))
    target = {"observation_dir": str(source), "target_label": "桌面空白处",
              "detected_label": "深度图桌面空白区域",
              "bbox_xywh": [u - box_radius, v - box_radius,
                            box_radius * 2, box_radius * 2],
              "provider": "local_rgbd_table_clearance"}
    preview = cv2.imread(str(source / "rgb.png"), cv2.IMREAD_COLOR)
    cv2.circle(preview, (u, v), int(radius), (0, 255, 255), 2)
    cv2.drawMarker(preview, (u, v), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
    preview_path = source / f"empty_table_place_{time.time_ns()}.png"
    if not cv2.imwrite(str(preview_path), preview):
        raise RuntimeError("无法保存桌面空白放置点预览")
    target["bbox_visualization_path"] = str(preview_path)
    print(f"BBOX_VIS_PATH={preview_path}", flush=True)
    geometry = {"target_pixel": [u, v], "target_depth_m": None,
                "target_point_camera_m": camera_point.tolist(),
                "target_point_base_m": point_base.tolist(),
                "depth_source": depth_source,
                "table_height_base_m": table_z, "clearance_pixels": float(radius),
                "near_bbox_xywh": list(near_bbox) if near_bbox is not None else None}
    return target, geometry


def _target_on_base_plane(target, z_base=0.06):
    """Project a target box center onto a fixed base-frame horizontal plane."""
    source = Path(target["observation_dir"])
    metadata = json.loads((source / "observation.json").read_text(encoding="utf-8"))
    x, y, width, height = target["bbox_xywh"]
    u, v = int(x + width / 2), int(y + height / 2)
    intr = metadata["intrinsics"]
    ray_camera = np.array([(u - intr["ppx"]) / intr["fx"],
                           (v - intr["ppy"]) / intr["fy"], 1.0])
    transform = _camera_transform_base()
    ray_base = transform[:3, :3] @ ray_camera
    if abs(ray_base[2]) < 1e-9:
        raise ValueError("相机射线与 base 水平面平行，无法计算推拉目标位置")
    distance = (z_base - transform[2, 3]) / ray_base[2]
    if not np.isfinite(distance) or distance <= 0:
        raise ValueError("目标像素无法投影到 base z=0 平面")
    point_base = transform[:3, 3] + distance * ray_base
    point_base[2] = z_base
    return {"target_pixel": [u, v], "target_point_base_m": point_base.tolist(),
            "contact_z_base_m": z_base, "position_source": "camera_ray_base_plane"}


def _execute_place_target(target, geometry, pick_result, release_height,
                          gripper_open, speed_fraction):
    """Place at a destination already measured in base before any camera motion."""
    if not 0.01 <= release_height <= 0.20:
        raise ValueError("release_height 必须在 0.01–0.20 m")
    pick_path, _, lift = _read_pick_result(pick_result)
    point_base = np.asarray(geometry["target_point_base_m"], dtype=float)
    release_xyz = point_base + np.array([0.0, 0.0, release_height])
    release_quat = Rotation.from_matrix(lift[:3, :3]).as_quat()
    plan = {"target": target, "pick_result": str(pick_path), **geometry,
            "release_height_m": release_height,
            "release_tcp_xyz_base": release_xyz.tolist(),
            "release_tcp_quat_xyzw_base": release_quat.tolist()}
    (pick_path.parent / "place_target_plan.json").write_text(
        json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    result = place(pick_result=pick_path, tcp_xyz_base=release_xyz,
                   tcp_quat_xyzw_base=release_quat, gripper_open=gripper_open,
                   speed_fraction=speed_fraction)
    return {"target": target, "placement_plan": plan, "place": result,
            "result_path": str(pick_path.parent / "place_result.json")}


def pick_and_place_target(*, pick_label, place_label, observation_dir=None,
                          gripper_open=0.12, speed_fraction=0.2,
                          release_height=0.08, review_model=None, grasp_review=True,
                          pick_bbox_2d=None, pick_bbox_source=None,
                          pick_outside_plate=False):
    """Compose the two named-target skills without asking the model for poses."""
    source = (Path(observation_dir).resolve(strict=True) if observation_dir
              else Path(observe()["observation_dir"]))
    suffix = str(time.time_ns())
    if pick_bbox_2d is None:
        pick_target_box = locate_target(observation_dir=source, target_label=pick_label,
                                        artifact_stem=f"pick_target_{suffix}",
                                        allow_initial_observation=observation_dir is not None)
    else:
        if (not isinstance(pick_bbox_2d, list) or len(pick_bbox_2d) != 4
                or any(isinstance(v, bool) or not isinstance(v, (int, float))
                       or not 0 <= v <= 1000 for v in pick_bbox_2d)
                or pick_bbox_2d[0] >= pick_bbox_2d[2]
                or pick_bbox_2d[1] >= pick_bbox_2d[3]):
            raise ValueError("清空清单的抓取框无效")
        if pick_bbox_source and source != Path(pick_bbox_source).resolve(strict=True):
            from .qwen_robot_client import _plate_inventory

            refreshed = _plate_inventory(source / "rgb.png", model=review_model,
                                         need_apple=pick_outside_plate)
            original_center = ((pick_bbox_2d[0] + pick_bbox_2d[2]) / 2,
                               (pick_bbox_2d[1] + pick_bbox_2d[3]) / 2)
            choices = []
            for item in ([refreshed["outside_apple"]] if pick_outside_plate
                         else refreshed["items"]):
                box = item["bbox_2d"]
                distance = math.hypot((box[0] + box[2]) / 2 - original_center[0],
                                      (box[1] + box[3]) / 2 - original_center[1])
                choices.append((distance, item))
            choices.sort(key=lambda pair: pair[0])
            if (not choices or choices[0][0] > 120
                    or len(choices) > 1 and choices[1][0] - choices[0][0] < 30):
                raise ValueError("新画面中无法唯一对应原抓取目标；未执行动作")
            pick_bbox_2d = choices[0][1]["bbox_2d"]
            pick_label = choices[0][1]["label"]
        import cv2
        meta = json.loads((source / "observation.json").read_text(encoding="utf-8"))
        width, height = meta["image_size"]
        x0 = round(pick_bbox_2d[0] * (width - 1) / 1000)
        y0 = round(pick_bbox_2d[1] * (height - 1) / 1000)
        x1 = round(pick_bbox_2d[2] * (width - 1) / 1000)
        y1 = round(pick_bbox_2d[3] * (height - 1) / 1000)
        if x1 - x0 < 8 or y1 - y0 < 8:
            raise ValueError("清空清单的抓取框过小")
        preview = cv2.imread(str(source / "rgb.png"), cv2.IMREAD_COLOR)
        if preview is None or preview.shape[:2] != (height, width):
            raise ValueError("清空清单的 RGB 图像无效")
        cv2.rectangle(preview, (x0, y0), (x1, y1), (0, 0, 255), 3)
        preview_path = source / f"pick_target_{suffix}_bbox.png"
        if not cv2.imwrite(str(preview_path), preview):
            raise RuntimeError("无法保存清空清单抓取框")
        print(f"BBOX_VIS_PATH={preview_path}", flush=True)
        pick_target_box = {"observation_dir": str(source), "target_label": pick_label,
                           "detected_label": pick_label,
                           "bbox_xywh": [x0, y0, x1 - x0, y1 - y0],
                           "bbox_visualization_path": str(preview_path),
                           "provider": "plate_inventory"}
    transform_path = source / "initial_camera_tf.json" if observation_dir else None
    if transform_path and transform_path.is_file():
        camera_transform_base = np.asarray(json.loads(transform_path.read_text()), dtype=float)
    elif transform_path:
        camera_transform_base = _camera_transform_base()
        transform_path.write_text(json.dumps(camera_transform_base.tolist()), encoding="utf-8")
    else:
        camera_transform_base = None
    if re.search(r"桌面空白|空白桌面|空桌面|empty (?:table|spot)", place_label, re.I):
        if camera_transform_base is None:
            camera_transform_base = _camera_transform_base()
        place_target_box, geometry = _empty_table_geometry(
            source, camera_transform_base, pick_target_box["bbox_xywh"])
    elif "附近" in place_label:
        nearby = locate_target(observation_dir=source,
                               target_label=place_label.replace("附近", "").strip(),
                               purpose="作为附近放置参照", artifact_stem=f"place_target_{suffix}",
                               allow_initial_observation=observation_dir is not None)
        if camera_transform_base is None:
            camera_transform_base = _camera_transform_base()
        place_target_box, geometry = _empty_table_geometry(
            source, camera_transform_base, pick_target_box["bbox_xywh"],
            near_bbox=nearby["bbox_xywh"])
        place_target_box["target_label"] = place_label
        place_target_box["near_target"] = nearby
    else:
        place_target_box = locate_target(observation_dir=source, target_label=place_label,
                                         purpose="放置到", artifact_stem=f"place_target_{suffix}",
                                         allow_initial_observation=observation_dir is not None)
        try:
            geometry = _place_geometry(place_target_box, camera_transform_base=camera_transform_base)
        except ValueError as exc:
            if str(exc) != "放置目标框内没有有效深度，无法计算三维放置点":
                raise
            if camera_transform_base is None:
                camera_transform_base = _camera_transform_base()
            geometry = None
    picked_result = pick(observation_dir=source, bbox_xywh=pick_target_box["bbox_xywh"],
                         gripper_open=gripper_open, speed_fraction=speed_fraction,
                         base_from_camera_json=transform_path,
                         reuse_initial_observation=observation_dir is not None,
                         review_model=review_model, grasp_review=grasp_review)
    picked = {"target": pick_target_box, "pick": picked_result}
    if picked_result["execution_status"] != "pick_complete":
        raise RuntimeError("抓取未完成，不能执行放置")
    if geometry is None:
        geometry = _place_geometry(place_target_box,
                                   fallback_pick_result=picked_result["result_path"],
                                   camera_transform_base=camera_transform_base)
    placed = _execute_place_target(place_target_box, geometry, picked_result["result_path"],
                                   release_height, gripper_open, speed_fraction)
    return {"pick": picked, "place": placed,
            "observation_dir": str(source)}


def _stack_cube_height(source, transform, base_top_z):
    """Estimate the common cube height from the dominant table plane."""
    meta = json.loads((source / "observation.json").read_text(encoding="utf-8"))
    depth = np.load(source / "depth_m.npy", allow_pickle=False)[::4, ::4]
    v, u = np.mgrid[0:depth.shape[0], 0:depth.shape[1]] * 4
    intr = meta["intrinsics"]
    valid = np.isfinite(depth) & (depth >= 0.15) & (depth <= 1.20)
    if not np.any(valid):
        raise ValueError("初始深度图没有有效点，无法估计方块高度")
    z = depth[valid]
    points = np.stack(((u[valid] - intr["ppx"]) * z / intr["fx"],
                       (v[valid] - intr["ppy"]) * z / intr["fy"], z), axis=1)
    base_z = (points @ transform[:3, :3].T + transform[:3, 3])[:, 2]
    # Only surfaces below the bottom cube can contribute to the table plane.
    base_z = base_z[np.isfinite(base_z) & (base_z < base_top_z - 0.01)]
    if len(base_z) < 20:
        raise ValueError("桌面有效深度不足，无法估计方块高度")
    bins = np.arange(np.floor(base_z.min() / .005) * .005,
                     np.ceil(base_z.max() / .005) * .005 + .01, .005)
    counts, edges = np.histogram(base_z, bins=bins)
    peak = int(np.argmax(counts))
    table_z = float(np.median(base_z[(base_z >= edges[peak]) &
                                     (base_z < edges[peak + 1])]))
    height = float(base_top_z - table_z)
    if not 0.01 <= height <= 0.15:
        raise ValueError(f"估计方块高度异常：{height:.3f} m")
    return height, table_z


def _return_home(speed_fraction):
    """Move to the measured home joint waypoint after a completed placement."""
    import rclpy
    import yaml
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

    workspace = Path(__file__).resolve().parents[3]
    waypoint = yaml.safe_load((workspace / "config" / "waypoints.yaml").read_text(
        encoding="utf-8"))["waypoints"]["home"]
    if waypoint["joint_names"] != JOINT_NAMES:
        raise ValueError("home 航点关节顺序与 UR5 不一致")
    target = [float(value) for value in waypoint["position_rad"]]
    if len(target) != len(JOINT_NAMES) or not all(math.isfinite(value) for value in target):
        raise ValueError("home 航点关节角无效")
    rclpy.init()
    client = Ur5MoveItClient("base", "tool0", "camera_color_optical_frame")
    try:
        client.wait_ready(require_motion=True)
        current = client.canonical_joint_positions()
        duration = max(2.0, max(abs(a - b) for a, b in zip(target, current)) / 0.5)
        trajectory = JointTrajectory()
        trajectory.joint_names = list(JOINT_NAMES)
        point = JointTrajectoryPoint()
        point.positions = target
        point.velocities = [0.0] * len(target)
        point.time_from_start.sec = int(duration)
        point.time_from_start.nanosec = int((duration - int(duration)) * 1e9)
        trajectory.points = [point]
        client.execute_trajectory(trajectory, speed_fraction)
        return {"waypoint": "home", "joint_positions_rad": target,
                "execution_status": "home_complete"}
    finally:
        client.close()
        rclpy.shutdown()


def stack_target(*, pick_label, base_label, layer_index, observation_dir=None,
                 support_label=None,
                 gripper_open=0.12, speed_fraction=0.2, stack_gap=0.005):
    """Place one cube above the bottom cube, using the initial RGB-D frame."""
    if isinstance(layer_index, bool) or not isinstance(layer_index, int) or layer_index < 1:
        raise ValueError("layer_index 必须为正整数")
    if not math.isfinite(stack_gap) or not 0 <= stack_gap <= 0.03:
        raise ValueError("stack_gap 必须在 0–0.03 m")
    source = (Path(observation_dir).resolve(strict=True) if observation_dir
              else Path(observe()["observation_dir"]))
    suffix = str(time.time_ns())
    pick_box = locate_target(observation_dir=source, target_label=pick_label,
                             artifact_stem=f"pick_target_{suffix}",
                             allow_initial_observation=observation_dir is not None)
    support_label = support_label or base_label
    base_box = locate_target(observation_dir=source, target_label=support_label,
                             purpose="堆叠底座", artifact_stem=f"place_target_{suffix}",
                             allow_initial_observation=observation_dir is not None)
    transform_path = source / "initial_camera_tf.json"
    if transform_path.is_file():
        transform = np.asarray(json.loads(transform_path.read_text()), dtype=float)
    else:
        transform = _camera_transform_base()
        transform_path.write_text(json.dumps(transform.tolist()), encoding="utf-8")
    if transform.shape != (4, 4) or not np.all(np.isfinite(transform)):
        raise ValueError("初始相机变换无效")
    base_geometry = _place_geometry(base_box, camera_transform_base=transform)
    source_geometry = _place_geometry(pick_box, camera_transform_base=transform)
    anchor = np.asarray(base_geometry["target_point_base_m"], dtype=float)
    source_top_z = float(source_geometry["target_point_base_m"][2])
    height, table_z = _stack_cube_height(source, transform, source_top_z)
    picked_result = pick(observation_dir=source, bbox_xywh=pick_box["bbox_xywh"],
                         gripper_open=gripper_open, speed_fraction=speed_fraction,
                         base_from_camera_json=transform_path,
                         reuse_initial_observation=observation_dir is not None,
                         bbox_center_grasp=True)
    if picked_result["execution_status"] != "pick_complete":
        raise RuntimeError("抓取未完成，不能执行堆叠")
    _, report, _ = _read_pick_result(picked_result["result_path"])
    grasp_z = float(np.asarray(report["planned_poses_base"]["grasp_contact"])[2, 3])
    held_bottom_offset = height + grasp_z - source_top_z
    release_height = held_bottom_offset + stack_gap
    support_z = float(anchor[2])
    geometry = {**base_geometry,
                "target_point_base_m": [float(anchor[0]), float(anchor[1]), support_z],
                "stack_base_label": base_label, "stack_support_label": support_label,
                "stack_layer_index": layer_index,
                "cube_height_m": height, "table_z_base_m": table_z,
                "source_top_z_base_m": source_top_z,
                "support_top_z_base_m": support_z,
                "held_bottom_offset_m": held_bottom_offset, "stack_gap_m": stack_gap}
    placed = _execute_place_target(base_box, geometry, picked_result["result_path"],
                                   release_height, gripper_open, speed_fraction)
    if placed["place"]["execution_status"] != "place_complete":
        raise RuntimeError("放置未完成，不能返回 home 或继续堆叠")
    home = _return_home(speed_fraction)
    return {"pick": {"target": pick_box, "pick": picked_result},
            "place": placed, "home": home, "observation_dir": str(source)}


def rotate(*, angle_deg, held_result, speed_fraction=0.2):
    """Move only wrist_3_joint by a relative angle; leave the gripper closed."""
    angle = float(angle_deg)
    if not math.isfinite(angle) or not 0 < abs(angle) <= 180:
        raise ValueError("旋转角度必须为非零且绝对值不超过 180 度")
    if not 0 < speed_fraction <= 1.0:
        raise ValueError("速度比例必须在 (0, 1.0] 范围")
    source = Path(held_result).resolve(strict=True)
    held = json.loads(source.read_text(encoding="utf-8"))
    if held.get("stage") not in {"pick", "grasp"} or held.get("execution_status") not in {
        "pick_complete", "grasp_complete"
    }:
        raise ValueError("rotate 需要已完成抓取或已夹紧未抬升的记录")
    report_path = source.parent / "rotate_result.json"
    if report_path.exists():
        report_path = source.parent / f"rotate_{int(time.time() * 1_000_000)}.json"
    report = {"skill": "rotate", "held_result": str(source),
              "joint": "wrist_3_joint", "angle_deg": angle,
              "speed_fraction": speed_fraction, "execution_status": "not_started",
              "created_at_unix": time.time()}

    def record(status):
        report["execution_status"] = status
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    record("not_started")
    import rclpy
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

    rclpy.init()
    client = Ur5MoveItClient("base", "tool0", "camera_color_optical_frame")
    try:
        client.wait_ready(require_motion=True)
        start = client.canonical_joint_positions()
        index = JOINT_NAMES.index("wrist_3_joint")
        target = start.copy()
        target[index] += math.radians(angle)
        if abs(target[index]) > 2 * math.pi:
            raise ValueError("目标 wrist_3_joint 超出 ±2π 范围")
        trajectory = JointTrajectory()
        trajectory.joint_names = list(JOINT_NAMES)
        waypoint = JointTrajectoryPoint()
        waypoint.positions = target
        trajectory.points = [waypoint]
        client._retime(trajectory, start)
        report["joint_start_rad"] = start[index]
        report["joint_target_rad"] = target[index]
        record("planned")
        client.execute_trajectory(trajectory, speed_fraction)
        record("rotate_complete")
        return {"result_path": str(report_path), **report}
    except Exception as exc:
        record(f"error:{type(exc).__name__}:{exc}")
        raise
    finally:
        client.close()
        rclpy.shutdown()


def rotate_target(*, target_label, angle_deg, gripper_open=0.12, speed_fraction=0.2,
                  review_model=None, grasp_review=True):
    """Grasp a table target without lifting, then rotate only wrist_3_joint."""
    angle = float(angle_deg)
    if not math.isfinite(angle) or not 0 < abs(angle) <= 180:
        raise ValueError("旋转角度必须为非零且绝对值不超过 180 度")
    if not 0 < speed_fraction <= 1.0:
        raise ValueError("速度比例必须在 (0, 1.0] 范围")
    observation = observe()
    target = locate_target(observation_dir=observation["observation_dir"],
                           target_label=target_label)
    grasp = pick(observation_dir=target["observation_dir"], bbox_xywh=target["bbox_xywh"],
                 gripper_open=gripper_open, speed_fraction=speed_fraction, lift=False,
                 review_model=review_model, grasp_review=grasp_review)
    if grasp["execution_status"] != "grasp_complete":
        raise RuntimeError("夹紧未完成，不能旋转")
    rotation = rotate(angle_deg=angle_deg, held_result=grasp["result_path"],
                      speed_fraction=speed_fraction)
    _release_table_grasp(gripper_open=gripper_open, speed_fraction=speed_fraction)
    return {"target": target, "grasp": grasp, "rotation": rotation,
            "released_after_rotation": True}


def _release_table_grasp(*, gripper_open, speed_fraction):
    """Open after an in-place rotation, then retreat before the home move."""
    import rclpy
    from rclpy.duration import Duration
    from rclpy.time import Time

    rclpy.init()
    client = Ur5MoveItClient("base", "tool0", "camera_color_optical_frame")
    try:
        client.wait_ready(require_motion=True)
        tcp_tf = client.lookup("gripper_tcp")
        mount_tf = client.tf_buffer.lookup_transform(
            "tool0", "gripper_tcp", Time(), timeout=Duration(seconds=1.0)).transform
        base_tcp = np.eye(4)
        base_tcp[:3, :3] = Rotation.from_quat([
            tcp_tf.rotation.x, tcp_tf.rotation.y,
            tcp_tf.rotation.z, tcp_tf.rotation.w]).as_matrix()
        base_tcp[:3, 3] = [tcp_tf.translation.x, tcp_tf.translation.y, tcp_tf.translation.z]
        tool_tcp = np.eye(4)
        tool_tcp[:3, :3] = Rotation.from_quat([
            mount_tf.rotation.x, mount_tf.rotation.y,
            mount_tf.rotation.z, mount_tf.rotation.w]).as_matrix()
        tool_tcp[:3, 3] = [mount_tf.translation.x,
                           mount_tf.translation.y, mount_tf.translation.z]
        retreat = base_tcp.copy()
        retreat[2, 3] += .12
        retreat_tool = retreat @ np.linalg.inv(tool_tcp)
        client.plan_cartesian_poses([retreat_tool])
        client.command_gripper(gripper_open, .1, .2)
        client.execute_trajectory(client.plan_cartesian_poses([retreat_tool]), speed_fraction)
    finally:
        client.close()
        rclpy.shutdown()


def _downward_tcp_rotation_and_mount(client):
    """Return a downward TCP orientation and the tool0-from-TCP inverse TF."""
    from rclpy.duration import Duration
    from rclpy.time import Time

    client.spin_until(lambda: client.tf_buffer.can_transform("tool0", "gripper_tcp", Time()),
                      8.0, "缺少 TF：tool0 -> gripper_tcp")
    mount_tf = client.tf_buffer.lookup_transform(
        "tool0", "gripper_tcp", Time(), timeout=Duration(seconds=1.0)).transform
    mount = np.eye(4)
    mount[:3, :3] = Rotation.from_quat([
        mount_tf.rotation.x, mount_tf.rotation.y,
        mount_tf.rotation.z, mount_tf.rotation.w]).as_matrix()
    mount[:3, 3] = [mount_tf.translation.x, mount_tf.translation.y,
                    mount_tf.translation.z]
    current_tf = client.lookup("gripper_tcp")
    current_rotation = Rotation.from_quat([
        current_tf.rotation.x, current_tf.rotation.y,
        current_tf.rotation.z, current_tf.rotation.w]).as_matrix()
    x_axis = current_rotation[:2, 0]
    norm = np.linalg.norm(x_axis)
    x_axis = np.array([x_axis[0] / norm, x_axis[1] / norm, 0.0]) if norm > 0.15 else np.array([1.0, 0.0, 0.0])
    z_axis = np.array([0.0, 0.0, -1.0])
    rotation = np.column_stack((x_axis, np.cross(z_axis, x_axis), z_axis))
    return rotation, np.linalg.inv(mount)


def press_target(*, target_label, press_depth=0.005, approach_height=0.08,
                 speed_fraction=0.2):
    """Close the gripper and press a visual target along base -Z with Cartesian motion."""
    if not 0.001 <= press_depth <= 0.03:
        raise ValueError("按压深度必须在 0.001–0.03 m")
    if not 0.02 <= approach_height <= 0.20:
        raise ValueError("接近高度必须在 0.02–0.20 m")
    if not 0 < speed_fraction <= 1.0:
        raise ValueError("速度比例必须在 (0, 1.0] 范围")
    observation = observe()
    target = locate_target(observation_dir=observation["observation_dir"],
                           target_label=target_label, purpose="按压")
    geometry = _place_geometry(target)
    point = np.asarray(geometry["target_point_base_m"], dtype=float)
    report_path = Path(target["observation_dir"]) / "press_result.json"
    report = {"skill": "press_target", "target": target, **geometry,
              "press_depth_m": press_depth, "approach_height_m": approach_height,
              "speed_fraction": speed_fraction, "gripper_closed_for_press": False,
              "execution_status": "not_started", "created_at_unix": time.time()}

    def record(status):
        report["execution_status"] = status
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    record("not_started")
    import rclpy
    rclpy.init()
    client = Ur5MoveItClient("base", "tool0", "camera_color_optical_frame")
    try:
        client.wait_ready(require_motion=True)
        rotation, tcp_from_tool = _downward_tcp_rotation_and_mount(client)
        touch = np.eye(4)
        touch[:3, :3] = rotation
        touch[:3, 3] = point
        approach = touch.copy()
        approach[2, 3] += approach_height
        pressed = touch.copy()
        pressed[2, 3] -= press_depth
        waypoints = [pose @ tcp_from_tool for pose in (approach, touch, pressed, approach)]
        report["approach_tcp_base"] = approach.tolist()
        report["touch_tcp_base"] = touch.tolist()
        report["pressed_tcp_base"] = pressed.tolist()
        client.plan_cartesian_poses(waypoints)
        record("planned")
        client.command_gripper(0.0, 0.1, 0.2)
        report["gripper_closed_for_press"] = True
        record("gripper_closed")
        for name, waypoint in zip(("approach_reached", "touch_reached", "press_reached", "retreat_reached"),
                                  waypoints):
            client.execute_trajectory(client.plan_cartesian_poses([waypoint]), speed_fraction)
            record(name)
        record("press_complete")
        return {"result_path": str(report_path), **report}
    except Exception as exc:
        record(f"error:{type(exc).__name__}:{exc}")
        raise
    finally:
        client.close()
        rclpy.shutdown()


def _move_radial_target(*, action, target_label, travel_distance,
                        contact_offset, lead_distance, approach_height,
                        speed_fraction):
    """Execute a closed-gripper horizontal stroke toward or away from base."""
    if action not in {"push", "pull"}:
        raise ValueError("未知推拉动作")
    if not 0.005 <= travel_distance <= 0.15:
        raise ValueError("推拉行程必须在 0.005–0.15 m")
    if not 0.0 <= contact_offset <= 0.10:
        raise ValueError("接触偏移必须在 0–0.10 m")
    if not 0.01 <= lead_distance <= 0.12:
        raise ValueError("接触前距离必须在 0.01–0.12 m")
    if not 0.02 <= approach_height <= 0.20:
        raise ValueError("接近高度必须在 0.02–0.20 m")
    if not 0 < speed_fraction <= 1.0:
        raise ValueError("速度比例必须在 (0, 1.0] 范围")
    observation = observe()
    target = locate_target(observation_dir=observation["observation_dir"],
                           target_label=target_label, purpose="推动" if action == "push" else "拉动")
    geometry = _target_on_base_plane(target)
    point = np.asarray(geometry["target_point_base_m"], dtype=float)
    radius = float(np.linalg.norm(point[:2]))
    if radius < 0.05:
        raise ValueError("目标过于接近 base 原点，无法定义水平推拉方向")
    radial = np.array([point[0] / radius, point[1] / radius, 0.0])
    direction = radial if action == "push" else -radial
    contact_xyz = point - direction * contact_offset
    precontact_xyz = contact_xyz - direction * lead_distance
    end_xyz = contact_xyz + direction * travel_distance
    report_path = Path(target["observation_dir"]) / f"{action}_result.json"
    report = {"skill": f"{action}_target", "target": target, **geometry,
              "direction_base": direction.tolist(),
              "travel_distance_m": travel_distance, "contact_offset_m": contact_offset,
              "lead_distance_m": lead_distance, "approach_height_m": approach_height,
              "speed_fraction": speed_fraction, "gripper_closed_for_motion": False,
              "execution_status": "not_started", "created_at_unix": time.time()}

    def record(status):
        report["execution_status"] = status
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    record("not_started")
    import rclpy

    rclpy.init()
    client = Ur5MoveItClient("base", "tool0", "camera_color_optical_frame")
    try:
        client.wait_ready(require_motion=True)
        rotation, tcp_from_tool = _downward_tcp_rotation_and_mount(client)

        def tcp_pose(xyz):
            pose = np.eye(4)
            pose[:3, :3] = rotation
            pose[:3, 3] = xyz
            return pose

        hover_xyz = precontact_xyz + np.array([0.0, 0.0, approach_height])
        retreat_xyz = end_xyz + np.array([0.0, 0.0, approach_height])
        tcp_poses = [tcp_pose(xyz) for xyz in (
            hover_xyz, precontact_xyz, contact_xyz, end_xyz, retreat_xyz)]
        tool_poses = [pose @ tcp_from_tool for pose in tcp_poses]
        report["planned_tcp_poses_base"] = {
            name: pose.tolist() for name, pose in zip(
                ("hover", "precontact", "contact", "end", "retreat"), tcp_poses)}
        client.plan_cartesian_poses(tool_poses)
        record("planned")
        client.command_gripper(0.0, 0.1, 0.2)
        report["gripper_closed_for_motion"] = True
        record("gripper_closed")
        for name, waypoint in zip(("hover_reached", "precontact_reached",
                                   "contact_reached", "stroke_reached", "retreat_reached"),
                                  tool_poses):
            client.execute_trajectory(client.plan_cartesian_poses([waypoint]), speed_fraction)
            record(name)
        record(f"{action}_complete")
        return {"result_path": str(report_path), **report}
    except Exception as exc:
        record(f"error:{type(exc).__name__}:{exc}")
        raise
    finally:
        client.close()
        rclpy.shutdown()


def push_target(*, target_label, travel_distance=0.05, contact_offset=0.03,
                lead_distance=0.04, approach_height=0.08, speed_fraction=0.2):
    """Push horizontally away from the base origin."""
    return _move_radial_target(action="push", target_label=target_label,
                               travel_distance=travel_distance, contact_offset=contact_offset,
                               lead_distance=lead_distance, approach_height=approach_height,
                               speed_fraction=speed_fraction)


def pull_target(*, target_label, travel_distance=0.05, contact_offset=0.03,
                lead_distance=0.04, approach_height=0.08, speed_fraction=0.2):
    """Pull horizontally toward the base origin using far-side contact."""
    return _move_radial_target(action="pull", target_label=target_label,
                               travel_distance=travel_distance, contact_offset=contact_offset,
                               lead_distance=lead_distance, approach_height=approach_height,
                               speed_fraction=speed_fraction)


def _pose(xyz, quat):
    xyz, quat = np.asarray(xyz, dtype=float), np.asarray(quat, dtype=float)
    if xyz.shape != (3,) or quat.shape != (4,) or not np.all(np.isfinite(xyz)) or not np.all(np.isfinite(quat)):
        raise ValueError("TCP 位姿必须是有限的 xyz(3) 和 xyzw(4)")
    if not np.isclose(np.linalg.norm(quat), 1, atol=0.02):
        raise ValueError("TCP 四元数必须为单位四元数")
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_quat(quat / np.linalg.norm(quat)).as_matrix()
    pose[:3, 3] = xyz
    return pose


def _read_pick_result(path):
    path = Path(path).resolve(strict=True)
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("stage") != "pick" or report.get("execution_status") != "pick_complete":
        raise ValueError("place 要求已完成的 pick 运行记录")
    lift = np.asarray(report["planned_poses_base"]["lift_contact"], dtype=float)
    if lift.shape != (4, 4) or not np.all(np.isfinite(lift)):
        raise ValueError("pick 抬升位姿无效")
    return path, report, lift


def place(*, pick_result, tcp_xyz_base, tcp_quat_xyzw_base, approach_height=0.12,
          retreat_height=0.12, gripper_open=0.12, speed_fraction=0.2,
          base_frame="base", tool_frame="tool0",
          tcp_frame="gripper_tcp", output_dir=None):
    """Plan and execute one complete Cartesian place for a held object."""
    if not 0.02 <= approach_height <= 0.25 or not 0.02 <= retreat_height <= 0.25:
        raise ValueError("接近和撤离高度必须在 0.02–0.25 m")
    if not 0 < gripper_open <= 0.142 or not 0 < speed_fraction <= 1.0:
        raise ValueError("夹爪开口或速度比例超出范围")
    pick_path, _, lift = _read_pick_result(pick_result)
    release = _pose(tcp_xyz_base, tcp_quat_xyzw_base)
    approach = release.copy()
    approach[2, 3] += approach_height
    retreat = release.copy()
    retreat[2, 3] += retreat_height
    out_root = Path(output_dir) if output_dir else pick_path.parent
    out_root.mkdir(parents=True, exist_ok=True)
    if (out_root / "place_result.json").exists():
        raise FileExistsError("这次 pick 已有 place 记录")
    report_path = out_root / "place_result.json"
    if report_path.exists():
        raise FileExistsError(f"本次 pick 已有 place 记录：{report_path}")
    report = {"skill": "place", "pick_result": str(pick_path),
              "execution_status": "not_started", "base_frame": base_frame,
              "tcp_frame": tcp_frame, "release_tcp_base": release.tolist(),
              "approach_tcp_base": approach.tolist(), "retreat_tcp_base": retreat.tolist(),
              "speed_fraction": speed_fraction, "gripper_open": gripper_open,
              "created_at_unix": time.time()}

    def record(status):
        report["execution_status"] = status
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    record("not_started")

    import rclpy
    from rclpy.duration import Duration
    from rclpy.time import Time

    rclpy.init()
    client = Ur5MoveItClient(base_frame, tool_frame, "camera_color_optical_frame")
    try:
        client.wait_ready(require_motion=True)
        client.spin_until(lambda: client.tf_buffer.can_transform(tool_frame, tcp_frame, Time()),
                          8.0, f"缺少 TF：{tool_frame} -> {tcp_frame}")
        mount_tf = client.tf_buffer.lookup_transform(tool_frame, tcp_frame, Time(),
                                                      timeout=Duration(seconds=1.0)).transform
        mount = np.eye(4)
        mount[:3, :3] = Rotation.from_quat([mount_tf.rotation.x, mount_tf.rotation.y,
                                            mount_tf.rotation.z, mount_tf.rotation.w]).as_matrix()
        mount[:3, 3] = [mount_tf.translation.x, mount_tf.translation.y, mount_tf.translation.z]
        current_tf = client.lookup(tcp_frame)
        current = np.array([current_tf.translation.x, current_tf.translation.y,
                            current_tf.translation.z])
        if np.linalg.norm(current - lift[:3, 3]) > 0.05:
            import yaml
            waypoint_path = Path(__file__).resolve().parents[3] / "config" / "waypoints.yaml"
            home_target = yaml.safe_load(waypoint_path.read_text(encoding="utf-8"))["waypoints"]["home"]["position_rad"]
            at_home = max(abs(a - b) for a, b in zip(client.canonical_joint_positions(), home_target)) < .10
            if not at_home:
                raise RuntimeError("当前 TCP 不在 pick 抬升终点，关节也不在 home；未发送放置运动")
            report["start_pose_source"] = "home_after_verified_pick"
        else:
            report["start_pose_source"] = "pick_lift"
        tcp_from_tool = np.linalg.inv(mount)
        approach_tool, release_tool, retreat_tool = [p @ tcp_from_tool for p in (approach, release, retreat)]
        client.plan_cartesian_poses([approach_tool, release_tool, retreat_tool])
        record("planned")
        client.execute_trajectory(client.plan_cartesian_poses([approach_tool]), speed_fraction)
        record("approach_reached")
        client.execute_trajectory(client.plan_cartesian_poses([release_tool]), speed_fraction)
        record("release_reached")
        client.command_gripper(gripper_open, 0.1, 0.2)
        record("gripper_opened")
        client.execute_trajectory(client.plan_cartesian_poses([retreat_tool]), speed_fraction)
        record("place_complete")
        return report
    except Exception as exc:
        record(f"error:{type(exc).__name__}:{exc}")
        raise
    finally:
        client.close()
        rclpy.shutdown()


def call_tool(name: str, arguments: dict):
    """Dispatch an LLM tool call after a host application has approved it."""
    if not isinstance(arguments, dict):
        raise ValueError("工具参数必须是 JSON object")
    functions = {"observe": observe, "locate_target": locate_target,
                 "pick_target": pick_target, "place_target": place_target,
                 "pick_and_place_target": pick_and_place_target,
                 "stack_target": stack_target,
                 "rotate": rotate, "rotate_target": rotate_target,
                 "press_target": press_target,
                 "push": push_target, "pull": pull_target,
                 "pick": pick, "place": place}
    if name not in functions:
        raise ValueError(f"未知工具：{name}")
    allowed = {"observe": {"output_dir"},
               "locate_target": {"observation_dir", "target_label"},
               "pick_target": {"target_label", "gripper_open", "gripper_close",
                               "approach_distance", "probe_distance", "grasp_clearance",
                               "lift_height", "speed_fraction", "review_model", "grasp_review"},
               "place_target": {"target_label", "pick_result", "release_height",
                                "gripper_open", "speed_fraction"},
               "pick_and_place_target": {"pick_label", "place_label", "observation_dir",
                                         "gripper_open", "speed_fraction", "release_height",
                                         "review_model", "grasp_review", "pick_bbox_2d",
                                         "pick_bbox_source", "pick_outside_plate"},
               "stack_target": {"pick_label", "base_label", "layer_index", "observation_dir",
                                "support_label",
                                "gripper_open", "speed_fraction", "stack_gap"},
               "rotate": {"angle_deg", "held_result", "speed_fraction"},
               "rotate_target": {"target_label", "angle_deg", "gripper_open", "speed_fraction",
                                 "review_model", "grasp_review"},
               "press_target": {"target_label", "press_depth", "approach_height", "speed_fraction"},
               "push": {"target_label", "travel_distance", "contact_offset",
                               "lead_distance", "approach_height", "speed_fraction"},
               "pull": {"target_label", "travel_distance", "contact_offset",
                               "lead_distance", "approach_height", "speed_fraction"},
               "pick": {"observation_dir", "bbox_xywh", "gripper_open", "gripper_close", "approach_distance",
                        "probe_distance", "grasp_clearance", "lift_height", "speed_fraction",
                        "output_dir", "lift", "review_model", "bbox_center_grasp", "grasp_review"},
               "place": {"pick_result", "tcp_xyz_base", "tcp_quat_xyzw_base",
                         "approach_height", "retreat_height", "gripper_open",
                         "speed_fraction", "output_dir"}}
    unknown = set(arguments) - allowed[name]
    if unknown:
        raise ValueError(f"未知参数：{sorted(unknown)}")
    return functions[name](**arguments)


AI_MOTION_TOOLS = {"pick_target", "place_target", "pick_and_place_target",
                   "stack_target", "rotate", "rotate_target", "press_target",
                   "push", "pull"}


def _result_observation_dir(name, result):
    if name == "stack_target":
        return result["observation_dir"]
    if name == "pick_and_place_target":
        return result["observation_dir"]
    if name == "place_target":
        return result["target"]["observation_dir"]
    if name in {"pick_target", "rotate_target", "press_target", "push", "pull"}:
        return result["target"]["observation_dir"]
    return None


def _tool_execution_complete(name, result):
    if name == "pick_target":
        return result["pick"]["execution_status"] == "pick_complete"
    if name == "place_target":
        return result["place"]["execution_status"] == "place_complete"
    if name == "pick_and_place_target":
        return result["place"]["place"]["execution_status"] == "place_complete"
    if name == "stack_target":
        return result["home"]["execution_status"] == "home_complete"
    if name == "rotate_target":
        return result["rotation"]["execution_status"] == "rotate_complete"
    return result["execution_status"] == f"{name}_complete"


def execute_verified_tool(name: str, arguments: dict, *, model=None,
                          max_retries=1, verify_task=True):
    """Run one AI tool, return home, inspect a new image, retry visible failures."""
    if name not in AI_MOTION_TOOLS:
        return call_tool(name, arguments)
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
        raise ValueError("max_retries 必须为非负整数")
    if not isinstance(verify_task, bool):
        raise ValueError("verify_task 必须为布尔值")
    if verify_task:
        from .task_verification import assess_tool_completion

    attempts = []
    next_arguments = dict(arguments)
    for attempt in range(max_retries + 1):
        cancel_file = os.environ.get("WMW_ROBOT_CANCEL_FILE")
        if cancel_file and Path(cancel_file).exists():
            raise RuntimeError("AI 任务已取消")
        before_observation = None
        if name == "rotate":
            before_observation = observe(quiet=True)["observation_dir"]
        result = call_tool(name, next_arguments)
        before_observation = (_result_observation_dir(name, result) or
                              before_observation or next_arguments.get("observation_dir"))
        if verify_task and not before_observation:
            raise RuntimeError("工具未提供动作前图像，无法评估任务结果")
        home = result.get("home") if name == "stack_target" else _return_home(
            float(next_arguments.get("speed_fraction", .2)))
        if home.get("execution_status") != "home_complete":
            raise RuntimeError("未确认回到 home，不能评估或继续任务")
        result["home"] = home
        after = observe(quiet=True)
        result["post_home_observation_dir"] = after["observation_dir"]
        if not verify_task:
            result["verification_status"] = (
                "verification_skipped" if _tool_execution_complete(name, result)
                else "execution_incomplete")
            print(f"[任务结果评估] {name}: 已关闭；执行状态={result['verification_status']}；"
                  "已回 home 并采集下一帧", flush=True)
            return result
        print(f"VERIFICATION_VIS_PATH={after['rgb_path']}", flush=True)
        assessment = assess_tool_completion(
            name=name, arguments=next_arguments,
            before_rgb=str(Path(before_observation) / "rgb.png"),
            after_rgb=after["rgb_path"], model=model,
            output_dir=Path(after["observation_dir"]))
        print(f"[任务复核] {name} 第 {attempt + 1} 次："
              f"{assessment['success']}，{assessment['reason']}", flush=True)
        attempts.append({"attempt": attempt + 1,
                         "tool_result_path": (result.get("result_path") or
                                              result.get("place", {}).get("result_path") or
                                              result.get("pick", {}).get("result_path")),
                         "verification": assessment})
        result["verification"] = assessment
        result["verification_attempts"] = attempts
        if assessment["success"] is True:
            result["verification_status"] = "verified_complete"
            return result
        if assessment["success"] is None:
            result["verification_status"] = "inconclusive"
            return result
        if attempt < max_retries:
            print(f"[任务复核] 明确失败，使用新画面重试 {name}", flush=True)
            if name in {"stack_target", "pick_and_place_target"}:
                next_arguments["observation_dir"] = after["observation_dir"]
            if name == "place_target":
                intent_path = Path(next_arguments["pick_result"]).parent / "pick_intent.json"
                if not intent_path.is_file():
                    result["verification_status"] = "retry_unavailable_without_source_label"
                    return result
                source_label = json.loads(intent_path.read_text(encoding="utf-8"))["target_label"]
                reacquired = execute_verified_tool(
                    "pick_target", {"target_label": source_label,
                                    "speed_fraction": next_arguments.get("speed_fraction", .2),
                                    "gripper_open": next_arguments.get("gripper_open", .12),
                                    "review_model": model},
                    model=model, max_retries=max_retries)
                if reacquired.get("verification_status") != "verified_complete":
                    result["verification_status"] = "recovery_pick_failed"
                    result["recovery_pick"] = reacquired
                    return result
                next_arguments["pick_result"] = reacquired["pick"]["result_path"]
        else:
            result["verification_status"] = "failed_after_retry"
            return result
    raise AssertionError("不可达：工具重试循环未返回")
