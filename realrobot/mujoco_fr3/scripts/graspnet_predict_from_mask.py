"""Run GraspNet on an RGB-D frame restricted by a binary mask.

The integrated pipeline launches this helper as an external command so GraspNet
can live in a different Python environment if needed. The output is a compact
JSON grasp pose in OpenCV camera coordinates.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


ROOT = pathlib.Path(__file__).resolve().parents[1]
GRASPNET_DIR = ROOT / "franka-graspnet"


def _add_graspnet_paths() -> None:
    for sub in ["", "franka_graspnet", "graspnetAPI", "models", "dataset", "utils", "pointnet2"]:
        path = GRASPNET_DIR / sub if sub else GRASPNET_DIR
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict GraspNet grasps from masked RGB-D.")
    parser.add_argument("--rgb", type=pathlib.Path, required=True)
    parser.add_argument("--depth", type=pathlib.Path, required=True)
    parser.add_argument("--mask", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--checkpoint-path", type=pathlib.Path, required=True)
    parser.add_argument("--fx", type=float, required=True)
    parser.add_argument("--fy", type=float, required=True)
    parser.add_argument("--cx", type=float, required=True)
    parser.add_argument("--cy", type=float, required=True)
    parser.add_argument("--num-view", type=int, default=300)
    parser.add_argument("--num-point", type=int, default=20000)
    parser.add_argument("--voxel-size", type=float, default=0.01)
    parser.add_argument("--collision-thresh", type=float, default=0.01)
    parser.add_argument("--angle-threshold-deg", type=float, default=120.0)
    parser.add_argument("--output-top-k", type=int, default=8)
    parser.add_argument("--min-valid-depth-pixels", type=int, default=20)
    parser.add_argument("--target-label", type=str, default="object")
    parser.add_argument("--attempt", type=str, default="0")
    parser.add_argument("--label-output", type=pathlib.Path, default=None)
    parser.add_argument("--vis-output", type=pathlib.Path, default=None)
    return parser.parse_args()


def _write_failure(path: pathlib.Path, reason: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"success": False, "reason": reason}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _default_label_output(output_path: pathlib.Path) -> pathlib.Path:
    return output_path.with_name(f"{output_path.stem}_label.json")


def _default_vis_output(output_path: pathlib.Path) -> pathlib.Path:
    return output_path.with_name(f"{output_path.stem}_label.png")


def _project_point(point_cam: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> tuple[int, int] | None:
    z = float(point_cam[2])
    if z <= 1e-6:
        return None
    u = int(round(float(point_cam[0]) * fx / z + cx))
    v = int(round(float(point_cam[1]) * fy / z + cy))
    return u, v


def _line_if_visible(
    draw: ImageDraw.ImageDraw,
    p0: np.ndarray,
    p1: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    fill: tuple[int, int, int],
    width: int,
) -> None:
    uv0 = _project_point(p0, fx, fy, cx, cy)
    uv1 = _project_point(p1, fx, fy, cx, cy)
    if uv0 is not None and uv1 is not None:
        draw.line([uv0, uv1], fill=fill, width=width)


def _draw_projected_grasp_visualization(
    rgb: np.ndarray,
    mask: np.ndarray,
    best: object,
    args: argparse.Namespace,
    output_path: pathlib.Path,
) -> None:
    image = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    if mask.shape == image.shape[:2]:
        tint = np.array([30, 220, 90], dtype=np.uint8)
        image[mask] = (0.65 * image[mask] + 0.35 * tint).astype(np.uint8)

    pil = Image.fromarray(image)
    draw = ImageDraw.Draw(pil)

    center = np.asarray(best.translation, dtype=np.float64)
    rotation = np.asarray(best.rotation_matrix, dtype=np.float64)
    approach_axis = rotation[:, 0]
    opening_axis = rotation[:, 1]
    width = float(best.width)
    depth = max(float(best.depth), 0.025)

    left_tip = center + opening_axis * (width / 2.0)
    right_tip = center - opening_axis * (width / 2.0)
    left_base = left_tip - approach_axis * depth
    right_base = right_tip - approach_axis * depth
    palm_mid = 0.5 * (left_base + right_base)
    approach_end = center + approach_axis * 0.055

    # Shadow lines first, then bright gripper lines for readability.
    for color, line_width in [((0, 0, 0), 6), ((0, 225, 255), 3)]:
        _line_if_visible(draw, left_tip, right_tip, args.fx, args.fy, args.cx, args.cy, color, line_width)
        _line_if_visible(draw, left_tip, left_base, args.fx, args.fy, args.cx, args.cy, color, line_width)
        _line_if_visible(draw, right_tip, right_base, args.fx, args.fy, args.cx, args.cy, color, line_width)
        _line_if_visible(draw, left_base, right_base, args.fx, args.fy, args.cx, args.cy, color, line_width)

    _line_if_visible(draw, center, approach_end, args.fx, args.fy, args.cx, args.cy, (255, 80, 60), 4)

    center_uv = _project_point(center, args.fx, args.fy, args.cx, args.cy)
    if center_uv is not None:
        u, v = center_uv
        draw.ellipse([u - 5, v - 5, u + 5, v + 5], fill=(255, 240, 0), outline=(0, 0, 0), width=2)

    label = (
        f"{args.target_label} grasp #0  "
        f"score={float(best.score):.3f}  width={width:.3f}m"
    )
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    text_xy = (12, 12)
    bbox = draw.textbbox(text_xy, label, font=font)
    pad = 6
    draw.rectangle(
        [bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad],
        fill=(0, 0, 0),
        outline=(0, 225, 255),
        width=2,
    )
    draw.text(text_xy, label, fill=(255, 255, 255), font=font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pil.save(output_path)


def _draw_official_graspnet_visualization(
    cloud_o3d: object,
    best: object,
    output_path: pathlib.Path,
    width: int = 1280,
    height: int = 720,
) -> None:
    import open3d as o3d
    from graspnetAPI import GraspGroup

    selected_gg = GraspGroup(np.asarray(best.grasp_array, dtype=np.float64).reshape(1, -1))
    cloud_vis = o3d.geometry.PointCloud(cloud_o3d)
    grippers = selected_gg.to_open3d_geometry_list()

    # Match the local GraspNet demos: flip camera Z so the Open3D view faces the grasp cleanly.
    t_flip = np.diag([1.0, 1.0, -1.0, 1.0])
    cloud_vis.transform(t_flip)
    for gripper in grippers:
        gripper.transform(t_flip)

    geometries = [cloud_vis, *grippers]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    vis = o3d.visualization.Visualizer()
    created = vis.create_window(width=width, height=height, visible=False)
    if not created:
        raise RuntimeError("Open3D could not create an offscreen visualization window")
    try:
        for geometry in geometries:
            vis.add_geometry(geometry)
        vis.poll_events()
        vis.update_renderer()
        ctr = vis.get_view_control()
        bbox = cloud_vis.get_axis_aligned_bounding_box()
        center = bbox.get_center()
        extent = max(float(np.linalg.norm(bbox.get_extent())), 1e-6)
        ctr.set_lookat(center)
        ctr.set_front([0.0, 0.0, -1.0])
        ctr.set_up([0.0, -1.0, 0.0])
        ctr.set_zoom(float(np.clip(0.45 / extent, 0.18, 0.85)))
        vis.poll_events()
        vis.update_renderer()
        vis.capture_screen_image(str(output_path), do_render=True)
    finally:
        vis.destroy_window()


def _draw_selected_grasp_visualization(
    rgb: np.ndarray,
    mask: np.ndarray,
    best: object,
    cloud_o3d: object,
    args: argparse.Namespace,
    output_path: pathlib.Path,
) -> str:
    try:
        _draw_official_graspnet_visualization(cloud_o3d, best, output_path)
        return "graspnetapi_open3d_to_open3d_geometry_list"
    except Exception as exc:
        _draw_projected_grasp_visualization(rgb, mask, best, args, output_path)
        return f"projected_fallback_after_official_visualization_failed:{type(exc).__name__}:{exc}"


def _grasp_to_payload(grasp: object, rank: int) -> dict[str, object]:
    score = float(grasp.score)
    width = float(grasp.width)
    height = float(grasp.height)
    depth = float(grasp.depth)
    object_id = int(round(float(grasp.object_id)))
    return {
        "rank": int(rank),
        "score": score,
        "width": width,
        "height": height,
        "depth": depth,
        "object_id": object_id,
        "grasp_array_format": [
            "score",
            "width",
            "height",
            "depth",
            "rotation_matrix_9",
            "translation_3",
            "object_id",
        ],
        "grasp_array": np.asarray(grasp.grasp_array, dtype=float).tolist(),
        "translation_cam": np.asarray(grasp.translation, dtype=float).tolist(),
        "rotation_matrix_cam": np.asarray(grasp.rotation_matrix, dtype=float).tolist(),
    }


def _selected_grasp_label(best: object, target_label: str, attempt: str, rank: int = 0) -> dict[str, object]:
    grasp_payload = _grasp_to_payload(best, rank)
    score = float(grasp_payload["score"])
    width = float(grasp_payload["width"])
    depth = float(grasp_payload["depth"])
    object_id = int(grasp_payload["object_id"])
    label_text = (
        f"{target_label}:grasp_rank_{int(rank):03d}:"
        f"score_{score:.4f}:width_{width:.4f}:depth_{depth:.4f}:object_{object_id}"
    )
    return {
        "label_text": label_text,
        "target_label": target_label,
        "attempt": str(attempt),
        "selected_rank": int(rank),
        "selection_policy": "highest_score_after_collision_nms_angle_filter",
        **grasp_payload,
    }


def main() -> None:
    args = _parse_args()
    rgb = np.array(Image.open(args.rgb).convert("RGB")).astype(np.float32) / 255.0
    depth = np.load(args.depth).astype(np.float32)
    mask = np.load(args.mask).astype(bool)

    if depth.shape != mask.shape:
        _write_failure(args.output, f"depth shape {depth.shape} does not match mask shape {mask.shape}")
        return
    valid = mask & (depth > 0.01) & (depth < 10.0)
    valid_count = int(valid.sum())
    if valid_count < args.min_valid_depth_pixels:
        _write_failure(args.output, f"masked valid depth pixels too few: {valid_count}")
        return
    if not torch.cuda.is_available():
        _write_failure(args.output, "GraspNet pointnet2 CUDA ops require a CUDA-enabled torch environment")
        return

    _add_graspnet_paths()
    from graspnet_infer import GraspNetInfer

    cfgs = argparse.Namespace(
        checkpoint_path=str(args.checkpoint_path.expanduser().resolve()),
        num_view=args.num_view,
        num_point=args.num_point,
        voxel_size=args.voxel_size,
        collision_thresh=args.collision_thresh,
        angle_threshold_deg=args.angle_threshold_deg,
    )
    graspnet = GraspNetInfer(cfgs)
    graspnet.top_k_grasps = max(1, int(args.output_top_k))
    end_points, cloud_o3d = graspnet.process_realsense_data(
        rgb,
        depth,
        args.fx,
        args.fy,
        args.cx,
        args.cy,
        workspace_mask=valid,
        plane_remove=False,
    )
    grasps = graspnet.predict_grasps(end_points, cloud_o3d, return_best=False)
    if len(grasps) == 0:
        _write_failure(args.output, "GraspNet returned no valid grasps")
        return

    best = grasps[0]
    candidate_grasps = [
        _grasp_to_payload(grasps[idx], idx)
        for idx in range(min(len(grasps), max(1, int(args.output_top_k))))
    ]
    payload = {
        "success": True,
        "score": float(best.score),
        "width": float(best.width),
        "height": float(best.height),
        "depth": float(best.depth),
        "translation_cam": np.asarray(best.translation, dtype=float).tolist(),
        "rotation_matrix_cam": np.asarray(best.rotation_matrix, dtype=float).tolist(),
        "object_id": int(round(float(best.object_id))),
        "mask_pixels": int(mask.sum()),
        "valid_depth_pixels": valid_count,
        "checkpoint_path": str(args.checkpoint_path),
        "candidate_count": len(candidate_grasps),
        "candidate_grasps": candidate_grasps,
    }
    selected_label = _selected_grasp_label(best, args.target_label, args.attempt)
    label_output = args.label_output or _default_label_output(args.output)
    vis_output = args.vis_output or _default_vis_output(args.output)
    visualization_method = _draw_selected_grasp_visualization(rgb, mask, best, cloud_o3d, args, vis_output)
    payload["selected_grasp"] = selected_label
    payload["selected_grasp_label_path"] = str(label_output)
    payload["selected_grasp_visualization_path"] = str(vis_output)
    payload["selected_grasp_visualization_method"] = visualization_method

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    label_output.parent.mkdir(parents=True, exist_ok=True)
    label_output.write_text(json.dumps(selected_label, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
