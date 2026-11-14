"""Project XML object poses into a MuJoCo camera image.

This is a geometry sanity-check tool for validating whether the camera->world
and world->camera transforms are consistent.

It can:
  - render the current camera image from the XML scene,
  - project XML body positions into the camera image,
  - optionally overlay detection boxes/points for comparison.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont


DEFAULT_BODIES = ["target_cube", "tomato", "small_box", "blue_cube", "star"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Project XML object poses into a camera image")
    parser.add_argument("--xml", type=str, default=str(Path(__file__).resolve().parents[1] / "fr3_table_grasp.xml"))
    parser.add_argument("--camera", type=str, default="d435i_rgb")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--bodies", nargs="*", default=DEFAULT_BODIES)
    parser.add_argument("--detections", type=str, default="", help="Optional detections.json to overlay")
    parser.add_argument("--output", type=str, default="", help="Optional output image path")
    parser.add_argument("--no-render", action="store_true", help="Do not render the camera image; draw on black canvas")
    return parser.parse_args()


def _load_detections(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        raw = payload.get("targets", [])
    elif isinstance(payload, list):
        raw = payload
    else:
        raw = []
    return [item for item in raw if isinstance(item, dict)]


def _body_positions(model: mujoco.MjModel, data: mujoco.MjData, body_names: list[str]) -> dict[str, np.ndarray]:
    poses: dict[str, np.ndarray] = {}
    for name in body_names:
        try:
            poses[name] = data.body(name).xpos.copy().astype(np.float64)
        except Exception:
            continue
    return poses


def _cam_intrinsics(model: mujoco.MjModel, cam_name: str, width: int, height: int) -> tuple[float, float, float, float]:
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    fovy_rad = np.deg2rad(model.cam_fovy[cam_id])
    fy = height / (2.0 * np.tan(fovy_rad / 2.0))
    fx = fy
    cx = width / 2.0
    cy = height / 2.0
    return float(fx), float(fy), float(cx), float(cy)


def _world_to_pixel(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_name: str,
    width: int,
    height: int,
    world_point: np.ndarray,
) -> tuple[int, int, float] | None:
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    fx, fy, cx, cy = _cam_intrinsics(model, cam_name, width, height)

    # MuJoCo camera pose is in OpenGL convention. The existing pipeline uses
    # T_cv2gl = diag(1, -1, -1), so we invert that path here.
    r_gl_world = data.cam_xmat[cam_id].reshape(3, 3).copy()
    t_gl_world = data.cam_xpos[cam_id].copy()
    p_gl = r_gl_world.T @ (world_point - t_gl_world)

    # Convert OpenGL camera coordinates to OpenCV-like coordinates for pinhole projection.
    p_cv = np.array([p_gl[0], -p_gl[1], -p_gl[2]], dtype=np.float64)
    if p_cv[2] <= 1e-8:
        return None

    u = int(round(fx * (p_cv[0] / p_cv[2]) + cx))
    v = int(round(fy * (p_cv[1] / p_cv[2]) + cy))
    return u, v, float(p_cv[2])


def _get_font(size: int = 18):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for font_path in candidates:
        try:
            return ImageFont.truetype(font_path, size)
        except (OSError, IOError):
            continue
    return ImageFont.load_default()


def _draw_detection_overlay(draw: ImageDraw.ImageDraw, det: dict, color: tuple[int, int, int]) -> None:
    bbox = det.get("bbox_2d") or det.get("bbox")
    point = det.get("point_2d") or det.get("point")
    label = str(det.get("label", "det"))
    font = _get_font(16)

    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        draw.text((x1, max(0, y1 - 16)), f"det:{label}", fill=color, font=font)

    if isinstance(point, (list, tuple)) and len(point) == 2:
        px, py = [int(round(v)) for v in point]
        r = 4
        draw.ellipse([px - r, py - r, px + r, py + r], fill=color)


def main() -> None:
    args = parse_args()
    xml_path = Path(args.xml)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)

    if args.no_render:
        image = Image.new("RGB", (args.width, args.height), (20, 20, 20))
    else:
        renderer = mujoco.Renderer(model, args.height, args.width)
        renderer.update_scene(data, camera=args.camera)
        image = Image.fromarray(renderer.render().copy())
        renderer.close()

    draw = ImageDraw.Draw(image)
    font = _get_font(18)
    body_poses = _body_positions(model, data, args.bodies)

    colors = [
        (255, 99, 71),
        (255, 215, 0),
        (65, 105, 225),
        (60, 179, 113),
        (186, 85, 211),
        (255, 140, 0),
    ]

    print("XML projection:")
    for idx, (name, pos) in enumerate(body_poses.items()):
        proj = _world_to_pixel(model, data, args.camera, args.width, args.height, pos)
        if proj is None:
            print(f"  {name:>12s}: behind camera or invalid")
            continue
        u, v, depth = proj
        color = colors[idx % len(colors)]
        r = 6
        draw.ellipse([u - r, v - r, u + r, v + r], outline=color, width=2, fill=color)
        draw.text((u + 8, v - 10), f"xml:{name}", fill=color, font=font)
        print(f"  {name:>12s}: pixel=({u:4d}, {v:4d}) depth={depth:.3f} world={pos.tolist()}")

    if args.detections:
        dets = _load_detections(Path(args.detections))
        for idx, det in enumerate(dets):
            _draw_detection_overlay(draw, det, colors[(idx + 3) % len(colors)])

    output_path = Path(args.output) if args.output else xml_path.with_name(f"{args.camera}_xml_projection.png")
    image.save(output_path)
    print(f"saved: {output_path}")


if __name__ == "__main__":
    main()
