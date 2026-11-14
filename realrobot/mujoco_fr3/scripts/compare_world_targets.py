"""Compare perceived world targets against XML initial object positions.

This script loads the MuJoCo XML, extracts the initial world positions of the
known graspable objects, and compares them to the `world_point` entries saved
by the perception pipeline.

It is useful for checking whether the 2D->3D lifting is geometrically sound.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import mujoco
import numpy as np


DEFAULT_OBJECT_BODIES = ["target_cube", "tomato", "small_box", "blue_cube", "star"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare world targets to XML object poses")
    parser.add_argument("--xml", type=str, default=str(Path(__file__).resolve().parents[1] / "fr3_table_grasp.xml"))
    parser.add_argument("--world-targets", type=str, required=True)
    parser.add_argument("--bodies", nargs="*", default=DEFAULT_OBJECT_BODIES)
    parser.add_argument("--xy-only", action="store_true", help="Report only XY error")
    return parser.parse_args()


def _load_targets(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        raw = payload.get("targets", [])
    elif isinstance(payload, list):
        raw = payload
    else:
        raw = []
    return [item for item in raw if isinstance(item, dict)]


def _xml_body_positions(xml_path: str, body_names: Iterable[str]) -> dict[str, np.ndarray]:
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    poses: dict[str, np.ndarray] = {}
    for name in body_names:
        try:
            poses[name] = data.body(name).xpos.copy()
        except Exception:
            continue
    return poses


def _format_vec(v: np.ndarray) -> str:
    return "[" + ", ".join(f"{x:.4f}" for x in v.tolist()) + "]"


def _nearest_body(target_xyz: np.ndarray, body_poses: dict[str, np.ndarray]) -> tuple[str, np.ndarray, float]:
    best_name = ""
    best_pose = None
    best_dist = float("inf")
    for name, pose in body_poses.items():
        dist = float(np.linalg.norm(target_xyz - pose))
        if dist < best_dist:
            best_name = name
            best_pose = pose
            best_dist = dist
    assert best_pose is not None
    return best_name, best_pose, best_dist


def main() -> None:
    args = parse_args()
    targets = _load_targets(Path(args.world_targets))
    body_poses = _xml_body_positions(args.xml, args.bodies)

    if not body_poses:
        raise RuntimeError("No body poses were extracted from the XML")

    print("XML body poses:")
    for name, pose in body_poses.items():
        print(f"  {name:>12s}: {_format_vec(pose)}")

    print("\nTarget comparison:")
    header = "label | target_world | nearest_body | body_world | err_xy | err_xyz"
    print(header)
    print("-" * len(header))

    for item in targets:
        label = str(item.get("label", "unknown"))
        world_point = item.get("world_point")
        if not (isinstance(world_point, list) and len(world_point) == 3):
            continue
        target_xyz = np.asarray(world_point, dtype=np.float64)
        nearest_name, nearest_pose, dist = _nearest_body(target_xyz, body_poses)
        err = target_xyz - nearest_pose
        err_xy = float(np.linalg.norm(err[:2]))
        err_xyz = float(np.linalg.norm(err))
        if args.xy_only:
            print(f"{label} | {_format_vec(target_xyz)} | {nearest_name} | {_format_vec(nearest_pose)} | {err_xy:.4f}")
        else:
            print(
                f"{label} | {_format_vec(target_xyz)} | {nearest_name} | {_format_vec(nearest_pose)} | "
                f"{err_xy:.4f} | {err_xyz:.4f}"
            )


if __name__ == "__main__":
    main()
