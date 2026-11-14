"""Capture RGB and depth images from the global D435i camera."""
from __future__ import annotations

import argparse
import pathlib

import mujoco
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_XML = ROOT / "fr3_table_grasp.xml"

WIDTH, HEIGHT = 640, 480
DEPTH_RANGE = (0.105, 10.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture RGB+depth from global D435i camera.")
    parser.add_argument("--xml", type=pathlib.Path, default=DEFAULT_XML)
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "captures",
                        help="Output directory for saved images.")
    parser.add_argument("--show", action="store_true", help="Display images with matplotlib.")
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(str(args.xml))
    data = mujoco.MjData(model)

    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    if key_id >= 0:
        mujoco.mj_resetDataKeyframe(model, data, key_id)
    mujoco.mj_forward(model, data)

    renderer = mujoco.Renderer(model, HEIGHT, WIDTH)

    # --- RGB ---
    renderer.update_scene(data, camera="d435i_global_rgb")
    rgb = renderer.render().copy()

    # --- Depth ---
    renderer.enable_depth_rendering()
    renderer.update_scene(data, camera="d435i_global_depth")
    depth = renderer.render().copy()
    renderer.disable_depth_rendering()

    depth = np.clip(depth, DEPTH_RANGE[0], DEPTH_RANGE[1])

    print(f"RGB  : {rgb.shape}, dtype={rgb.dtype}")
    print(f"Depth: {depth.shape}, range=[{depth.min():.3f}, {depth.max():.3f}] m")

    # Save
    out_dir = args.out.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    np.save(str(out_dir / "d435i_global_rgb.npy"), rgb)
    np.save(str(out_dir / "d435i_global_depth.npy"), depth)
    print(f"Saved to {out_dir}")

    if args.show:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        axes[0].imshow(rgb)
        axes[0].set_title("Global D435i RGB")
        axes[0].axis("off")
        im = axes[1].imshow(depth, cmap="turbo")
        axes[1].set_title("Global D435i Depth (m)")
        axes[1].axis("off")
        fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
        plt.tight_layout()
        preview_path = out_dir / "d435i_global_preview.png"
        plt.savefig(str(preview_path), dpi=120)
        print(f"Saved preview: {preview_path}")


if __name__ == "__main__":
    main()
