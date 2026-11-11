"""Prompted SAM2 image segmentation helper.

This script is intentionally small because it is usually launched through a
separate conda environment from the main MuJoCo pipeline. It accepts one RGB
image plus a bbox/positive point prompt and writes a boolean mask as .npy.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import pathlib
import sys

import numpy as np
import torch
from PIL import Image


def _parse_csv_ints(text: str, count: int, name: str) -> tuple[int, ...]:
    values = [int(round(float(part.strip()))) for part in text.split(",") if part.strip()]
    if len(values) != count:
        raise ValueError(f"{name} must contain {count} comma-separated values, got {text!r}")
    return tuple(values)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SAM2 from a bbox/point prompt and save a binary mask.")
    parser.add_argument("--image", type=pathlib.Path, required=True)
    parser.add_argument("--bbox", type=str, required=True, help="x1,y1,x2,y2")
    parser.add_argument("--point", type=str, required=True, help="x,y positive point")
    parser.add_argument("--output-mask", type=pathlib.Path, required=True)
    parser.add_argument("--output-json", type=pathlib.Path, required=True)
    parser.add_argument("--repo", type=pathlib.Path, default=pathlib.Path("/home/user/Desktop/Grounded-SAM-2"))
    parser.add_argument("--checkpoint", type=pathlib.Path, default=pathlib.Path("/home/user/Desktop/Grounded-SAM-2/checkpoints/sam2.1_hiera_large.pt"))
    parser.add_argument("--config", type=str, default="sam2.1/sam2.1_hiera_l")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    repo = args.repo.expanduser().resolve()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    from hydra import initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    image = np.array(Image.open(args.image).convert("RGB"))
    h, w = image.shape[:2]

    x1, y1, x2, y2 = _parse_csv_ints(args.bbox, 4, "bbox")
    px, py = _parse_csv_ints(args.point, 2, "point")
    x1 = int(np.clip(min(x1, x2), 0, w - 1))
    x2 = int(np.clip(max(x1 + 1, x2), 1, w))
    y1 = int(np.clip(min(y1, y2), 0, h - 1))
    y2 = int(np.clip(max(y1 + 1, y2), 1, h))
    px = int(np.clip(px, x1, x2 - 1))
    py = int(np.clip(py, y1, y2 - 1))

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    GlobalHydra.instance().clear()
    config_dir = repo / "sam2" / "configs"
    with initialize_config_dir(config_dir=str(config_dir), version_base="1.1"):
        model = build_sam2(args.config, str(args.checkpoint.expanduser().resolve()), device=device)
    predictor = SAM2ImagePredictor(model)
    predictor.set_image(image)

    autocast_ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if device == "cuda"
        else contextlib.nullcontext()
    )
    with torch.inference_mode(), autocast_ctx:
        masks, scores, _ = predictor.predict(
            point_coords=np.array([[px, py]], dtype=np.float32),
            point_labels=np.array([1], dtype=np.int32),
            box=np.array([x1, y1, x2, y2], dtype=np.float32),
            multimask_output=True,
        )

    best_idx = int(np.argmax(scores))
    mask = masks[best_idx].astype(bool)
    box_mask = np.zeros((h, w), dtype=bool)
    box_mask[y1:y2, x1:x2] = True
    mask &= box_mask

    args.output_mask.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output_mask, mask)
    mask_png = args.output_mask.with_suffix(".png")
    Image.fromarray((mask.astype(np.uint8) * 255)).save(mask_png)

    payload = {
        "success": True,
        "image": str(args.image),
        "mask_path": str(args.output_mask),
        "mask_png": str(mask_png),
        "bbox": [x1, y1, x2, y2],
        "point": [px, py],
        "score": float(scores[best_idx]),
        "mask_pixels": int(mask.sum()),
        "device": device,
        "checkpoint": str(args.checkpoint),
        "config": args.config,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
