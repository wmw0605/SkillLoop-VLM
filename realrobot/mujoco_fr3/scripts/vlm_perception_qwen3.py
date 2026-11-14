"""DashScope task-object grounding with an explicit 0..1000 coordinate contract."""

from __future__ import annotations

import argparse
import json
import pathlib
import re
from typing import Any

from PIL import Image

from dashscope_client import chat_completion, image_data_url, model_name


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ground task-relevant objects with DashScope.")
    parser.add_argument("--image", type=pathlib.Path, required=True)
    parser.add_argument("--task", type=str, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--model", type=str, default="")
    parser.add_argument("--max-new-tokens", type=int, default=768)
    return parser.parse_args()


def _extract_json(text: str) -> Any:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        array_start = cleaned.find("[")
        array_end = cleaned.rfind("]")
        if array_start >= 0 and array_end > array_start:
            return json.loads(cleaned[array_start:array_end + 1])
        object_start = cleaned.find("{")
        object_end = cleaned.rfind("}")
        if object_start >= 0 and object_end > object_start:
            return json.loads(cleaned[object_start:object_end + 1])
        raise


def _normalized_to_pixel(value: Any, size: int) -> int:
    number = float(value)
    return int(round(max(0.0, min(1000.0, number)) * max(size - 1, 1) / 1000.0))


def _convert_bbox(value: Any, width: int, height: int) -> list[int] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    x1 = _normalized_to_pixel(value[0], width)
    y1 = _normalized_to_pixel(value[1], height)
    x2 = _normalized_to_pixel(value[2], width)
    y2 = _normalized_to_pixel(value[3], height)
    return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]


def _convert_point(value: Any, width: int, height: int) -> list[int] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    return [
        _normalized_to_pixel(value[0], width),
        _normalized_to_pixel(value[1], height),
    ]


def _prompt(task: str) -> str:
    return (
        "你是机器人视觉感知模型。根据图片和任务定位完成任务所需的全部物体。\n"
        f"任务：{task}\n"
        "必须包括：任务中的容器、容器内部的每个物体、以及任务明确点名的容器外物体。"
        "使用真实语义类别命名，例如盘子、苹果、柠檬、面包、罐头、刀、瓶子、纸盒；"
        "不要仅用颜色或几何形状代替可识别类别。每个物理实例只能输出一次。"
        "所有 bbox_2d 和 point_2d 坐标必须使用 0..1000 归一化坐标，"
        "与图片宽高无关。bbox_2d 格式为 [x1,y1,x2,y2]。"
        "只输出严格 JSON 对象，不要 Markdown 或解释："
        '{"targets":[{"label":"语义类别","bbox_2d":[x1,y1,x2,y2],"point_2d":[x,y]}]}'
    )


def main() -> None:
    args = _parse_args()
    image_path = args.image.expanduser().resolve()
    if not image_path.exists():
        raise FileNotFoundError(f"Image does not exist: {image_path}")

    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": _prompt(args.task)},
                {
                    "type": "image_url",
                    "image_url": {"url": image_data_url(image_path)},
                },
            ],
        }
    ]
    selected_model = model_name(args.model or None)
    raw_text = chat_completion(
        messages=messages,
        model=selected_model,
        max_tokens=args.max_new_tokens,
        json_object=True,
    )
    payload = _extract_json(raw_text)
    raw_targets = payload.get("targets", []) if isinstance(payload, dict) else payload
    if not isinstance(raw_targets, list):
        raise ValueError("Perception model output must be a JSON array or an object containing targets.")

    targets: list[dict[str, Any]] = []
    for item in raw_targets:
        if not isinstance(item, dict):
            continue
        bbox = _convert_bbox(item.get("bbox_2d"), width, height)
        point = _convert_point(item.get("point_2d"), width, height)
        if bbox is None and point is None:
            continue
        targets.append(
            {
                "label": str(item.get("label", "物体")).strip() or "物体",
                "bbox_2d": bbox,
                "point_2d": point,
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "image_path": str(image_path),
                "coordinate_space": "normalized_0_1000_converted_once_to_pixels",
                "image_size": [width, height],
                "provider": "dashscope_openai_compatible",
                "model": selected_model,
                "targets": targets,
                "raw_text": raw_text,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"targets": len(targets), "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
