"""Image-only DashScope task evaluator for the UR5e grasp pipeline.

This script intentionally accepts only an image and task text. It must not be
given world coordinates, XML body poses, or robot plans.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
from typing import Any

from dashscope_client import chat_completion, image_data_url, model_name


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate task completion using DashScope.")
    parser.add_argument("--image", "--image-path", dest="image_path", type=pathlib.Path, required=True)
    parser.add_argument("--task", type=str, required=True)
    parser.add_argument("--output", "--output-json", dest="output_json", type=pathlib.Path, required=True)
    parser.add_argument("--model", type=str, default="")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    return parser.parse_args()


def _extract_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start < 0 or end <= start:
            return {
                "success": False,
                "reason": "模型没有输出可解析的 JSON。",
                "raw_text": text,
            }
        try:
            payload = json.loads(cleaned[start:end + 1])
        except json.JSONDecodeError:
            return {
                "success": False,
                "reason": "模型输出包含 JSON 片段，但解析失败。",
                "raw_text": text,
            }

    if not isinstance(payload, dict):
        return {
            "success": False,
            "reason": "模型 JSON 输出不是对象。",
            "raw_text": text,
        }
    return payload


def _normalize_payload(payload: dict[str, Any], raw_text: str) -> dict[str, Any]:
    success = payload.get("success", payload.get("task_complete", payload.get("completed", False)))
    if isinstance(success, str):
        success_bool = success.strip().lower() in {"true", "yes", "1", "success", "complete", "completed", "pass"}
    else:
        success_bool = bool(success)

    reason = payload.get("reason") or payload.get("feedback") or payload.get("explanation") or ""
    observed = payload.get("observed") or payload.get("observation") or ""

    return {
        "success": success_bool,
        "task_complete": success_bool,
        "reason": str(reason),
        "feedback": str(reason),
        "observed": str(observed),
        "raw_text": raw_text,
    }


def _prompt(task: str) -> str:
    return (
        "你是机械臂抓取任务的视觉验收员。你只能根据当前图片判断任务是否完成，"
        "不能假设任何图片外的信息，也不能使用机器人内部坐标、XML、规划结果或检测结果。\n"
        f"任务：{task}\n"
        "请检查五角星/目标放置区域上是否放了任务要求的正确物体，特别注意颜色和数量。"
        "如果图片看不清、目标被遮挡、或无法确认正确完成，则判定为失败。\n"
        "只输出严格 JSON，不要输出 Markdown："
        "{\"success\": true/false, \"reason\": \"一句话说明\", \"observed\": \"你在图中看到的关键事实\"}"
    )


def main() -> None:
    args = _parse_args()
    image_path = args.image_path.expanduser().resolve()
    if not image_path.exists():
        raise FileNotFoundError(f"Image does not exist: {image_path}")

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
    output_text = chat_completion(
        messages=messages,
        model=selected_model,
        max_tokens=args.max_new_tokens,
        json_object=True,
    )

    payload = _normalize_payload(_extract_json(output_text), output_text)
    payload["image_path"] = str(image_path)
    payload["task"] = args.task
    payload["provider"] = "dashscope_openai_compatible"
    payload["model"] = selected_model

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
