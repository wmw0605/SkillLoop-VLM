"""Visual yes/no review of one GraspNet pose before robot motion."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mujoco_fr3" / "scripts"))
from dashscope_client import chat_completion, image_data_url, model_name  # noqa: E402


def _project(point, intr):
    if point[2] <= 0:
        raise ValueError("抓取位姿在相机后方")
    return (int(round(intr.fx * point[0] / point[2] + intr.ppx)),
            int(round(intr.fy * point[1] / point[2] + intr.ppy)))


def review_candidate(color, intr, bbox, row, output_dir, rank, *,
                     base_from_camera=None, orientation_mode="upright", model=None):
    """Return True only for an explicit visual-model acceptance."""
    row = np.asarray(row, dtype=float)
    rotation = row[4:13].reshape(3, 3)
    center = row[13:16] + (rotation[:, 0] * row[3]
                           if orientation_mode != "fixed" else 0)
    opening = rotation[:, 1]
    approach = rotation[:, 0]
    half_width = max(.02, float(row[1]) / 2)
    preview = color.copy()
    x, y, width, height = bbox
    cv2.rectangle(preview, (x, y), (x + width, y + height), (0, 0, 255), 2)
    left, middle, right = (_project(center - opening * half_width, intr),
                           _project(center, intr),
                           _project(center + opening * half_width, intr))
    approach_pixel = _project(center - approach * .04, intr)
    cv2.line(preview, left, right, (0, 255, 255), 3)
    cv2.circle(preview, left, 5, (0, 255, 255), -1)
    cv2.circle(preview, right, 5, (0, 255, 255), -1)
    cv2.arrowedLine(preview, approach_pixel, middle, (255, 255, 0), 2)
    cv2.putText(preview, f"grasp {rank}", (max(5, x), max(25, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 255, 255), 2)
    output_dir = Path(output_dir)
    image_path = output_dir / f"grasp_review_{rank:03d}.png"
    if not cv2.imwrite(str(image_path), preview):
        raise RuntimeError("无法保存抓取候选评估图")
    frame = "camera optical"
    transform = np.eye(4) if base_from_camera is None else np.asarray(base_from_camera)
    if base_from_camera is not None:
        frame = "base"
    pose = {"frame": frame,
            "position_m": (transform[:3, :3] @ center + transform[:3, 3]).tolist(),
            "approach_axis": (transform[:3, :3] @ approach).tolist(),
            "finger_opening_axis": (transform[:3, :3] @ opening).tolist(),
            "gripper_width_m": float(row[1]),
            "orientation_mode": orientation_mode}
    prompt = ("检查这一个机械臂抓取候选。红框是目标，黄色线段表示夹爪张开时的两指位置，"
              "青色箭头是接近方向。抓取时夹爪会从张开位置向中心闭合；"
              "黄色线段比目标长、两指张开时位于目标外侧，本身属于正常情况，"
              "只要闭合路径能够夹住目标，就应判为合格，不要仅因夹爪过长或开口较宽判不合格。"
              "结合画面和下列位姿判断闭合后是否能合理夹住目标，"
              "若中心明显夹空，或接近、闭合过程明显会撞到相邻物体，仍判不合格。"
              "upright 模式实际会保持夹爪朝下，"
              "只使用候选的水平开合角。你只能回答合格或不合格，不能修改位姿。"
              "只输出 JSON：{\"acceptable\":true或false,\"reason\":\"简短原因\"}。"
              "候选位姿=" + json.dumps(pose, ensure_ascii=False, separators=(",", ":")))
    response = chat_completion(messages=[
        {"role": "system", "content": "你是抓取候选视觉检查器，只评估当前一个候选。"},
        {"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": image_data_url(image_path)}}]}],
        model=model, max_tokens=100, timeout_seconds=30, retries=1)
    try:
        answer = json.loads(response)
    except json.JSONDecodeError as exc:
        raise ValueError("视觉模型没有返回有效的抓取评估 JSON") from exc
    if not isinstance(answer, dict) or type(answer.get("acceptable")) is not bool:
        raise ValueError("视觉模型没有明确回答抓取候选是否合格")
    record = {"candidate_rank": rank, "model": model_name(model), "pose": pose,
              "acceptable": answer["acceptable"], "reason": str(answer.get("reason", ""))[:300],
              "preview_path": str(image_path)}
    (output_dir / f"grasp_review_{rank:03d}.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return record
