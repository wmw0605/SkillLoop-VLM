"""Vision assessment of a completed robot tool using before/after RGB frames."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path


WORKSPACE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(WORKSPACE / "mujoco_fr3" / "scripts"))
from dashscope_client import chat_completion, image_data_url, model_name  # noqa: E402


def assess_tool_completion(*, name: str, arguments: dict, before_rgb: str,
                           after_rgb: str, model: str | None = None,
                           output_dir: str | Path | None = None) -> dict:
    """Return success=True/False/None; None means the images cannot prove the outcome."""
    before, after = Path(before_rgb).resolve(strict=True), Path(after_rgb).resolve(strict=True)
    visible_args = {key: arguments[key] for key in (
        "target_label", "pick_label", "place_label", "base_label", "support_label",
        "layer_index", "angle_deg") if key in arguments}
    prompt = (
        "你是机器人任务结果检查器。第一张是动作前的相机画面，第二张是机械臂回 home 后的画面。"
        "请根据前后变化评估刚完成的工具任务。特别检查目标是否掉落、是否仍在原处、"
        "堆叠是否倒塌、放置位置是否正确。夹爪可能遮挡局部画面。"
        "只有明确看到任务完成才回答 true；明确看到失败才回答 false；"
        "无法从图像判断时回答 null。不要仅凭执行器报告判断。"
        '只输出 JSON：{"success":true或false或null,"reason":"简短原因"}。'
        f"工具：{name}；参数：{json.dumps(visible_args, ensure_ascii=False)}"
    )
    raw = chat_completion(messages=[
        {"role": "system", "content": "只根据动作前后图像检查机器人工具任务的可见结果。"},
        {"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": image_data_url(before)}},
            {"type": "image_url", "image_url": {"url": image_data_url(after)}}]}],
        model=model, max_tokens=120, timeout_seconds=30, retries=0)
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("任务评估模型未返回有效 JSON") from exc
    success = payload.get("success") if isinstance(payload, dict) and "success" in payload else "invalid"
    if success is not None and type(success) is not bool:
        raise ValueError("任务评估模型未明确返回 true、false 或 null")
    record = {"tool": name, "arguments": visible_args, "model": model_name(model),
              "before_rgb": str(before), "after_rgb": str(after),
              "success": success, "reason": str(payload.get("reason", ""))[:300],
              "evaluated_at_unix": time.time()}
    if output_dir is not None:
        root = Path(output_dir)
        root.mkdir(parents=True, exist_ok=True)
        record_path = root / f"{int(time.time() * 1_000_000)}_{name}_verification.json"
        record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        record["record_path"] = str(record_path)
    return record
