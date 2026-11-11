"""DashScope RAG planner that preserves spatial-relation metadata."""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import re
import time
from typing import Any

from catalog_retrieval import catalog_text_length, retrieval_records, retrieve_entries
from dashscope_client import chat_completion, model_name

ROOT = pathlib.Path(__file__).resolve().parents[1]
SKILLS_JSON_PATH = ROOT / "skills" / "atomic_skills.json"
RECOVERY_TEMPLATES_JSON_PATH = ROOT / "skills" / "recovery_templates.json"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Relation-aware DashScope RAG robot planner.")
    parser.add_argument("--task", type=str, required=True)
    parser.add_argument(
        "--retrieval-query",
        type=str,
        default="",
        help="Original user task used for retrieval when --task contains added constraints.",
    )
    parser.add_argument("--targets-json", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--feedback", type=str, default="")
    parser.add_argument(
        "--recovery-query-mode",
        choices=["structured", "task_only"],
        default="structured",
        help=(
            "structured retrieves recovery templates with task plus failure feedback; "
            "task_only is the ablation that replans with feedback but retrieves using only the task."
        ),
    )
    parser.add_argument("--model", type=str, default="")
    parser.add_argument("--max-new-tokens", type=int, default=900)
    parser.add_argument(
        "--retrieval-mode",
        choices=["topk", "matched_random", "all"],
        default="topk",
        help=(
            "topk retrieves relevant cards; matched_random selects the same number of cards "
            "without using the query; all is the full static-prompt baseline."
        ),
    )
    parser.add_argument("--skill-top-k", type=int, default=4)
    parser.add_argument("--recovery-top-k", type=int, default=2)
    parser.add_argument("--retrieval-seed", type=int, default=0)
    parser.add_argument("--retrieval-report", type=pathlib.Path)
    args = parser.parse_args()
    if args.skill_top_k <= 0 or args.recovery_top_k <= 0:
        parser.error("skill-top-k and recovery-top-k must be positive")
    return args


def _load_targets(path: pathlib.Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw_targets = payload.get("targets", []) if isinstance(payload, dict) else payload
    targets: list[dict[str, Any]] = []
    for item in raw_targets:
        if not isinstance(item, dict):
            continue
        world_point = item.get("world_point")
        if not isinstance(world_point, (list, tuple)) or len(world_point) != 3:
            continue
        targets.append(
            {
                "label": str(item.get("label", "物体")),
                "world_point": [float(value) for value in world_point],
                "pixel": item.get("pixel"),
                "bbox_2d": item.get("bbox_2d"),
                "inside_container": item.get("inside_container"),
                "container_label": item.get("container_label"),
                "container_radius_m": item.get("container_radius_m"),
                "score": item.get("score"),
            }
        )
    return targets


def _read_catalog(path: pathlib.Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not all(isinstance(item, dict) for item in payload):
        raise ValueError(f"Catalog must be a JSON list of objects: {path}")
    return payload


def _load_skills_context(skills: list[dict[str, Any]] | None = None) -> str:
    """Load complete skill cards; cloud LLM performs relevance reasoning."""
    skills = _read_catalog(SKILLS_JSON_PATH) if skills is None else skills
    blocks: list[str] = []
    for rank, skill in enumerate(skills, start=1):
        if not isinstance(skill, dict):
            continue
        blocks.append(
            f"技能{rank}: {skill.get('name', '')}\n"
            f"动作名: {skill.get('action', '')}\n"
            f"别名: {skill.get('aliases', [])}\n"
            f"功能: {skill.get('description', '')}\n"
            f"适用场景: {skill.get('applicable_scenarios', [])}\n"
            f"前置条件: {skill.get('preconditions', [])}\n"
            f"成功条件: {skill.get('success_conditions', [])}\n"
            f"禁止条件: {skill.get('forbidden_conditions', [])}\n"
            f"易混淆技能区别: {skill.get('confusable_with', {})}\n"
            f"接口: {skill.get('function_call', '')}\n"
            f"参数: {skill.get('parameters', '')}\n"
            f"示例: {skill.get('examples', [])}\n"
            f"可用恢复模板: {skill.get('recovery_template_ids', [])}"
        )
    return "\n---\n".join(blocks)


def _load_recovery_context(
    templates: list[dict[str, Any]] | None = None,
) -> str:
    """Load planner guidance for one-shot recovery during closed-loop replanning."""
    templates = (
        _read_catalog(RECOVERY_TEMPLATES_JSON_PATH)
        if templates is None
        else templates
    )
    blocks: list[str] = []
    for rank, template in enumerate(templates, start=1):
        if not isinstance(template, dict):
            continue
        steps = [
            f"{step.get('order')}. {step.get('operation')}: {step.get('description')}"
            for step in template.get("recovery_steps", [])
            if isinstance(step, dict)
        ]
        blocks.append(
            f"恢复模板{rank}: {template.get('name', '')}\n"
            f"模板ID: {template.get('id', '')}\n"
            f"失败类型: {template.get('failure_type', '')}\n"
            f"适用技能: {template.get('applicable_skills', [])}\n"
            f"触发信号: {template.get('trigger_signals', [])}\n"
            f"恢复步骤: {steps}\n"
            f"恢复验证: {template.get('verification', [])}\n"
            f"终止条件: {template.get('abort_conditions', [])}\n"
            f"最多重试: {template.get('max_retries', 0)}"
        )
    return "\n---\n".join(blocks)


def _retrieve_catalog_contexts(
    task: str,
    feedback: str,
    mode: str,
    skill_top_k: int,
    recovery_top_k: int,
    recovery_query_mode: str = "structured",
    retrieval_seed: int = 0,
) -> tuple[str, str, dict[str, Any]]:
    skills = _read_catalog(SKILLS_JSON_PATH)
    recoveries = _read_catalog(RECOVERY_TEMPLATES_JSON_PATH)

    recovery_query = ""
    if mode == "all":
        skill_hits = [(entry, 0.0) for entry in skills]
        recovery_hits = [(entry, 0.0) for entry in recoveries] if feedback.strip() else []
    elif mode == "matched_random":
        selector = random.Random(retrieval_seed)
        skill_count = min(skill_top_k, len(skills))
        recovery_count = min(recovery_top_k, len(recoveries))
        skill_indices = sorted(selector.sample(range(len(skills)), skill_count))
        recovery_indices = (
            sorted(selector.sample(range(len(recoveries)), recovery_count))
            if feedback.strip()
            else []
        )
        skill_hits = [(skills[index], 0.0) for index in skill_indices]
        recovery_hits = [(recoveries[index], 0.0) for index in recovery_indices]
        recovery_query = "query_independent_seeded_subset" if feedback.strip() else ""
    elif mode == "topk":
        skill_hits = retrieve_entries(task, skills, skill_top_k)
        selected_actions = {entry.get("action") for entry, _ in skill_hits}
        if "place" in selected_actions and "pick" not in selected_actions and skill_top_k >= 2:
            pick_hit = next(
                (
                    hit
                    for hit in retrieve_entries(task, skills, len(skills))
                    if hit[0].get("action") == "pick"
                ),
                None,
            )
            if pick_hit is not None:
                skill_hits = [*skill_hits[:-1], pick_hit]
        if recovery_query_mode == "structured":
            recovery_query = f"{task}\n失败反馈：{feedback}" if feedback.strip() else ""
        elif recovery_query_mode == "task_only":
            recovery_query = task if feedback.strip() else ""
        else:
            raise ValueError(f"Unsupported recovery query mode: {recovery_query_mode}")
        recovery_hits = (
            retrieve_entries(recovery_query, recoveries, recovery_top_k)
            if recovery_query
            else []
        )
    else:
        raise ValueError(f"Unsupported retrieval mode: {mode}")

    selected_skills = [entry for entry, _ in skill_hits]
    selected_recoveries = [entry for entry, _ in recovery_hits]
    skills_context = _load_skills_context(selected_skills)
    recovery_context = _load_recovery_context(selected_recoveries)
    report = {
        "mode": mode,
        "recovery_query_mode": recovery_query_mode,
        "recovery_query": recovery_query if mode != "all" else "static_catalog",
        "retrieval_seed": retrieval_seed,
        "task": task,
        "feedback": feedback,
        "skill_top_k": skill_top_k,
        "recovery_top_k": recovery_top_k,
        "catalog_sizes": {"skills": len(skills), "recoveries": len(recoveries)},
        "catalog_text_chars": {
            "skills": catalog_text_length(skills),
            "recoveries": catalog_text_length(recoveries),
        },
        "selected_skills": retrieval_records(skill_hits),
        "selected_recoveries": retrieval_records(recovery_hits),
        "context_chars": {
            "skills": len(skills_context),
            "recoveries": len(recovery_context),
            "total": len(skills_context) + len(recovery_context),
        },
    }
    return skills_context, recovery_context, report


def _extract_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    fenced = re.search(r"```json\s*(.*?)\s*```", cleaned, re.DOTALL)
    if fenced:
        cleaned = fenced.group(1)
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0 or end <= start:
            raise
        payload = json.loads(cleaned[start:end + 1])
    if not isinstance(payload, dict) or not isinstance(payload.get("steps"), list):
        raise ValueError("Planner output must be a JSON object containing a steps list.")
    return payload


def _normalize_step_schema(plan: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Accept an unambiguous action-key step and expose the executor schema."""
    actions = {"pick", "place", "push", "press", "pull", "rotate", "pick_and_place"}
    normalized = []
    changed = False
    for step in plan["steps"]:
        if isinstance(step, dict) and "action" not in step:
            action_keys = [key for key in step if key in actions]
            if len(action_keys) != 1:
                normalized.append(step)
                continue
            action = action_keys[0]
            params = step[action]
            extra = {key: value for key, value in step.items() if key != action}
            if action in actions and isinstance(params, dict) and "action" not in params:
                normalized.append({"action": action, **params, **extra})
                changed = True
                continue
            if action in {"pick", "press"} and isinstance(params, str):
                normalized.append({"action": action, "target_label": params, **extra})
                changed = True
                continue
            if action == "pick" and isinstance(params, list) and 1 <= len(params) <= 3 and isinstance(params[0], str):
                fields = {"action": action, "target_label": params[0]}
                if len(params) > 1 and params[1] is not None:
                    fields["grasp_z_offset"] = params[1]
                if len(params) > 2 and params[2] is not None:
                    fields["lift_height"] = params[2]
                normalized.append({**fields, **extra})
                changed = True
                continue
            if action == "rotate" and isinstance(params, str):
                normalized.append({"action": action, "target_label": params, **extra})
                changed = True
                continue
            if action in {"push", "pull"} and isinstance(params, list) and 3 <= len(params) <= 4 and isinstance(params[0], str):
                fields = {"action": action, "target_label": params[0], "direction": params[1], "distance": params[2]}
                if len(params) > 3 and params[3] is not None:
                    fields["contact_z_offset" if action == "push" else "grasp_z_offset"] = params[3]
                normalized.append({**fields, **extra})
                changed = True
                continue
            if action == "place" and isinstance(params, list) and len(params) == 3:
                normalized.append({"action": action, "place_xyz": params, **extra})
                changed = True
                continue
            if action == "press" and isinstance(params, list) and len(params) == 3:
                normalized.append({"action": action, "target_point": params, **extra})
                changed = True
                continue
        normalized.append(step)
    return {**plan, "steps": normalized}, changed


def llm_plan(
    task: str,
    targets: list[dict[str, Any]],
    skills_context: str,
    recovery_context: str,
    model: str,
    max_new_tokens: int,
    metadata_out: dict[str, Any] | None = None,
) -> dict[str, Any]:
    available_actions = re.findall(r"^动作名:\s*([a-z_]+)\s*$", skills_context, re.MULTILINE)
    available_interfaces = re.findall(r"^接口:\s*(.+)$", skills_context, re.MULTILINE)
    if not available_actions:
        raise ValueError("skills_context contains no executable action cards")
    allowed_text = "；".join(available_interfaces)
    if {"pick", "place"}.issubset(available_actions):
        allowed_text += "；pick_and_place(target_label,place_xyz)"
    recovery_reference = (
        recovery_context
        if recovery_context.strip()
        else "当前没有失败反馈，不提供恢复模板，也不要生成恢复动作。"
    )
    system_prompt = (
        "你是机器人任务规划模型。只输出严格JSON对象，顶层格式为{\"steps\":[...]}。"
        "每个动作的参数字段必须直接放在对应step对象中，禁止使用params或arguments子对象。"
        "只允许使用本次检索到的技能，不得使用未出现在可选技能参考中的动作。"
        f"本次允许的动作接口为：{allowed_text}。"
        "模型推理是动作选择和顺序的唯一来源。"
        "target_label 必须逐字匹配目标表中的 label。"
        "inside_container 和 container_label 是视觉系统给出的空间事实，必须严格遵守。"
        "清空容器时只能选择 inside_container=true 的物体，绝不能选择 false 的物体或容器本身。"
        "清空物体的 place_xyz 必须位于容器中心之外："
        "其 XY 到容器 world_point 的距离必须大于 container_radius_m 加 0.05 米，"
        "并位于可用桌面区域内。为避免算错，优先让 x 或 y 至少有一个坐标"
        "与容器中心对应坐标相差 container_radius_m 加 0.08 米以上；请实际计算，不要凭直觉。"
        "任务要求最终放入容器的物体若 inside_container=false，应选择该实例，"
        "并把它作为清空动作之后的最后一步放到容器 world_point。"
        "闭环纠错必须基于当前状态：如果任务点名的最终物体已经 inside_container=true，"
        "不要把它清走，也不要重复抓放它；保留它并只清理容器内其他物体。"
        "只有任务文本包含上一轮失败反馈时才使用恢复模板；根据失败类型选择模板，"
        "重新检查当前状态并修正计划，且同一失败最多重试一次。"
        "不要因为目标表中出现某物体就自动移动它；不要重复动作，除非任务明确要求。"
    )
    user_prompt = (
        f"任务：\n{task}\n\n"
        f"可选技能参考：\n{skills_context}\n\n"
        f"闭环恢复模板参考：\n{recovery_reference}\n\n"
        "视觉目标与空间关系：\n"
        f"{json.dumps(targets, ensure_ascii=False, indent=2)}\n\n"
        "请逐项核对空间关系并输出最终动作计划 JSON。"
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    started = time.monotonic()
    response = chat_completion(
        messages=messages,
        model=model,
        max_tokens=max_new_tokens,
        json_object=True,
        metadata_out=metadata_out,
    )
    if metadata_out is not None:
        metadata_out["latency_seconds"] = time.monotonic() - started
        metadata_out["prompt_chars"] = sum(
            len(str(message.get("content", ""))) for message in messages
        )
        metadata_out["response_chars"] = len(response)
    raw_plan = _extract_json(response)
    plan, normalized = _normalize_step_schema(raw_plan)
    if metadata_out is not None:
        metadata_out["schema_normalized"] = normalized
        if normalized:
            metadata_out["raw_plan"] = raw_plan
    return plan


def main() -> None:
    args = _parse_args()
    targets = _load_targets(args.targets_json.expanduser().resolve())
    if not targets:
        raise RuntimeError("No valid targets found in targets-json.")
    skills_context, recovery_context, retrieval_report = _retrieve_catalog_contexts(
        task=args.retrieval_query.strip() or args.task,
        feedback=args.feedback,
        mode=args.retrieval_mode,
        skill_top_k=args.skill_top_k,
        recovery_top_k=args.recovery_top_k,
        recovery_query_mode=args.recovery_query_mode,
        retrieval_seed=args.retrieval_seed,
    )
    selected_model = model_name(args.model or None)
    generation_metadata: dict[str, Any] = {}
    plan = llm_plan(
        task=args.task,
        targets=targets,
        skills_context=skills_context,
        recovery_context=recovery_context,
        model=selected_model,
        max_new_tokens=args.max_new_tokens,
        metadata_out=generation_metadata,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path = (
        args.retrieval_report.expanduser().resolve()
        if args.retrieval_report is not None
        else args.output.with_name(f"{args.output.stem}_retrieval.json")
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(
            {**retrieval_report, "generation": generation_metadata},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "steps": len(plan["steps"]),
                "output": str(args.output),
                "provider": "dashscope_openai_compatible",
                "model": selected_model,
                "retrieval_mode": args.retrieval_mode,
                "selected_skills": [
                    item["id"] for item in retrieval_report["selected_skills"]
                ],
                "selected_recoveries": [
                    item["id"] for item in retrieval_report["selected_recoveries"]
                ],
                "retrieval_report": str(report_path),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
