"""Interactive Qwen client for natural-language UR5 pick and place commands."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

from .robot_skills import TOOL_SCHEMAS, execute_verified_tool, observe


WORKSPACE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(WORKSPACE / "mujoco_fr3" / "scripts"))
from dashscope_client import chat_completion, chat_with_tools, image_data_url, model_name  # noqa: E402


SYSTEM_PROMPT = (
    "你是连接 UR5 机械臂的自然语言助手。每次都会收到当前相机画面和用户指令。"
    "结合图像理解指代、省略和数量，自主决定要操作的可见物品，并调用合适的工具。"
    "用户说‘所有物品’时，根据画面列出可见的待移动物品，放置容器本身不算待移动物品；"
    "多个物品时，对每个物品分别调用一次单目标工具，并按执行顺序返回多个工具调用。"
    "堆叠方块时使用 stack_target，每增加一块调用一次；base_label 始终填写最底层方块，"
    "layer_index 从最底层上方的第一块开始依次为 1、2、3，不要把中间方块的原始位置当作落点。"
    "物品名称可用位置、颜色等简短描述区分同类实例；不要编造看不见的物品。"
    "如果指令需要放到某个容器，但画面里看不到容器，请说明无法定位该容器。"
    "清空容器时，每个待移出的物品都调用 pick_and_place_target。"
    "若用户没有指定移出物品的目的地，place_label 一律写‘桌面空白处’；"
    "若用户指定了目的地，必须保留该目的地。"
    "坐标和运动参数由本地执行器处理。如果只是聊天或提问，自然回答即可。"
    "工具尚未执行，不要声称已经完成。"
)


MODEL_ARGUMENTS = {"pick_target": {"target_label"},
                   "place_target": {"target_label"},
                   "pick_and_place_target": {"pick_label", "place_label"},
                   "stack_target": {"pick_label", "base_label", "layer_index"},
                   "rotate": {"angle_deg"},
                   "rotate_target": {"target_label", "angle_deg"},
                   "press_target": {"target_label"},
                   "push": {"target_label"},
                   "pull": {"target_label"}}


_COLORS = {"红": "红色方块", "黄": "黄色方块", "蓝": "蓝色方块", "绿": "绿色方块"}


def _plate_clear_request(instruction: str) -> bool:
    return "盘子" in instruction and bool(re.search(r"清空|清理|移走|拿走", instruction))


def _valid_normalized_box(value) -> bool:
    return (isinstance(value, list) and len(value) == 4
            and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                    and 0 <= v <= 1000 for v in value)
            and value[0] < value[2] and value[1] < value[3])


def _box_center_inside(box, container, margin=20) -> bool:
    u, v = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return (container[0] - margin <= u <= container[2] + margin
            and container[1] - margin <= v <= container[3] + margin)


def _plate_inventory(image_path: Path, *, model: str, need_apple: bool = False) -> dict:
    """Get a grounded inventory before constructing a clearing plan."""
    inventory_model = (os.environ.get("WMW_CLEAR_INVENTORY_MODEL") or
                       ("qwen3.8-27b" if "flash" in model_name(model).lower() else model_name(model)))
    prompt = ("查看图像中的盘子。只列出当前位于盘子内的每个独立物体，不要列盘子本身、桌面上的物体。"
              "同类物体请用位置或颜色区分，确保每个 label 能唯一定位。"
              "bbox_2d 为 0..1000 归一化坐标 [x1,y1,x2,y2]。"
              "若盘子不可见或盘内物体无法确定，visible=false。"
              "返回严格 JSON："
              '{"visible":true,"plate_bbox_2d":[x1,y1,x2,y2],'
              '"items":[{"label":"物体名称","bbox_2d":[x1,y1,x2,y2]}]}'
              + ('，并增加 "outside_apple":{"label":"盘外苹果的唯一名称",'
                 '"bbox_2d":[x1,y1,x2,y2]}；盘外苹果不唯一或不可见时设为 null。'
                 if need_apple else ""))
    started = time.monotonic()
    raw = chat_completion(messages=[{"role": "user", "content": [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": image_data_url(image_path)}}]}],
        model=inventory_model, max_tokens=600, json_object=True)
    print(f"[清空清单] {inventory_model} 用时 {time.monotonic() - started:.1f}s",
          file=sys.stderr, flush=True)
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("盘内物品清单不是有效 JSON；未执行动作") from exc
    if (not isinstance(payload, dict) or payload.get("visible") is not True
            or not _valid_normalized_box(payload.get("plate_bbox_2d"))
            or not isinstance(payload.get("items"), list)):
        raise ValueError("无法确认盘子及盘内物品清单；未执行动作")
    plate = payload["plate_bbox_2d"]
    seen = set()
    for item in payload["items"]:
        if (not isinstance(item, dict) or not isinstance(item.get("label"), str)
                or not item["label"].strip() or not _valid_normalized_box(item.get("bbox_2d"))
                or not _box_center_inside(item["bbox_2d"], plate)):
            raise ValueError("盘内物品清单存在不明确目标；未执行动作")
        key = item["label"].strip().casefold()
        if key in seen:
            raise ValueError("盘内物品名称重复，无法唯一定位；未执行动作")
        seen.add(key)
    if need_apple:
        apple = payload.get("outside_apple")
        if (not isinstance(apple, dict) or not isinstance(apple.get("label"), str)
                or not re.search(r"苹果|apple", apple["label"], re.I)
                or not _valid_normalized_box(apple.get("bbox_2d"))
                or _box_center_inside(apple["bbox_2d"], plate)):
            raise ValueError("无法唯一确认盘外苹果；未执行动作")
    payload["inventory_model"] = inventory_model
    print("[清空清单] 盘内=" + json.dumps([item["label"] for item in payload["items"]],
                                   ensure_ascii=False), file=sys.stderr, flush=True)
    return payload


def _clear_plan_from_inventory(instruction: str, calls: list[dict], inventory: dict) -> list[dict]:
    """Expand inventory into one move per item, preserving the requested destination."""
    if _clear_destination_unspecified(instruction):
        destination = "桌面空白处"
    else:
        destinations = [call.get("arguments", {}).get("place_label")
                        for call in calls if call.get("name") == "pick_and_place_target"
                        and not re.search(r"盘子|plate", str(call.get("arguments", {}).get("place_label", "")), re.I)]
        destinations = [value for value in destinations if isinstance(value, str) and value.strip()]
        if not destinations or len(set(destinations)) != 1:
            raise ValueError("无法确定清空物品的指定放置位置；未执行动作")
        destination = destinations[0]
    planned = [{"name": "pick_and_place_target", "arguments": {
        "pick_label": item["label"], "place_label": destination},
        "pick_bbox_2d": item["bbox_2d"]}
        for item in inventory["items"]]
    return planned


def _clear_followup(instruction: str) -> str:
    """Return the clause after clearing, if it requests another action."""
    parts = re.split(r"(?:，|,)?(?:然后|随后|接着|再|并且|并(?=把|将))",
                     instruction, maxsplit=1)
    return parts[1].strip(" ，,。") if len(parts) > 1 else ""


def _plate_add_calls(calls: list[dict]) -> list[dict]:
    return [call for call in calls if call.get("name") == "pick_and_place_target"
            and re.search(r"盘子|plate", str(call.get("arguments", {}).get("place_label", "")), re.I)]


def _requested_plate_object(followup: str) -> str:
    match = re.search(r"(?:把|将)(.+?)(?:放入|放到|放进|放在|放)", followup)
    if not match:
        return ""
    label = re.sub(r"^(?:桌上|桌面上|桌子上|外面|旁边|附近|右上角|左上角|右下角|左下角)的?", "",
                   match.group(1).strip())
    return label.rstrip("等")


def _clear_destination_unspecified(instruction: str) -> bool:
    """Detect a clear-container request without an explicit clearing destination."""
    if not re.search(r"清空|清理|移走|拿走", instruction):
        return False
    first_stage = instruction.split(_clear_followup(instruction), 1)[0] if _clear_followup(instruction) else instruction
    return not bool(re.search(r"(?:放|移|挪|搬|拿)(?:到|在|至|往|去|于)", first_stage))


def _default_clear_destinations(calls: list[dict], instruction: str) -> list[dict]:
    if not _clear_destination_unspecified(instruction):
        return calls
    normalized = []
    for call in calls:
        name, args = call.get("name"), call.get("arguments")
        if not isinstance(args, dict):
            normalized.append(call)
            continue
        if name == "pick_and_place_target" and not re.search(
                r"盘子|plate", str(args.get("place_label", "")), re.I):
            normalized.append({"name": name, "arguments": {
                **args, "place_label": "桌面空白处"}})
        elif name == "pick_target":
            normalized.append({"name": "pick_and_place_target", "arguments": {
                "pick_label": args.get("target_label"), "place_label": "桌面空白处"}})
        else:
            normalized.append(call)
    return normalized


def _explicit_stack_calls(instruction: str) -> list[dict]:
    """Expand a stated color order into one call per added cube."""
    if not re.search(r"堆叠|叠放|叠起|摞", instruction):
        return []
    colors = re.findall(r"红|黄|蓝|绿", instruction)
    # A sentence may explain the same order twice; prefer its first complete run.
    ordered = []
    for color in colors:
        if color not in ordered:
            ordered.append(color)
    if len(ordered) < 3:
        return []
    return [{"name": "stack_target", "arguments": {
        "pick_label": _COLORS[color], "base_label": _COLORS[ordered[0]],
        "layer_index": index}}
        for index, color in enumerate(ordered[1:], start=1)]


def choose_tool(instruction: str, *, model: str | None = None,
                held_pick_result: str | None = None) -> dict:
    """Send a fresh scene and instruction to Qwen; this function never moves the robot."""
    instruction = instruction.strip()
    if not instruction:
        raise ValueError("指令不能为空")
    capture_started = time.monotonic()
    observation = observe(quiet=True)
    print("PLANNING_OBSERVATION_PATH=" + observation["rgb_path"], file=sys.stderr, flush=True)
    print(f"[规划耗时] 相机采集 {time.monotonic() - capture_started:.1f}s；正在分析画面",
          file=sys.stderr, flush=True)
    names = {"pick_target", "pick_and_place_target", "stack_target", "rotate_target", "press_target",
             "push", "pull"}
    held_status = None
    if held_pick_result:
        held_path = Path(held_pick_result)
        if held_path.is_file():
            held_status = json.loads(held_path.read_text(encoding="utf-8")).get("execution_status")
        names.add("rotate")
        if held_status != "grasp_complete":
            names.add("place_target")
    tools = []
    for schema in TOOL_SCHEMAS:
        if schema["name"] not in names:
            continue
        properties = {key: schema["parameters"]["properties"][key]
                      for key in MODEL_ARGUMENTS[schema["name"]]}
        tools.append({"type": "function", "function": {
            "name": schema["name"], "description": schema["description"],
            "parameters": {"type": "object", "properties": properties,
                           "required": sorted(properties), "additionalProperties": False}}})
    context = ("当前夹爪在桌面抓取位夹紧物体、尚未抬升；可以旋转，不能单独放置。"
               if held_status == "grasp_complete" else
               "当前夹爪中有上一次成功抓取的物体，可以单独放置或旋转。" if held_pick_result
               else "当前没有已确认抓取的物体；单独放置或旋转不可用。")
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "system", "content": context},
                  {"role": "user", "content": [
                      {"type": "text", "text": instruction},
                      {"type": "image_url", "image_url": {
                          "url": image_data_url(Path(observation["rgb_path"]))}}]}]
    model_started = time.monotonic()
    response = chat_with_tools(messages=messages, tools=tools, model=model, max_tokens=1024)
    print(f"[规划耗时] Qwen 第一次响应 {time.monotonic() - model_started:.1f}s",
          file=sys.stderr, flush=True)
    if _plate_clear_request(instruction):
        proposed = []
        for call in response.get("tool_calls") or []:
            try:
                proposed.append({"name": call["function"]["name"],
                                 "arguments": json.loads(call["function"]["arguments"])})
            except (KeyError, TypeError, ValueError):
                raise ValueError("清空任务工具参数无效；未执行动作")
        followup = _clear_followup(instruction)
        additions = _plate_add_calls(proposed)
        requested_object = _requested_plate_object(followup)
        if requested_object:
            additions = [call for call in additions if requested_object in str(
                call["arguments"].get("pick_label", ""))]
        if followup and not additions:
            repair_messages = [messages[0], messages[1], {"role": "user", "content": [
                {"type": "text", "text": "只规划以下后续步骤，不包含清空盘子的步骤：" + followup},
                messages[2]["content"][1]]}]
            repair = chat_with_tools(messages=repair_messages, tools=tools, model=model,
                                     max_tokens=512)
            for call in repair.get("tool_calls") or []:
                try:
                    proposed.append({"name": call["function"]["name"],
                                     "arguments": json.loads(call["function"]["arguments"])})
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError("后续步骤工具参数无效；未执行动作") from exc
            additions = _plate_add_calls(proposed)
            if requested_object:
                additions = [call for call in additions if requested_object in str(
                    call["arguments"].get("pick_label", ""))]
        if followup and re.search(r"(?:放|放入|放到|放进).*盘子", followup) and not additions:
            raise ValueError("未规划将物品放入盘子的后续步骤；未执行动作")
        inventory = _plate_inventory(Path(observation["rgb_path"]), model=model_name(model))
        planned = _clear_plan_from_inventory(instruction, proposed, inventory) + additions
        for call in planned:
            if "pick_bbox_2d" in call:
                call["pick_bbox_source"] = observation["observation_dir"]
        return {"message": str(response.get("content") or ""),
                "tool_call": planned[0] if planned else None,
                "tool_calls": planned, "observation": observation,
                "clear_inventory": inventory}
    calls = response.get("tool_calls") or []
    explicit_stack = _explicit_stack_calls(instruction)
    if explicit_stack:
        return {"message": str(response.get("content") or ""),
                "tool_call": explicit_stack[0], "tool_calls": explicit_stack,
                "observation": observation}
    if not calls:
        return {"message": str(response.get("content") or "未选择机器人工具"),
                "tool_call": None, "tool_calls": [], "observation": observation}
    selected_calls = []
    for call in calls:
        name = call.get("function", {}).get("name")
        if name not in names:
            raise ValueError("模型返回了不支持的工具调用")
        arguments = json.loads(call["function"]["arguments"])
        if not isinstance(arguments, dict):
            raise ValueError("模型工具参数必须是 JSON 对象")
        if set(arguments) != MODEL_ARGUMENTS[name] or any(
            not isinstance(arguments[key], str) or not arguments[key].strip()
            for key in MODEL_ARGUMENTS[name] - {"angle_deg", "layer_index"}
        ):
            raise ValueError("模型目标名称无效或包含运动参数")
        if "angle_deg" in arguments:
            angle = arguments["angle_deg"]
            if isinstance(angle, bool) or not isinstance(angle, (int, float)) or not 0 < abs(angle) <= 180:
                raise ValueError("模型旋转角度无效")
        if "layer_index" in arguments and (isinstance(arguments["layer_index"], bool)
                                           or not isinstance(arguments["layer_index"], int)
                                           or arguments["layer_index"] < 1):
            raise ValueError("模型堆叠层数无效")
        selected_calls.append({"name": name, "arguments": arguments})
    selected_calls = _default_clear_destinations(selected_calls, instruction)
    return {"message": str(response.get("content") or ""),
            "tool_call": selected_calls[0], "tool_calls": selected_calls,
            "observation": observation}


def handle_instruction(instruction: str, *, model: str | None = None,
                       plan_only: bool = False, output_dir: Path | None = None,
                       held_pick_result: str | None = None,
                       verify_task: bool = True) -> dict:
    """Resolve one instruction against a current image and execute its task."""
    selected = choose_tool(instruction, model=model, held_pick_result=held_pick_result)
    root = output_dir or WORKSPACE / "artifacts" / "qwen_robot_client"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.json"
    record = {"instruction": instruction, "model": model_name(model),
              "plan_only": plan_only, **selected, "status": "no_tool"}
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    if selected["tool_call"] is None:
        return {"record_path": str(path), **record}
    if plan_only:
        record["status"] = "planned"
    else:
        try:
            record["status"] = "executing"
            path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
            record["tool_results"] = []
            latest_observation_dir = selected["observation"]["observation_dir"]
            for selected_call in selected["tool_calls"]:
                cancel_file = os.environ.get("WMW_ROBOT_CANCEL_FILE")
                if cancel_file and Path(cancel_file).exists():
                    raise RuntimeError("AI 任务已取消")
                name = selected_call["name"]
                arguments = dict(selected_call["arguments"])
                if "pick_bbox_2d" in selected_call:
                    arguments["pick_bbox_2d"] = selected_call["pick_bbox_2d"]
                    arguments["pick_bbox_source"] = selected_call["pick_bbox_source"]
                    arguments["pick_outside_plate"] = selected_call.get("pick_outside_plate", False)
                if name in {"pick_target", "pick_and_place_target", "rotate_target"}:
                    arguments["review_model"] = model_name(model)
                if name in {"pick_and_place_target", "stack_target"}:
                    arguments["observation_dir"] = latest_observation_dir
                if name == "stack_target" and arguments["layer_index"] > 1:
                    previous = selected["tool_calls"][arguments["layer_index"] - 2]
                    arguments["support_label"] = previous["arguments"]["pick_label"]
                if name == "place_target":
                    arguments["pick_result"] = held_pick_result
                elif name == "rotate":
                    arguments["held_result"] = held_pick_result
                result = execute_verified_tool(name, arguments, model=model_name(model),
                                               verify_task=verify_task)
                latest_observation_dir = result.get("post_home_observation_dir", latest_observation_dir)
                record["tool_result"] = result
                record["tool_results"].append({"name": name, "result": result})
                record["status"] = (result["pick"]["execution_status"] if name == "pick_target"
                                    else result["place"]["execution_status"] if name == "place_target"
                                    else result["place"]["place"]["execution_status"] if name == "pick_and_place_target"
                                    else result["home"]["execution_status"] if name == "stack_target"
                                    else result["rotation"]["execution_status"] if name == "rotate_target"
                                    else result["execution_status"])
                if result.get("verification_status"):
                    record["status"] = result["verification_status"]
                path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
                if record["status"] not in {"verified_complete", "verification_skipped"}:
                    break
        except Exception as exc:
            record["status"] = "error"
            record["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    if plan_only:
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"record_path": str(path), **record}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Qwen natural-language UR5 pick and place client")
    parser.add_argument("--once", help="执行一条指令；不填则进入交互模式")
    parser.add_argument("--execute-tool-json", help=argparse.SUPPRESS)
    parser.add_argument("--plan-only", action="store_true", help="只查看 Qwen 的工具选择，不调用机器人")
    parser.add_argument("--skip-task-verification", action="store_true", help="执行后跳过视觉任务结果评估")
    parser.add_argument("--model", default=None)
    parser.add_argument("--held-pick-result", default=None, help="已完成抓取的 result.json，用于后续自然语言放置")
    args = parser.parse_args(argv)
    if args.execute_tool_json:
        arguments = json.loads(args.execute_tool_json)
        if not isinstance(arguments, dict):
            parser.error("工具参数必须是 JSON 对象")
        if "name" in arguments and "arguments" in arguments:
            name, tool_arguments = arguments["name"], arguments["arguments"]
        else:
            name, tool_arguments = "pick_target", arguments
        result = execute_verified_tool(name, tool_arguments, model=arguments.get("model"),
                                       verify_task=arguments.get("verify_task", True))
        print("TOOL_RESULT_JSON=" + json.dumps({"name": name, "result": result}, ensure_ascii=False), flush=True)
        return
    if args.once:
        print(json.dumps(handle_instruction(args.once, model=args.model,
                                            plan_only=args.plan_only,
                                            held_pick_result=args.held_pick_result,
                                            verify_task=not args.skip_task_verification), ensure_ascii=False, indent=2))
        return
    print("输入抓取或放置指令；输入 exit 退出。")
    held_pick_result = args.held_pick_result
    while True:
        try:
            instruction = input("机器人指令> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if instruction.lower() in {"exit", "quit"}:
            return
        if not instruction:
            continue
        try:
            result = handle_instruction(instruction, model=args.model,
                                        plan_only=args.plan_only,
                                        held_pick_result=held_pick_result,
                                        verify_task=not args.skip_task_verification)
            if not args.plan_only and result.get("tool_calls"):
                name = result["tool_calls"][-1]["name"]
                tool_result = result.get("tool_result", {})
                if name == "pick_target" and result["status"] in {"verified_complete", "verification_skipped"}:
                    held_pick_result = tool_result["pick"]["result_path"]
                elif name in {"place_target", "pick_and_place_target", "stack_target", "rotate_target"} and result["status"] in {"verified_complete", "verification_skipped"}:
                    held_pick_result = None
            print(json.dumps(result, ensure_ascii=False, indent=2))
        except Exception as exc:
            print(f"执行失败：{type(exc).__name__}: {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
