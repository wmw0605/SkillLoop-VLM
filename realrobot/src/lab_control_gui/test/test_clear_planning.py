"""Planning guards for clearing a plate before any robot tool runs."""

import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from lab_control_gui.qwen_robot_client import (
    _clear_plan_from_inventory, _plate_inventory, choose_tool,
)
from lab_control_gui.robot_skills import pick_and_place_target


def _inventory():
    return {"visible": True, "plate_bbox_2d": [100, 100, 600, 700],
            "items": [
                {"label": "橙色物体", "bbox_2d": [180, 200, 350, 400]},
                {"label": "紫色物体", "bbox_2d": [370, 300, 520, 550]}],
            "outside_apple": {"label": "右上角红苹果", "bbox_2d": [750, 100, 900, 300]}}


def test_flash_one_call_expands_to_all_plate_items():
    calls = [{"name": "pick_and_place_target", "arguments": {
        "pick_label": "橙色物体", "place_label": "桌面"}}]
    plan = _clear_plan_from_inventory(
        "清空盘子里的物品，然后把乒乓球放到盘子里", calls, _inventory())
    assert [(call["arguments"]["pick_label"], call["arguments"]["place_label"])
            for call in plan] == [
                ("橙色物体", "桌面空白处"),
                ("紫色物体", "桌面空白处")]


def test_unspecified_destination_uses_full_tool_planning(tmp_path: Path):
    image = tmp_path / "rgb.png"
    image.write_bytes(b"image")
    response = {"content": "", "tool_calls": [{"function": {
        "name": "pick_and_place_target", "arguments": json.dumps({
            "pick_label": "橙色物体", "place_label": "桌面"})}}]}
    with patch("lab_control_gui.qwen_robot_client.observe",
               return_value={"rgb_path": str(image), "observation_dir": str(tmp_path)}), \
         patch("lab_control_gui.qwen_robot_client.chat_with_tools", return_value=response) as planner, \
         patch("lab_control_gui.qwen_robot_client._plate_inventory", return_value=_inventory()):
        selected = choose_tool("清空盘子里的物品", model="qwen3.8-flash")
    assert len(selected["tool_calls"]) == 2
    planner.assert_called_once()


@pytest.mark.parametrize("model", ["qwen3.8-flash", "qwen3.8-27b", "qwen3.8-max"])
def test_clear_then_place_ball_preserves_followup(tmp_path: Path, model: str):
    image = tmp_path / "rgb.png"
    image.write_bytes(b"image")
    response = {"content": "", "tool_calls": [{"function": {
        "name": "pick_and_place_target", "arguments": json.dumps({
            "pick_label": "橙色物体", "place_label": "桌面空白处"}, ensure_ascii=False)}}]}
    addition = {"content": "", "tool_calls": [{"function": {
        "name": "pick_and_place_target", "arguments": json.dumps({
            "pick_label": "乒乓球", "place_label": "盘子"}, ensure_ascii=False)}}]}
    with patch("lab_control_gui.qwen_robot_client.observe",
               return_value={"rgb_path": str(image), "observation_dir": str(tmp_path)}), \
         patch("lab_control_gui.qwen_robot_client.chat_with_tools",
               side_effect=[response, addition]) as planner, \
         patch("lab_control_gui.qwen_robot_client._plate_inventory", return_value=_inventory()):
        selected = choose_tool("将盘子里的物体清空，并把乒乓球放到盘子里", model=model)
    assert [call["arguments"]["pick_label"] for call in selected["tool_calls"]] == [
        "橙色物体", "紫色物体", "乒乓球"]
    assert selected["tool_calls"][-1]["arguments"]["place_label"] == "盘子"
    assert planner.call_count == 2


def test_complete_plan_keeps_ball_without_replanning(tmp_path: Path):
    image = tmp_path / "rgb.png"
    image.write_bytes(b"image")
    calls = [("橙色物体", "桌面空白处"), ("乒乓球", "盘子")]
    response = {"content": "", "tool_calls": [{"function": {
        "name": "pick_and_place_target", "arguments": json.dumps({
            "pick_label": pick, "place_label": place}, ensure_ascii=False)}}
        for pick, place in calls]}
    with patch("lab_control_gui.qwen_robot_client.observe",
               return_value={"rgb_path": str(image), "observation_dir": str(tmp_path)}), \
         patch("lab_control_gui.qwen_robot_client.chat_with_tools", return_value=response) as planner, \
         patch("lab_control_gui.qwen_robot_client._plate_inventory", return_value=_inventory()):
        selected = choose_tool("清空盘子，然后把乒乓球放到盘子里", model="qwen3.8-max")
    assert selected["tool_calls"][-1]["arguments"] == {
        "pick_label": "乒乓球", "place_label": "盘子"}
    planner.assert_called_once()


def test_missing_ball_aborts_before_execution(tmp_path: Path):
    image = tmp_path / "rgb.png"
    image.write_bytes(b"image")
    response = {"content": "", "tool_calls": []}
    with patch("lab_control_gui.qwen_robot_client.observe",
               return_value={"rgb_path": str(image), "observation_dir": str(tmp_path)}), \
         patch("lab_control_gui.qwen_robot_client.chat_with_tools", return_value=response), \
         patch("lab_control_gui.qwen_robot_client._plate_inventory") as inventory:
        with pytest.raises(ValueError, match="后续步骤"):
            choose_tool("清空盘子，然后把乒乓球放到盘子里", model="qwen3.8-flash")
    inventory.assert_not_called()


def test_explicit_destination_expands_flash_single_call(tmp_path: Path):
    image = tmp_path / "rgb.png"
    image.write_bytes(b"image")
    response = {"content": "", "tool_calls": [{"function": {
        "name": "pick_and_place_target", "arguments": json.dumps({
            "pick_label": "橙色物体", "place_label": "绿色方块附近"}, ensure_ascii=False)}}]}
    with patch("lab_control_gui.qwen_robot_client.observe",
               return_value={"rgb_path": str(image), "observation_dir": str(tmp_path)}), \
         patch("lab_control_gui.qwen_robot_client.chat_with_tools", return_value=response), \
         patch("lab_control_gui.qwen_robot_client._plate_inventory", return_value=_inventory()):
        selected = choose_tool("清空盘子里的物品放到绿色方块附近", model="qwen3.8-flash")
    assert len(selected["tool_calls"]) == 2
    assert all(call["arguments"]["place_label"] == "绿色方块附近"
               for call in selected["tool_calls"])


def test_inventory_rejects_object_outside_plate(tmp_path: Path):
    image = tmp_path / "rgb.png"
    image.write_bytes(b"image")
    payload = _inventory()
    payload["items"][1]["bbox_2d"] = [750, 300, 900, 500]
    with patch("lab_control_gui.qwen_robot_client.chat_completion",
               return_value=json.dumps(payload, ensure_ascii=False)):
        with pytest.raises(ValueError, match="不明确目标"):
            _plate_inventory(image, model="qwen3.8-flash", need_apple=False)


def test_explicit_destination_requires_planner_destination():
    with pytest.raises(ValueError, match="指定放置位置"):
        _clear_plan_from_inventory("清空盘子里的物品放到绿色方块附近", [], _inventory())


def test_later_step_refreshes_bbox_on_new_observation(tmp_path: Path):
    current = tmp_path / "current"
    original = tmp_path / "original"
    current.mkdir()
    original.mkdir()
    cv2.imwrite(str(current / "rgb.png"), np.zeros((480, 640, 3), dtype=np.uint8))
    (current / "observation.json").write_text(json.dumps({"image_size": [640, 480]}))
    inventory = {"items": [{"label": "紫薯", "bbox_2d": [370, 300, 520, 550]}]}

    class PickReached(Exception):
        pass

    with patch("lab_control_gui.qwen_robot_client._plate_inventory", return_value=inventory) as refreshed, \
         patch("lab_control_gui.robot_skills._camera_transform_base", return_value=np.eye(4)), \
         patch("lab_control_gui.robot_skills._empty_table_geometry",
               return_value=({"bbox_xywh": [1, 1, 20, 20]}, {})), \
         patch("lab_control_gui.robot_skills.pick", side_effect=PickReached) as pick:
        with pytest.raises(PickReached):
            pick_and_place_target(
                pick_label="紫色物体", place_label="桌面空白处",
                observation_dir=str(current), pick_bbox_2d=[360, 290, 510, 540],
                pick_bbox_source=str(original))
    refreshed.assert_called_once()
    assert pick.call_args.kwargs["bbox_xywh"] == [236, 144, 96, 119]
