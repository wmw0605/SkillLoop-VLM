"""Publish checked UR5 grasp hand-eye and gripper TCP static TFs from YAML."""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class StaticFrame:
    parent: str
    child: str
    translation_m: tuple[float, float, float]
    rotation_xyzw: tuple[float, float, float, float]


def load_tf_config(path: Path) -> tuple[StaticFrame, StaticFrame]:
    """Validate both transforms before publishing either one."""
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"无法读取 TF 配置 {path}: {exc}") from exc
    if not isinstance(document, dict):
        raise ValueError("TF 配置必须是 YAML 映射")

    def parse(label: str, parent: str, child: str) -> StaticFrame:
        item = document.get(label)
        if not isinstance(item, dict):
            raise ValueError(f"TF 配置缺少 {label}")
        if item.get("parent") != parent or item.get("child") != child:
            raise ValueError(f"{label} 坐标系必须为 {parent} -> {child}")

        def numbers(key: str, count: int) -> tuple[float, ...]:
            values = item.get(key)
            if not isinstance(values, (list, tuple)) or len(values) != count:
                raise ValueError(f"{label}.{key} 必须包含 {count} 个数字")
            if any(isinstance(value, bool) for value in values):
                raise ValueError(f"{label}.{key} 不允许布尔值")
            try:
                result = tuple(float(value) for value in values)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{label}.{key} 必须包含数字") from exc
            if not all(math.isfinite(value) for value in result):
                raise ValueError(f"{label}.{key} 含无效数值")
            return result

        translation = numbers("translation_m", 3)
        rotation = numbers("rotation_xyzw", 4)
        norm = math.sqrt(sum(value * value for value in rotation))
        if not math.isclose(norm, 1.0, abs_tol=0.01):
            raise ValueError(f"{label}.rotation_xyzw 不是单位四元数")
        if label == "gripper_tcp" and not 0.05 <= math.sqrt(
            sum(value * value for value in translation)
        ) <= 0.40:
            raise ValueError("gripper_tcp 平移距离超出 0.05–0.40 m，请核对单位和实测值")
        return StaticFrame(parent, child, translation, tuple(value / norm for value in rotation))

    return (
        parse("hand_eye", "tool0", "camera_color_optical_frame"),
        parse("gripper_tcp", "tool0", "gripper_tcp"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish UR5 grasp static TFs from YAML")
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    frames = load_tf_config(args.config)

    import rclpy
    from geometry_msgs.msg import TransformStamped
    from rclpy.executors import ExternalShutdownException
    from rclpy.time import Time
    from tf2_ros import Buffer, StaticTransformBroadcaster, TransformListener

    rclpy.init()
    node = rclpy.create_node("ur5_grasp_tf_environment")
    try:
        buffer = Buffer()
        listener = TransformListener(buffer, node, spin_thread=False)
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.05)
            existing = [
                f"{frame.parent}->{frame.child}"
                for frame in frames
                if buffer.can_transform(frame.parent, frame.child, Time())
            ]
            if existing:
                raise RuntimeError(
                    "已有 TF 发布者，拒绝重复发布：" + ", ".join(existing)
                    + "；请先停止旧的 easy_handeye2/static_transform_publisher"
                )
        broadcaster = StaticTransformBroadcaster(node)
        messages = []
        for frame in frames:
            message = TransformStamped()
            message.header.stamp = node.get_clock().now().to_msg()
            message.header.frame_id = frame.parent
            message.child_frame_id = frame.child
            (message.transform.translation.x,
             message.transform.translation.y,
             message.transform.translation.z) = frame.translation_m
            (message.transform.rotation.x,
             message.transform.rotation.y,
             message.transform.rotation.z,
             message.transform.rotation.w) = frame.rotation_xyzw
            messages.append(message)
            node.get_logger().info(
                f"Publishing {frame.parent} -> {frame.child}: "
                f"t={frame.translation_m}, q={frame.rotation_xyzw}"
            )
        broadcaster.sendTransform(messages)
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
