"""ROS 2 Action server for bounded LFP101ST water dosing."""

from __future__ import annotations

import math
from threading import Event, Lock
from typing import Optional

import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_srvs.srv import Trigger

from irs42_test import Irs42Client, Irs42Error
from pump_interfaces.action import DispenseWater

from .dosing import DosingCancelled, DosingFeedback, Irs42Doser


class PumpNode(Node):
    def __init__(self) -> None:
        super().__init__("lfp101st_pump")
        default_port = (
            "/dev/serial/by-id/"
            "usb-FTDI_FT231X_USB_UART_DU0DH3B7-if00-port0"
        )
        self.declare_parameter("port", default_port)
        self.declare_parameter("baudrate", 9600)
        self.declare_parameter("slave", 1)
        self.declare_parameter("serial_timeout_s", 0.6)
        self.declare_parameter("ml_per_revolution", 0.0)
        self.declare_parameter("direction", 1)
        self.declare_parameter("max_volume_ml", 1000.0)
        self.declare_parameter("max_motor_rpm", 60.0)
        self.declare_parameter("start_speed_rpm", 1)
        self.declare_parameter("accel_ms", 500)
        self.declare_parameter("decel_ms", 500)
        self.declare_parameter("startup_timeout_s", 3.0)
        self.declare_parameter("max_duration_s", 600.0)
        self.declare_parameter("poll_interval_s", 0.1)
        self.declare_parameter("hardware_enabled", False)
        self.declare_parameter("verbose_modbus", False)

        self._state_lock = Lock()
        self._goal_reserved = False
        self._stop_requested = Event()
        self._active_client: Optional[Irs42Client] = None
        callback_group = ReentrantCallbackGroup()
        self._action_server = ActionServer(
            self,
            DispenseWater,
            "dispense_water",
            execute_callback=self._execute,
            goal_callback=self._on_goal,
            cancel_callback=self._on_cancel,
            callback_group=callback_group,
        )
        self._stop_service = self.create_service(
            Trigger,
            "emergency_stop",
            self._on_emergency_stop,
            callback_group=callback_group,
        )
        if self.get_parameter("hardware_enabled").value:
            self.get_logger().warning(
                "真机控制已启用。发出 Action 前请确认管路、容器和急停。"
            )
        else:
            self.get_logger().warning(
                "hardware_enabled=false：所有加水目标都会被拒绝。"
            )

    def _on_goal(self, request: DispenseWater.Goal) -> GoalResponse:
        calibration = float(self.get_parameter("ml_per_revolution").value)
        max_volume = float(self.get_parameter("max_volume_ml").value)
        max_rpm = float(self.get_parameter("max_motor_rpm").value)
        if not bool(self.get_parameter("hardware_enabled").value):
            self.get_logger().error("拒绝加水：hardware_enabled=false")
            return GoalResponse.REJECT
        if not math.isfinite(calibration) or calibration <= 0:
            self.get_logger().error("拒绝加水：必须先标定 ml_per_revolution")
            return GoalResponse.REJECT
        if (
            not math.isfinite(request.volume_ml)
            or request.volume_ml <= 0
            or request.volume_ml > max_volume
        ):
            self.get_logger().error(
                f"拒绝加水：volume_ml 必须在 (0, {max_volume}] 范围内"
            )
            return GoalResponse.REJECT
        if (
            not math.isfinite(request.motor_rpm)
            or request.motor_rpm < 1
            or request.motor_rpm > max_rpm
        ):
            self.get_logger().error(
                f"拒绝加水：motor_rpm 必须在 [1, {max_rpm}] 范围内"
            )
            return GoalResponse.REJECT
        with self._state_lock:
            if self._goal_reserved:
                self.get_logger().error("拒绝加水：已有目标正在执行")
                return GoalResponse.REJECT
            self._goal_reserved = True
        return GoalResponse.ACCEPT

    def _on_cancel(self, _goal_handle) -> CancelResponse:
        self._stop_requested.set()
        return CancelResponse.ACCEPT

    def _publish_feedback(
        self, goal_handle, feedback_data: DosingFeedback
    ) -> None:
        message = DispenseWater.Feedback()
        message.progress = feedback_data.progress
        message.elapsed_s = feedback_data.elapsed_s
        message.actual_motor_rpm = feedback_data.actual_motor_rpm
        message.measured_pulse_delta = feedback_data.measured_pulse_delta
        goal_handle.publish_feedback(message)

    def _execute(self, goal_handle) -> DispenseWater.Result:
        request = goal_handle.request
        result = DispenseWater.Result()
        self._stop_requested.clear()
        client = Irs42Client(
            str(self.get_parameter("port").value),
            int(self.get_parameter("baudrate").value),
            timeout=float(self.get_parameter("serial_timeout_s").value),
            verbose=bool(self.get_parameter("verbose_modbus").value),
        )
        with self._state_lock:
            self._active_client = client
        try:
            client.open()
            doser = Irs42Doser(client, int(self.get_parameter("slave").value))
            self.get_logger().info(
                f"开始加水：{request.volume_ml:.3f} mL，"
                f"电机速度 {request.motor_rpm:.1f} rpm"
            )
            outcome = doser.dispense(
                volume_ml=request.volume_ml,
                motor_rpm=request.motor_rpm,
                ml_per_revolution=float(
                    self.get_parameter("ml_per_revolution").value
                ),
                direction=int(self.get_parameter("direction").value),
                start_speed_rpm=int(self.get_parameter("start_speed_rpm").value),
                accel_ms=int(self.get_parameter("accel_ms").value),
                decel_ms=int(self.get_parameter("decel_ms").value),
                startup_timeout_s=float(
                    self.get_parameter("startup_timeout_s").value
                ),
                max_duration_s=float(self.get_parameter("max_duration_s").value),
                poll_interval_s=float(
                    self.get_parameter("poll_interval_s").value
                ),
                cancel_requested=lambda: (
                    self._stop_requested.is_set()
                    or goal_handle.is_cancel_requested
                ),
                feedback=lambda data: self._publish_feedback(goal_handle, data),
            )
            result.success = True
            result.estimated_volume_ml = outcome.estimated_volume_ml
            result.commanded_pulses = outcome.commanded_pulses
            result.measured_pulse_delta = outcome.measured_pulse_delta
            result.message = "加水动作完成；体积为按标定值计算的估计值"
            goal_handle.succeed()
            self.get_logger().info(result.message)
        except DosingCancelled as exc:
            result.success = False
            result.message = str(exc)
            goal_handle.canceled()
            self.get_logger().warning(f"加水已取消：{exc}")
        except (Irs42Error, ValueError) as exc:
            result.success = False
            result.message = str(exc)
            goal_handle.abort()
            self.get_logger().error(f"加水失败并已执行停止/释放：{exc}")
        except Exception as exc:  # keep an unexpected failure from skipping cleanup
            result.success = False
            result.message = f"未预期错误: {exc}"
            goal_handle.abort()
            self.get_logger().error(result.message)
        finally:
            try:
                client.close()
            finally:
                with self._state_lock:
                    self._active_client = None
                    self._goal_reserved = False
                self._stop_requested.clear()
        return result

    def _on_emergency_stop(
        self, _request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        self._stop_requested.set()
        with self._state_lock:
            client = self._active_client
        if client is None:
            response.success = True
            response.message = "当前没有由本节点执行的加水动作"
            return response
        try:
            slave = int(self.get_parameter("slave").value)
            client.write_register(slave, 0x0038, 1)
            client.write_register(slave, 0x0037, 0)
            client.write_register(slave, 0x0039, 0)
            response.success = True
            response.message = "已发送急停、清除启动和释放电机命令"
        except Irs42Error as exc:
            response.success = False
            response.message = f"急停通信失败，请立即切断驱动器电源：{exc}"
            self.get_logger().error(response.message)
        return response

    def emergency_shutdown(self) -> None:
        """Best-effort stop for Ctrl+C or process shutdown."""
        self._stop_requested.set()
        with self._state_lock:
            client = self._active_client
        if client is None:
            return
        try:
            slave = int(self.get_parameter("slave").value)
            client.write_register(slave, 0x0038, 1)
            client.write_register(slave, 0x0037, 0)
            client.write_register(slave, 0x0039, 0)
        except Exception as exc:
            self.get_logger().error(
                f"关闭节点时无法停止泵，请立即切断驱动器电源：{exc}"
            )

    def destroy_node(self) -> None:
        self._action_server.destroy()
        super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = PumpNode()
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        node.get_logger().warning("收到 Ctrl+C，尝试急停并释放泵电机")
        node.emergency_shutdown()
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
