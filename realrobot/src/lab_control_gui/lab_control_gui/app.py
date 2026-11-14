#!/usr/bin/env python3
"""Qt control panel for the UR5/Robotiq laboratory setup."""

from __future__ import annotations

import math
import os
import re
import shlex
import signal
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml
from PyQt5.QtCore import QObject, QProcess, QTimer, pyqtSignal
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

import rclpy
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import Pose, PoseStamped
from moveit_msgs.srv import GetCartesianPath
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from robotiq_2f_gripper_msgs.action import MoveTwoFingerGripper
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener
from trajectory_msgs.msg import JointTrajectoryPoint
from ur_msgs.srv import SetSpeedSliderFraction

from .tf_environment import load_tf_config
from .qwen_robot_gui import RobotClientPanel


JOINT_NAMES = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]
WAYPOINT_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,63}$")
MAX_GUI_SPEED_PERCENT = 30
STATIONARY_LIMIT_RAD_S = 0.01
STATE_MAX_AGE_S = 1.0


class RosBridge(QObject):
    log = pyqtSignal(str)
    motion_finished = pyqtSignal(bool, str)
    gripper_finished = pyqtSignal(bool, str)
    program_finished = pyqtSignal(bool, str)

    def __init__(self) -> None:
        super().__init__()
        self.node: Node = rclpy.create_node("lab_control_gui")
        self.latest_joint_state: Optional[JointState] = None
        self.latest_joint_monotonic = 0.0
        self.latest_tcp_pose: Optional[PoseStamped] = None
        self.latest_tcp_monotonic = 0.0
        self.motion_goal_handle = None
        self.gripper_goal_handle = None

        self.node.create_subscription(
            JointState, "/joint_states", self._joint_state_cb, qos_profile_sensor_data
        )
        self.node.create_subscription(
            PoseStamped,
            "/tcp_pose_broadcaster/pose",
            self._tcp_pose_cb,
            qos_profile_sensor_data,
        )
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self.node, spin_thread=False)

        self.motion_client = ActionClient(
            self.node,
            FollowJointTrajectory,
            "/scaled_joint_trajectory_controller/follow_joint_trajectory",
        )
        self.gripper_client = ActionClient(
            self.node,
            MoveTwoFingerGripper,
            "/robotiq_2f_gripper_action",
        )
        self.speed_client = self.node.create_client(
            SetSpeedSliderFraction,
            "/io_and_status_controller/set_speed_slider",
        )
        self.play_client = self.node.create_client(Trigger, "/dashboard_client/play")
        self.cartesian_client = self.node.create_client(
            GetCartesianPath, "/compute_cartesian_path"
        )

    def _joint_state_cb(self, msg: JointState) -> None:
        self.latest_joint_state = msg
        self.latest_joint_monotonic = time.monotonic()

    def _tcp_pose_cb(self, msg: PoseStamped) -> None:
        self.latest_tcp_pose = msg
        self.latest_tcp_monotonic = time.monotonic()

    def spin_once(self) -> None:
        try:
            if rclpy.ok():
                rclpy.spin_once(self.node, timeout_sec=0.0)
        except Exception as exc:
            if rclpy.ok():
                self.log.emit(f"ROS spin 异常：{exc}")

    def joint_state_age(self) -> float:
        if self.latest_joint_state is None:
            return math.inf
        return time.monotonic() - self.latest_joint_monotonic

    def canonical_joint_state(self) -> Tuple[List[float], List[float]]:
        msg = self.latest_joint_state
        if msg is None or self.joint_state_age() > STATE_MAX_AGE_S:
            raise RuntimeError("没有新鲜的 /joint_states；请先启动并连接 UR 驱动")
        position_by_name = dict(zip(msg.name, msg.position))
        velocity_by_name = dict(zip(msg.name, msg.velocity))
        missing = [name for name in JOINT_NAMES if name not in position_by_name]
        if missing:
            raise RuntimeError("/joint_states 缺少关节：" + ", ".join(missing))
        positions = [float(position_by_name[name]) for name in JOINT_NAMES]
        velocities = [float(velocity_by_name.get(name, 0.0)) for name in JOINT_NAMES]
        return positions, velocities

    def current_tool0_transform(self):
        try:
            return self.tf_buffer.lookup_transform(
                "base", "tool0", Time(), timeout=Duration(seconds=0.05)
            )
        except TransformException:
            return None

    def has_transform(self, parent: str, child: str) -> bool:
        return self.tf_buffer.can_transform(parent, child, Time())

    def servers(self) -> Tuple[bool, bool, bool, bool, bool]:
        if not rclpy.ok():
            return False, False, False, False, False
        try:
            return (
                self.motion_client.server_is_ready(),
                self.gripper_client.server_is_ready(),
                self.speed_client.service_is_ready(),
                self.play_client.service_is_ready(),
                self.cartesian_client.service_is_ready(),
            )
        except Exception:
            return False, False, False, False, False

    def play_external_control(self) -> None:
        if not self.play_client.service_is_ready():
            self.program_finished.emit(False, "Dashboard play 服务不可用")
            return
        future = self.play_client.call_async(Trigger.Request())

        def done(call_future):
            try:
                result = call_future.result()
                self.program_finished.emit(bool(result.success), result.message)
            except Exception as exc:  # ROS future surfaces transport errors here
                self.program_finished.emit(False, str(exc))

        future.add_done_callback(done)

    def command_gripper(self, position: float, speed: float, force: float) -> None:
        if not self.gripper_client.server_is_ready():
            self.gripper_finished.emit(False, "夹爪 action server 不可用")
            return
        goal = MoveTwoFingerGripper.Goal()
        goal.target_position = float(position)
        goal.target_speed = float(speed)
        goal.target_force = float(force)
        future = self.gripper_client.send_goal_async(goal)

        def goal_response(goal_future):
            try:
                handle = goal_future.result()
                if not handle.accepted:
                    self.gripper_finished.emit(False, "夹爪目标被拒绝")
                    return
                self.gripper_goal_handle = handle
                result_future = handle.get_result_async()
                result_future.add_done_callback(gripper_result)
            except Exception as exc:
                self.gripper_finished.emit(False, str(exc))

        def gripper_result(result_future):
            try:
                wrapped = result_future.result()
                success = bool(wrapped.result.success)
                text = "夹爪动作完成" if success else "夹爪驱动报告失败"
                self.gripper_finished.emit(success, text)
            except Exception as exc:
                self.gripper_finished.emit(False, str(exc))
            finally:
                self.gripper_goal_handle = None

        future.add_done_callback(goal_response)

    def move_to(self, positions: List[float], speed_percent: int, duration_s: float) -> None:
        if not self.motion_client.server_is_ready():
            self.motion_finished.emit(
                False, "轨迹 action server 不可用；请启动 UR 驱动并运行 External Control"
            )
            return
        if not self.speed_client.service_is_ready():
            self.motion_finished.emit(False, "UR 速度服务不可用")
            return

        request = SetSpeedSliderFraction.Request()
        request.speed_slider_fraction = float(speed_percent) / 100.0
        speed_future = self.speed_client.call_async(request)

        def speed_done(call_future):
            try:
                response = call_future.result()
                if not response.success:
                    self.motion_finished.emit(False, "UR 拒绝设置速度滑块")
                    return
                self._send_trajectory(positions, duration_s)
            except Exception as exc:
                self.motion_finished.emit(False, f"设置速度失败：{exc}")

        speed_future.add_done_callback(speed_done)

    def _send_trajectory(self, positions: List[float], duration_s: float) -> None:
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = list(JOINT_NAMES)
        point = JointTrajectoryPoint()
        point.positions = [float(value) for value in positions]
        point.velocities = [0.0] * len(JOINT_NAMES)
        point.time_from_start = Duration(seconds=float(duration_s)).to_msg()
        goal.trajectory.points = [point]
        future = self.motion_client.send_goal_async(goal)

        def goal_response(goal_future):
            try:
                handle = goal_future.result()
                if not handle.accepted:
                    self.motion_finished.emit(False, "机械臂轨迹目标被拒绝")
                    return
                self.motion_goal_handle = handle
                self.log.emit("机械臂轨迹已接受，正在执行")
                result_future = handle.get_result_async()
                result_future.add_done_callback(motion_result)
            except Exception as exc:
                self.motion_finished.emit(False, str(exc))

        def motion_result(result_future):
            try:
                wrapped = result_future.result()
                result = wrapped.result
                success = result.error_code == FollowJointTrajectory.Result.SUCCESSFUL
                text = result.error_string or (
                    "已到达目标点" if success else f"轨迹错误码 {result.error_code}"
                )
                self.motion_finished.emit(success, text)
            except Exception as exc:
                self.motion_finished.emit(False, str(exc))
            finally:
                self.motion_goal_handle = None

        future.add_done_callback(goal_response)


    def move_cartesian(self, axis: str, distance_m: float, speed_percent: int) -> None:
        """Plan a straight tool0 translation in the robot base frame."""
        if not self.cartesian_client.service_is_ready():
            self.motion_finished.emit(False, "MoveIt 笛卡尔路径服务不可用")
            return
        if not self.motion_client.server_is_ready():
            self.motion_finished.emit(False, "轨迹控制器不可用")
            return
        if not self.speed_client.service_is_ready():
            self.motion_finished.emit(False, "UR 速度服务不可用")
            return
        transform = self.current_tool0_transform()
        if transform is None:
            self.motion_finished.emit(False, "没有可用的 base 到 tool0 变换")
            return
        try:
            positions, _ = self.canonical_joint_state()
        except Exception as exc:
            self.motion_finished.emit(False, str(exc))
            return

        request = GetCartesianPath.Request()
        request.header.frame_id = "base"
        request.group_name = "ur_manipulator"
        request.link_name = "tool0"
        request.start_state.joint_state.name = list(JOINT_NAMES)
        request.start_state.joint_state.position = positions
        request.start_state.is_diff = True

        current = transform.transform
        target = Pose()
        target.position.x = current.translation.x
        target.position.y = current.translation.y
        target.position.z = current.translation.z
        target.orientation = current.rotation
        setattr(target.position, axis, getattr(target.position, axis) + float(distance_m))
        request.waypoints = [target]
        request.max_step = min(0.002, max(0.0005, abs(distance_m) / 5.0))
        request.jump_threshold = 2.0
        request.revolute_jump_threshold = 0.20
        request.avoid_collisions = True

        future = self.cartesian_client.call_async(request)

        def path_done(path_future):
            try:
                response = path_future.result()
                if response.error_code.val != 1:
                    self.motion_finished.emit(
                        False, f"MoveIt 路径计算失败，错误码 {response.error_code.val}"
                    )
                    return
                if response.fraction < 0.999:
                    self.motion_finished.emit(
                        False, f"只规划出 {response.fraction * 100.0:.1f}% 的直线路径，拒绝执行"
                    )
                    return
                trajectory = response.solution.joint_trajectory
                if not trajectory.points:
                    self.motion_finished.emit(False, "MoveIt 返回了空轨迹")
                    return
                start_by_name = dict(zip(JOINT_NAMES, positions))
                ordered_start = [start_by_name[name] for name in trajectory.joint_names]
                self._retime_cartesian_trajectory(
                    trajectory, abs(distance_m), ordered_start
                )
                self._set_speed_and_send_trajectory(trajectory, speed_percent)
            except Exception as exc:
                self.motion_finished.emit(False, f"笛卡尔路径处理失败：{exc}")

        future.add_done_callback(path_done)

    @staticmethod
    def _retime_cartesian_trajectory(
        trajectory, distance_m: float, start_positions: List[float]
    ) -> None:
        """Apply conservative Cartesian and joint timing before UR speed scaling."""
        point_count = len(trajectory.points)
        cartesian_step_time = max(0.4, distance_m / 0.05) / point_count
        elapsed = 0.0
        previous = list(start_positions)
        for point in trajectory.points:
            joint_step = max(
                abs(float(target) - float(actual))
                for target, actual in zip(point.positions, previous)
            )
            elapsed += max(0.02, cartesian_step_time, joint_step / 0.30)
            whole = int(elapsed)
            point.time_from_start.sec = whole
            point.time_from_start.nanosec = int((elapsed - whole) * 1_000_000_000)
            point.velocities = []
            point.accelerations = []
            previous = list(point.positions)
        trajectory.points[-1].velocities = [0.0] * len(trajectory.joint_names)

    def _set_speed_and_send_trajectory(self, trajectory, speed_percent: int) -> None:
        request = SetSpeedSliderFraction.Request()
        request.speed_slider_fraction = float(speed_percent) / 100.0
        future = self.speed_client.call_async(request)

        def speed_done(speed_future):
            try:
                response = speed_future.result()
                if not response.success:
                    self.motion_finished.emit(False, "UR 拒绝设置速度滑块")
                    return
                goal = FollowJointTrajectory.Goal()
                goal.trajectory = trajectory
                goal_future = self.motion_client.send_goal_async(goal)
                goal_future.add_done_callback(goal_response)
            except Exception as exc:
                self.motion_finished.emit(False, f"设置速度失败：{exc}")

        def goal_response(goal_future):
            try:
                handle = goal_future.result()
                if not handle.accepted:
                    self.motion_finished.emit(False, "笛卡尔微调轨迹被拒绝")
                    return
                self.motion_goal_handle = handle
                self.log.emit("笛卡尔微调轨迹已接受")
                result_future = handle.get_result_async()
                result_future.add_done_callback(result_done)
            except Exception as exc:
                self.motion_finished.emit(False, str(exc))

        def result_done(result_future):
            try:
                wrapped = result_future.result()
                result = wrapped.result
                success = result.error_code == FollowJointTrajectory.Result.SUCCESSFUL
                text = result.error_string or (
                    "笛卡尔微调完成" if success else f"轨迹错误码 {result.error_code}"
                )
                self.motion_finished.emit(success, text)
            except Exception as exc:
                self.motion_finished.emit(False, str(exc))
            finally:
                self.motion_goal_handle = None

        future.add_done_callback(speed_done)

    def cancel_motion(self) -> None:
        if self.motion_goal_handle is None:
            self.log.emit("当前没有可取消的机械臂轨迹")
            return
        future = self.motion_goal_handle.cancel_goal_async()
        future.add_done_callback(lambda _: self.log.emit("已发送轨迹取消请求"))

    def shutdown(self) -> None:
        self.motion_client.destroy()
        self.gripper_client.destroy()
        self.node.destroy_node()


class DriverProcess(QObject):
    log = pyqtSignal(str)
    state_changed = pyqtSignal()

    def __init__(self, label: str, command: str) -> None:
        super().__init__()
        self.label = label
        self.command = command
        self.process = QProcess(self)
        self.process.setProcessChannelMode(QProcess.MergedChannels)
        self.process.readyReadStandardOutput.connect(self._drain_output)
        self.process.started.connect(self._started)
        self.process.finished.connect(self._finished)
        self.process.errorOccurred.connect(self._error)

    def is_running(self) -> bool:
        return self.process.state() != QProcess.NotRunning

    def start(self) -> None:
        if self.is_running():
            self.log.emit(f"{self.label} 已由本界面启动")
            return
        self.process.start("/bin/bash", ["-lc", self.command])

    def stop(self) -> None:
        if not self.is_running():
            self.log.emit(f"{self.label} 没有由本界面启动的进程")
            return
        self.log.emit(f"正在关闭 {self.label}…")
        self.process.terminate()
        if not self.process.waitForFinished(4000):
            self.process.kill()
            self.process.waitForFinished(2000)

    def _started(self) -> None:
        self.log.emit(f"{self.label} 启动命令已运行")
        self.state_changed.emit()

    def _finished(self, exit_code: int, _status) -> None:
        self.log.emit(f"{self.label} 已退出（代码 {exit_code}）")
        self.state_changed.emit()

    def _error(self, _error) -> None:
        self.log.emit(f"{self.label} 进程错误：{self.process.errorString()}")
        self.state_changed.emit()

    def _drain_output(self) -> None:
        text = bytes(self.process.readAllStandardOutput()).decode(errors="replace")
        for line in text.splitlines():
            if any(marker in line for marker in ("ERROR", "FATAL", "Traceback", "RuntimeError", "ValueError")):
                self.log.emit(f"{self.label}: {line.strip()}")


class MainWindow(QMainWindow):
    def __init__(self, bridge: RosBridge) -> None:
        super().__init__()
        self.bridge = bridge
        self.motion_busy = False
        self.gripper_busy = False
        self.ai_busy = False

        workspace = Path(os.environ.get("WMW_WS", str(Path.home() / "wmw_ws")))
        self.default_waypoints = workspace / "config" / "waypoints.yaml"
        calibration = workspace / "config" / "ur5_calibration.yaml"
        self.tf_config = workspace / "config" / "ur5_grasp_tf.yaml"
        workspace_setup = workspace / "install" / "setup.bash"

        ur_command = (
            "source /opt/ros/humble/setup.bash && "
            f"source {workspace_setup} && "
            "export ROS_LOG_DIR=/tmp/wmw_ur_ros_logs && "
            "exec ros2 launch ur_robot_driver ur_control.launch.py "
            "ur_type:=ur5 robot_ip:=192.168.1.211 "
            f"kinematics_params_file:={calibration} launch_rviz:=false"
        )
        moveit_command = (
            "source /opt/ros/humble/setup.bash && "
            "source /home/rvl/collect_datasets_ws/install/setup.bash && "
            f"source {workspace_setup} && "
            "export ROS_LOG_DIR=/tmp/wmw_moveit_ros_logs && "
            "exec ros2 launch ur_moveit_config ur_moveit.launch.py "
            "ur_type:=ur5 launch_rviz:=false launch_servo:=false"
        )
        gripper_command = (
            "source /opt/ros/humble/setup.bash && "
            "source /home/rvl/collect_datasets_ws/install/setup.bash && "
            "export ROS_LOG_DIR=/tmp/wmw_gripper_ros_logs && "
            "exec ros2 launch robotiq_2f_gripper_hardware "
            "robotiq_2f_gripper_launch.py serial_port:=/dev/robotiq_gripper "
            "baudrate:=115200 slave_address:=9 rviz2:=false"
        )
        tf_command = (
            "source /opt/ros/humble/setup.bash && "
            f"source {shlex.quote(str(workspace_setup))} && "
            f"export PYTHONPATH={shlex.quote(str(workspace / 'src/lab_control_gui'))}:\"${{PYTHONPATH:-}}\" && "
            "export ROS_LOG_DIR=/tmp/wmw_grasp_tf_ros_logs && "
            "mkdir -p \"$ROS_LOG_DIR\" && "
            f"exec {shlex.quote(str(workspace / '.venv/bin/python'))} "
            "-m lab_control_gui.tf_environment "
            f"--config {shlex.quote(str(self.tf_config))}"
        )
        self.ur_process = DriverProcess("UR5 驱动", ur_command)
        self.moveit_process = DriverProcess("MoveIt", moveit_command)
        self.gripper_process = DriverProcess("夹爪驱动", gripper_command)
        self.tf_process = DriverProcess("抓取 TF（手眼+夹爪）", tf_command)

        self.setWindowTitle("UR5 实验流程与 AI 任务面板")
        self.resize(1040, 940)
        self._build_ui()
        self._connect_signals()
        self.reload_waypoints()

        self.spin_timer = QTimer(self)
        self.spin_timer.timeout.connect(self.bridge.spin_once)
        self.spin_timer.start(20)
        self.status_timer = QTimer(self)
        self.status_timer.timeout.connect(self.refresh_status)
        self.status_timer.start(500)
        self.refresh_status()

    def _build_ui(self) -> None:
        root = QWidget()
        layout = QVBoxLayout(root)

        warning = QLabel(
            "安全提示：关节点位不做环境碰撞规划；笛卡尔微调仅检查机器人模型自碰撞。运动前必须确认人员、货架、软管和容器均不在路径中；急停与示教器限制始终优先。"
        )
        warning.setWordWrap(True)
        warning.setStyleSheet(
            "QLabel { background:#fff3cd; color:#7a4b00; padding:10px; border:1px solid #e3b341; }"
        )
        layout.addWidget(warning)

        driver_group = QGroupBox("驱动与连接")
        driver_grid = QGridLayout(driver_group)
        self.ur_status = QLabel("UR5：未连接")
        self.moveit_status = QLabel("MoveIt：未启动")
        self.gripper_status = QLabel("夹爪：未连接")
        self.tf_status = QLabel("抓取 TF：未发布")
        self.ur_start = QPushButton("启动 UR5 驱动")
        self.ur_stop = QPushButton("关闭 UR5 驱动")
        self.play_button = QPushButton("运行 External Control")
        self.moveit_start = QPushButton("启动 MoveIt")
        self.moveit_stop = QPushButton("关闭 MoveIt")
        self.gripper_start = QPushButton("启动夹爪驱动")
        self.gripper_stop = QPushButton("关闭夹爪驱动")
        self.tf_start = QPushButton("准备抓取 TF 环境")
        self.tf_stop = QPushButton("关闭抓取 TF")
        driver_grid.addWidget(self.ur_status, 0, 0)
        driver_grid.addWidget(self.ur_start, 0, 1)
        driver_grid.addWidget(self.ur_stop, 0, 2)
        driver_grid.addWidget(self.play_button, 0, 3)
        driver_grid.addWidget(self.moveit_status, 1, 0)
        driver_grid.addWidget(self.moveit_start, 1, 1)
        driver_grid.addWidget(self.moveit_stop, 1, 2)
        driver_grid.addWidget(self.gripper_status, 2, 0)
        driver_grid.addWidget(self.gripper_start, 2, 1)
        driver_grid.addWidget(self.gripper_stop, 2, 2)
        driver_grid.addWidget(self.tf_status, 3, 0)
        driver_grid.addWidget(self.tf_start, 3, 1)
        driver_grid.addWidget(self.tf_stop, 3, 2)
        layout.addWidget(driver_group)

        gripper_group = QGroupBox("夹爪")
        gripper_grid = QGridLayout(gripper_group)
        self.gripper_speed = QDoubleSpinBox()
        self.gripper_speed.setRange(0.01, 1.0)
        self.gripper_speed.setSingleStep(0.05)
        self.gripper_speed.setValue(0.10)
        self.gripper_force = QDoubleSpinBox()
        self.gripper_force.setRange(0.01, 1.0)
        self.gripper_force.setSingleStep(0.05)
        self.gripper_force.setValue(0.20)
        self.open_button = QPushButton("打开夹爪（0.14 m）")
        self.close_button = QPushButton("关闭夹爪（0.00 m）")
        gripper_grid.addWidget(QLabel("速度比例"), 0, 0)
        gripper_grid.addWidget(self.gripper_speed, 0, 1)
        gripper_grid.addWidget(QLabel("力比例"), 0, 2)
        gripper_grid.addWidget(self.gripper_force, 0, 3)
        gripper_grid.addWidget(self.open_button, 1, 0, 1, 2)
        gripper_grid.addWidget(self.close_button, 1, 2, 1, 2)
        layout.addWidget(gripper_group)

        waypoint_group = QGroupBox("点位记录")
        waypoint_layout = QVBoxLayout(waypoint_group)
        file_row = QHBoxLayout()
        self.waypoint_file = QLineEdit(str(self.default_waypoints))
        self.browse_button = QPushButton("选择文件")
        self.reload_button = QPushButton("刷新")
        file_row.addWidget(QLabel("点位文件"))
        file_row.addWidget(self.waypoint_file, 1)
        file_row.addWidget(self.browse_button)
        file_row.addWidget(self.reload_button)
        waypoint_layout.addLayout(file_row)
        record_row = QHBoxLayout()
        self.record_name = QLineEdit()
        self.record_name.setPlaceholderText("例如 vessel_above；仅字母、数字和下划线")
        self.record_button = QPushButton("记录当前位置")
        record_row.addWidget(QLabel("新点位名称"))
        record_row.addWidget(self.record_name, 1)
        record_row.addWidget(self.record_button)
        waypoint_layout.addLayout(record_row)
        layout.addWidget(waypoint_group)

        motion_group = QGroupBox("回到已记录位置")
        motion_grid = QGridLayout(motion_group)
        self.waypoint_combo = QComboBox()
        self.speed_percent = QSpinBox()
        self.speed_percent.setRange(1, MAX_GUI_SPEED_PERCENT)
        self.speed_percent.setSuffix(" %")
        self.speed_percent.setValue(5)
        self.path_clear = QCheckBox("我已确认夹爪状态合适，且整条运动路径无人、无障碍物")
        self.move_button = QPushButton("执行关节运动")
        self.cancel_button = QPushButton("取消当前运动")
        self.cancel_button.setStyleSheet("QPushButton { color:#a00000; }")
        self.waypoint_detail = QPlainTextEdit()
        self.waypoint_detail.setReadOnly(True)
        self.waypoint_detail.setMaximumHeight(100)
        motion_grid.addWidget(QLabel("目标点位"), 0, 0)
        motion_grid.addWidget(self.waypoint_combo, 0, 1)
        motion_grid.addWidget(QLabel("UR 速度上限"), 0, 2)
        motion_grid.addWidget(self.speed_percent, 0, 3)
        motion_grid.addWidget(self.waypoint_detail, 1, 0, 1, 4)
        motion_grid.addWidget(self.path_clear, 2, 0, 1, 4)
        motion_grid.addWidget(self.move_button, 3, 0, 1, 3)
        motion_grid.addWidget(self.cancel_button, 3, 3)
        layout.addWidget(motion_group)

        cartesian_group = QGroupBox("末端笛卡尔微调（基座坐标系，保持姿态）")
        cartesian_grid = QGridLayout(cartesian_group)
        self.tcp_position_label = QLabel("tool0: 未连接")
        self.cartesian_step_cm = QDoubleSpinBox()
        self.cartesian_step_cm.setRange(0.1, 5.0)
        self.cartesian_step_cm.setDecimals(1)
        self.cartesian_step_cm.setSingleStep(0.1)
        self.cartesian_step_cm.setValue(0.5)
        self.cartesian_step_cm.setSuffix(" cm")
        self.cartesian_clear = QCheckBox("我已确认所选方向和移动距离安全")
        self.cartesian_buttons = {}
        directions = [
            ("X−", "x", -1.0),
            ("X+", "x", 1.0),
            ("Y−", "y", -1.0),
            ("Y+", "y", 1.0),
            ("Z− 下", "z", -1.0),
            ("Z+ 上", "z", 1.0),
        ]
        cartesian_grid.addWidget(self.tcp_position_label, 0, 0, 1, 4)
        cartesian_grid.addWidget(QLabel("单次移动距离"), 1, 0)
        cartesian_grid.addWidget(self.cartesian_step_cm, 1, 1)
        note = QLabel("X/Y 方向以机器人 base 坐标为准；首次请用 0.1 cm 确认实际方向。")
        note.setWordWrap(True)
        cartesian_grid.addWidget(note, 1, 2, 1, 2)
        for index, (label, axis, sign_value) in enumerate(directions):
            button = QPushButton(label)
            button.clicked.connect(
                lambda _checked=False, a=axis, s=sign_value: self.execute_cartesian_jog(a, s)
            )
            self.cartesian_buttons[label] = button
            cartesian_grid.addWidget(button, 2 + index // 3, index % 3)
        cartesian_grid.addWidget(self.cartesian_clear, 4, 0, 1, 4)
        layout.addWidget(cartesian_group)

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(500)
        layout.addWidget(QLabel("运行日志"))
        layout.addWidget(self.log_view, 1)
        self.qwen_panel = RobotClientPanel()
        self.tabs = QTabWidget()
        self.tabs.addTab(root, "UR5 手动控制")
        self.tabs.addTab(self.qwen_panel, "Qwen 自然语言任务")
        central = QWidget()
        central_layout = QVBoxLayout(central)
        self.shared_status = QLabel("正在读取机器人状态…")
        self.shared_status.setWordWrap(True)
        central_layout.addWidget(self.shared_status)
        central_layout.addWidget(self.tabs, 1)
        self.setCentralWidget(central)

    def _connect_signals(self) -> None:
        self.ur_start.clicked.connect(self.ur_process.start)
        self.ur_stop.clicked.connect(self.ur_process.stop)
        self.moveit_start.clicked.connect(self.moveit_process.start)
        self.moveit_stop.clicked.connect(self.moveit_process.stop)
        self.gripper_start.clicked.connect(self.gripper_process.start)
        self.gripper_stop.clicked.connect(self.gripper_process.stop)
        self.tf_start.clicked.connect(self.start_tf_environment)
        self.tf_stop.clicked.connect(self.stop_tf_environment)
        self.play_button.clicked.connect(self._play_external_control)
        self.open_button.clicked.connect(lambda: self._gripper_command(0.14, "打开"))
        self.close_button.clicked.connect(lambda: self._gripper_command(0.0, "关闭"))
        self.browse_button.clicked.connect(self.browse_waypoints)
        self.reload_button.clicked.connect(self.reload_waypoints)
        self.record_button.clicked.connect(self.record_waypoint)
        self.waypoint_combo.currentTextChanged.connect(self.show_waypoint_detail)
        self.move_button.clicked.connect(self.execute_motion)
        self.cancel_button.clicked.connect(self._cancel_current_motion)
        self.qwen_panel.task_active_changed.connect(self._ai_task_changed)
        self.qwen_panel.cancel_requested.connect(lambda: self.append_log("已请求取消 AI 当前动作"))

        self.bridge.log.connect(self.append_log)
        self.bridge.motion_finished.connect(self._motion_finished)
        self.bridge.gripper_finished.connect(self._gripper_finished)
        self.bridge.program_finished.connect(self._program_finished)
        self.ur_process.log.connect(self.append_log)
        self.moveit_process.log.connect(self.append_log)
        self.gripper_process.log.connect(self.append_log)
        self.tf_process.log.connect(self.append_log)
        self.ur_process.state_changed.connect(self.refresh_status)
        self.moveit_process.state_changed.connect(self.refresh_status)
        self.gripper_process.state_changed.connect(self.refresh_status)
        self.tf_process.state_changed.connect(self.refresh_status)

    def append_log(self, text: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        self.log_view.appendPlainText(f"[{stamp}] {text}")

    def _ai_task_changed(self, active: bool) -> None:
        self.ai_busy = active
        self.append_log("AI 任务开始" if active else "AI 任务结束")
        self.refresh_status()

    def _cancel_current_motion(self) -> None:
        if self.ai_busy:
            self.qwen_panel.request_cancel()
        elif self.motion_busy:
            self.bridge.cancel_motion()

    def refresh_status(self) -> None:
        motion, gripper, speed_service, play_service, cartesian_service = self.bridge.servers()
        age = self.bridge.joint_state_age()
        ur_connected = age < 1.5
        self.ur_status.setText(
            "UR5：已连接" + ("，轨迹可用" if motion else "，等待 External Control")
            if ur_connected
            else "UR5：未连接"
        )
        self.gripper_status.setText("夹爪：action 可用" if gripper else "夹爪：未连接")
        tf_hand_eye = self.bridge.has_transform("tool0", "camera_color_optical_frame")
        tf_gripper = self.bridge.has_transform("tool0", "gripper_tcp")
        tf_complete = tf_hand_eye and tf_gripper
        tf_owner = "面板" if self.tf_process.is_running() else "外部"
        self.tf_status.setText(
            f"抓取 TF：已发布（{tf_owner}）" if tf_complete else
            f"抓取 TF：缺少{'手眼' if not tf_hand_eye else ''}"
            f"{'、' if not tf_hand_eye and not tf_gripper else ''}"
            f"{'夹爪 TCP' if not tf_gripper else ''}"
        )
        self.moveit_status.setText(
            "MoveIt：笛卡尔服务可用" if cartesian_service else "MoveIt：未就绪"
        )
        self.shared_status.setText("  |  ".join((
            self.ur_status.text(), self.moveit_status.text(),
            self.gripper_status.text(), self.tf_status.text(),
            "AI：执行中" if self.ai_busy else "AI：空闲",
        )))
        tool0_transform = self.bridge.current_tool0_transform() if ur_connected else None
        tcp_ready = tool0_transform is not None
        if tcp_ready:
            position = tool0_transform.transform.translation
            self.tcp_position_label.setText(
                f"tool0 / base: X={position.x:.4f} m, "
                f"Y={position.y:.4f} m, Z={position.z:.4f} m"
            )
        else:
            self.tcp_position_label.setText("tool0: 没有新鲜位姿")
        cartesian_enabled = (
            cartesian_service and motion and speed_service and tcp_ready
            and not self.motion_busy and not self.ai_busy and not self.gripper_busy
        )
        for button in self.cartesian_buttons.values():
            button.setEnabled(cartesian_enabled)
        self.play_button.setEnabled(play_service and not self.motion_busy and not self.ai_busy)
        self.open_button.setEnabled(gripper and not self.gripper_busy and not self.ai_busy and not self.motion_busy)
        self.close_button.setEnabled(gripper and not self.gripper_busy and not self.ai_busy and not self.motion_busy)
        self.record_button.setEnabled(ur_connected and not self.motion_busy and not self.ai_busy)
        self.move_button.setEnabled(motion and speed_service and not self.motion_busy and not self.ai_busy and not self.gripper_busy)
        self.cancel_button.setEnabled(self.motion_busy or self.ai_busy)
        self.cancel_button.setText("取消 AI 任务" if self.ai_busy else "取消当前运动")
        self.ur_start.setEnabled(not self.ur_process.is_running() and not self.moveit_process.is_running() and not self.motion_busy and not self.ai_busy)
        self.ur_stop.setEnabled(self.ur_process.is_running() and not self.moveit_process.is_running() and not self.motion_busy and not self.ai_busy)
        self.moveit_start.setEnabled(
            not self.moveit_process.is_running() and not self.motion_busy and not self.ai_busy
        )
        self.moveit_stop.setEnabled(
            self.moveit_process.is_running() and not self.motion_busy and not self.ai_busy
        )
        self.gripper_start.setEnabled(not self.gripper_process.is_running() and not self.ai_busy)
        self.gripper_stop.setEnabled(self.gripper_process.is_running() and not self.gripper_busy and not self.ai_busy)
        self.tf_start.setEnabled(not self.tf_process.is_running() and not (tf_hand_eye or tf_gripper) and not self.ai_busy)
        self.tf_stop.setEnabled(self.tf_process.is_running() and not self.ai_busy)
        self.qwen_panel.set_external_busy(self.motion_busy or self.gripper_busy)

    def start_tf_environment(self) -> None:
        try:
            frames = load_tf_config(self.tf_config)
        except ValueError as exc:
            QMessageBox.warning(self, "抓取 TF 配置错误", str(exc))
            return
        existing = [
            f"{frame.parent}->{frame.child}"
            for frame in frames if self.bridge.has_transform(frame.parent, frame.child)
        ]
        if existing:
            QMessageBox.warning(
                self, "发现重复 TF",
                "当前已有 TF：" + ", ".join(existing)
                + "\n请先停止旧的手眼/夹爪 TF 发布终端，再使用面板启动。"
            )
            return
        self.append_log(f"从 {self.tf_config} 发布手眼和夹爪 TCP；不发送机械臂运动指令")
        self.tf_process.start()

    def stop_tf_environment(self) -> None:
        self.tf_process.stop()
        self.bridge.tf_buffer.clear()

    def _play_external_control(self) -> None:
        self.append_log("请求示教器运行当前已加载的 External Control 程序")
        self.bridge.play_external_control()

    def _program_finished(self, success: bool, text: str) -> None:
        self.append_log(("External Control：" if success else "External Control 失败：") + text)

    def _gripper_command(self, position: float, action_name: str) -> None:
        if self.gripper_busy or self.ai_busy or self.motion_busy:
            return
        answer = QMessageBox.question(
            self,
            f"确认{action_name}夹爪",
            f"将以速度比例 {self.gripper_speed.value():.2f}、力比例 "
            f"{self.gripper_force.value():.2f} {action_name}夹爪。\n\n"
            "请确认手指周围无人、无工具，并观察瓶子是否会掉落。",
        )
        if answer != QMessageBox.Yes:
            return
        self.gripper_busy = True
        self.refresh_status()
        self.append_log(f"发送夹爪{action_name}命令")
        self.bridge.command_gripper(
            position, self.gripper_speed.value(), self.gripper_force.value()
        )

    def _gripper_finished(self, success: bool, text: str) -> None:
        self.gripper_busy = False
        self.refresh_status()
        self.append_log(("成功：" if success else "失败：") + text)
        if not success:
            QMessageBox.warning(self, "夹爪动作失败", text)

    def browse_waypoints(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self, "选择点位文件", self.waypoint_file.text(), "YAML (*.yaml *.yml)"
        )
        if filename:
            self.waypoint_file.setText(filename)
            self.reload_waypoints()

    def _load_document(self) -> dict:
        path = Path(self.waypoint_file.text()).expanduser()
        if not path.exists():
            raise RuntimeError(f"点位文件不存在：{path}")
        with path.open("r", encoding="utf-8") as stream:
            document = yaml.safe_load(stream) or {}
        waypoints = document.get("waypoints")
        if not isinstance(waypoints, dict):
            raise RuntimeError("YAML 中缺少 waypoints 映射")
        return document

    def reload_waypoints(self) -> None:
        current = self.waypoint_combo.currentText() if hasattr(self, "waypoint_combo") else ""
        try:
            document = self._load_document()
            names = list(document["waypoints"].keys())
        except Exception as exc:
            if hasattr(self, "log_view"):
                self.append_log(f"读取点位失败：{exc}")
            names = []
        self.waypoint_combo.blockSignals(True)
        self.waypoint_combo.clear()
        self.waypoint_combo.addItems(names)
        if current in names:
            self.waypoint_combo.setCurrentText(current)
        self.waypoint_combo.blockSignals(False)
        self.show_waypoint_detail(self.waypoint_combo.currentText())

    def show_waypoint_detail(self, name: str) -> None:
        if not name:
            self.waypoint_detail.clear()
            return
        try:
            waypoint = self._load_document()["waypoints"][name]
            values = waypoint.get("position_rad", [])
            description = waypoint.get("description", "")
            self.waypoint_detail.setPlainText(
                f"{description}\n关节角(rad): " + ", ".join(f"{float(v):.6f}" for v in values)
            )
        except Exception as exc:
            self.waypoint_detail.setPlainText(str(exc))

    def record_waypoint(self) -> None:
        name = self.record_name.text().strip()
        if not WAYPOINT_NAME_RE.fullmatch(name):
            QMessageBox.warning(
                self,
                "名称无效",
                "名称必须以英文字母开头，只能包含英文字母、数字和下划线，最多 64 个字符。",
            )
            return
        try:
            positions, velocities = self.bridge.canonical_joint_state()
        except Exception as exc:
            QMessageBox.warning(self, "无法记录", str(exc))
            return
        max_velocity = max(abs(value) for value in velocities)
        if max_velocity > STATIONARY_LIMIT_RAD_S:
            QMessageBox.warning(
                self,
                "机械臂尚未静止",
                f"最大关节速度为 {max_velocity:.5f} rad/s，请等待机械臂完全停止。",
            )
            return

        path = Path(self.waypoint_file.text()).expanduser()
        try:
            document = self._load_document()
        except Exception as exc:
            QMessageBox.warning(self, "无法记录", str(exc))
            return
        exists = name in document["waypoints"]
        if exists:
            answer = QMessageBox.question(
                self, "覆盖点位", f"点位 {name} 已存在，是否用当前位置覆盖？"
            )
            if answer != QMessageBox.Yes:
                return

        transform = self.bridge.current_tool0_transform()
        block = self._format_waypoint_block(name, positions, transform)
        try:
            original = path.read_text(encoding="utf-8")
            pattern = re.compile(
                rf"(?ms)^  {re.escape(name)}:\s*\n.*?(?=^  [A-Za-z][A-Za-z0-9_]*:\s*$|\Z)"
            )
            if pattern.search(original):
                updated = pattern.sub(block, original, count=1)
            else:
                updated = original.rstrip() + "\n\n" + block
            yaml.safe_load(updated)
            self._atomic_write(path, updated)
        except Exception as exc:
            QMessageBox.critical(self, "写入失败", str(exc))
            return

        self.append_log(f"已记录点位 {name}；最大关节速度 {max_velocity:.6f} rad/s")
        self.reload_waypoints()
        self.waypoint_combo.setCurrentText(name)

    @staticmethod
    def _format_waypoint_block(name: str, positions: List[float], transform) -> str:
        degrees = [math.degrees(value) for value in positions]
        lines = [
            f"  {name}:",
            '    description: "由 Qt 控制面板记录的实测位置"',
            f'    recorded_at: "{time.strftime("%Y-%m-%d %H:%M:%S")}"',
            "    joint_names:",
        ]
        lines.extend(f"      - {joint}" for joint in JOINT_NAMES)
        lines.append("    position_rad:")
        lines.extend(f"      - {value:.15g}" for value in positions)
        lines.append("    position_deg:")
        lines.extend(f"      - {value:.9f}" for value in degrees)
        if transform is None:
            lines.extend(
                [
                    "    measured_tcp_reference: null",
                    '    tcp_note: "记录时没有可用的 base -> tool0 TF"',
                ]
            )
        else:
            t = transform.transform.translation
            q = transform.transform.rotation
            lines.extend(
                [
                    "    measured_tcp_reference:",
                    "      frame_id: base",
                    "      child_frame_id: tool0",
                    "      position_m:",
                    f"        x: {t.x:.12f}",
                    f"        y: {t.y:.12f}",
                    f"        z: {t.z:.12f}",
                    "      orientation_xyzw:",
                    f"        x: {q.x:.12f}",
                    f"        y: {q.y:.12f}",
                    f"        z: {q.z:.12f}",
                    f"        w: {q.w:.12f}",
                    '      source: "机器人模型 TF(base -> tool0)，不是示教器活动 TCP"',
                    "      tcp_definition_verified: false",
                ]
            )
        return "\n".join(lines) + "\n"

    @staticmethod
    def _atomic_write(path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        old_mode = path.stat().st_mode if path.exists() else 0o644
        temporary_name = ""
        try:
            with tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", dir=path.parent, delete=False
            ) as stream:
                temporary_name = stream.name
                stream.write(text)
                stream.flush()
                os.fsync(stream.fileno())
            os.chmod(temporary_name, old_mode)
            os.replace(temporary_name, path)
        finally:
            if temporary_name and os.path.exists(temporary_name):
                os.unlink(temporary_name)

    def execute_cartesian_jog(self, axis: str, sign_value: float) -> None:
        if self.motion_busy or self.ai_busy or self.gripper_busy:
            return
        if not self.cartesian_clear.isChecked():
            QMessageBox.warning(
                self, "尚未确认安全", "请先确认所选基座坐标方向和移动距离安全。"
            )
            return
        try:
            _, velocities = self.bridge.canonical_joint_state()
            max_velocity = max(abs(value) for value in velocities)
            if max_velocity > STATIONARY_LIMIT_RAD_S:
                raise RuntimeError(
                    f"机械臂尚未静止，最大关节速度 {max_velocity:.5f} rad/s"
                )
            tool0_transform = self.bridge.current_tool0_transform()
            if tool0_transform is None:
                raise RuntimeError("没有可用的 base 到 tool0 变换")
        except Exception as exc:
            QMessageBox.warning(self, "不能微调", str(exc))
            return

        distance_cm = self.cartesian_step_cm.value() * sign_value
        distance_m = distance_cm / 100.0
        current = tool0_transform.transform.translation
        target_value = getattr(current, axis) + distance_m
        speed = self.speed_percent.value()
        estimated_duration = abs(distance_m) / (0.05 * speed / 100.0)
        direction_symbol = "+" if sign_value > 0 else "−"
        answer = QMessageBox.question(
            self,
            "确认末端直线微调",
            f"方向：基座坐标 {axis.upper()}{direction_symbol}\n"
            f"距离：{abs(distance_cm):.1f} cm\n"
            f"目标 {axis.upper()}：{target_value:.4f} m\n"
            f"UR 速度上限：{speed}%\n"
            f"预计时间：约 {estimated_duration:.1f} 秒\n\n"
            "末端姿态保持不变；MoveIt 只检查机器人模型自碰撞，"
            "不会识别现场货架、容器和人员。确认执行吗？",
        )
        if answer != QMessageBox.Yes:
            return

        self.motion_busy = True
        self.cartesian_clear.setChecked(False)
        self.path_clear.setChecked(False)
        self.refresh_status()
        self.append_log(
            f"规划基座坐标 {axis.upper()} 方向直线移动 {distance_cm:+.1f} cm，"
            f"速度上限 {speed}%"
        )
        self.bridge.move_cartesian(axis, distance_m, speed)

    def execute_motion(self) -> None:
        if self.motion_busy or self.ai_busy or self.gripper_busy:
            return
        name = self.waypoint_combo.currentText()
        if not name:
            QMessageBox.warning(self, "没有目标", "请选择目标点位。")
            return
        if not self.path_clear.isChecked():
            QMessageBox.warning(self, "尚未确认安全", "请先确认并勾选整条运动路径已经清空。")
            return
        try:
            current, velocities = self.bridge.canonical_joint_state()
            if max(abs(value) for value in velocities) > STATIONARY_LIMIT_RAD_S:
                raise RuntimeError("机械臂尚未静止，不能开始新的轨迹")
            waypoint = self._load_document()["waypoints"][name]
            positions = [float(value) for value in waypoint["position_rad"]]
            stored_names = waypoint.get("joint_names", JOINT_NAMES)
            if len(positions) != 6 or stored_names != JOINT_NAMES:
                raise RuntimeError("目标点位的关节数量或顺序不正确")
            if not all(math.isfinite(value) for value in positions):
                raise RuntimeError("目标点位含有非有限数值")
        except Exception as exc:
            QMessageBox.warning(self, "不能运动", str(exc))
            return

        max_delta = max(abs(target - actual) for target, actual in zip(positions, current))
        nominal_duration = max(2.0, max_delta / 0.5)
        speed = self.speed_percent.value()
        estimated_duration = nominal_duration * 100.0 / speed
        answer = QMessageBox.question(
            self,
            "最后确认机械臂运动",
            f"目标：{name}\nUR 速度上限：{speed}%\n"
            f"最大关节位移：{max_delta:.3f} rad\n"
            f"预计执行时间：约 {estimated_duration:.1f} 秒\n\n"
            "该轨迹是关节空间插值，不包含碰撞规划。确认执行吗？",
        )
        if answer != QMessageBox.Yes:
            return
        self.motion_busy = True
        self.path_clear.setChecked(False)
        self.refresh_status()
        self.append_log(f"准备移动到 {name}，速度上限 {speed}%")
        self.bridge.move_to(positions, speed, nominal_duration)

    def _motion_finished(self, success: bool, text: str) -> None:
        self.motion_busy = False
        self.refresh_status()
        self.append_log(("轨迹成功：" if success else "轨迹失败/取消：") + text)
        if not success:
            QMessageBox.warning(self, "机械臂轨迹未成功完成", text)

    def closeEvent(self, event) -> None:
        if self.ai_busy:
            answer = QMessageBox.question(
                self, "AI 任务仍在执行",
                "AI 任务仍在执行。是否请求取消？\n\n本次不会退出；请等待任务停止后再关闭窗口。",
            )
            if answer == QMessageBox.Yes:
                self.qwen_panel.request_cancel()
            event.ignore()
            return
        if self.motion_busy:
            answer = QMessageBox.question(
                self,
                "轨迹仍在执行",
                "机械臂轨迹仍在执行。是否发送取消请求？\n\n"
                "为避免突然断开驱动，本次不会退出；请等待机械臂停止后再关闭窗口。",
            )
            if answer == QMessageBox.Yes:
                self.bridge.cancel_motion()
            event.ignore()
            return
        if self.gripper_busy:
            QMessageBox.warning(self, "夹爪动作仍在执行", "请等待夹爪动作结束后再关闭窗口。")
            event.ignore()
            return
        self.qwen_panel.shutdown_idle()
        self.spin_timer.stop()
        self.status_timer.stop()
        self.gripper_process.stop()
        self.tf_process.stop()
        self.moveit_process.stop()
        self.ur_process.stop()
        event.accept()


def main(args=None) -> None:
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    app = QApplication(sys.argv)
    bridge = RosBridge()
    window = MainWindow(bridge)
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    signal.signal(signal.SIGTERM, lambda *_: app.quit())
    window.show()
    exit_code = app.exec_()
    bridge.shutdown()
    if rclpy.ok():
        rclpy.shutdown()
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
