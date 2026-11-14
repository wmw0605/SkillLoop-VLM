"""Qt front end for Qwen natural-language UR5 tools."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

from PyQt5.QtCore import QLibraryInfo, QProcess, QProcessEnvironment, Qt, pyqtSignal
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox, QPlainTextEdit,
    QPushButton, QVBoxLayout, QWidget,
)

class RobotClientPanel(QWidget):
    task_active_changed = pyqtSignal(bool)
    cancel_requested = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.process: QProcess | None = None
        self.external_busy = False
        self.task_active = False
        self.cancel_marker: Path | None = None
        self.cancel_pending = False
        self.phase = "idle"
        self.execute_after_plan = False
        self.stdout_buffer = ""
        self.stdout_line_buffer = ""
        self.stderr_line_buffer = ""
        self.pending_instruction = ""
        self.pending_model = ""
        self.pending_arguments: dict | None = None
        self.pending_tool: str | None = None
        self.pending_calls: list[dict] = []
        self.pending_index = 0
        self.pending_observation_dir: str | None = None
        self.held_pick_result: str | None = None

        layout = QVBoxLayout(self)

        settings = QGroupBox("模型与执行设置")
        form = QFormLayout(settings)
        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        self.model_combo.addItem(os.environ.get("DASHSCOPE_MODEL", "qwen3.8-flash"))
        self.model_combo.setToolTip("填写 DashScope 支持的模型名称；默认使用当前环境配置")
        form.addRow("Qwen 模型", self.model_combo)
        self.grasp_review_check = QCheckBox("启用抓取候选视觉复核")
        self.grasp_review_check.setChecked(True)
        self.grasp_review_check.setToolTip("关闭后使用通过深度、开口及方向筛选的最高分抓取候选；任务完成后的结果验证仍会执行")
        form.addRow("抓取前检查", self.grasp_review_check)
        self.task_review_check = QCheckBox("启用每步任务结果评估")
        self.task_review_check.setChecked(True)
        self.task_review_check.setToolTip("关闭后仍回到 home 并采集下一帧，但不调用视觉模型评估结果，也不自动重试失败动作")
        form.addRow("执行后检查", self.task_review_check)
        self.open_spin = QDoubleSpinBox()
        self.open_spin.setRange(0.001, 0.142)
        self.open_spin.setDecimals(3)
        self.open_spin.setSingleStep(0.005)
        self.open_spin.setValue(0.12)
        self.open_spin.setSuffix(" m")
        form.addRow("夹爪张开宽度", self.open_spin)
        self.speed_spin = QDoubleSpinBox()
        self.speed_spin.setRange(0.01, 1.00)
        self.speed_spin.setDecimals(2)
        self.speed_spin.setSingleStep(0.01)
        self.speed_spin.setValue(0.20)
        form.addRow("速度比例", self.speed_spin)
        self.release_spin = QDoubleSpinBox()
        self.release_spin.setRange(0.01, 0.20)
        self.release_spin.setDecimals(3)
        self.release_spin.setValue(0.08)
        self.release_spin.setSuffix(" m")
        form.addRow("放置释放高度", self.release_spin)
        self.press_spin = QDoubleSpinBox()
        self.press_spin.setRange(0.001, 0.030)
        self.press_spin.setDecimals(3)
        self.press_spin.setSingleStep(0.001)
        self.press_spin.setValue(0.005)
        self.press_spin.setSuffix(" m")
        form.addRow("按压深度", self.press_spin)
        self.press_approach_spin = QDoubleSpinBox()
        self.press_approach_spin.setRange(0.02, 0.20)
        self.press_approach_spin.setDecimals(3)
        self.press_approach_spin.setSingleStep(0.01)
        self.press_approach_spin.setValue(0.08)
        self.press_approach_spin.setSuffix(" m")
        form.addRow("按压接近高度", self.press_approach_spin)
        self.radial_travel_spin = QDoubleSpinBox()
        self.radial_travel_spin.setRange(0.005, 0.15)
        self.radial_travel_spin.setDecimals(3)
        self.radial_travel_spin.setSingleStep(0.005)
        self.radial_travel_spin.setValue(0.05)
        self.radial_travel_spin.setSuffix(" m")
        form.addRow("推拉行程", self.radial_travel_spin)
        self.radial_offset_spin = QDoubleSpinBox()
        self.radial_offset_spin.setRange(0.0, 0.10)
        self.radial_offset_spin.setDecimals(3)
        self.radial_offset_spin.setSingleStep(0.005)
        self.radial_offset_spin.setValue(0.03)
        self.radial_offset_spin.setSuffix(" m")
        form.addRow("推拉接触偏移", self.radial_offset_spin)
        self.radial_lead_spin = QDoubleSpinBox()
        self.radial_lead_spin.setRange(0.01, 0.12)
        self.radial_lead_spin.setDecimals(3)
        self.radial_lead_spin.setSingleStep(0.005)
        self.radial_lead_spin.setValue(0.04)
        self.radial_lead_spin.setSuffix(" m")
        form.addRow("推拉接触前距离", self.radial_lead_spin)
        self.radial_height_spin = QDoubleSpinBox()
        self.radial_height_spin.setRange(0.02, 0.20)
        self.radial_height_spin.setDecimals(3)
        self.radial_height_spin.setSingleStep(0.01)
        self.radial_height_spin.setValue(0.08)
        self.radial_height_spin.setSuffix(" m")
        form.addRow("推拉接近高度", self.radial_height_spin)
        layout.addWidget(settings)

        command_row = QHBoxLayout()
        self.instruction = QLineEdit()
        self.instruction.setPlaceholderText("例如：香蕉、放到盘子里、按下按钮、向外推盒子、拉近盒子")
        self.instruction.returnPressed.connect(self.start_execute)
        command_row.addWidget(self.instruction, 1)
        self.plan_button = QPushButton("仅分析工具")
        self.plan_button.clicked.connect(self.start_plan_only)
        command_row.addWidget(self.plan_button)
        self.execute_button = QPushButton("发送并执行")
        self.execute_button.clicked.connect(self.start_execute)
        command_row.addWidget(self.execute_button)
        self.cancel_button = QPushButton("取消 AI 任务")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.request_cancel)
        command_row.addWidget(self.cancel_button)
        layout.addLayout(command_row)

        self.status = QLabel("就绪。执行按钮会调用真实机械臂。")
        self.status.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        layout.addWidget(self.status)
        self.tool_label = QLabel("模型工具调用：尚无")
        self.tool_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.tool_label)

        layout.addWidget(QLabel("目标框可视化"))
        self.preview = QLabel("抓取开始后显示相机目标框")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setFixedSize(320, 240)
        self.preview.setStyleSheet("QLabel { border: 1px solid #888; background: #222; color: white; }")
        layout.addWidget(self.preview)
        self.preview_path = QLabel("")
        self.preview_path.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.preview_path)

        layout.addWidget(QLabel("运行日志"))
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        layout.addWidget(self.log, 1)

    def _append(self, text: str) -> None:
        if text:
            self.log.appendPlainText(text.rstrip("\n"))

    def _busy(self, value: bool) -> None:
        self.plan_button.setEnabled(not value)
        self.execute_button.setEnabled(not value and not self.external_busy)
        self.cancel_button.setEnabled(value and self.task_active and not self.cancel_pending)
        self.instruction.setEnabled(not value)
        self.model_combo.setEnabled(not value)
        self.grasp_review_check.setEnabled(not value)
        self.task_review_check.setEnabled(not value)
        self.open_spin.setEnabled(not value)
        self.speed_spin.setEnabled(not value)
        self.release_spin.setEnabled(not value)
        self.press_spin.setEnabled(not value)
        self.press_approach_spin.setEnabled(not value)
        self.radial_travel_spin.setEnabled(not value)
        self.radial_offset_spin.setEnabled(not value)
        self.radial_lead_spin.setEnabled(not value)
        self.radial_height_spin.setEnabled(not value)

    def set_external_busy(self, value: bool) -> None:
        self.external_busy = value
        self.execute_button.setEnabled(self.process is None and not value)

    def _set_task_active(self, value: bool) -> None:
        if self.task_active != value:
            self.task_active = value
            self.task_active_changed.emit(value)
        self.cancel_button.setEnabled(value and not self.cancel_pending)

    def request_cancel(self) -> None:
        if not self.task_active or self.cancel_pending:
            return
        self.cancel_pending = True
        self.cancel_button.setEnabled(False)
        if self.cancel_marker:
            self.cancel_marker.write_text("cancel\n", encoding="utf-8")
        self.status.setText("已请求取消 AI 任务；等待当前动作停止。")
        self._append("[取消] 已请求停止后续动作和当前轨迹。")
        self.cancel_requested.emit()
        if self.phase == "planning" and self.process is not None:
            self.process.kill()

    def shutdown_idle(self) -> None:
        if self.process is not None and self.phase == "planning" and not self.task_active:
            self.process.kill()
            self.process.waitForFinished(1000)

    def start_plan_only(self) -> None:
        self._start_plan(False)

    def start_execute(self) -> None:
        self._start_plan(True)

    def _start_plan(self, execute_after_plan: bool) -> None:
        if self.process is not None:
            return
        if execute_after_plan and self.external_busy:
            self.status.setText("手动运动或夹爪动作进行中，请等待完成。")
            return
        instruction = self.instruction.text().strip()
        model = self.model_combo.currentText().strip()
        if not instruction or not model:
            QMessageBox.warning(self, "缺少输入", "请输入机器人指令和模型名称。")
            return
        self.pending_instruction = instruction
        self.pending_model = model
        self.pending_arguments = None
        self.pending_tool = None
        self.pending_calls = []
        self.pending_index = 0
        self.pending_observation_dir = None
        self.execute_after_plan = execute_after_plan
        self.cancel_pending = False
        if execute_after_plan:
            self._set_task_active(True)
        self.tool_label.setText("模型工具调用：分析中…")
        self.preview.setText("正在采集当前画面")
        self.preview_path.setText("")
        self.status.setText("正在采集相机画面并调用 Qwen 分析…")
        self._append(f"\n[指令] {instruction}\n[模型] {model}")
        self._busy(True)
        command = ["--plan-only", "--once", instruction, "--model", model]
        if self.held_pick_result:
            command += ["--held-pick-result", self.held_pick_result]
        self._launch(command, "planning")

    def _launch(self, arguments: list[str], phase: str) -> None:
        process = QProcess(self)
        workspace = Path(__file__).resolve().parents[3]
        worker_python = workspace / ".venv" / "bin" / "python"
        process.setProgram(str(worker_python if worker_python.is_file() else sys.executable))
        process.setArguments(["-m", "lab_control_gui.qwen_robot_client", *arguments])
        process.setWorkingDirectory(str(workspace))
        environment = QProcessEnvironment.systemEnvironment()
        pythonpath = environment.value("PYTHONPATH")
        environment.insert("PYTHONPATH", f"{workspace / 'src' / 'lab_control_gui'}:{pythonpath}" if pythonpath else str(workspace / "src" / "lab_control_gui"))
        if phase == "executing":
            self.cancel_marker = Path(tempfile.gettempdir()) / f"wmw_ai_cancel_{os.getpid()}_{time.time_ns()}"
            environment.insert("WMW_ROBOT_CANCEL_FILE", str(self.cancel_marker))
        process.setProcessEnvironment(environment)
        process.readyReadStandardOutput.connect(self._read_stdout)
        process.readyReadStandardError.connect(self._read_stderr)
        process.finished.connect(self._finished)
        process.errorOccurred.connect(self._process_error)
        self.process = process
        self.phase = phase
        self.stdout_buffer = ""
        self.stdout_line_buffer = ""
        self.stderr_line_buffer = ""
        process.start()

    def _show_bbox(self, path: str) -> None:
        pixmap = QPixmap(path)
        if pixmap.isNull():
            self._append(f"无法加载目标框图片：{path}")
            return
        self.preview.setPixmap(pixmap.scaled(self.preview.size(), Qt.KeepAspectRatio,
                                             Qt.SmoothTransformation))
        self.preview_path.setText(path)

    def _read_stdout(self) -> None:
        if self.process is None:
            return
        chunk = bytes(self.process.readAllStandardOutput()).decode("utf-8", errors="replace")
        self.stdout_buffer += chunk
        if self.phase == "executing":
            self.stdout_line_buffer += chunk
            while "\n" in self.stdout_line_buffer:
                line, self.stdout_line_buffer = self.stdout_line_buffer.split("\n", 1)
                if line.startswith(("BBOX_VIS_PATH=", "GRASP_REVIEW_VIS_PATH=",
                                    "VERIFICATION_VIS_PATH=")):
                    self._show_bbox(line.partition("=")[2].strip())
                elif not line.startswith("TOOL_RESULT_JSON="):
                    self._append(line)

    def _read_stderr(self) -> None:
        if self.process is not None:
            chunk = bytes(self.process.readAllStandardError()).decode("utf-8", errors="replace")
            self.stderr_line_buffer += chunk
            while "\n" in self.stderr_line_buffer:
                line, self.stderr_line_buffer = self.stderr_line_buffer.split("\n", 1)
                if self.phase == "planning" and line.startswith("PLANNING_OBSERVATION_PATH="):
                    self._show_bbox(line.partition("=")[2].strip())
                    self.status.setText("相机采集完成，正在等待 Qwen 规划…")
                elif line:
                    self._append(line)

    def _process_error(self, _error) -> None:
        if self.process is not None:
            self._append(f"进程错误：{self.process.errorString()}")
            if _error == QProcess.FailedToStart:
                self.process.deleteLater()
                self.process = None
                self.phase = "idle"
                if self.cancel_marker:
                    self.cancel_marker.unlink(missing_ok=True)
                    self.cancel_marker = None
                self._set_task_active(False)
                self._busy(False)

    def _finished(self, exit_code: int, _exit_status) -> None:
        finished_process = self.process
        self._read_stdout()
        self._read_stderr()
        phase, output = self.phase, self.stdout_buffer
        self.process = None
        self.phase = "idle"
        if finished_process is not None:
            finished_process.deleteLater()
        if phase == "executing" and self.cancel_marker:
            self.cancel_marker.unlink(missing_ok=True)
            self.cancel_marker = None
        if exit_code != 0:
            self.status.setText(f"{phase} 失败（退出码 {exit_code}）；查看日志。")
            self._set_task_active(False)
            self._busy(False)
            return
        if phase == "planning":
            try:
                result = json.loads(output)
                self.pending_observation_dir = result.get("observation", {}).get("observation_dir")
                rgb_path = result.get("observation", {}).get("rgb_path")
                if rgb_path:
                    self._show_bbox(rgb_path)
                calls = result.get("tool_calls") or ([result["tool_call"]] if result.get("tool_call") else [])
                if not calls:
                    self.tool_label.setText("模型工具调用：无")
                    self._append(result.get("message", "模型没有选择工具。"))
                    self.status.setText("未执行机械臂。")
                    self._set_task_active(False)
                    self._busy(False)
                    return
                expected = {"pick_target": {"target_label"},
                            "place_target": {"target_label"},
                            "pick_and_place_target": {"pick_label", "place_label"},
                            "stack_target": {"pick_label", "base_label", "layer_index"},
                            "rotate": {"angle_deg"},
                            "rotate_target": {"target_label", "angle_deg"},
                            "press_target": {"target_label"},
                            "push": {"target_label"},
                            "pull": {"target_label"}}
                for call in calls:
                    name, args = call.get("name"), call.get("arguments")
                    if name not in expected or not isinstance(args, dict) or set(args) != expected[name]:
                        raise ValueError("模型工具调用不符合约定")
                    self._append(f"[工具] {name}({json.dumps(args, ensure_ascii=False)})")
                self.pending_calls = calls
                self.pending_index = 0
                self.pending_tool = calls[0]["name"]
                self.pending_arguments = calls[0]["arguments"]
                self.tool_label.setText(f"模型工具调用：{len(calls)} 次；" + ", ".join(call["name"] for call in calls))
                if self.execute_after_plan:
                    if self.cancel_pending:
                        self.status.setText("AI 任务已取消。")
                        self._set_task_active(False)
                        self._busy(False)
                    else:
                        self._start_tool()
                else:
                    self.status.setText("工具分析完成；未执行机械臂。")
                    self._set_task_active(False)
                    self._busy(False)
            except Exception as exc:
                self.status.setText("无法解析 Qwen 工具响应；未执行机械臂。")
                self._append(f"解析失败：{type(exc).__name__}: {exc}")
                self._set_task_active(False)
                self._busy(False)
        else:
            marker = "TOOL_RESULT_JSON="
            lines = [line for line in output.splitlines() if line.startswith(marker)]
            if lines:
                try:
                    result = json.loads(lines[-1][len(marker):])
                    name, result = result["name"], result["result"]
                    bbox_path = (result.get("target", {}).get("bbox_visualization_path")
                                 or result.get("place", {}).get("target", {}).get("bbox_visualization_path"))
                    if bbox_path:
                        self._show_bbox(bbox_path)
                    if name == "pick_target":
                        status = result["pick"]["execution_status"]
                        path = result["pick"]["result_path"]
                        if status == "pick_complete" and result.get("verification_status") in {"verified_complete", "verification_skipped"}:
                            self.held_pick_result = path
                        else:
                            self.held_pick_result = None
                    elif name == "place_target":
                        status = result["place"]["execution_status"]
                        path = result["result_path"]
                        if status == "place_complete":
                            self.held_pick_result = None
                    elif name in {"pick_and_place_target", "stack_target"}:
                        status = (result["home"]["execution_status"] if name == "stack_target"
                                  else result["place"]["place"]["execution_status"])
                        path = result["place"]["result_path"]
                        if status in {"place_complete", "home_complete"}:
                            self.held_pick_result = None
                    elif name == "rotate":
                        status = result["execution_status"]
                        path = result["result_path"]
                    elif name == "rotate_target":
                        status = result["rotation"]["execution_status"]
                        path = result["rotation"]["result_path"]
                        if result.get("released_after_rotation"):
                            self.held_pick_result = None
                    else:
                        status = result["execution_status"]
                        path = result["result_path"]
                    verification = result.get("verification", {})
                    if verification:
                        self._append(f"[视觉复核] {result['verification_status']}：{verification.get('reason', '')}")
                        self._append(f"[复核记录] {verification.get('record_path', '')}")
                        status = result["verification_status"]
                    elif result.get("verification_status") == "verification_skipped":
                        self._append("[任务结果评估] 已关闭；本步未由视觉模型验证。")
                        status = "verification_skipped"
                    if result.get("post_home_observation_dir"):
                        self.pending_observation_dir = result["post_home_observation_dir"]
                    self._append(f"[结果] {status}")
                    self._append(f"[记录] {path}")
                    if status not in {"verified_complete", "verification_skipped"}:
                        self.status.setText(f"执行未完成：{status}；已停止后续步骤。")
                    elif self.pending_index + 1 < len(self.pending_calls) and not self.cancel_pending:
                        self.pending_index += 1
                        next_call = self.pending_calls[self.pending_index]
                        self.pending_tool = next_call["name"]
                        self.pending_arguments = next_call["arguments"]
                        self.status.setText(f"已完成 {self.pending_index}/{len(self.pending_calls)}，执行下一步…")
                        self._start_tool()
                        return
                    self.status.setText(f"执行结束：{status}")
                except (ValueError, KeyError, TypeError) as exc:
                    self.status.setText(f"执行结束，但结果解析失败：{exc}")
            else:
                self.status.setText("执行结束，未收到结构化结果；查看日志。")
            self._set_task_active(False)
            self._busy(False)

    def _start_tool(self) -> None:
        if self.pending_arguments is None or self.pending_tool is None:
            self.status.setText("没有可执行的工具调用。")
            self._set_task_active(False)
            self._busy(False)
            return
        args = {**self.pending_arguments, "speed_fraction": self.speed_spin.value()}
        current_call = self.pending_calls[self.pending_index]
        if "pick_bbox_2d" in current_call:
            args["pick_bbox_2d"] = current_call["pick_bbox_2d"]
            args["pick_bbox_source"] = current_call["pick_bbox_source"]
            args["pick_outside_plate"] = current_call.get("pick_outside_plate", False)
        if self.pending_tool in {"pick_target", "pick_and_place_target", "rotate_target"}:
            args["review_model"] = self.pending_model
            args["grasp_review"] = self.grasp_review_check.isChecked()
        if self.pending_tool in {"pick_and_place_target", "stack_target"} and self.pending_observation_dir:
            args["observation_dir"] = self.pending_observation_dir
        if self.pending_tool == "stack_target" and self.pending_index > 0:
            previous = self.pending_calls[self.pending_index - 1]
            if previous["name"] != "stack_target":
                raise ValueError("堆叠前一步不是堆叠工具")
            args["support_label"] = previous["arguments"]["pick_label"]
            self._append("[重新观测] 使用回 home 后的复核画面定位下一层。")
        if self.pending_tool not in {"rotate", "press_target", "push", "pull"}:
            args["gripper_open"] = self.open_spin.value()
        if self.pending_tool == "place_target":
            if not self.held_pick_result:
                self.status.setText("当前没有已完成抓取记录，无法单独放置。")
                self._set_task_active(False)
                self._busy(False)
                return
            args["pick_result"] = self.held_pick_result
        if self.pending_tool in {"place_target", "pick_and_place_target"}:
            args["release_height"] = self.release_spin.value()
        if self.pending_tool == "rotate":
            if not self.held_pick_result:
                self.status.setText("当前没有已夹持物体的记录，无法旋转。")
                self._set_task_active(False)
                self._busy(False)
                return
            args["held_result"] = self.held_pick_result
        if self.pending_tool == "press_target":
            args["press_depth"] = self.press_spin.value()
            args["approach_height"] = self.press_approach_spin.value()
        if self.pending_tool in {"push", "pull"}:
            args["travel_distance"] = self.radial_travel_spin.value()
            args["contact_offset"] = self.radial_offset_spin.value()
            args["lead_distance"] = self.radial_lead_spin.value()
            args["approach_height"] = self.radial_height_spin.value()
        request = {"name": self.pending_tool, "arguments": args, "model": self.pending_model,
                   "verify_task": self.task_review_check.isChecked()}
        self.status.setText("正在执行机器人任务；请观察现场机械臂状态。")
        self._append(f"[执行] {json.dumps(request, ensure_ascii=False)}")
        self._launch(["--execute-tool-json", json.dumps(request, ensure_ascii=False)], "executing")

    def closeEvent(self, event) -> None:
        if self.process is not None and self.phase == "executing":
            QMessageBox.warning(self, "抓取运行中", "抓取命令仍在运行；请等待结束或使用现场急停。")
            event.ignore()
            return
        if self.process is not None:
            self.process.kill()
            self.process.waitForFinished(1000)
        super().closeEvent(event)


class RobotClientWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Qwen · UR5 机器人客户端")
        self.resize(800, 780)
        self.panel = RobotClientPanel()
        self.setCentralWidget(self.panel)

    def closeEvent(self, event) -> None:
        if self.panel.task_active:
            self.panel.request_cancel()
            event.ignore()
            return
        self.panel.shutdown_idle()
        super().closeEvent(event)


def main() -> None:
    # OpenCV's wheel overwrites this path on import; the GUI needs PyQt5's xcb.
    os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = QLibraryInfo.location(QLibraryInfo.PluginsPath)
    os.environ.pop("QT_QPA_FONTDIR", None)
    app = QApplication(sys.argv)
    window = RobotClientWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
