"""Finite-volume dosing built on the existing IRS42 Modbus client."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable, List, Optional

from irs42_test import (
    Irs42Client,
    Irs42Error,
    Snapshot,
    _split_signed32,
    read_snapshot,
    signed16,
    signed32,
)


class DosingCancelled(Irs42Error):
    """Raised when a caller requests cancellation during a dose."""


@dataclass(frozen=True)
class DosingOutcome:
    commanded_pulses: int
    measured_pulse_delta: int
    estimated_volume_ml: float
    elapsed_s: float


@dataclass(frozen=True)
class DosingFeedback:
    progress: float
    elapsed_s: float
    actual_motor_rpm: int
    measured_pulse_delta: int


def _validate_idle(snapshot: Snapshot) -> None:
    drive_fault = (snapshot.faults[2] << 16) | snapshot.faults[1]
    if snapshot.state & 0x40 or snapshot.status[7] or any(snapshot.faults):
        raise Irs42Error(
            "开始前驱动器存在报警："
            f"状态=0x{snapshot.state:04X}, 错误=0x{snapshot.status[7]:04X}, "
            f"通讯故障=0x{snapshot.faults[0]:04X}, 驱动故障=0x{drive_fault:08X}"
        )
    if snapshot.state & 0x02:
        raise Irs42Error("驱动器已经在运动，拒绝接管当前动作")
    if snapshot.open_loop is None or snapshot.open_loop[1] < 200:
        raise Irs42Error("无法读取有效的电机细分值")


def _cleanup_position(
    client: Irs42Client,
    slave: int,
    original_motion: Optional[List[int]],
    emergency: bool,
) -> List[str]:
    """Stop, release and restore volatile settings; return cleanup warnings."""
    warnings: List[str] = []

    def attempt(label: str, operation: Callable[[], None]) -> None:
        try:
            operation()
        except (Irs42Error, KeyboardInterrupt) as exc:
            warnings.append(f"{label}失败: {exc}")

    attempt(
        "急停命令" if emergency else "停止命令",
        lambda: client.write_register(slave, 0x0038, 1 if emergency else 0),
    )
    if emergency:
        time.sleep(0.08)
    attempt("清除启动命令", lambda: client.write_register(slave, 0x0037, 0))
    attempt("释放电机", lambda: client.write_register(slave, 0x0039, 0))

    if original_motion is None or len(original_motion) < 10:
        if original_motion is not None:
            warnings.append("原运动参数长度不足，无法完整恢复")
        return warnings

    attempt(
        "恢复运动参数",
        lambda: client.write_registers(slave, 0x0030, original_motion[:7]),
    )
    attempt(
        "恢复停止设置",
        lambda: client.write_register(slave, 0x0038, original_motion[8]),
    )
    attempt(
        "恢复上电自使能设置",
        lambda: client.write_register(slave, 0x0039, original_motion[9] & 0x0002),
    )
    attempt("清除位置命令", lambda: client.write_register(slave, 0x003A, 0))
    return warnings


class Irs42Doser:
    """Run one bounded, relative-position dose on an IRS42 drive."""

    def __init__(self, client: Irs42Client, slave: int = 1) -> None:
        self.client = client
        self.slave = slave

    def dispense(
        self,
        *,
        volume_ml: float,
        motor_rpm: float,
        ml_per_revolution: float,
        direction: int,
        start_speed_rpm: int,
        accel_ms: int,
        decel_ms: int,
        startup_timeout_s: float,
        max_duration_s: float,
        poll_interval_s: float,
        cancel_requested: Callable[[], bool] = lambda: False,
        feedback: Callable[[DosingFeedback], None] = lambda _feedback: None,
    ) -> DosingOutcome:
        if not math.isfinite(volume_ml) or volume_ml <= 0:
            raise ValueError("加水体积必须为有限正数")
        if not math.isfinite(motor_rpm) or not 1 <= motor_rpm <= 3000:
            raise ValueError("电机速度必须在 1..3000 rpm 范围内")
        if not math.isfinite(ml_per_revolution) or ml_per_revolution <= 0:
            raise ValueError("ml_per_revolution 必须先标定为有限正数")
        if direction not in (-1, 1):
            raise ValueError("direction 只能是 1 或 -1")
        if not 1 <= start_speed_rpm <= round(motor_rpm):
            raise ValueError("start_speed_rpm 必须在 1..motor_rpm 范围内")
        if not 0 <= accel_ms <= 2000 or not 0 <= decel_ms <= 2000:
            raise ValueError("加减速时间必须在 0..2000 ms 范围内")
        for name, value in (
            ("startup_timeout_s", startup_timeout_s),
            ("max_duration_s", max_duration_s),
            ("poll_interval_s", poll_interval_s),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} 必须为有限正数")

        before = read_snapshot(self.client, self.slave)
        _validate_idle(before)
        microsteps = before.open_loop[1]  # type: ignore[index]
        revolutions = volume_ml / ml_per_revolution
        pulses = direction * int(round(revolutions * microsteps))
        if pulses == 0:
            raise ValueError("目标体积小于一个驱动脉冲所代表的体积")
        if not -0x8000_0000 <= pulses <= 0x7FFF_FFFF:
            raise ValueError("目标体积换算后的脉冲数超出驱动器范围")

        expected_s = revolutions / motor_rpm * 60.0
        required_timeout = expected_s + (accel_ms + decel_ms) / 1000.0 + 2.0
        if required_timeout > max_duration_s:
            raise ValueError(
                f"预计动作需要约 {required_timeout:.1f}s，超过最大运行时间 "
                f"{max_duration_s:.1f}s"
            )

        original_motion = list(before.motion)
        configured = False
        completed = False
        start_position = before.position
        started_at = time.monotonic()
        low, high = _split_signed32(pulses)
        try:
            temporary = [
                start_speed_rpm,
                accel_ms,
                decel_ms,
                int(round(motor_rpm)),
                low,
                high,
                0,  # relative position mode
            ]
            configured = True
            self.client.write_registers(self.slave, 0x0030, temporary)
            self.client.write_register(self.slave, 0x0038, 0)
            enable_value = (before.motion[9] & 0x0002) | 0x0001
            self.client.write_register(self.slave, 0x0039, enable_value)
            self.client.write_register(self.slave, 0x0037, 0x02)

            saw_motion = False
            motion_finished = False
            deadline = started_at + min(max_duration_s, max(3.0, required_timeout))
            startup_deadline = started_at + startup_timeout_s
            last_position = start_position
            while time.monotonic() < deadline:
                if cancel_requested():
                    raise DosingCancelled("收到取消或停止请求")

                status = self.client.read_register(self.slave, 0x0004)
                actual_rpm = signed16(self.client.read_register(self.slave, 0x0006))
                error = self.client.read_register(self.slave, 0x0007)
                pos_low, pos_high = self.client.read_registers(self.slave, 0x000B, 2)
                last_position = signed32(pos_low, pos_high)
                comm_fault = self.client.read_register(self.slave, 0x019A)
                drive_low, drive_high = self.client.read_registers(
                    self.slave, 0x019C, 2
                )
                if status & 0x40 or error or comm_fault or drive_low or drive_high:
                    raise Irs42Error(
                        "加水期间驱动器报警："
                        f"状态=0x{status:04X}, 错误=0x{error:04X}, "
                        f"通讯故障=0x{comm_fault:04X}, "
                        f"驱动故障=0x{drive_high:04X}{drive_low:04X}"
                    )

                delta = 0 if start_position is None else last_position - start_position
                elapsed = time.monotonic() - started_at
                progress = min(1.0, abs(delta) / abs(pulses))
                feedback(DosingFeedback(progress, elapsed, actual_rpm, delta))

                moving = bool(status & 0x02)
                if moving or actual_rpm:
                    saw_motion = True
                elif saw_motion:
                    motion_finished = True
                    break
                elif start_position is not None and delta == pulses:
                    motion_finished = True
                    break
                elif time.monotonic() >= startup_deadline:
                    raise Irs42Error(
                        f"启动后 {startup_timeout_s:.1f}s 仍未检测到运动"
                    )
                time.sleep(poll_interval_s)
            else:
                raise Irs42Error(f"加水动作超过 {max_duration_s:.1f}s 安全时限")

            final_delta = 0 if start_position is None else last_position - start_position
            if not motion_finished:
                raise Irs42Error("驱动器未报告位置动作完成")
            if final_delta != pulses:
                raise Irs42Error(
                    f"内部位置计数不符：目标 {pulses}，实际变化 {final_delta}"
                )
            completed = True
            elapsed = time.monotonic() - started_at
            estimated_ml = abs(final_delta) / microsteps * ml_per_revolution
            return DosingOutcome(pulses, final_delta, estimated_ml, elapsed)
        finally:
            if configured:
                warnings = _cleanup_position(
                    self.client,
                    self.slave,
                    original_motion,
                    emergency=not completed,
                )
                if warnings:
                    raise Irs42Error("；".join(warnings))
