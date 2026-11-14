#!/usr/bin/env python3
"""Safe communication and motion test tool for an IRS42 drive.

The drive speaks Modbus-RTU over half-duplex RS-485.  The default command is
read-only diagnosis; any motion command must be explicitly requested with
--yes.
"""

from __future__ import annotations

import argparse
import math
import struct
import sys
import time
from dataclasses import dataclass
from threading import Lock
from typing import Any, List, Optional, Sequence, Tuple, Union


BAUD_CODES = {
    0: 9600,
    1: 14400,
    2: 19200,
    3: 38400,
    4: 115200,
    5: 128000,
    6: 256000,
}
PROBE_BAUDS = (9600, 115200, 14400, 19200, 38400, 128000, 256000)
SERIAL_FORMATS = {0: "8N1", 1: "8N2", 2: "8E1", 3: "8O1"}
EXCEPTION_CODES = {
    1: "CRC 校验错误",
    2: "功能码错误",
    3: "读取地址错误",
    4: "写入地址越界",
    5: "读取寄存器数量超过 16",
    6: "非法读写属性",
    7: "寄存器值超出范围",
}


class Irs42Error(Exception):
    """Base class for protocol and transport errors."""


class TransportError(Irs42Error):
    pass


class ProtocolError(Irs42Error):
    pass


class ModbusException(ProtocolError):
    def __init__(self, function: int, code: int):
        text = EXCEPTION_CODES.get(code, "未知异常")
        super().__init__(f"从站返回异常: 功能码 0x{function:02X}, 异常码 {code} ({text})")
        self.function = function
        self.code = code


def crc16_modbus(data: bytes) -> int:
    """Return the Modbus CRC-16 integer (wire order is low byte first)."""

    crc = 0xFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ 0xA001
            else:
                crc >>= 1
    return crc & 0xFFFF


def with_crc(payload: bytes) -> bytes:
    return payload + struct.pack("<H", crc16_modbus(payload))


def frame_hex(frame: bytes) -> str:
    return " ".join(f"{b:02X}" for b in frame)


def _check_slave(slave: int) -> None:
    if not 1 <= slave <= 247:
        raise ValueError("slave 地址必须在 1..247 之间")


def build_read_frame(slave: int, address: int, count: int = 1) -> bytes:
    _check_slave(slave)
    if not 0 <= address <= 0xFFFF:
        raise ValueError("寄存器地址必须在 0..65535 之间")
    if not 1 <= count <= 16:
        raise ValueError("一次最多读取 16 个寄存器")
    return with_crc(struct.pack(">BBHH", slave, 0x03, address, count))


def build_write_single_frame(slave: int, address: int, value: int) -> bytes:
    _check_slave(slave)
    if not 0 <= address <= 0xFFFF:
        raise ValueError("寄存器地址必须在 0..65535 之间")
    if not 0 <= value <= 0xFFFF:
        raise ValueError("单个寄存器值必须在 0..65535 之间")
    return with_crc(struct.pack(">BBHH", slave, 0x06, address, value))


def build_write_multiple_frame(
    slave: int, address: int, values: Sequence[int]
) -> bytes:
    _check_slave(slave)
    if not 0 <= address <= 0xFFFF:
        raise ValueError("寄存器地址必须在 0..65535 之间")
    if not 1 <= len(values) <= 123:
        raise ValueError("写入寄存器数量必须在 1..123 之间")
    if any(not 0 <= value <= 0xFFFF for value in values):
        raise ValueError("寄存器值必须在 0..65535 之间")
    payload = struct.pack(">BBHHB", slave, 0x10, address, len(values), 2 * len(values))
    payload += b"".join(struct.pack(">H", value) for value in values)
    return with_crc(payload)


def signed16(value: int) -> int:
    return value - 0x10000 if value & 0x8000 else value


def signed32(low_word: int, high_word: int) -> int:
    value = (high_word << 16) | low_word
    return value - 0x1_0000_0000 if value & 0x8000_0000 else value


def _split_signed32(value: int) -> Tuple[int, int]:
    if not -0x8000_0000 <= value <= 0x7FFF_FFFF:
        raise ValueError("脉冲数必须在有符号 32 位范围内")
    raw = value & 0xFFFF_FFFF
    return raw & 0xFFFF, (raw >> 16) & 0xFFFF


def _encode_signed16(value: int) -> int:
    """Encode a signed 16-bit register value in Modbus unsigned form."""

    if not -0x8000 <= value <= 0x7FFF:
        raise ValueError("有符号 16 位数超出范围")
    return value & 0xFFFF


class Irs42Client:
    """Small Modbus-RTU client tailored to the IRS42 register layout.

    ``serial_obj`` is injectable so protocol tests can run without hardware.
    The object only needs ``read``, ``write``, ``flush``, and buffer methods.
    """

    def __init__(
        self,
        port: str,
        baudrate: int = 9600,
        timeout: float = 0.6,
        inter_frame_delay: float = 0.025,
        serial_obj: Any = None,
        verbose: bool = False,
    ) -> None:
        self.port = port
        self.baudrate = baudrate
        self.timeout = max(0.05, timeout)
        # The manual specifies about 20 ms turnaround at 9600 baud.
        self.inter_frame_delay = max(0.0, inter_frame_delay)
        self.serial = serial_obj
        self.verbose = verbose
        self._lock = Lock()

    def open(self) -> "Irs42Client":
        if self.serial is not None:
            return self
        try:
            import serial  # type: ignore
        except ImportError as exc:
            raise TransportError(
                "缺少 pyserial，请先运行: python -m pip install -r requirements.txt"
            ) from exc
        try:
            self.serial = serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
                timeout=self.timeout,
                write_timeout=self.timeout,
            )
        except Exception as exc:  # pyserial uses platform-specific exceptions
            raise TransportError(f"无法打开串口 {self.port}: {exc}") from exc
        return self

    def close(self) -> None:
        if self.serial is not None and hasattr(self.serial, "close"):
            self.serial.close()
        self.serial = None

    def __enter__(self) -> "Irs42Client":
        return self.open()

    def __exit__(self, _typ: Any, _value: Any, _traceback: Any) -> None:
        self.close()

    def _require_serial(self) -> Any:
        if self.serial is None:
            self.open()
        return self.serial

    def _read_exact(self, size: int) -> bytes:
        ser = self._require_serial()
        result = bytearray()
        deadline = time.monotonic() + self.timeout
        while len(result) < size:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            # pyserial's timeout is configured on the port.  Limiting the
            # requested size and looping also works with simple test doubles.
            chunk = ser.read(size - len(result))
            if chunk:
                result.extend(chunk)
        if len(result) != size:
            raise TransportError(
                f"串口响应超时（需要 {size} 字节，实际 {len(result)} 字节）"
            )
        return bytes(result)

    def transact(self, request: bytes) -> bytes:
        if len(request) < 4:
            raise ValueError("Modbus 请求帧过短")
        ser = self._require_serial()
        with self._lock:
            try:
                if hasattr(ser, "reset_input_buffer"):
                    ser.reset_input_buffer()
                if self.inter_frame_delay:
                    time.sleep(self.inter_frame_delay)
                if self.verbose:
                    print(f">> {frame_hex(request)}")
                written = ser.write(request)
                if written is not None and written != len(request):
                    raise TransportError(f"串口只写入 {written}/{len(request)} 字节")
                if hasattr(ser, "flush"):
                    ser.flush()

                head = self._read_exact(3)
                function = head[1]
                if function & 0x80:
                    tail = self._read_exact(2)  # exception code + CRC
                elif function == 0x03:
                    byte_count = head[2]
                    if byte_count == 0 or byte_count > 32 or byte_count % 2:
                        raise ProtocolError(f"非法的返回字节数: {byte_count}")
                    tail = self._read_exact(byte_count + 2)
                elif function in (0x06, 0x10):
                    tail = self._read_exact(5)
                else:
                    raise ProtocolError(f"返回了未知功能码 0x{function:02X}")
                response = head + tail
            except Irs42Error:
                raise
            except Exception as exc:
                raise TransportError(f"串口收发失败: {exc}") from exc

            if self.verbose:
                print(f"<< {frame_hex(response)}")
            self._validate_response(request, response)
            return response

    @staticmethod
    def _validate_response(request: bytes, response: bytes) -> None:
        if len(response) < 5:
            raise ProtocolError("响应帧过短")
        if crc16_modbus(response[:-2]) != struct.unpack("<H", response[-2:])[0]:
            raise ProtocolError(f"响应 CRC 错误: {frame_hex(response)}")
        if response[0] != request[0]:
            raise ProtocolError(
                f"响应地址不匹配: 收到 {response[0]}, 期望 {request[0]}"
            )
        request_function = request[1]
        if response[1] == (request_function | 0x80):
            if len(response) != 5:
                raise ProtocolError("异常响应帧长度错误")
            raise ModbusException(request_function, response[2])
        if response[1] != request_function:
            raise ProtocolError(
                f"响应功能码不匹配: 收到 0x{response[1]:02X}, "
                f"期望 0x{request_function:02X}"
            )

        if request_function == 0x03:
            expected = 5 + 2 * struct.unpack(">H", request[4:6])[0]
            if len(response) != expected or response[2] != expected - 5:
                raise ProtocolError("读响应长度或字节数错误")
        elif request_function == 0x06:
            if len(response) != 8 or response != request:
                raise ProtocolError("写单寄存器响应不是请求帧回显")
        elif request_function == 0x10:
            if len(response) != 8 or response[2:6] != request[2:6]:
                raise ProtocolError("写多寄存器响应内容错误")

    def read_registers(self, slave: int, address: int, count: int = 1) -> List[int]:
        request = build_read_frame(slave, address, count)
        response = self.transact(request)
        payload = response[3:-2]
        return list(struct.unpack(f">{len(payload) // 2}H", payload))

    def read_register(self, slave: int, address: int) -> int:
        return self.read_registers(slave, address, 1)[0]

    def write_register(self, slave: int, address: int, value: int) -> None:
        request = build_write_single_frame(slave, address, value)
        self.transact(request)

    def write_registers(self, slave: int, address: int, values: Sequence[int]) -> None:
        request = build_write_multiple_frame(slave, address, values)
        self.transact(request)


@dataclass
class Snapshot:
    status: List[int]
    comm: List[int]
    motion: List[int]
    faults: List[int]
    open_loop: Optional[List[int]] = None
    dip: Optional[int] = None

    @property
    def state(self) -> int:
        return self.status[4] if len(self.status) > 4 else 0

    @property
    def position(self) -> Optional[int]:
        if len(self.status) <= 12:
            return None
        return signed32(self.status[11], self.status[12])


def read_snapshot(client: Irs42Client, slave: int) -> Snapshot:
    """Read only stable/defined groups used by diagnosis and motion safety."""

    status = client.read_registers(slave, 0x0000, 14)  # through current mA
    comm = client.read_registers(slave, 0x0014, 3)
    motion = client.read_registers(slave, 0x0030, 11)  # through clear-position
    # 0x019B is reserved in the manual; reading across it can produce an
    # "illegal address" response on some firmware revisions.
    comm_fault = client.read_register(slave, 0x019A)
    drive_fault_low, drive_fault_high = client.read_registers(slave, 0x019C, 2)
    faults = [comm_fault, drive_fault_low, drive_fault_high]
    # 0x0011 and 0x001E/0x001F are defined by the IRS42 manual.  Do not hide
    # transport/CRC failures here: a partial snapshot is unsafe for motion.
    dip: Optional[int] = client.read_register(slave, 0x0011)
    open_loop: Optional[List[int]] = client.read_registers(slave, 0x001E, 2)
    return Snapshot(
        status=status,
        comm=comm,
        motion=motion,
        faults=faults,
        open_loop=open_loop,
        dip=dip,
    )


def status_text(status: int) -> str:
    labels: List[str] = []
    labels.append("使能" if status & 0x01 else "释放")
    labels.append("运动中" if status & 0x02 else "静止")
    home = (status >> 2) & 0x03
    if home == 1:
        labels.append("回零中")
    elif home == 2:
        labels.append("回零完成")
    direction = (status >> 4) & 0x03
    if direction == 1:
        labels.append("正向")
    elif direction == 2:
        labels.append("反向")
    if status & 0x40:
        labels.append("报警")
    return ", ".join(labels)


def print_snapshot(snapshot: Snapshot, baudrate: int) -> None:
    status = snapshot.status
    comm = snapshot.comm
    motion = snapshot.motion
    faults = snapshot.faults
    print("IRS42 诊断（只读）")
    print(f"  版本: 0x{status[0]:04X}    标号: 0x{status[1]:04X}    节点: {status[2]}")
    print(f"  工作模式: 0x{status[3]:04X}    状态: 0x{status[4]:04X} ({status_text(status[4])})")
    print(f"  速度: 理论 {signed16(status[5])} rpm, 实际 {signed16(status[6])} rpm")
    print(f"  当前错误: 0x{status[7]:04X}/子码 0x{status[8]:04X}")
    print(f"  当前位置: {snapshot.position} 脉冲    实际电流: {status[13]} mA")
    print(
        f"  通讯设置寄存器: 节点 {comm[0]}, 波特率代码 {comm[1]} "
        f"({BAUD_CODES.get(comm[1], '未知')}), 格式 {comm[2]} ({SERIAL_FORMATS.get(comm[2], '未知')})"
    )
    dip_text = f"0x{snapshot.dip:04X}" if snapshot.dip is not None else "不可读"
    print(f"  当前连接: {baudrate} 8N1; DIP 状态: {dip_text}")
    print(
        f"  运动参数: 起速 {motion[0]} rpm, 加速 {motion[1]} ms, "
        f"减速 {motion[2]} ms, 最大速度 {signed16(motion[3])} rpm"
    )
    pulses = signed32(motion[4], motion[5])
    print(f"  位置参数: {pulses} 脉冲, {'绝对' if motion[6] else '相对'}模式")
    if snapshot.open_loop is not None:
        print(f"  开环参数: 电流 {snapshot.open_loop[0]} mA, 细分 {snapshot.open_loop[1]} Pul/rev")
    print(
        f"  故障信息: 通讯 0x{faults[0]:04X}, 驱动器低/高 "
        f"0x{faults[1]:04X}/0x{faults[2]:04X}"
    )


def connect_client(
    port: str,
    baud: Union[int, str],
    slave: int,
    timeout: float,
    verbose: bool,
) -> Tuple[Irs42Client, int]:
    """Open at a requested baud, or probe the supported baud list."""

    if baud != "auto":
        client = Irs42Client(port, int(baud), timeout=timeout, verbose=verbose).open()
        return client, int(baud)

    errors: List[str] = []
    for candidate in PROBE_BAUDS:
        client = Irs42Client(port, candidate, timeout=timeout, verbose=verbose)
        try:
            client.open()
            # A read-only node query is enough to identify a valid baud.
            client.read_register(slave, 0x0002)
            print(f"已自动探测波特率: {candidate}")
            return client, candidate
        except Irs42Error as exc:
            errors.append(f"{candidate}: {exc}")
            client.close()
    raise TransportError("未能在常用波特率下收到有效响应。\n" + "\n".join(errors))


def diagnose(args: argparse.Namespace) -> int:
    client, actual_baud = connect_client(
        args.port, args.baud, args.slave, args.timeout, args.verbose
    )
    try:
        snapshot = read_snapshot(client, args.slave)
        print_snapshot(snapshot, actual_baud)
        if snapshot.state & 0x40:
            print("警告: 驱动器当前处于报警状态，请先检查接线、电源和红色指示灯。")
        return 0
    finally:
        client.close()


def _confirm_motion(args: argparse.Namespace, pulses: int, microsteps: int) -> None:
    print("即将执行有限位置测试：")
    print(f"  脉冲数: {pulses}（按当前细分约 {pulses / microsteps:.5f} 圈）")
    print(f"  最大速度: {args.speed} rpm，未连接软管时请确认转轴和联轴器周围无障碍物。")
    if not args.yes:
        if not sys.stdin.isatty():
            raise Irs42Error("运动测试需要显式添加 --yes（非交互终端不会自动确认）")
        answer = input("输入 YES 才开始，其他输入取消: ").strip()
        if answer != "YES":
            raise Irs42Error("已取消运动测试")


def _poll_motion(
    client: Irs42Client,
    slave: int,
    start_position: Optional[int],
    timeout_s: float,
) -> Optional[int]:
    deadline = time.monotonic() + timeout_s
    saw_motion = False
    last_print = 0.0
    while time.monotonic() < deadline:
        status = client.read_register(slave, 0x0004)
        actual_speed = signed16(client.read_register(slave, 0x0006))
        error = client.read_register(slave, 0x0007)
        low, high = client.read_registers(slave, 0x000B, 2)
        position = signed32(low, high)
        now = time.monotonic()
        if now - last_print >= 0.25:
            print(
                f"  状态 0x{status:04X} ({status_text(status)}), "
                f"速度 {actual_speed} rpm, 位置 {position}, 错误 0x{error:04X}"
            )
            last_print = now
        if status & 0x40 or error:
            raise Irs42Error(f"运动期间检测到报警/错误: 状态 0x{status:04X}, 错误 0x{error:04X}")
        if status & 0x02:
            saw_motion = True
        elif saw_motion:
            return position
        # If the move is so short that the motion bit was missed, a changed
        # position after a short grace period is still a valid completion.
        if not saw_motion and start_position is not None and position != start_position:
            if now + 0.15 >= deadline or now - (deadline - timeout_s) > 0.35:
                return position
        time.sleep(0.08)
    raise Irs42Error(f"等待位置动作完成超时（{timeout_s:.1f}s）")


def position_test(args: argparse.Namespace) -> int:
    client, _actual_baud = connect_client(
        args.port, args.baud, args.slave, args.timeout, args.verbose
    )
    # Cleanup is needed as soon as an enable write succeeds.  A failure while
    # sending the trigger must never leave the motor locked indefinitely.
    enabled = False
    started = False
    configured = False
    original_motion: Optional[List[int]] = None
    try:
        before = read_snapshot(client, args.slave)
        if before.state & 0x40 or before.status[7] or before.faults[0]:
            raise Irs42Error(
                f"开始前检测到报警: 状态 0x{before.state:04X}, "
                f"错误 0x{before.status[7]:04X}, 通讯故障 0x{before.faults[0]:04X}"
            )
        if before.state & 0x02:
            raise Irs42Error("驱动器已经在运动，未接管当前动作；请先确认并停止它。")
        if before.open_loop is None or before.open_loop[1] < 200:
            raise Irs42Error("无法读取有效的细分值，拒绝执行运动测试。")

        microsteps = before.open_loop[1]
        if args.pulses is not None:
            pulses = args.pulses
        else:
            if args.revolutions == 0:
                raise Irs42Error("--revolutions 不能为 0")
            pulses = int(round(args.revolutions * microsteps))
            if pulses == 0:
                pulses = 1 if args.revolutions > 0 else -1
        if pulses == 0:
            raise Irs42Error("脉冲数不能为 0")
        if abs(pulses) > args.max_pulses:
            raise Irs42Error(f"脉冲数超过安全上限 {args.max_pulses}；如确有需要请显式调大 --max-pulses")
        if abs(pulses) / microsteps > args.max_revolutions:
            raise Irs42Error(
                f"本次动作约 {abs(pulses) / microsteps:.3f} 圈，超过安全上限 "
                f"{args.max_revolutions:.3f} 圈；请减小 --pulses 或显式调大 --max-revolutions"
            )
        _confirm_motion(args, pulses, microsteps)

        # Save only volatile motion settings.  We intentionally do not write
        # the EEPROM save register, so the user's persistent setup is safe.
        original_motion = list(before.motion)
        low, high = _split_signed32(pulses)
        temporary = [
            1,  # start speed (rpm; minimum valid value)
            args.accel_ms,
            args.decel_ms,
            args.speed,
            low,
            high,
            0,  # relative position
        ]
        configured = True
        client.write_registers(args.slave, 0x0030, temporary)
        # Clear a possible stale command, then enable and trigger relative move.
        client.write_register(args.slave, 0x0038, 0)
        enabled = True
        enable_value = (before.motion[9] & 0x0002) | 0x0001
        client.write_register(args.slave, 0x0039, enable_value)
        client.write_register(args.slave, 0x0037, 0x02)
        started = True
        print("已发送相对位置启动命令，开始轮询状态。")

        # ``pulses`` is a fraction of a revolution, so include the current
        # microstep setting when estimating the watchdog timeout.
        expected_s = (abs(pulses) / microsteps) / max(1, args.speed) * 60.0
        timeout_s = min(args.timeout_limit, max(3.0, expected_s + args.accel_ms / 1000 + args.decel_ms / 1000 + 2.0))
        final_position = _poll_motion(client, args.slave, before.position, timeout_s)
        if before.position is not None and final_position is not None:
            delta = final_position - before.position
            if delta != pulses:
                raise Irs42Error(
                    f"位置计数与目标不符：目标 {pulses}，实际变化 {delta}"
                )
        print(f"位置动作完成，当前位置: {final_position}")
        print(
            "通信和驱动器内部位置计数正常；这是开环驱动器，脚本无法检测失步。"
            "请目视确认电机轴实际转动、方向符合预期且无异常声音。"
        )
        return 0
    finally:
        if enabled or started or configured:
            # A hard stop is deliberate here: it bounds the risk if polling or
            # a later restore write fails.  Follow it by releasing the motor.
            try:
                client.write_register(args.slave, 0x0038, 1)
            except Irs42Error as exc:
                print(f"警告: 急停命令发送失败: {exc}", file=sys.stderr)
            time.sleep(0.08)
            try:
                client.write_register(args.slave, 0x0039, 0)
            except Irs42Error as exc:
                print(f"警告: 释放电机命令发送失败: {exc}", file=sys.stderr)
            if original_motion is not None:
                try:
                    client.write_registers(args.slave, 0x0030, original_motion[:7])
                except Irs42Error as exc:
                    print(f"警告: 恢复原运动参数失败: {exc}", file=sys.stderr)
                # Command registers are transient.  Clear a stale trigger and
                # restore the user's stop policy, while preserving the
                # power-on self-enable bit but never re-locking the motor now.
                try:
                    client.write_register(args.slave, 0x0037, 0)
                except Irs42Error as exc:
                    print(f"警告: 清除启动命令失败: {exc}", file=sys.stderr)
                try:
                    client.write_register(args.slave, 0x0038, original_motion[8])
                except Irs42Error as exc:
                    print(f"警告: 恢复停止设置失败: {exc}", file=sys.stderr)
                try:
                    client.write_register(args.slave, 0x0039, original_motion[9] & 0x0002)
                except Irs42Error as exc:
                    print(f"警告: 恢复上电自使能设置失败: {exc}", file=sys.stderr)
                try:
                    # 0x003A is a command, not a persistent setting; leave it
                    # in its neutral state rather than replaying a clear.
                    client.write_register(args.slave, 0x003A, 0)
                except Irs42Error as exc:
                    print(f"警告: 清除位置命令寄存器失败: {exc}", file=sys.stderr)
        client.close()


def _confirm_speed(args: argparse.Namespace) -> None:
    print("即将以连续速度运行，直到手动停止：")
    print(f"  目标速度: {args.rpm} rpm，按 Ctrl+C（或 Windows 控制台按 q）停止并减速释放电机。")
    if not args.yes:
        if not sys.stdin.isatty():
            raise Irs42Error("连续运行需要显式添加 --yes（非交互终端不会自动确认）")
        answer = input("输入 YES 才开始，其他输入取消: ").strip()
        if answer != "YES":
            raise Irs42Error("已取消连续运行")


def _quit_key_pressed() -> bool:
    """Return True when q/Q is available on a Windows console."""

    try:
        import msvcrt  # type: ignore
    except ImportError:
        return False
    try:
        if not msvcrt.kbhit():
            return False
        return msvcrt.getwch().lower() == "q"
    except (OSError, ValueError):
        # stdin may be redirected or hosted by a terminal that does not expose
        # a console keyboard buffer; Ctrl+C remains the portable exit path.
        return False


def _stop_speed_run(
    client: Irs42Client,
    slave: int,
    original_motion: Optional[Sequence[int]],
    graceful: bool,
    stop_timeout: float,
) -> None:
    """Stop a speed-mode run and leave the drive released.

    A user-requested exit gets the configured deceleration first. Any setup,
    transport, or drive-fault failure goes straight to the emergency command.
    Cleanup operations are independent so one failed write cannot prevent the
    release or the remaining restoration attempts.
    """

    stopped = False
    need_emergency = not graceful
    if graceful:
        try:
            client.write_register(slave, 0x0038, 0)
        except (Irs42Error, KeyboardInterrupt) as exc:
            print(f"警告: 正常停止命令发送失败: {exc}", file=sys.stderr)
            need_emergency = True
        else:
            deadline = time.monotonic() + stop_timeout
            while time.monotonic() < deadline:
                try:
                    state = client.read_register(slave, 0x0004)
                except (Irs42Error, KeyboardInterrupt) as exc:
                    print(f"警告: 正常停止状态确认失败: {exc}", file=sys.stderr)
                    need_emergency = True
                    break
                if not (state & 0x02):
                    stopped = True
                    break
                try:
                    time.sleep(min(0.08, max(0.0, deadline - time.monotonic())))
                except KeyboardInterrupt:
                    # A second Ctrl+C must not skip the emergency fallback.
                    need_emergency = True
                    break
            if not stopped:
                need_emergency = True

    if need_emergency:
        try:
            client.write_register(slave, 0x0038, 1)
        except (Irs42Error, KeyboardInterrupt) as exc:
            print(f"警告: 急停命令发送失败: {exc}", file=sys.stderr)
        try:
            time.sleep(0.08)
        except KeyboardInterrupt:
            # Continue with release/restoration even if the operator presses
            # Ctrl+C again while the emergency stop settles.
            pass

    # These are transient commands and must be cleared even when a preceding
    # stop/status transaction failed.
    try:
        client.write_register(slave, 0x0037, 0)
    except (Irs42Error, KeyboardInterrupt) as exc:
        print(f"警告: 清除启动命令失败: {exc}", file=sys.stderr)
    try:
        client.write_register(slave, 0x0039, 0)
    except (Irs42Error, KeyboardInterrupt) as exc:
        print(f"警告: 释放电机命令发送失败: {exc}", file=sys.stderr)

    if original_motion is None:
        return
    if len(original_motion) < 10:
        print("警告: 原运动参数长度不足，无法完整恢复", file=sys.stderr)
        return

    # Speed mode changes only 0x0030..0x0033. Restore each related command
    # independently, preserving bit1 without re-locking the motor now.
    try:
        client.write_registers(slave, 0x0030, list(original_motion[:4]))
    except (Irs42Error, KeyboardInterrupt) as exc:
        print(f"警告: 恢复原速度参数失败: {exc}", file=sys.stderr)
    try:
        client.write_register(slave, 0x0038, original_motion[8])
    except (Irs42Error, KeyboardInterrupt) as exc:
        print(f"警告: 恢复停止设置失败: {exc}", file=sys.stderr)
    try:
        client.write_register(slave, 0x0039, original_motion[9] & 0x0002)
    except (Irs42Error, KeyboardInterrupt) as exc:
        print(f"警告: 恢复上电自使能设置失败: {exc}", file=sys.stderr)


def speed_run(args: argparse.Namespace) -> int:
    """Run the drive in continuous speed mode until Ctrl+C or a fault."""

    client, _actual_baud = connect_client(
        args.port, args.baud, args.slave, args.timeout, args.verbose
    )
    enabled = False
    configured = False
    original_motion: Optional[List[int]] = None
    manual_stop = False
    try:
        before = read_snapshot(client, args.slave)
        if before.state & 0x40 or before.status[7] or any(before.faults):
            raise Irs42Error(
                f"开始前检测到报警: 状态 0x{before.state:04X}, "
                f"错误 0x{before.status[7]:04X}, 通讯故障 0x{before.faults[0]:04X}, "
                f"驱动故障 0x{before.faults[2]:04X}{before.faults[1]:04X}"
            )
        if before.state & 0x02:
            raise Irs42Error("驱动器已经在运动，未接管当前动作；请先确认并停止它。")
        _confirm_speed(args)

        original_motion = list(before.motion)
        # Speed mode uses only 0x0030..0x0033.  The start speed is positive;
        # the sign of maximum speed selects the direction.
        temporary = [args.start_speed, args.accel_ms, args.decel_ms, _encode_signed16(args.rpm)]
        configured = True
        client.write_registers(args.slave, 0x0030, temporary)
        client.write_register(args.slave, 0x0037, 0)
        client.write_register(args.slave, 0x0038, 2)  # run continuously until stopped
        # Mark this before the write: a lost response must still trigger the
        # release path in the finally block.
        enabled = True
        client.write_register(args.slave, 0x0039, before.motion[9] | 0x0001)
        client.write_register(args.slave, 0x0037, 0x01)  # speed-mode trigger
        print("连续运行已启动；按 Ctrl+C 停止，Windows 控制台也可按 q。")

        last_print = 0.0
        startup_deadline = time.monotonic() + args.startup_timeout
        saw_motion = False
        while True:
            if _quit_key_pressed():
                print("收到 q，开始停止。")
                manual_stop = True
                break
            status = client.read_register(args.slave, 0x0004)
            actual_speed = signed16(client.read_register(args.slave, 0x0006))
            error = client.read_register(args.slave, 0x0007)
            comm_fault = client.read_register(args.slave, 0x019A)
            drive_low, drive_high = client.read_registers(args.slave, 0x019C, 2)
            now = time.monotonic()
            if now - last_print >= args.status_interval:
                print(
                    f"  状态 0x{status:04X} ({status_text(status)}), "
                    f"速度 {actual_speed} rpm, 错误 0x{error:04X}, "
                    f"驱动故障 0x{drive_high:04X}{drive_low:04X}"
                )
                last_print = now
            if status & 0x40 or error or comm_fault or drive_low or drive_high:
                raise Irs42Error(
                    f"运行期间检测到报警/错误: 状态 0x{status:04X}, "
                    f"错误 0x{error:04X}, 通讯故障 0x{comm_fault:04X}, "
                    f"驱动故障 0x{drive_high:04X}{drive_low:04X}"
                )
            if status & 0x02 or actual_speed:
                saw_motion = True
            elif not saw_motion and time.monotonic() >= startup_deadline:
                raise Irs42Error(
                    f"启动后 {args.startup_timeout:.1f}s 仍未检测到运动，已拒绝继续空转"
                )
            sleep_for = args.poll_interval
            if not saw_motion:
                sleep_for = min(
                    sleep_for, max(0.0, startup_deadline - time.monotonic())
                )
            time.sleep(sleep_for)
    except KeyboardInterrupt:
        manual_stop = True
        print("收到 Ctrl+C，开始正常减速停止。")
    finally:
        try:
            if enabled or configured:
                _stop_speed_run(
                    client,
                    args.slave,
                    original_motion,
                    graceful=manual_stop,
                    stop_timeout=args.stop_timeout,
                )
        finally:
            try:
                client.close()
            except Exception as exc:
                print(f"警告: 关闭串口失败: {exc}", file=sys.stderr)
    return 0


def parse_baud(value: str) -> Union[int, str]:
    if value.lower() == "auto":
        return "auto"
    try:
        baud = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("波特率应为数字或 auto") from exc
    if baud not in BAUD_CODES.values():
        raise argparse.ArgumentTypeError(
            "支持的波特率: " + ", ".join(str(x) for x in PROBE_BAUDS)
        )
    return baud


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="IRS42 RS-485/MODBUS-RTU 诊断、连续速度和有限位置测试工具"
    )
    parser.add_argument("--port", default="COM4", help="串口（默认 COM4）")
    parser.add_argument("--slave", type=int, default=1, help="驱动器地址（默认 1）")
    parser.add_argument(
        "--baud", type=parse_baud, default=9600, help="波特率或 auto（默认 9600）"
    )
    parser.add_argument("--timeout", type=float, default=0.6, help="单次响应超时秒数")
    parser.add_argument("--verbose", action="store_true", help="打印原始 Modbus 帧")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("diagnose", help="只读诊断（默认操作）")
    move = sub.add_parser("position", help="短距离相对位置测试（会转动电机）")
    amount = move.add_mutually_exclusive_group()
    amount.add_argument("--pulses", type=int, help="脉冲数，可为负数反向")
    amount.add_argument(
        "--revolutions", type=float, default=0.05, help="圈数（默认 0.05 圈）"
    )
    move.add_argument("--speed", type=int, default=5, help="最大速度 rpm（1..20）")
    move.add_argument("--accel-ms", type=int, default=100, help="加速时间 ms")
    move.add_argument("--decel-ms", type=int, default=100, help="减速时间 ms")
    move.add_argument("--max-pulses", type=int, default=6000, help="脉冲安全上限")
    move.add_argument("--max-revolutions", type=float, default=0.25, help="圈数安全上限")
    move.add_argument("--timeout-limit", type=float, default=30.0, help="动作总超时上限秒数")
    move.add_argument("--yes", action="store_true", help="确认执行运动（脚本不会代替人工确认）")
    speed = sub.add_parser(
        "speed", aliases=["continuous", "run"], help="以指定速度持续运行，直到手动退出"
    )
    speed.add_argument(
        "--rpm",
        "--speed",
        dest="rpm",
        type=int,
        required=True,
        help="目标速度 rpm，负数反向（-3000..3000，不能为 0）",
    )
    speed.add_argument("--start-speed", type=int, default=1, help="起始速度 rpm（默认 1）")
    speed.add_argument("--accel-ms", type=int, default=100, help="加速时间 ms")
    speed.add_argument("--decel-ms", type=int, default=100, help="减速时间 ms")
    speed.add_argument("--max-rpm", type=int, default=600, help="默认安全速度上限（可显式调大至 3000）")
    speed.add_argument("--poll-interval", type=float, default=0.25, help="状态轮询间隔秒数")
    speed.add_argument("--status-interval", type=float, default=1.0, help="状态打印间隔秒数")
    speed.add_argument("--startup-timeout", type=float, default=3.0, help="启动后等待检测到运动的秒数")
    speed.add_argument("--stop-timeout", type=float, default=5.0, help="正常减速停止等待秒数")
    speed.add_argument("--yes", action="store_true", help="确认执行连续运动")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = make_parser()
    args = parser.parse_args(argv)
    if args.command in (None, "diagnose"):
        return diagnose(args)
    if args.command == "position":
        if not 1 <= args.speed <= 20:
            parser.error("--speed 必须在 1..20 rpm 之间")
        if not 0 <= args.accel_ms <= 2000 or not 0 <= args.decel_ms <= 2000:
            parser.error("加减速时间必须在 0..2000 ms 之间")
        if args.max_pulses <= 0 or args.max_revolutions <= 0 or args.timeout_limit <= 0:
            parser.error("安全上限和超时必须为正数")
        if (
            not math.isfinite(args.timeout)
            or args.timeout <= 0
            or not math.isfinite(args.revolutions)
            or not math.isfinite(args.max_revolutions)
            or not math.isfinite(args.timeout_limit)
        ):
            parser.error("超时参数必须为有限正数，圈数/上限必须为有限数字")
        try:
            return position_test(args)
        except KeyboardInterrupt:
            print("\n用户中断；脚本将尝试急停并释放电机。", file=sys.stderr)
            return 130
    if args.command in ("speed", "continuous", "run"):
        if args.rpm == 0 or not -3000 <= args.rpm <= 3000:
            parser.error("--rpm 必须在 -3000..3000 之间且不能为 0")
        if args.max_rpm <= 0 or args.max_rpm > 3000 or abs(args.rpm) > args.max_rpm:
            parser.error("--rpm 超过 --max-rpm 安全上限（范围 1..3000）")
        if not 1 <= args.start_speed <= 3000 or args.start_speed > abs(args.rpm):
            parser.error("--start-speed 必须在 1..|rpm| 之间")
        if not 0 <= args.accel_ms <= 2000 or not 0 <= args.decel_ms <= 2000:
            parser.error("加减速时间必须在 0..2000 ms 之间")
        if (
            not math.isfinite(args.poll_interval)
            or not math.isfinite(args.status_interval)
            or not math.isfinite(args.startup_timeout)
            or not math.isfinite(args.stop_timeout)
            or args.poll_interval <= 0
            or args.status_interval <= 0
            or args.startup_timeout <= 0
            or args.stop_timeout <= 0
        ):
            parser.error("轮询、打印、启动和停止超时必须为有限正数")
        if not math.isfinite(args.timeout) or args.timeout <= 0:
            parser.error("串口超时参数必须为有限正数")
        try:
            return speed_run(args)
        except KeyboardInterrupt:
            print("\n用户中断；脚本将正常减速停止并释放电机。", file=sys.stderr)
            return 130
    parser.error(f"未知命令: {args.command}")
    return 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Irs42Error as exc:
        print(f"错误: {exc}", file=sys.stderr)
        raise SystemExit(1)
