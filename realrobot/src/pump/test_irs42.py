"""Protocol-only tests for irs42_test.py; no serial device is required."""

import struct
import unittest
from collections import deque
from unittest.mock import patch

import irs42_test as dut


class FakeSerial:
    def __init__(self):
        self.rx = deque()
        self.writes = []
        self.closed = False

    def reset_input_buffer(self):
        # A real device's reply is queued by write(), so this is intentionally
        # a no-op for the fake.
        pass

    def write(self, payload):
        payload = bytes(payload)
        self.writes.append(payload)
        function = payload[1]
        if function == 0x03:
            start, count = struct.unpack(">HH", payload[2:6])
            values = [start + i for i in range(count)]
            body = bytes([payload[0], 0x03, count * 2]) + b"".join(
                struct.pack(">H", value & 0xFFFF) for value in values
            )
            response = dut.with_crc(body)
        elif function == 0x06:
            response = payload
        elif function == 0x10:
            response = dut.with_crc(payload[:6])
        else:
            raise AssertionError(function)
        self.rx.extend(response)
        return len(payload)

    def flush(self):
        pass

    def read(self, size=1):
        out = bytearray()
        while self.rx and len(out) < size:
            out.append(self.rx.popleft())
        return bytes(out)

    def close(self):
        self.closed = True


class FakeSpeedClient:
    """Minimal client double for the continuous-run safety paths."""

    def __init__(self, statuses=None, actual_speed=5):
        self.statuses = deque(statuses or [0])
        self.actual_speed = actual_speed
        self.writes = []
        self.reads = []
        self.closed = False

    def write_registers(self, slave, address, values):
        self.writes.append(("multi", slave, address, list(values)))

    def write_register(self, slave, address, value):
        self.writes.append(("single", slave, address, value))

    def read_register(self, slave, address):
        self.reads.append((slave, address))
        if address == 0x0004:
            return self.statuses[0] if len(self.statuses) == 1 else self.statuses.popleft()
        if address == 0x0006:
            return self.actual_speed
        if address in (0x0007, 0x019A):
            return 0
        raise AssertionError(f"unexpected register read 0x{address:04X}")

    def read_registers(self, slave, address, count=1):
        self.reads.append((slave, address, count))
        if address == 0x019C and count == 2:
            return [0, 0]
        raise AssertionError(f"unexpected register block read 0x{address:04X}/{count}")

    def close(self):
        self.closed = True


def idle_snapshot():
    return dut.Snapshot(
        status=[0x3F0E, 0x0064, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 500],
        comm=[1, 0, 0],
        motion=[5, 100, 100, 60, 5000, 0, 0, 0, 2, 0, 0],
        faults=[0, 0, 0],
        open_loop=[1000, 10000],
        dip=0,
    )


class ProtocolTests(unittest.TestCase):
    def test_crc_and_manual_examples(self):
        self.assertEqual(dut.crc16_modbus(bytes.fromhex("01 03 00 33 00 01")), 0x0574)
        self.assertEqual(
            dut.build_read_frame(1, 0x0033, 1).hex(" "),
            "01 03 00 33 00 01 74 05",
        )
        self.assertEqual(
            dut.build_write_single_frame(1, 0x0039, 1).hex(" "),
            "01 06 00 39 00 01 98 07",
        )
        self.assertEqual(
            dut.build_write_multiple_frame(1, 0x0030, [0x012C, 0x03E8]).hex(" "),
            "01 10 00 30 00 02 04 01 2c 03 e8 30 30",
        )

    def test_client_read_write_and_signed_position(self):
        fake = FakeSerial()
        client = dut.Irs42Client("FAKE", serial_obj=fake, inter_frame_delay=0)
        self.assertEqual(client.read_registers(1, 0x0030, 2), [0x30, 0x31])
        client.write_register(1, 0x0039, 1)
        client.write_registers(1, 0x0030, [1, 2])
        self.assertEqual(len(fake.writes), 3)
        self.assertEqual(dut.signed32(0x7960, 0xFFFE), -100000)

    def test_signed_speed_encoding_and_parser(self):
        self.assertEqual(dut._encode_signed16(300), 0x012C)
        self.assertEqual(dut._encode_signed16(-300), 0xFED4)
        with self.assertRaises(ValueError):
            dut._encode_signed16(0x8000)
        frame = dut.build_write_multiple_frame(
            1, 0x0030, [1, 100, 100, dut._encode_signed16(-5)]
        )
        self.assertEqual(frame[0:7], bytes.fromhex("01 10 00 30 00 04 08"))
        self.assertEqual(frame[13:15], bytes.fromhex("FF FB"))
        parser = dut.make_parser()
        args = parser.parse_args(["speed", "--rpm", "-5", "--yes"])
        self.assertEqual(args.command, "speed")
        self.assertEqual(args.rpm, -5)
        alias = parser.parse_args(["continuous", "--rpm", "5", "--yes"])
        self.assertEqual(alias.command, "continuous")
        run_alias = parser.parse_args(["run", "--speed", "5", "--yes"])
        self.assertEqual(run_alias.command, "run")
        self.assertEqual(run_alias.rpm, 5)

    def test_speed_manual_exit_decelerates_releases_and_restores(self):
        fake = FakeSpeedClient(statuses=[0x02, 0])
        parser = dut.make_parser()
        args = parser.parse_args(
            ["speed", "--rpm", "-5", "--yes", "--poll-interval", "0.01"]
        )
        with patch.object(dut, "connect_client", return_value=(fake, 9600)), patch.object(
            dut, "read_snapshot", return_value=idle_snapshot()
        ), patch.object(dut, "_quit_key_pressed", side_effect=[False, True]), patch.object(
            dut.time, "sleep", return_value=None
        ):
            self.assertEqual(dut.speed_run(args), 0)

        self.assertIn(("multi", 1, 0x0030, [1, 100, 100, 0xFFFB]), fake.writes)
        self.assertIn(("single", 1, 0x0038, 2), fake.writes)
        self.assertIn(("single", 1, 0x0039, 1), fake.writes)
        self.assertIn(("single", 1, 0x0037, 1), fake.writes)
        # Manual exit uses normal stop and should not need the emergency fallback.
        self.assertIn(("single", 1, 0x0038, 0), fake.writes)
        self.assertNotIn(("single", 1, 0x0038, 1), fake.writes)
        self.assertIn(("single", 1, 0x0037, 0), fake.writes)
        self.assertIn(("single", 1, 0x0039, 0), fake.writes)
        self.assertIn(("multi", 1, 0x0030, [5, 100, 100, 60]), fake.writes)
        self.assertTrue(fake.closed)

    def test_speed_fault_uses_emergency_stop(self):
        fake = FakeSpeedClient(statuses=[0x40])
        parser = dut.make_parser()
        args = parser.parse_args(["speed", "--rpm", "5", "--yes"])
        with patch.object(dut, "connect_client", return_value=(fake, 9600)), patch.object(
            dut, "read_snapshot", return_value=idle_snapshot()
        ), patch.object(dut, "_quit_key_pressed", return_value=False), patch.object(
            dut.time, "sleep", return_value=None
        ):
            with self.assertRaises(dut.Irs42Error):
                dut.speed_run(args)

        self.assertIn(("single", 1, 0x0038, 1), fake.writes)
        self.assertIn(("single", 1, 0x0039, 0), fake.writes)
        self.assertTrue(fake.closed)

    def test_speed_startup_watchdog_stops_if_drive_never_moves(self):
        fake = FakeSpeedClient(statuses=[0], actual_speed=0)
        parser = dut.make_parser()
        args = parser.parse_args(
            [
                "speed",
                "--rpm",
                "5",
                "--yes",
                "--poll-interval",
                "0.001",
                "--startup-timeout",
                "0.001",
            ]
        )
        with patch.object(dut, "connect_client", return_value=(fake, 9600)), patch.object(
            dut, "read_snapshot", return_value=idle_snapshot()
        ), patch.object(dut, "_quit_key_pressed", return_value=False), patch.object(
            dut.time, "sleep", return_value=None
        ):
            with self.assertRaises(dut.Irs42Error):
                dut.speed_run(args)

        self.assertIn(("single", 1, 0x0038, 1), fake.writes)
        self.assertTrue(fake.closed)

    def test_bad_crc_and_exception_are_rejected(self):
        request = dut.build_read_frame(1, 0x0002, 1)
        good = dut.with_crc(bytes.fromhex("01 83 03"))
        with self.assertRaises(dut.ModbusException):
            dut.Irs42Client._validate_response(request, good)
        with self.assertRaises(dut.ProtocolError):
            dut.Irs42Client._validate_response(request, good[:-1] + bytes([good[-1] ^ 0xFF]))


if __name__ == "__main__":
    unittest.main()
