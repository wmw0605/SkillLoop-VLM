from collections import deque

import pytest

from irs42_test import Snapshot
from lfp101st_pump.dosing import DosingCancelled, Irs42Doser


def idle_snapshot(position=1000):
    return Snapshot(
        status=[
            0x3F0E, 0x0064, 1, 0, 0, 0, 0, 0, 0, 0, 0,
            position & 0xFFFF, (position >> 16) & 0xFFFF, 500,
        ],
        comm=[1, 0, 0],
        motion=[5, 100, 100, 60, 5000, 0, 0, 0, 2, 0, 0],
        faults=[0, 0, 0],
        open_loop=[1000, 1000],
        dip=0,
    )


class FakeClient:
    def __init__(self, statuses=(2, 0), positions=(1000, 11000)):
        self.statuses = deque(statuses)
        self.positions = deque(positions)
        self.writes = []

    def write_registers(self, slave, address, values):
        self.writes.append(("multi", slave, address, list(values)))

    def write_register(self, slave, address, value):
        self.writes.append(("single", slave, address, value))

    def read_register(self, _slave, address):
        if address == 0x0004:
            return self.statuses[0] if len(self.statuses) == 1 else self.statuses.popleft()
        if address == 0x0006:
            return 5 if self.statuses and self.statuses[0] else 0
        if address in (0x0007, 0x019A):
            return 0
        raise AssertionError(f"unexpected read 0x{address:04X}")

    def read_registers(self, _slave, address, count=1):
        if address == 0x000B and count == 2:
            position = self.positions[0] if len(self.positions) == 1 else self.positions.popleft()
            return [position & 0xFFFF, (position >> 16) & 0xFFFF]
        if address == 0x019C and count == 2:
            return [0, 0]
        raise AssertionError(f"unexpected block read 0x{address:04X}/{count}")


def dosing_args(**overrides):
    values = dict(
        volume_ml=10.0,
        motor_rpm=60.0,
        ml_per_revolution=1.0,
        direction=1,
        start_speed_rpm=1,
        accel_ms=100,
        decel_ms=100,
        startup_timeout_s=1.0,
        max_duration_s=20.0,
        poll_interval_s=0.001,
    )
    values.update(overrides)
    return values


def test_finite_dose_completes_and_releases(monkeypatch):
    fake = FakeClient()
    monkeypatch.setattr("lfp101st_pump.dosing.read_snapshot", lambda *_: idle_snapshot())
    monkeypatch.setattr("lfp101st_pump.dosing.time.sleep", lambda *_: None)

    outcome = Irs42Doser(fake, 1).dispense(**dosing_args())

    assert outcome.commanded_pulses == 10000
    assert outcome.measured_pulse_delta == 10000
    assert outcome.estimated_volume_ml == pytest.approx(10.0)
    assert ("multi", 1, 0x0030, [1, 100, 100, 60, 10000, 0, 0]) in fake.writes
    assert ("single", 1, 0x0037, 2) in fake.writes
    assert ("single", 1, 0x0039, 0) in fake.writes
    assert ("single", 1, 0x0038, 1) not in fake.writes


def test_cancel_uses_emergency_stop_and_release(monkeypatch):
    fake = FakeClient()
    monkeypatch.setattr("lfp101st_pump.dosing.read_snapshot", lambda *_: idle_snapshot())
    monkeypatch.setattr("lfp101st_pump.dosing.time.sleep", lambda *_: None)

    with pytest.raises(DosingCancelled):
        Irs42Doser(fake, 1).dispense(
            **dosing_args(), cancel_requested=lambda: True
        )

    assert ("single", 1, 0x0038, 1) in fake.writes
    assert ("single", 1, 0x0037, 0) in fake.writes
    assert ("single", 1, 0x0039, 0) in fake.writes


def test_uncalibrated_volume_is_rejected_without_writes():
    fake = FakeClient()
    with pytest.raises(ValueError, match="ml_per_revolution"):
        Irs42Doser(fake, 1).dispense(**dosing_args(ml_per_revolution=0.0))
    assert fake.writes == []
