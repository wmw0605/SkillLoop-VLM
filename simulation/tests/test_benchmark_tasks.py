from __future__ import annotations

import pathlib
import json
import sys
import unittest

import mujoco
import numpy as np


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from benchmark_tasks import PhysicalTaskMonitor, _move_free, setup_task
from active_disturbance import build_event_plan


class SixTaskPhysicalOracleTests(unittest.TestCase):
    def test_active_disturbance_plan_is_seeded_and_bounded(self):
        first = build_event_plan("pose_shift", "moderate", 42)
        second = build_event_plan("pose_shift", "moderate", 42)
        self.assertEqual(first, second)
        self.assertIn(first["trigger_after_action"], range(3))
        self.assertAlmostEqual(first["shift_m"], 0.08)
        self.assertAlmostEqual(
            sum(value * value for value in first["direction_xy"]), 1.0, places=6
        )

    def scene(self, task_id):
        filename = ("ur5e_robotiq_table_five_cubes.xml" if task_id in (1, 2, 4)
                    else "ur5e_robotiq_table_grasp_robust.xml")
        model = mujoco.MjModel.from_xml_path(str(ROOT / filename))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        setup = setup_task(model, data, task_id, seed=0)
        monitor = PhysicalTaskMonitor(model, data, task_id, setup)
        monitor.observe()
        return model, data, setup, monitor

    def move(self, model, data, name, xyz):
        _move_free(model, data, name, xyz)
        mujoco.mj_forward(model, data)

    def test_initial_states_are_not_successful(self):
        for task_id in range(1, 7):
            with self.subTest(task_id=task_id):
                _, _, _, monitor = self.scene(task_id)
                self.assertFalse(monitor.result()["success"])
                json.dumps(monitor.result())

    def test_cube_support_and_farthest_reference(self):
        for task_id, support in ((1, "yellow_cube"), (2, "red_cube")):
            with self.subTest(task_id=task_id):
                model, data, _, monitor = self.scene(task_id)
                base = data.body(support).xpos.copy()
                self.move(model, data, "green_cube", (base[0], base[1], base[2] + 0.05))
                self.assertTrue(monitor.result()["success"])
                self.move(model, data, "green_cube", (base[0] + 0.08, base[1], base[2] + 0.05))
                self.assertFalse(monitor.result()["success"])

    def test_qr_requires_correct_layer_order(self):
        model, data, _, monitor = self.scene(4)
        qr = data.body("qr_target").xpos.copy()
        for i, color in enumerate(("red", "yellow", "blue", "green")):
            self.move(model, data, f"{color}_cube", (qr[0], qr[1], 0.777 + i * 0.05))
        self.assertTrue(monitor.result()["success"])
        self.move(model, data, "blue_cube", (qr[0] + 0.07, qr[1], 0.877))
        self.assertFalse(monitor.result()["success"])

    def test_apple_in_plate_tasks(self):
        for task_id in (3, 5):
            with self.subTest(task_id=task_id):
                model, data, setup, monitor = self.scene(task_id)
                if task_id == 5:
                    self.assertGreaterEqual(setup["occlusion"]["occlusion_fraction"], 0.10)
                    self.assertLessEqual(setup["occlusion"]["occlusion_fraction"], 0.30)
                plate = data.body("plate").xpos.copy()
                self.move(model, data, "apple", (plate[0], plate[1], plate[2] + 0.042))
                self.assertTrue(monitor.result()["success"])

    def test_clear_then_place_order_is_required(self):
        model, data, _, monitor = self.scene(6)
        plate = data.body("plate").xpos.copy()
        self.move(model, data, "plate_item", (0.48, -0.42, 0.78))
        data.time = 0.2
        monitor.observe()
        data.time = 0.32
        monitor.observe()
        self.move(model, data, "apple", (plate[0], plate[1], plate[2] + 0.042))
        data.time = 0.45
        monitor.observe()
        self.assertTrue(monitor.result()["success"])

        model, data, _, monitor = self.scene(6)
        plate = data.body("plate").xpos.copy()
        self.move(model, data, "apple", (plate[0], plate[1], plate[2] + 0.042))
        data.time = 0.1
        monitor.observe()
        self.move(model, data, "plate_item", (0.48, -0.42, 0.78))
        data.time = 0.25
        monitor.observe()
        data.time = 0.4
        monitor.observe()
        self.assertFalse(monitor.result()["success"])


if __name__ == "__main__":
    unittest.main()
