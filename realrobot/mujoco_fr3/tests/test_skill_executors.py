from __future__ import annotations

import pathlib
import sys
import unittest
from types import SimpleNamespace

import mujoco
import numpy as np


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import integrated_grasp_pipeline as pipeline
from fr3_controller import FrankaSimController
from skill_executors import AtomicSkillExecutor, SkillMotionConfig


class _FakeRobot:
    def __init__(self) -> None:
        self.commands: list[tuple] = []
        self._ee_position = np.array([0.3, 0.0, 1.0], dtype=np.float64)

    @property
    def ee_position(self) -> np.ndarray:
        return self._ee_position.copy()

    def move_to_ee_position(self, target_pos, duration=2.0, damping=0.01, target_quat=None):
        target = np.asarray(target_pos, dtype=np.float64)
        quat = None if target_quat is None else np.asarray(target_quat, dtype=np.float64)
        self.commands.append(("move", target.copy(), float(duration), quat))
        self._ee_position = target.copy()

    def gripper_open(self, width=None, duration=0.5):
        self.commands.append(("open", width, float(duration)))

    def gripper_close(self, width=None, duration=0.5):
        self.commands.append(("close", width, float(duration)))

    def step_simulation(self, duration):
        self.commands.append(("step", float(duration)))


def _target(label: str) -> pipeline.Target3D:
    return pipeline.Target3D(
        label=label,
        pixel=(0, 0),
        world_point=np.array([0.32, 0.0, 0.80], dtype=np.float64),
        depth_m=0.5,
    )


class SkillPlanSchemaTests(unittest.TestCase):
    def setUp(self) -> None:
        self.targets = [_target("cube"), _target("button")]
        self.home = np.zeros(7, dtype=np.float64)

    def test_all_six_atomic_action_schemas_are_accepted(self) -> None:
        plan = {
            "steps": [
                {"action": "pick", "target_label": "cube"},
                {"action": "place", "place_xyz": [0.4, 0.1, 0.80]},
                {"action": "push", "target_label": "cube", "direction": [1, 0], "distance": 0.05},
                {"action": "press", "target_label": "button", "travel": 0.01},
                {"action": "pull", "target_label": "cube", "direction": [-1, 0], "distance": 0.04},
                {"action": "rotate", "target_label": "cube", "angle_degrees": 45},
            ]
        }

        pipeline._validate_model_plan(plan, self.targets, self.home)

    def test_zero_direction_and_non_positive_distance_are_rejected(self) -> None:
        plan = {
            "steps": [
                {"action": "push", "target_label": "cube", "direction": [0, 0], "distance": 0.0}
            ]
        }
        with self.assertRaises(ValueError):
            pipeline._validate_model_plan(plan, self.targets, self.home)

    def test_place_requires_explicit_destination(self) -> None:
        with self.assertRaisesRegex(ValueError, "place_xyz"):
            pipeline._validate_model_plan(
                {"steps": [{"action": "place"}]},
                self.targets,
                self.home,
            )

    def test_place_requires_a_preceding_pick(self) -> None:
        with self.assertRaisesRegex(ValueError, "preceding pick"):
            pipeline._validate_model_plan(
                {"steps": [{"action": "place", "place_xyz": [0.4, 0.1, 0.8]}]},
                self.targets,
                self.home,
            )

    def test_mixed_action_cannot_break_pick_place_state(self) -> None:
        with self.assertRaisesRegex(ValueError, "while 'cube' is held"):
            pipeline._validate_model_plan(
                {
                    "steps": [
                        {"action": "pick", "target_label": "cube"},
                        {
                            "action": "push",
                            "target_label": "button",
                            "direction": [1, 0],
                            "distance": 0.02,
                        },
                    ]
                },
                self.targets,
                self.home,
            )

    def test_press_requires_exactly_one_target_selector(self) -> None:
        with self.assertRaisesRegex(ValueError, "exactly one"):
            pipeline._validate_model_plan(
                {
                    "steps": [
                        {
                            "action": "press",
                            "target_label": "button",
                            "target_point": [0.3, 0.0, 0.8],
                        }
                    ]
                },
                self.targets,
                self.home,
            )


class SkillExecutorCommandTests(unittest.TestCase):
    def setUp(self) -> None:
        self.robot = _FakeRobot()
        self.executor = AtomicSkillExecutor(
            self.robot,
            SkillMotionConfig(move_duration=0.1, transport_height=1.0),
        )

    def _moves(self) -> list[np.ndarray]:
        return [command[1] for command in self.robot.commands if command[0] == "move"]

    def test_pick_then_place_tracks_held_object(self) -> None:
        self.executor.pick([0.3, 0.0, 0.80], target_label="cube")
        self.assertEqual(self.executor.held_target, "cube")
        self.executor.place([0.4, 0.1, 0.80])
        self.assertIsNone(self.executor.held_target)
        self.assertEqual([cmd[0] for cmd in self.robot.commands].count("open"), 2)
        self.assertEqual([cmd[0] for cmd in self.robot.commands].count("close"), 1)

    def test_place_without_pick_is_rejected(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "preceding successful pick"):
            self.executor.place([0.4, 0.1, 0.80])

    def test_push_moves_contact_path_in_requested_direction(self) -> None:
        self.executor.push([0.3, 0.0, 0.80], [1.0, 0.0], 0.08)
        moves = self._moves()
        self.assertGreater(moves[2][0], moves[1][0])
        self.assertAlmostEqual(moves[2][0] - moves[1][0], 0.12)

    def test_press_descends_and_retreats(self) -> None:
        self.executor.press([0.3, 0.0, 0.80], travel=0.01, hold_seconds=0.2)
        moves = self._moves()
        self.assertLess(moves[1][2], moves[0][2])
        np.testing.assert_allclose(moves[2], moves[0])

    def test_pull_grasps_then_moves_in_requested_direction(self) -> None:
        self.executor.pull([0.3, 0.0, 0.80], [0.0, 1.0], 0.06, target_label="cube")
        moves = self._moves()
        self.assertAlmostEqual(moves[2][1] - moves[1][1], 0.06)
        self.assertIsNone(self.executor.held_target)

    def test_rotate_changes_commanded_orientation(self) -> None:
        self.executor.rotate([0.3, 0.0, 0.80], 90.0, target_label="cube")
        move_commands = [cmd for cmd in self.robot.commands if cmd[0] == "move"]
        initial_quat = move_commands[1][3]
        rotated_quat = move_commands[2][3]
        self.assertFalse(np.allclose(initial_quat, rotated_quat))
        self.assertAlmostEqual(float(np.linalg.norm(rotated_quat)), 1.0)

    def test_negative_clearance_disables_table_floor(self) -> None:
        executor = AtomicSkillExecutor(
            self.robot,
            SkillMotionConfig(clearance=-1.0, move_duration=0.1, transport_height=0.9),
        )
        executor.press([0.3, 0.0, 0.70], travel=0.01, hold_seconds=0.0)
        moves = self._moves()
        self.assertAlmostEqual(moves[1][2], 0.69)

    def test_other_actions_are_rejected_while_an_object_is_held(self) -> None:
        self.executor.pick([0.3, 0.0, 0.80], target_label="cube")
        with self.assertRaisesRegex(RuntimeError, "while 'cube' is held"):
            self.executor.push([0.4, 0.0, 0.80], [1, 0], 0.02)


class PipelineDispatchTests(unittest.TestCase):
    def test_pipeline_dispatches_all_six_atomic_actions(self) -> None:
        robot = _FakeRobot()
        targets = {
            "cube": _target("cube"),
            "button": _target("button"),
        }
        plan = {
            "steps": [
                {"action": "pick", "target_label": "cube"},
                {"action": "place", "place_xyz": [0.40, 0.10, 0.80]},
                {"action": "push", "target_label": "cube", "direction": [1, 0], "distance": 0.03},
                {"action": "press", "target_label": "button", "travel": 0.01},
                {"action": "pull", "target_label": "cube", "direction": [0, 1], "distance": 0.03},
                {"action": "rotate", "target_label": "cube", "angle_degrees": 30},
            ]
        }

        pipeline._execute_plan(
            robot=robot,
            plan=plan,
            target_map=targets,
            home_joints=np.zeros(7),
            pregrasp_offset=0.08,
            grasp_z_offset=-0.01,
            min_grasp_clearance=0.02,
            move_duration=0.1,
            disturbance_level="none",
            rng=np.random.default_rng(0),
            args=SimpleNamespace(transport_height=1.0),
        )

        command_names = [command[0] for command in robot.commands]
        self.assertGreaterEqual(command_names.count("open"), 5)
        self.assertGreaterEqual(command_names.count("close"), 5)
        self.assertGreaterEqual(command_names.count("move"), 18)
        np.testing.assert_allclose(targets["cube"].world_point[:2], [0.43, 0.13])


class MujocoSkillSmokeTests(unittest.TestCase):
    def test_real_controller_executes_six_skill_motion_paths(self) -> None:
        robot = FrankaSimController(
            xml_path=ROOT / "ur5e_robotiq_table_five_cubes.xml",
            viewer=False,
            realtime=False,
        )
        executor = AtomicSkillExecutor(
            robot,
            SkillMotionConfig(
                table_z=0.76,
                clearance=0.03,
                approach_height=0.04,
                retreat_height=0.04,
                transport_height=0.90,
                contact_backoff=0.01,
                move_duration=0.15,
            ),
        )
        target = np.array([0.30, -0.05, 0.82], dtype=np.float64)
        try:
            executor.pick(target, target_label="smoke", lift_height=0.90)
            executor.place([0.32, -0.05, 0.82])
            executor.push(target, [1.0, 0.0], 0.01)
            executor.press(target, travel=0.005, hold_seconds=0.0)
            executor.pull(target, [0.0, 1.0], 0.01, target_label="smoke")
            executor.rotate(target, 5.0, target_label="smoke")
            self.assertTrue(np.all(np.isfinite(robot.data.qpos)))
            self.assertTrue(np.all(np.isfinite(robot.ee_position)))
            self.assertGreater(robot.sim_time, 0.0)
        finally:
            robot.close()


class MujocoSkillEffectTests(unittest.TestCase):
    def _cube_setup(self) -> tuple[FrankaSimController, AtomicSkillExecutor]:
        robot = FrankaSimController(
            xml_path=ROOT / "ur5e_robotiq_table_five_cubes.xml",
            viewer=False,
            realtime=False,
        )
        robot.move_to_joint_position(robot.home_joints, duration=0.3)
        robot.step_simulation(0.2)
        executor = AtomicSkillExecutor(
            robot,
            SkillMotionConfig(
                table_z=0.76,
                clearance=0.012,
                approach_height=0.10,
                retreat_height=0.10,
                transport_height=1.0,
                contact_backoff=0.04,
                move_duration=1.0,
            ),
        )
        return robot, executor

    def test_pick_and_place_move_a_cube_to_the_requested_region(self) -> None:
        robot, executor = self._cube_setup()
        try:
            before = robot.data.body("red_cube").xpos.copy()
            destination = np.array([0.30, -0.10, 0.79], dtype=np.float64)
            executor.pick(before, target_label="red_cube", grasp_z_offset=0.005)
            executor.place(destination)
            robot.step_simulation(0.5)
            after = robot.data.body("red_cube").xpos.copy()
            self.assertGreater(float(np.linalg.norm(after[:2] - before[:2])), 0.05)
            self.assertLess(float(np.linalg.norm(after[:2] - destination[:2])), 0.04)
        finally:
            robot.close()

    def test_push_and_pull_change_cube_position_in_requested_direction(self) -> None:
        for action in ("push", "pull"):
            with self.subTest(action=action):
                robot, executor = self._cube_setup()
                try:
                    before = robot.data.body("red_cube").xpos.copy()
                    if action == "push":
                        executor.push(before, [0.0, 1.0], 0.06)
                    else:
                        executor.pull(
                            before,
                            [0.0, 1.0],
                            0.06,
                            target_label="red_cube",
                            grasp_z_offset=0.005,
                        )
                    robot.step_simulation(0.5)
                    after = robot.data.body("red_cube").xpos.copy()
                    self.assertGreater(after[1] - before[1], 0.035)
                finally:
                    robot.close()

    def test_rotate_changes_cube_yaw_without_large_translation(self) -> None:
        robot, executor = self._cube_setup()
        try:
            before_pos = robot.data.body("red_cube").xpos.copy()
            before_mat = robot.data.body("red_cube").xmat.reshape(3, 3).copy()
            executor.rotate(
                before_pos,
                30.0,
                target_label="red_cube",
                grasp_z_offset=0.005,
            )
            robot.step_simulation(0.5)
            after_pos = robot.data.body("red_cube").xpos.copy()
            after_mat = robot.data.body("red_cube").xmat.reshape(3, 3).copy()
            before_yaw = float(np.arctan2(before_mat[1, 0], before_mat[0, 0]))
            after_yaw = float(np.arctan2(after_mat[1, 0], after_mat[0, 0]))
            yaw_delta = float(np.arctan2(np.sin(after_yaw - before_yaw), np.cos(after_yaw - before_yaw)))
            self.assertGreater(abs(np.degrees(yaw_delta)), 8.0)
            self.assertLess(float(np.linalg.norm(after_pos[:2] - before_pos[:2])), 0.03)
        finally:
            robot.close()

    def test_press_compresses_the_mujoco_button(self) -> None:
        robot = FrankaSimController(
            xml_path=ROOT / "fr3_table_button_test.xml",
            viewer=False,
            realtime=False,
        )
        robot.move_to_joint_position(robot.home_joints, duration=0.5)
        robot.step_simulation(0.2)
        executor = AtomicSkillExecutor(
            robot,
            SkillMotionConfig(
                table_z=0.76,
                clearance=0.02,
                approach_height=0.10,
                retreat_height=0.10,
                transport_height=1.0,
                move_duration=3.0,
            ),
        )
        joint_id = mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_JOINT, "button_slide")
        qpos_adr = robot.model.jnt_qposadr[joint_id]
        samples: list[float] = []
        original_step = robot.step_simulation

        def capture_button_position(duration: float) -> None:
            samples.append(float(robot.data.qpos[qpos_adr]))
            original_step(duration)
            samples.append(float(robot.data.qpos[qpos_adr]))

        robot.step_simulation = capture_button_position  # type: ignore[method-assign]
        try:
            executor.press(
                robot.data.site("button_top").xpos.copy(),
                travel=0.012,
                hold_seconds=0.3,
            )
            self.assertGreater(max(samples), 0.003)
        finally:
            robot.close()


if __name__ == "__main__":
    unittest.main()
