from __future__ import annotations

import copy
import pathlib
import sys
import unittest

import mujoco
import numpy as np


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import integrated_grasp_pipeline as pipeline


def _target(
    label: str,
    pixel: tuple[int, int] = (0, 0),
    bbox: tuple[int, int, int, int] | None = None,
) -> pipeline.Target3D:
    return pipeline.Target3D(
        label=label,
        pixel=pixel,
        world_point=np.array([0.3, 0.0, 0.8], dtype=np.float64),
        depth_m=0.5,
        bbox_2d=bbox,
    )


class ModelPlanContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.targets = [_target("bread"), _target("apple")]
        self.home_joints = np.zeros(6, dtype=np.float64)

    def test_validation_preserves_model_sequence_and_destinations(self) -> None:
        plan = {
            "steps": [
                {
                    "action": "pick_and_place",
                    "target_label": "bread",
                    "place_xyz": [0.24, 0.30, 0.80],
                },
                {
                    "action": "pick_and_place",
                    "target_label": "apple",
                    "place_xyz": [0.36, -0.10, 0.82],
                },
            ]
        }
        original = copy.deepcopy(plan)

        pipeline._validate_model_plan(plan, self.targets, self.home_joints)

        self.assertEqual(plan, original)

    def test_missing_model_destination_is_rejected(self) -> None:
        plan = {
            "steps": [
                {
                    "action": "pick_and_place",
                    "target_label": "apple",
                }
            ]
        }
        with self.assertRaisesRegex(ValueError, "place_xyz"):
            pipeline._validate_model_plan(plan, self.targets, self.home_joints)

    def test_surface_destination_below_release_clearance_is_accepted_unchanged(self) -> None:
        plan = {
            "steps": [
                {
                    "action": "pick_and_place",
                    "target_label": "apple",
                    "place_xyz": [0.36, -0.10, 0.7707],
                }
            ]
        }
        original = copy.deepcopy(plan)

        pipeline._validate_model_plan(plan, self.targets, self.home_joints)

        self.assertEqual(plan, original)

    def test_empty_model_plan_is_not_replaced_by_fallback(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-empty"):
            pipeline._validate_model_plan({"steps": []}, self.targets, self.home_joints)

    def test_unknown_or_non_graspable_target_is_rejected_not_dropped(self) -> None:
        plan = {
            "steps": [
                {
                    "action": "pick_and_place",
                    "target_label": "plate",
                    "place_xyz": [0.30, 0.20, 0.80],
                }
            ]
        }
        with self.assertRaisesRegex(ValueError, "exactly match"):
            pipeline._validate_model_plan(plan, self.targets, self.home_joints)

    def test_default_planner_source_contains_llm_generation_path(self) -> None:
        metadata = pipeline._planner_source_metadata(pipeline.DEFAULT_PLANNER_CMD)

        self.assertTrue(metadata["llm_generation_verified"])
        self.assertTrue(str(metadata["path"]).endswith("/scripts/rag_plan_qwen3.py"))

    def test_default_perception_camera_is_wrist_camera(self) -> None:
        self.assertEqual(pipeline.DEFAULT_PERCEPTION_CAMERA, "d435i_depth")

    def test_ur5e_compound_scene_targets_button_cap_and_both_cubes(self) -> None:
        model = mujoco.MjModel.from_xml_path(
            str(ROOT / "ur5e_robotiq_table_five_cubes.xml")
        )
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        targets = pipeline._body_targets_from_sim(
            model, data, ["red_button", "blue_cube", "green_cube"]
        )
        self.assertEqual([target.label for target in targets], [
            "red_button", "blue_cube", "green_cube"
        ])
        np.testing.assert_allclose(
            targets[0].world_point, data.site("red_button_top").xpos
        )
        self.assertGreater(targets[0].world_point[2], data.body("red_button").xpos[2])

    def test_green_cube_adjacency_is_checked_before_execution(self) -> None:
        records = [{"label": "green_cube", "world_point": [0.35, 0.0, 0.777]}]
        task = "先按下按钮，再拿起蓝色方块并放到绿色方块旁边"
        good = {"steps": [
            {"action": "press", "target_label": "red_button"},
            {"action": "pick", "target_label": "blue_cube"},
            {"action": "place", "place_xyz": [0.43, 0.0, 0.777]},
        ]}
        self.assertEqual(pipeline._task_semantic_errors(good, records, task), [])
        overlapping = copy.deepcopy(good)
        overlapping["steps"][-1]["place_xyz"] = [0.35, 0.0, 0.777]
        self.assertIn("旁边", " ".join(pipeline._task_semantic_errors(overlapping, records, task)))
        distant = copy.deepcopy(good)
        distant["steps"][-1]["place_xyz"] = [0.20, 0.0, 0.777]
        self.assertIn("旁边", " ".join(pipeline._task_semantic_errors(distant, records, task)))
        no_margin = copy.deepcopy(good)
        no_margin["steps"][-1]["place_xyz"] = [0.35, 0.12, 0.777]
        self.assertIn("余量", " ".join(pipeline._task_semantic_errors(no_margin, records, task)))

    def test_grasp_transform_can_use_camera_pose_frozen_at_capture_time(self) -> None:
        camera_pose_world = {
            "position": [10.0, 20.0, 30.0],
            "rotation_matrix": np.eye(3).tolist(),
        }

        rotation_world, translation_world = pipeline._grasp_cam_to_world(
            grasp_r_cam=np.eye(3),
            grasp_t_cam=np.array([1.0, 2.0, 3.0]),
            model=None,
            data=None,
            camera_pose_world=camera_pose_world,
        )

        np.testing.assert_allclose(
            rotation_world,
            np.diag([1.0, -1.0, -1.0]),
        )
        np.testing.assert_allclose(
            translation_world,
            np.array([11.0, 18.0, 27.0]),
        )

    def test_duplicate_perception_labels_receive_unique_instance_ids(self) -> None:
        targets = [_target("橙色方块"), _target("黄色球"), _target("橙色方块")]

        unique = pipeline._uniquify_target_labels(targets)

        self.assertEqual(
            [target.label for target in unique],
            ["橙色方块#1", "黄色球", "橙色方块#2"],
        )

    def test_duplicate_boxes_are_removed_before_instance_numbering(self) -> None:
        detections = [
            pipeline.Detection2D("苹果", (100, 100), (80, 80, 120, 120)),
            pipeline.Detection2D("苹果", (101, 100), (81, 80, 121, 120)),
            pipeline.Detection2D("苹果", (200, 200), (180, 180, 220, 220)),
        ]

        deduplicated = pipeline._deduplicate_detections(detections)

        self.assertEqual(len(deduplicated), 2)
        self.assertEqual([item.point_2d for item in deduplicated], [(100, 100), (200, 200)])

    def test_cube_targets_prefer_bbox_depth_footprint_over_vlm_point(self) -> None:
        original_footprint = pipeline._bbox_points_world_footprint_center
        original_point = pipeline._point_world_from_local_depth
        calls: list[str] = []

        def fake_footprint(*args, **kwargs):
            calls.append(f"footprint:{kwargs.get('foreground_depth_percentile')}")
            return np.array([1.0, 2.0, 3.0], dtype=np.float64), (5, 6), 0.7

        def fake_point(*args, **kwargs):
            calls.append("point")
            return np.array([9.0, 9.0, 9.0], dtype=np.float64), (1, 2), 0.9

        try:
            pipeline._bbox_points_world_footprint_center = fake_footprint
            pipeline._point_world_from_local_depth = fake_point
            targets = pipeline._detections_to_world_targets(
                dets=[pipeline.Detection2D("绿色方块", (1, 2), (3, 4, 8, 9))],
                depth=np.zeros((12, 12), dtype=np.float32),
                model=None,
                data=None,
                cam_name="camera",
                width=12,
                height=12,
            )
        finally:
            pipeline._bbox_points_world_footprint_center = original_footprint
            pipeline._point_world_from_local_depth = original_point

        self.assertEqual(calls, ["footprint:50.0"])
        self.assertEqual(targets[0].pixel, (5, 6))
        np.testing.assert_allclose(targets[0].world_point, [1.0, 2.0, 3.0])
        self.assertEqual(targets[0].depth_m, 0.7)

    def test_cube_footprint_center_uses_xy_extent_not_visible_point_mean(self) -> None:
        original_samples = pipeline._bbox_depth_samples
        original_to_world = pipeline._depth_samples_to_world_points
        biased_visible_points = np.array(
            [
                [0.0, 0.0, 0.8],
                [0.0, 0.0, 0.8],
                [0.0, 4.0, 0.8],
                [2.0, 4.0, 0.8],
                [2.0, 0.0, 0.8],
            ],
            dtype=np.float64,
        )

        def fake_samples(*args, **kwargs):
            return (
                np.array([10, 11, 12, 13, 14], dtype=np.float64),
                np.array([20, 21, 22, 23, 24], dtype=np.float64),
                np.full(5, 0.5, dtype=np.float64),
            )

        def fake_to_world(*args, **kwargs):
            return biased_visible_points

        try:
            pipeline._bbox_depth_samples = fake_samples
            pipeline._depth_samples_to_world_points = fake_to_world
            footprint = pipeline._bbox_points_world_footprint_center(
                depth=np.zeros((4, 4), dtype=np.float32),
                model=None,
                data=None,
                cam_name="camera",
                width=4,
                height=4,
                bbox=(0, 0, 3, 3),
            )
        finally:
            pipeline._bbox_depth_samples = original_samples
            pipeline._depth_samples_to_world_points = original_to_world

        self.assertIsNotNone(footprint)
        assert footprint is not None
        footprint_world, footprint_uv, footprint_depth = footprint
        np.testing.assert_allclose(footprint_world, [1.0, 2.0, 0.8])
        self.assertEqual(footprint_uv, (2, 2))
        self.assertEqual(footprint_depth, 0.5)

    def test_container_membership_is_annotated_for_planner(self) -> None:
        targets = [
            _target("盘子", pixel=(100, 100), bbox=(50, 50, 150, 150)),
            _target("柠檬", pixel=(90, 95), bbox=(80, 85, 100, 105)),
            _target("苹果", pixel=(220, 220), bbox=(210, 210, 230, 230)),
        ]

        annotated = pipeline._annotate_container_relations(targets)

        self.assertTrue(annotated[1].inside_container)
        self.assertEqual(annotated[1].container_label, "盘子")
        self.assertFalse(annotated[2].inside_container)
        self.assertIsNone(annotated[2].container_label)

    def test_generic_container_is_not_a_pickup_target(self) -> None:
        self.assertTrue(pipeline._is_star_label("容器"))
        self.assertTrue(pipeline._is_star_label("plate"))

    def test_long_object_crossing_container_rim_counts_as_inside(self) -> None:
        targets = [
            _target("盘子", pixel=(100, 100), bbox=(50, 50, 150, 150)),
            _target("刀", pixel=(175, 100), bbox=(125, 80, 205, 120)),
        ]

        annotated = pipeline._annotate_container_relations(targets)

        self.assertTrue(annotated[1].inside_container)
        self.assertEqual(annotated[1].container_label, "盘子")

    def test_semantic_validator_rejects_clear_point_inside_plate(self) -> None:
        records = [
            {
                "label": "盘子",
                "world_point": [0.36, -0.10, 0.774],
                "inside_container": False,
                "container_radius_m": 0.10,
            },
            {
                "label": "柠檬",
                "world_point": [0.28, -0.13, 0.795],
                "inside_container": True,
                "container_label": "盘子",
            },
            {
                "label": "苹果",
                "world_point": [0.43, 0.10, 0.811],
                "inside_container": False,
            },
        ]
        plan = {
            "steps": [
                {
                    "action": "pick_and_place",
                    "target_label": "柠檬",
                    "place_xyz": [0.30, -0.15, 0.80],
                },
                {
                    "action": "pick_and_place",
                    "target_label": "苹果",
                    "place_xyz": [0.36, -0.10, 0.80],
                },
            ]
        }

        errors = pipeline._task_semantic_errors(
            plan,
            records,
            "把盘子里的物品移到桌面空闲区域，然后把苹果放到盘子里",
        )

        self.assertTrue(any("仍过于靠近" in error for error in errors))

    def test_semantic_validator_accepts_correct_compound_plan(self) -> None:
        records = [
            {
                "label": "盘子",
                "world_point": [0.36, -0.10, 0.774],
                "inside_container": False,
                "container_radius_m": 0.10,
            },
            {
                "label": "柠檬",
                "world_point": [0.28, -0.13, 0.795],
                "inside_container": True,
                "container_label": "盘子",
            },
            {
                "label": "苹果",
                "world_point": [0.43, 0.10, 0.811],
                "inside_container": False,
            },
        ]
        plan = {
            "steps": [
                {
                    "action": "pick_and_place",
                    "target_label": "柠檬",
                    "place_xyz": [0.24, 0.12, 0.80],
                },
                {
                    "action": "pick_and_place",
                    "target_label": "苹果",
                    "place_xyz": [0.36, -0.10, 0.80],
                },
            ]
        }

        errors = pipeline._task_semantic_errors(
            plan,
            records,
            "把盘子里的物品移到桌面空闲区域，然后把苹果放到盘子里",
        )

        self.assertEqual(errors, [])

    def test_semantic_validator_accepts_atomic_pick_place_pairs(self) -> None:
        records = [
            {
                "label": "盘子",
                "world_point": [0.36, -0.10, 0.774],
                "inside_container": False,
                "container_radius_m": 0.10,
            },
            {
                "label": "柠檬",
                "world_point": [0.28, -0.13, 0.795],
                "inside_container": True,
                "container_label": "盘子",
            },
            {
                "label": "苹果",
                "world_point": [0.43, 0.10, 0.811],
                "inside_container": False,
            },
        ]
        plan = {
            "steps": [
                {"action": "pick", "target_label": "柠檬"},
                {"action": "place", "place_xyz": [0.24, 0.12, 0.80]},
                {"action": "pick", "target_label": "苹果"},
                {"action": "place", "place_xyz": [0.36, -0.10, 0.80]},
            ]
        }

        errors = pipeline._task_semantic_errors(
            plan,
            records,
            "把盘子里的物品移到桌面空闲区域，然后把苹果放到盘子里",
        )

        self.assertEqual(errors, [])

    def test_semantic_validator_accepts_push_that_clears_container(self) -> None:
        records = [
            {
                "label": "盘子",
                "world_point": [0.36, -0.10, 0.774],
                "inside_container": False,
                "container_radius_m": 0.10,
            },
            {
                "label": "柠檬",
                "world_point": [0.28, -0.13, 0.795],
                "inside_container": True,
                "container_label": "盘子",
            },
        ]
        plan = {
            "steps": [
                {
                    "action": "push",
                    "target_label": "柠檬",
                    "direction": [-1.0, 0.0],
                    "distance": 0.20,
                }
            ]
        }

        errors = pipeline._task_semantic_errors(plan, records, "清空盘子")

        self.assertEqual(errors, [])

    def test_corrective_plan_keeps_named_object_already_in_container(self) -> None:
        records = [
            {
                "label": "盘子",
                "world_point": [0.36, -0.10, 0.774],
                "inside_container": False,
                "container_radius_m": 0.10,
            },
            {
                "label": "柠檬",
                "world_point": [0.28, -0.13, 0.795],
                "inside_container": True,
                "container_label": "盘子",
            },
            {
                "label": "苹果",
                "world_point": [0.36, -0.10, 0.81],
                "inside_container": True,
                "container_label": "盘子",
            },
        ]
        plan = {
            "steps": [
                {
                    "action": "pick_and_place",
                    "target_label": "柠檬",
                    "place_xyz": [0.20, 0.14, 0.80],
                }
            ]
        }

        errors = pipeline._task_semantic_errors(
            plan,
            records,
            "把盘子里的物品移到桌面空闲区域，然后把苹果放到盘子里",
        )

        self.assertEqual(errors, [])

    def test_corrective_plan_rejects_moving_named_object_already_in_container(self) -> None:
        records = [
            {
                "label": "盘子",
                "world_point": [0.36, -0.10, 0.774],
                "inside_container": False,
                "container_radius_m": 0.10,
            },
            {
                "label": "苹果",
                "world_point": [0.36, -0.10, 0.81],
                "inside_container": True,
                "container_label": "盘子",
            },
        ]
        plan = {
            "steps": [
                {
                    "action": "pick_and_place",
                    "target_label": "苹果",
                    "place_xyz": [0.36, -0.10, 0.80],
                }
            ]
        }

        errors = pipeline._task_semantic_errors(
            plan,
            records,
            "把盘子里的物品移到桌面空闲区域，然后把苹果放到盘子里",
        )

        self.assertTrue(any("不应搬运" in error for error in errors))

    def test_feasibility_check_rejects_missing_named_object(self) -> None:
        records = [
            {
                "label": "盘子",
                "world_point": [0.36, -0.10, 0.774],
                "inside_container": False,
                "container_radius_m": 0.10,
            },
            {
                "label": "柠檬",
                "world_point": [0.28, -0.13, 0.795],
                "inside_container": True,
                "container_label": "盘子",
            },
        ]

        errors = pipeline._task_target_feasibility_errors(
            records,
            "把盘子里的物品移到桌面空闲区域，然后把苹果放到盘子里",
        )

        self.assertTrue(any("没有检测到" in error for error in errors))

    def test_feasibility_check_does_not_treat_cube_stacking_as_container_task(self) -> None:
        records = [
            {
                "label": "红色方块",
                "world_point": [0.30, 0.00, 0.80],
                "inside_container": False,
            },
            {
                "label": "黑色方块",
                "world_point": [0.44, 0.10, 0.80],
                "inside_container": False,
            },
        ]

        errors = pipeline._task_target_feasibility_errors(
            records,
            "将红色方块放到距离它最远的方块上",
        )

        self.assertEqual(errors, [])

    def test_feasibility_check_does_not_treat_stack_onto_black_cube_as_container_task(self) -> None:
        records = [
            {
                "label": "红色方块",
                "world_point": [0.30, 0.00, 0.80],
                "inside_container": False,
            },
            {
                "label": "黑色方块",
                "world_point": [0.44, 0.10, 0.80],
                "inside_container": False,
            },
        ]

        errors = pipeline._task_target_feasibility_errors(
            records,
            "按照红黄蓝绿的顺序将方块放到黑色方块上，注意堆叠时的高度",
        )

        self.assertEqual(errors, [])

    def test_feasibility_accepts_green_bottle_when_detector_says_bottle(self) -> None:
        records = [
            {
                "label": "盘子",
                "world_point": [0.36, -0.10, 0.774],
                "inside_container": False,
                "container_radius_m": 0.10,
            },
            {
                "label": "瓶子",
                "world_point": [0.19, -0.02, 0.91],
                "inside_container": False,
            },
        ]

        errors = pipeline._task_target_feasibility_errors(
            records,
            "把盘子里的物品移到桌面空闲区域，然后把绿瓶放到盘子里",
        )

        self.assertEqual(errors, [])

    def test_semantic_validator_accepts_bottle_alias_for_green_bottle_task(self) -> None:
        records = [
            {
                "label": "盘子",
                "world_point": [0.36, -0.10, 0.774],
                "inside_container": False,
                "container_radius_m": 0.10,
            },
            {
                "label": "柠檬",
                "world_point": [0.28, -0.13, 0.795],
                "inside_container": True,
                "container_label": "盘子",
            },
            {
                "label": "瓶子",
                "world_point": [0.19, -0.02, 0.91],
                "inside_container": False,
            },
        ]
        plan = {
            "steps": [
                {
                    "action": "pick_and_place",
                    "target_label": "柠檬",
                    "place_xyz": [0.24, 0.12, 0.80],
                },
                {
                    "action": "pick_and_place",
                    "target_label": "瓶子",
                    "place_xyz": [0.36, -0.10, 0.80],
                },
            ]
        }

        errors = pipeline._task_semantic_errors(
            plan,
            records,
            "把盘子里的物品移到桌面空闲区域，然后把绿瓶放到盘子里",
        )

        self.assertEqual(errors, [])

    def test_task_argument_cleaner_removes_accidental_nested_task_flag(self) -> None:
        self.assertEqual(
            pipeline._clean_task_argument('--task "把绿瓶放到盘子里"'),
            "把绿瓶放到盘子里",
        )


if __name__ == "__main__":
    unittest.main()
