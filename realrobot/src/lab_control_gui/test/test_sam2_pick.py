import numpy as np
import pytest
from types import SimpleNamespace

from lab_control_gui.sam2_pick import (
    Intrinsics,
    Ur5MoveItClient,
    build_parser,
    mask_depth_coverage,
    masked_point_cloud,
    observation_from_frames,
    parse_bbox,
    tool_position_for_tcp,
    transform_points,
)


def test_trajectory_timeout_accounts_for_ur_speed_slider():
    duration = SimpleNamespace(sec=10, nanosec=0)
    trajectory = SimpleNamespace(points=[SimpleNamespace(time_from_start=duration)])
    assert Ur5MoveItClient._trajectory_timeout(trajectory, 0.05) == pytest.approx(320.0)
    with pytest.raises(ValueError, match="速度比例无效"):
        Ur5MoveItClient._trajectory_timeout(trajectory, 0.0)


def test_safe_gripper_defaults_are_normalized_ratios():
    args = build_parser().parse_args([])
    assert args.gripper_speed == 0.10
    assert args.gripper_force == 0.20
    assert args.negative_point == []
    assert not args.tcp_calibrated


def test_parser_accepts_multiple_negative_points():
    args = build_parser().parse_args(
        ["--negative-point", "250,260", "--negative-point", "420,300"]
    )
    assert args.negative_point == ["250,260", "420,300"]


def test_parser_accepts_interactive_roi():
    assert build_parser().parse_args(["--select-roi"]).select_roi


def test_observation_copies_aligned_color_and_depth():
    class Profile:
        def as_video_stream_profile(self):
            return self

        @property
        def intrinsics(self):
            return type("CameraIntrinsics", (), {"fx": 100.0, "fy": 101.0, "ppx": 2.0, "ppy": 3.0})()

    class Frame:
        profile = Profile()

        def __init__(self, data):
            self.data = data

        def get_data(self):
            return self.data

    class Aligned:
        def get_color_frame(self):
            return Frame(rgb)

        def get_depth_frame(self):
            return Frame(depth)

    rgb = np.zeros((2, 3, 3), dtype=np.uint8)
    depth = np.full((2, 3), 200, dtype=np.uint16)
    observation = observation_from_frames(Aligned(), 0.001)
    rgb[:] = 255
    depth[:] = 0
    assert np.all(observation.rgb == 0)
    assert np.allclose(observation.depth_m, 0.2)
    assert observation.intrinsics == Intrinsics(100.0, 101.0, 2.0, 3.0)


def test_parse_bbox_clamps_and_sorts():
    assert parse_bbox("30,20,-2,200", 100, 80) == (0, 20, 30, 80)


def test_masked_point_cloud_projects_center_pixel():
    depth = np.ones((11, 11), dtype=np.float32)
    mask = np.ones_like(depth, dtype=bool)
    points = masked_point_cloud(mask, depth, Intrinsics(10.0, 10.0, 5.0, 5.0), 0.1, 2.0)
    assert points.shape[0] >= 81
    assert np.allclose(np.median(points, axis=0), [0.0, 0.0, 1.0])


def test_depth_coverage_detects_missing_target_depth():
    mask = np.ones((10, 10), dtype=bool)
    depth = np.zeros((10, 10), dtype=np.float32)
    depth[2:5, 2:5] = 0.5
    valid, total, fraction = mask_depth_coverage(mask, depth, 0.15, 1.2)
    assert valid == 9
    assert total == 100
    assert fraction == 0.09


def test_transform_points_translation():
    result = transform_points(np.array([[1.0, 2.0, 3.0]]), [0.5, -0.5, 1.0], [0, 0, 0, 1])
    assert np.allclose(result, [[1.5, 1.5, 4.0]])


def test_tool_position_accounts_for_tcp_offset():
    result = tool_position_for_tcp([0.1, 0.2, 0.3], [0, 0, 0, 1], [0, 0, 0.1])
    assert np.allclose(result, [0.1, 0.2, 0.2])
