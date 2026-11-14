from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from live_camera import clouds_from_frame
from live_ur5_pick import (
    grasp_projects_into_roi,
    grasp_from_tcp_axes,
    opening_sufficient,
    position_only_poses,
    parser_for_pick,
    selected_grasp_pose,
    six_dof_poses,
    upright_poses,
    validate_args,
)


def test_grasp_stage_requires_verified_staging(tmp_path):
    checkpoint = tmp_path / "checkpoint.tar"
    checkpoint.touch()
    parser = parser_for_pick()
    base = ["--stage", "grasp", "--orientation-mode", "6d", "--gripper-open", "0.12",
            "--checkpoint-path", str(checkpoint)]
    with pytest.raises(SystemExit):
        validate_args(parser, parser.parse_args(base))
    with pytest.raises(SystemExit):
        validate_args(parser, parser.parse_args(base + ["--verified-approach"]))
    with pytest.raises(SystemExit):
        validate_args(parser, parser.parse_args(base + ["--verified-approach", "--verified-probe"]))
    args = parser.parse_args(base + ["--verified-approach", "--verified-probe",
                                    "--grasp-from-tcp", "0,0.7071068,0,0.7071068"])
    validate_args(parser, args)
    assert args.stage == "grasp"


def test_upright_is_default_and_does_not_need_grasp_axes_quaternion(tmp_path):
    checkpoint = tmp_path / "checkpoint.tar"
    checkpoint.touch()
    parser = parser_for_pick()
    args = parser.parse_args(["--checkpoint-path", str(checkpoint),
                              "--stage", "approach", "--gripper-open", "0.12"])
    validate_args(parser, args)
    assert args.orientation_mode == "upright"


def test_selected_grasp_pose_uses_upstream_depth_along_approach():
    row = np.zeros(17, dtype=np.float64)
    row[3] = 0.03
    row[4:13] = np.eye(3).ravel()
    row[13:16] = [0.0, 0.0, 0.5]
    origin, tip = selected_grasp_pose(row)
    assert np.allclose(origin[:3, 3], [0, 0, 0.5])
    assert np.allclose(tip[:3, 3], [0.03, 0, 0.5])


def test_fixed_tcp_orientation_and_published_mount_map_to_tool0():
    base_from_tool0 = np.eye(4)
    base_from_tool0[:3, :3] = Rotation.from_euler("y", 30, degrees=True).as_matrix()
    base_from_tool0[:3, 3] = [0.1, -0.4, 0.5]
    tool0_from_tcp = np.eye(4)
    tool0_from_tcp[:3, :3] = Rotation.from_euler("z", -90, degrees=True).as_matrix()
    tool0_from_tcp[:3, 3] = [0.02, 0.01, 0.2]
    base_from_tcp_now = base_from_tool0 @ tool0_from_tcp
    target = np.array([0.2, -0.5, 0.1])
    poses = position_only_poses(target, base_from_tcp_now, tool0_from_tcp,
                                0.12, 0.08, 0.015, 0.12)
    assert np.allclose(poses["pregrasp_contact"][:3, 3], [0.2, -0.5, 0.22])
    assert np.allclose(poses["grasp_contact"][:3, 3], [0.2, -0.5, 0.115])
    for label in ("pregrasp", "probe", "grasp", "lift"):
        assert np.allclose(poses[f"{label}_contact"][:3, :3], base_from_tcp_now[:3, :3])
        assert np.allclose(poses[f"{label}_tool0"] @ tool0_from_tcp,
                           poses[f"{label}_contact"])


def test_6d_prediction_rotates_tcp_and_uses_published_mount():
    grasp = np.eye(4)
    grasp[:3, :3] = Rotation.from_euler("y", 35, degrees=True).as_matrix()
    grasp[:3, 3] = [0.2, -0.4, 0.3]
    axes = grasp_from_tcp_axes("0,0.7071068,0,0.7071068")
    mount = np.eye(4)
    mount[:3, :3] = Rotation.from_euler("z", -90, degrees=True).as_matrix()
    mount[:3, 3] = [0, 0, 0.2]
    poses = six_dof_poses(grasp, axes, mount, 0.12, 0.08, 0.015, 0.12)
    assert np.allclose(poses["grasp_contact"][:3, :3], grasp[:3, :3] @ axes[:3, :3])
    assert np.allclose(poses["pregrasp_contact"][:3, 3],
                       grasp[:3, 3] - grasp[:3, 0] * 0.12)
    for label in ("pregrasp", "probe", "grasp", "lift"):
        assert np.allclose(poses[f"{label}_tool0"] @ mount,
                           poses[f"{label}_contact"])


def test_upright_grasp_keeps_tcp_z_down_and_uses_model_opening_yaw():
    grasp = np.eye(4)
    grasp[:3, :3] = Rotation.from_euler("xyz", [25, 30, 40], degrees=True).as_matrix()
    grasp[:3, 3] = [0.2, -0.4, 0.1]
    current = np.eye(4)
    mount = np.eye(4)
    mount[:3, 3] = [0.01, 0, 0.2]
    poses = upright_poses(grasp, current, mount, 0.12, 0.08, 0.015, 0.12)
    opening = grasp[:2, 1] / np.linalg.norm(grasp[:2, 1])
    for label in ("pregrasp", "probe", "grasp", "lift"):
        tcp = poses[f"{label}_contact"]
        assert np.allclose(tcp[:3, 2], [0, 0, -1])
        assert abs(np.dot(tcp[:2, 0], opening)) == pytest.approx(1.0)
        assert np.allclose(poses[f"{label}_tool0"] @ mount, tcp)
    assert np.allclose(poses["pregrasp_contact"][:3, 3], [0.2, -0.4, 0.22])
    assert np.allclose(poses["grasp_contact"][:3, 3], [0.2, -0.4, 0.115])
    assert np.allclose(poses["lift_contact"][:3, 3], [0.2, -0.4, 0.235])


def test_upright_rejects_nearly_vertical_finger_opening():
    grasp = np.eye(4)
    grasp[:3, :3] = Rotation.from_euler("x", 90, degrees=True).as_matrix()
    with pytest.raises(ValueError, match="开合方向近乎竖直"):
        upright_poses(grasp, np.eye(4), np.eye(4), 0.12, 0.08, 0.015, 0.12)


def test_opening_check_tolerates_upstream_float32_rounding_only():
    assert opening_sufficient(0.12, np.float32(0.1), 0.02)
    assert not opening_sufficient(0.119, np.float32(0.1), 0.02)


def test_low_coverage_with_enough_points_can_still_run_inference(capsys):
    color = np.zeros((40, 40, 3), dtype=np.uint8)
    depth = np.zeros((40, 40), dtype=np.float32)
    depth[:15, :20] = 0.5  # 300 / 1600 = 18.75% coverage
    intr = SimpleNamespace(fx=100.0, fy=100.0, ppx=20.0, ppy=20.0)
    points, scene, _ = clouds_from_frame(color, depth, intr, (0, 0, 40, 40),
                                         0.15, 1.2, 2048)
    assert points.shape == (2048, 3)
    assert len(scene) == 300
    assert "DEPTH WARNING" in capsys.readouterr().out
    depth[:15, :20] = 0
    depth[:10, :20] = 0.5
    with pytest.raises(ValueError, match="至少需要 256"):
        clouds_from_frame(color, depth, intr, (0, 0, 40, 40), 0.15, 1.2, 2048)


def test_grasp_must_project_to_valid_roi_depth_for_motion():
    row = np.zeros(17, dtype=np.float64)
    row[13:16] = [0.0, 0.0, 0.5]
    depth = np.full((40, 40), 0.5, dtype=np.float32)
    intr = SimpleNamespace(fx=100.0, fy=100.0, ppx=20.0, ppy=20.0)
    assert grasp_projects_into_roi(row, depth, intr, (10, 10, 20, 20), 0.15, 1.2)
    assert not grasp_projects_into_roi(row, depth, intr, (0, 0, 10, 10), 0.15, 1.2)
    depth[17:24, 17:24] = 0.0
    assert not grasp_projects_into_roi(row, depth, intr, (10, 10, 20, 20), 0.15, 1.2)


