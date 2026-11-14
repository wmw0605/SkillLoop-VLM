from pathlib import Path

import pytest

from lab_control_gui.tf_environment import load_tf_config


ROOT = Path(__file__).resolve().parents[3]


def test_checked_real_calibration_has_expected_frames_and_current_tcp_offset():
    hand_eye, gripper = load_tf_config(ROOT / "config/ur5_grasp_tf.yaml")
    assert (hand_eye.parent, hand_eye.child) == ("tool0", "camera_color_optical_frame")
    assert hand_eye.translation_m == pytest.approx((-0.1125989748, 0.0315180705, 0.0861711086))
    assert (gripper.parent, gripper.child) == ("tool0", "gripper_tcp")
    assert gripper.translation_m == pytest.approx((0.0, 0.0, 0.23))
    assert gripper.rotation_xyzw == pytest.approx((0.0, 0.0, -0.70710678, 0.70710678))


def test_invalid_tf_config_fails_before_any_publication(tmp_path):
    path = tmp_path / "tf.yaml"
    path.write_text(
        "hand_eye:\n  parent: tool0\n  child: camera_color_optical_frame\n"
        "  translation_m: [0, 0, 0.1]\n  rotation_xyzw: [0, 0, 0, 1]\n"
        "gripper_tcp:\n  parent: tool0\n  child: gripper_tcp\n"
        "  translation_m: [0, 0, 230]\n  rotation_xyzw: [0, 0, 0, 1]\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="平移距离超出"):
        load_tf_config(path)
    path.write_text(path.read_text().replace("[0, 0, 230]", "[0, 0, 0.23]").replace(
        "child: gripper_tcp", "child: tool0"
    ), encoding="utf-8")
    with pytest.raises(ValueError, match="坐标系必须"):
        load_tf_config(path)
