"""MuJoCo robot controller with a franky-style API."""
from __future__ import annotations

import pathlib
import time
from typing import Sequence

import mujoco
import mujoco.viewer
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_XML = ROOT / "fr3_table_grasp.xml"
CAPTURE_DIR = ROOT / "captures" / "global_sequence"

ROBOT_SPECS = {
    "fr3": {
        "arm_joints": [f"fr3_joint{i}" for i in range(1, 8)],
        "finger_joints": ["left_finger_slide", "right_finger_slide"],
        "arm_ctrls": [f"fr3_joint{i}_ctrl" for i in range(1, 8)],
        "finger_ctrls": ["left_finger_ctrl", "right_finger_ctrl"],
        "ee_site": "pinch_site",
        "home_joints": [0, 0, 0, -1.57079, 0, 1.57079, -2.3212],
        "finger_open": 0.04,
        "finger_close": 0.0,
        "gripper_mode": "direct",
    },
    "ur5e_robotiq": {
        "arm_joints": [
            "ur5e_shoulder_pan_joint",
            "ur5e_shoulder_lift_joint",
            "ur5e_elbow_joint",
            "ur5e_wrist_1_joint",
            "ur5e_wrist_2_joint",
            "ur5e_wrist_3_joint",
        ],
        "finger_joints": ["robotiq_left_finger_joint", "robotiq_right_finger_joint"],
        "arm_ctrls": [
            "ur5e_shoulder_pan_ctrl",
            "ur5e_shoulder_lift_ctrl",
            "ur5e_elbow_ctrl",
            "ur5e_wrist_1_ctrl",
            "ur5e_wrist_2_ctrl",
            "ur5e_wrist_3_ctrl",
        ],
        "finger_ctrls": ["robotiq_left_finger_ctrl", "robotiq_right_finger_ctrl"],
        "ee_site": "pinch_site",
        "home_joints": [-0.314, -2.01, 1.57, -1.45, -1.63, 0.314],
        "finger_open": 0.04,
        "finger_close": 0.0,
        "gripper_mode": "direct",
    },
    "ur5e_menagerie_robotiq2f85": {
        "arm_joints": [
            "shoulder_pan_joint",
            "shoulder_lift_joint",
            "elbow_joint",
            "wrist_1_joint",
            "wrist_2_joint",
            "wrist_3_joint",
        ],
        "finger_joints": ["robotiq_right_driver_joint", "robotiq_left_driver_joint"],
        "arm_ctrls": [
            "shoulder_pan_ctrl",
            "shoulder_lift_ctrl",
            "elbow_ctrl",
            "wrist_1_ctrl",
            "wrist_2_ctrl",
            "wrist_3_ctrl",
        ],
        "finger_ctrls": ["robotiq_fingers_actuator"],
        "ee_site": "robotiq_pinch",
        "home_joints": [-0.314, -2.01, 1.57, -1.45, -1.63, 0.314],
        "finger_open": 0.0,
        "finger_close": 255.0,
        "gripper_mode": "robotiq_2f85_255",
        "finger_max_opening": 0.085,
        "finger_drive_range": 0.8,
    },
    "ur5e_robotiq_real": {
        "arm_joints": [
            "shoulder_pan_joint",
            "shoulder_lift_joint",
            "elbow_joint",
            "wrist_1_joint",
            "wrist_2_joint",
            "wrist_3_joint",
        ],
        "finger_joints": ["finger_joint", "right_outer_knuckle_joint"],
        "arm_ctrls": [
            "shoulder_pan_ctrl",
            "shoulder_lift_ctrl",
            "elbow_ctrl",
            "wrist_1_ctrl",
            "wrist_2_ctrl",
            "wrist_3_ctrl",
        ],
        "finger_ctrls": ["finger_joint_ctrl", "right_outer_knuckle_ctrl"],
        "ee_site": "pinch_site",
        "home_joints": [-0.314, -2.01, 1.57, -1.45, -1.63, 0.314],
        "finger_open": 0.0,
        "finger_close": 0.8,
        "gripper_mode": "direct",
    },
}


class FrankaSimController:
    """MuJoCo-based arm controller with a franky-like interface.

    Usage::

        robot = FrankaSimController()
        robot.move_to_joint_position([0, 0, 0, -1.57, 0, 1.57, -0.785])
        robot.gripper_close()
        robot.move_to_joint_position([0, 0, 0, -1.57, 0, 1.57, -0.785])
        robot.gripper_open()
    """

    def __init__(
        self,
        xml_path: str | pathlib.Path = DEFAULT_XML,
        viewer: bool = True,
        realtime: bool = True,
    ):
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        self._realtime = realtime
        self._viewer = None
        self.robot_name, self._robot_spec = self._detect_robot_spec()
        self.arm_joints = list(self._robot_spec["arm_joints"])
        self.finger_joints = list(self._robot_spec["finger_joints"])
        self.arm_ctrls = list(self._robot_spec["arm_ctrls"])
        self.finger_ctrls = list(self._robot_spec["finger_ctrls"])
        self.ee_site = str(self._robot_spec.get("ee_site", "pinch_site"))
        self.home_joints = np.asarray(self._robot_spec["home_joints"], dtype=np.float64)
        self.finger_open_width = float(self._robot_spec["finger_open"])
        self.finger_close_width = float(self._robot_spec["finger_close"])
        self._gripper_mode = str(self._robot_spec.get("gripper_mode", "direct"))
        self._finger_max_opening = float(self._robot_spec.get("finger_max_opening", 0.085))
        self._finger_drive_range = float(self._robot_spec.get("finger_drive_range", 0.8))

        # Cache actuator indices
        self._arm_ctrl_ids = self._ids_for_names(mujoco.mjtObj.mjOBJ_ACTUATOR, self.arm_ctrls)
        self._finger_ctrl_ids = self._ids_for_names(mujoco.mjtObj.mjOBJ_ACTUATOR, self.finger_ctrls)
        self._arm_joint_ids = self._ids_for_names(mujoco.mjtObj.mjOBJ_JOINT, self.arm_joints)
        self._finger_joint_ids = self._ids_for_names(mujoco.mjtObj.mjOBJ_JOINT, self.finger_joints)
        self._arm_qpos_adrs = [self.model.jnt_qposadr[j] for j in self._arm_joint_ids]
        self._finger_qpos_adrs = [self.model.jnt_qposadr[j] for j in self._finger_joint_ids]
        self._apply_keyframe_home_joints()

        # Reset to home
        self.reset()

        # Global camera periodic capture state
        self._capture_active = False
        self._capture_interval = 1.0   # seconds
        self._capture_last_time = 0.0
        self._capture_frames: list[dict] = []  # [{idx, sim_time, rgb}]
        self._capture_renderer = None
        self.step_observers = []  # Optional read-only callbacks after each physics step.

        if viewer:
            self._launch_viewer()

    def _detect_robot_spec(self) -> tuple[str, dict]:
        for name, spec in ROBOT_SPECS.items():
            arm_joint_ids = [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
                for joint_name in spec["arm_joints"]
            ]
            finger_joint_ids = [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
                for joint_name in spec["finger_joints"]
            ]
            actuator_ids = [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, ctrl_name)
                for ctrl_name in [*spec["arm_ctrls"], *spec["finger_ctrls"]]
            ]
            site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, str(spec.get("ee_site", "pinch_site")))
            if all(obj_id >= 0 for obj_id in [*arm_joint_ids, *finger_joint_ids, *actuator_ids, site_id]):
                return name, spec
        raise ValueError("Could not detect supported robot joints in XML. Expected FR3 or UR5e joint names.")

    def _ids_for_names(self, obj_type: mujoco.mjtObj, names: list[str]) -> list[int]:
        ids = [mujoco.mj_name2id(self.model, obj_type, name) for name in names]
        missing = [name for name, obj_id in zip(names, ids) if obj_id < 0]
        if missing:
            raise ValueError(f"Missing MuJoCo objects for {self.robot_name}: {missing}")
        return ids

    def _apply_keyframe_home_joints(self) -> None:
        """Use XML keyframe 'home' as the controller home pose when available."""
        key_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "home")
        if key_id < 0:
            return
        key_home = np.asarray(
            [self.model.key_qpos[key_id, qpos_adr] for qpos_adr in self._arm_qpos_adrs],
            dtype=np.float64,
        )
        if key_home.shape == self.home_joints.shape and np.all(np.isfinite(key_home)):
            self.home_joints = key_home

    # ── reset ────────────────────────────────────────────────────────────

    def reset(self) -> None:
        """Reset to the model keyframe, or to the detected robot spec home pose."""
        key_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "home")
        if key_id >= 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, key_id)
        else:
            mujoco.mj_resetData(self.model, self.data)
            for qpos_adr, q in zip(self._arm_qpos_adrs, self.home_joints):
                self.data.qpos[qpos_adr] = q
            for ctrl_id, q in zip(self._arm_ctrl_ids, self.home_joints):
                self.data.ctrl[ctrl_id] = q
            for qpos_adr in self._finger_qpos_adrs:
                self.data.qpos[qpos_adr] = self.finger_open_width
            for ctrl_id in self._finger_ctrl_ids:
                self.data.ctrl[ctrl_id] = self.finger_open_width
        mujoco.mj_forward(self.model, self.data)

    # ── properties ───────────────────────────────────────────────────────

    @property
    def joint_positions(self) -> np.ndarray:
        """Current arm joint positions (rad)."""
        return np.array([self.data.qpos[a] for a in self._arm_qpos_adrs])

    @property
    def joint_velocities(self) -> np.ndarray:
        """Current arm joint velocities (rad/s)."""
        return np.array([self.data.qvel[a] for a in self._arm_qpos_adrs])

    @property
    def ee_position(self) -> np.ndarray:
        """End-effector Cartesian position [x, y, z]."""
        return self.data.site(self.ee_site).xpos.copy()

    @property
    def ee_orientation(self) -> np.ndarray:
        """End-effector orientation as a 3x3 rotation matrix."""
        return self.data.site(self.ee_site).xmat.reshape(3, 3).copy()

    @property
    def gripper_width(self) -> float:
        """Total gripper opening width in meters."""
        if self._gripper_mode == "robotiq_2f85_255":
            drive = float(np.mean([self.data.qpos[a] for a in self._finger_qpos_adrs]))
            drive_ratio = np.clip(drive / self._finger_drive_range, 0.0, 1.0)
            return self._finger_max_opening * (1.0 - drive_ratio)
        return float(sum(self.data.qpos[a] for a in self._finger_qpos_adrs))

    @property
    def sim_time(self) -> float:
        return self.data.time

    # ── motion commands ──────────────────────────────────────────────────

    def move_to_joint_position(
        self,
        target: Sequence[float],
        duration: float = 2.0,
    ) -> None:
        """Move arm to target joint positions over *duration* seconds.

        Uses linear interpolation from current position to target.
        """
        target = np.asarray(target, dtype=np.float64)
        assert target.shape == self.home_joints.shape, f"Expected {self.home_joints.size} joint targets, got {target.shape}"

        start = self.joint_positions.copy()
        dt = self.model.opt.timestep
        n_steps = max(int(duration / dt), 1)

        for i in range(n_steps):
            alpha = (i + 1) / n_steps
            q_cmd = start + alpha * (target - start)
            for idx, ctrl_id in enumerate(self._arm_ctrl_ids):
                self.data.ctrl[ctrl_id] = q_cmd[idx]
            self._step()

    def move_to_ee_position(
        self,
        target_pos: Sequence[float],
        duration: float = 2.0,
        damping: float = 0.01,
        target_quat: Sequence[float] | None = None,
    ) -> None:
        """Move end-effector to *target_pos* via damped-least-squares IK.

        If *target_quat* (w, x, y, z) is given, also controls orientation.
        Uses adaptive step scaling and joint limit clamping.
        """
        target_pos = np.asarray(target_pos, dtype=np.float64)
        site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, self.ee_site)
        dt = self.model.opt.timestep
        n_steps = max(int(duration / dt), 1)

        jac_pos = np.zeros((3, self.model.nv))
        jac_rot = np.zeros((3, self.model.nv))
        arm_dof_ids = [self.model.jnt_dofadr[j] for j in self._arm_joint_ids]

        # Joint limits for clamping
        q_lo = np.array([self.model.jnt_range[j, 0] for j in self._arm_joint_ids])
        q_hi = np.array([self.model.jnt_range[j, 1] for j in self._arm_joint_ids])

        use_ori = target_quat is not None
        if use_ori:
            target_quat = np.asarray(target_quat, dtype=np.float64)
            target_quat = target_quat / np.linalg.norm(target_quat)

        for step in range(n_steps):
            mujoco.mj_forward(self.model, self.data)
            pos_err = target_pos - self.data.site(site_id).xpos
            pos_err_norm = np.linalg.norm(pos_err)

            mujoco.mj_jacSite(self.model, self.data, jac_pos, jac_rot, site_id)
            J_pos = jac_pos[:, arm_dof_ids]

            if use_ori:
                # Orientation error as angle-axis
                site_xmat = self.data.site(site_id).xmat.reshape(3, 3)
                site_quat = np.zeros(4)
                mujoco.mju_mat2Quat(site_quat, site_xmat.flatten())
                err_quat = np.zeros(4)
                mujoco.mju_negQuat(err_quat, site_quat)
                mujoco.mju_mulQuat(err_quat, target_quat, err_quat)
                if err_quat[0] < 0:
                    err_quat = -err_quat
                ori_err = 2.0 * err_quat[1:4]
                ori_err_norm = np.linalg.norm(ori_err)

                # Convergence check
                if pos_err_norm < 5e-4 and ori_err_norm < 5e-3:
                    break

                # Orientation weight: ramp up when position is close
                ori_w = np.clip(0.5 - 2.0 * pos_err_norm, 0.15, 0.5)
                if self.robot_name.startswith("ur5e"):
                    ori_w = np.clip(ori_w * 0.25, 0.03, 0.12)

                J_rot = jac_rot[:, arm_dof_ids]
                J_full = np.vstack([J_pos, ori_w * J_rot])
                err = np.concatenate([pos_err, ori_w * ori_err])

                # Singularity-robust damping via Jacobian condition
                sv = np.linalg.svd(J_full, compute_uv=False)
                min_sv = sv[-1] if len(sv) > 0 else 1e-6
                lam_adapt = damping * max(1.0, 0.01 / (min_sv + 1e-8))
                lam = lam_adapt * np.eye(6)
                dq = J_full.T @ np.linalg.solve(J_full @ J_full.T + lam, err)
            else:
                if pos_err_norm < 5e-4:
                    break
                sv = np.linalg.svd(J_pos, compute_uv=False)
                min_sv = sv[-1] if len(sv) > 0 else 1e-6
                lam_adapt = damping * max(1.0, 0.01 / (min_sv + 1e-8))
                lam = lam_adapt * np.eye(3)
                dq = J_pos.T @ np.linalg.solve(J_pos @ J_pos.T + lam, pos_err)

            # Step scaling: larger steps when far, precision when close
            max_dq = 0.1
            dq_norm = np.linalg.norm(dq)
            if dq_norm > max_dq:
                dq = dq * (max_dq / dq_norm)

            # Apply and clamp to joint limits
            q_new = self.joint_positions + dq
            q_cmd = np.clip(q_new, q_lo + 0.01, q_hi - 0.01)
            for idx, ctrl_id in enumerate(self._arm_ctrl_ids):
                self.data.ctrl[ctrl_id] = q_cmd[idx]
            self._step()

    # ── gripper ──────────────────────────────────────────────────────────

    def gripper_open(self, width: float | None = None, duration: float = 0.5) -> None:
        """Open gripper to *width* (per-finger distance, default fully open)."""
        target = self.finger_open_width if width is None else self._gripper_ctrl_from_opening(width)
        self._move_gripper(target, duration)

    def gripper_close(self, width: float | None = None, duration: float = 0.5) -> None:
        """Close gripper to *width* (0 = fully closed)."""
        target = self.finger_close_width if width is None else self._gripper_ctrl_from_opening(width)
        self._move_gripper(target, duration)

    def gripper_grasp(self, width: float = 0.0, force: float = 40.0, duration: float = 0.5) -> None:
        """Close gripper with specified grasping force."""
        self.gripper_close(width=width, duration=duration)

    def _gripper_ctrl_from_opening(self, opening_width: float) -> float:
        if self._gripper_mode == "robotiq_2f85_255":
            if opening_width > 1.0:
                return float(np.clip(opening_width, 0.0, 255.0))
            opening = float(np.clip(opening_width, 0.0, self._finger_max_opening))
            return 255.0 * (1.0 - opening / self._finger_max_opening)
        return float(opening_width)

    def _move_gripper(self, width: float, duration: float) -> None:
        dt = self.model.opt.timestep
        n_steps = max(int(duration / dt), 1)
        for _ in range(n_steps):
            for ctrl_id in self._finger_ctrl_ids:
                self.data.ctrl[ctrl_id] = width
            self._step()

    def step_simulation(self, duration: float) -> None:
        """Advance physics while holding the current controls."""
        dt = self.model.opt.timestep
        n_steps = max(int(duration / dt), 1)
        for _ in range(n_steps):
            self._step()

    # ── camera ───────────────────────────────────────────────────────────

    def get_camera_images(
        self,
        width: int = 640,
        height: int = 480,
        rgb_camera: str = "d435i_rgb",
        depth_camera: str = "d435i_depth",
    ) -> dict[str, np.ndarray]:
        """Render RGB and depth from the D435i wrist camera.

        Returns dict with keys 'rgb' (H,W,3 uint8) and 'depth' (H,W float32 meters).
        """
        renderer = mujoco.Renderer(self.model, height, width)

        renderer.update_scene(self.data, camera=rgb_camera)
        rgb = renderer.render().copy()

        renderer.enable_depth_rendering()
        renderer.update_scene(self.data, camera=depth_camera)
        depth = renderer.render().copy()
        renderer.disable_depth_rendering()

        depth = np.clip(depth, 0.105, 10.0)

        renderer.close()
        return {"rgb": rgb, "depth": depth}

    # ── global camera periodic capture ──────────────────────────────────

    def start_global_capture(self, interval: float = 2.0, width: int = 640, height: int = 480) -> None:
        """Start capturing RGB from global camera every *interval* seconds.

        Each frame is stored with a sequential index and sim timestamp.
        """
        if interval <= 0.0:
            raise ValueError("Global capture interval must be greater than zero")
        if self._capture_active:
            self.stop_global_capture()
        self._capture_interval = interval
        self._capture_last_time = self.data.time
        self._capture_frames = []
        self._capture_width = width
        self._capture_height = height
        self._capture_renderer = mujoco.Renderer(self.model, height, width)
        self._capture_active = True
        # Capture the first frame immediately
        self._capture_one_frame()

    def stop_global_capture(self) -> list[dict]:
        """Stop periodic capture and return all captured frames.

        Returns list of dicts: [{idx: int, sim_time: float, rgb: ndarray(H,W,3)}]
        """
        self._capture_active = False
        if self._capture_renderer is not None:
            self._capture_renderer.close()
            self._capture_renderer = None
        return self._capture_frames

    def save_global_captures(self, output_dir: pathlib.Path | str | None = None,
                             add_frame_number: bool = True) -> pathlib.Path:
        """Save all captured frames as numbered PNG files.

        Args:
            output_dir: Directory to save images. Defaults to CAPTURE_DIR.
            add_frame_number: If True, draw frame number (0001, 0002, ...) on
                top-left corner of each image.

        Returns the output directory path.
        """
        from PIL import Image, ImageDraw, ImageFont

        out = pathlib.Path(output_dir) if output_dir else CAPTURE_DIR
        out.mkdir(parents=True, exist_ok=True)

        for f in self._capture_frames:
            img = Image.fromarray(f["rgb"])

            if add_frame_number:
                draw = ImageDraw.Draw(img)
                frame_text = f"{f['idx']:04d}"
                # Try to use a larger font; fall back to default if unavailable
                try:
                    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 36)
                except (IOError, OSError):
                    font = ImageFont.load_default()
                # Draw text with black outline for better visibility
                x, y = 15, 10
                outline_color = (0, 0, 0)
                text_color = (255, 255, 255)
                for dx, dy in [(-1, -1), (-1, 1), (1, -1), (1, 1), (-2, 0), (2, 0), (0, -2), (0, 2)]:
                    draw.text((x + dx, y + dy), frame_text, font=font, fill=outline_color)
                draw.text((x, y), frame_text, font=font, fill=text_color)

            fname = out / f"{f['idx']:04d}.png"
            img.save(fname)

        return out

    @property
    def global_capture_frames(self) -> list[dict]:
        """Access captured frames so far (read-only view)."""
        return self._capture_frames

    def _capture_one_frame(self) -> None:
        """Render one RGB frame from the global camera and append to buffer."""
        self._capture_renderer.update_scene(self.data, camera="d435i_global_rgb")
        rgb = self._capture_renderer.render().copy()
        self._capture_frames.append({
            "idx": len(self._capture_frames),
            "sim_time": self.data.time,
            "rgb": rgb,
        })

    def _maybe_capture(self) -> None:
        """Called every sim step; capture if enough time has elapsed."""
        if not self._capture_active:
            return
        if self.data.time - self._capture_last_time >= self._capture_interval:
            self._capture_one_frame()
            self._capture_last_time = self.data.time

    # ── internals ────────────────────────────────────────────────────────

    def _step(self) -> None:
        t0 = time.time()
        mujoco.mj_step(self.model, self.data)
        for observer in self.step_observers:
            observer()
        self._maybe_capture()
        if self._viewer is not None:
            self._viewer.sync()
        if self._realtime:
            elapsed = time.time() - t0
            remaining = self.model.opt.timestep - elapsed
            if remaining > 0:
                time.sleep(remaining)

    def _launch_viewer(self) -> None:
        self._viewer = mujoco.viewer.launch_passive(
            self.model, self.data,
            show_left_ui=False, show_right_ui=False,
        )
        self._viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self._viewer.cam.lookat[:] = [0.1, 0.0, 0.85]
        self._viewer.cam.distance = 2.0
        self._viewer.cam.azimuth = 130
        self._viewer.cam.elevation = -25

    def close(self) -> None:
        if self._capture_active or self._capture_renderer is not None:
            self.stop_global_capture()
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
