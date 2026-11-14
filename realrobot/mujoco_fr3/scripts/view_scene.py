from __future__ import annotations

import argparse
import pathlib
import time

import mujoco
import mujoco.viewer

try:
    from scripts.fr3_controller import ROBOT_SPECS
except ModuleNotFoundError:
    from fr3_controller import ROBOT_SPECS


ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_XML = ROOT / "fr3_table_grasp.xml"


def load_model(xml_path: pathlib.Path) -> tuple[mujoco.MjModel, mujoco.MjData]:
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    return model, data


def reset_home(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    if key_id >= 0:
        mujoco.mj_resetDataKeyframe(model, data, key_id)
        mujoco.mj_forward(model, data)
        return

    mujoco.mj_resetData(model, data)

    for spec in ROBOT_SPECS.values():
        joint_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in spec["arm_joints"]
        ]
        ctrl_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            for name in spec["arm_ctrls"]
        ]
        if not all(obj_id >= 0 for obj_id in [*joint_ids, *ctrl_ids]):
            continue

        home = spec["home_joints"]
        for joint_id, q in zip(joint_ids, home):
            data.qpos[model.jnt_qposadr[joint_id]] = q
        for ctrl_id, q in zip(ctrl_ids, home):
            data.ctrl[ctrl_id] = q

        finger_ctrl_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            for name in spec["finger_ctrls"]
        ]
        if all(ctrl_id >= 0 for ctrl_id in finger_ctrl_ids):
            for ctrl_id in finger_ctrl_ids:
                data.ctrl[ctrl_id] = float(spec["finger_open"])
        break
    else:
        print("No home keyframe or supported robot spec found; using MuJoCo zero pose.")

    mujoco.mj_forward(model, data)


def main() -> None:
    parser = argparse.ArgumentParser(description="Open the simplified FR3 tabletop grasp scene.")
    parser.add_argument("--xml", type=pathlib.Path, default=DEFAULT_XML, help="Path to a MuJoCo XML scene.")
    parser.add_argument("--camera", default="overview",
                        help="Initial viewer camera name (e.g. overview, d435i_global_depth).")
    parser.add_argument("--fixed", action="store_true",
                        help="Use fixed (named) camera view instead of free camera.")
    args = parser.parse_args()

    xml_path = args.xml.expanduser().resolve()
    model, data = load_model(xml_path)
    reset_home(model, data)

    with mujoco.viewer.launch_passive(model, data, show_left_ui=True, show_right_ui=True) as viewer:
        if args.fixed:
            cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, args.camera)
            if cam_id < 0:
                print(f"Camera '{args.camera}' not found. Available cameras:")
                for i in range(model.ncam):
                    print(f"  - {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i)}")
                return
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            viewer.cam.fixedcamid = cam_id
            print(f"Viewing fixed camera: {args.camera}")
        else:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            viewer.cam.lookat[:] = [0.1, 0.0, 0.85]
            viewer.cam.distance = 2.0
            viewer.cam.azimuth = 130
            viewer.cam.elevation = -25

        while viewer.is_running():
            step_start = time.time()
            mujoco.mj_step(model, data)
            viewer.sync()

            elapsed = time.time() - step_start
            remaining = model.opt.timestep - elapsed
            if remaining > 0:
                time.sleep(remaining)


if __name__ == "__main__":
    main()
