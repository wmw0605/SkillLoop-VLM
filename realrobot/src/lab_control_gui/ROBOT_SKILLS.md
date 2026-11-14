# UR5 pick/place tools

## Natural-language pick and place client

For the integrated Qt interface, run `./run_control_gui.sh` and open the
**Qwen 自然语言任务** tab. The standalone `./run_qwen_robot_gui.sh` remains available.
Enter an instruction,
choose or type a Qwen model name, and use **仅分析工具** to preview the tool call
or **发送并执行** to analyze and then run it. The UI also exposes gripper opening
speed fraction and placement release height as operator settings and shows live process logs. Only one
command runs at a time. A bare target name such as `香蕉` is interpreted as a
pick request in the robot-control context; ordinary questions receive a text
reply without calling the robot. During a pick, the window displays the Qwen
target box; the observation stores `target_bbox.png` and `target_bbox.json`,
and the pick run also stores its own `target_bbox.png` beside `result.json`.

Run `/home/rvl/wmw_ws/run_qwen_robot_client.sh` and enter a command such as
`抓取香蕉`, `把香蕉放到盘子里`, or, after a successful pick in the same session,
`放到盘子里`. Qwen selects `pick_target`, `pick_and_place_target`, or
`place_target` and supplies only object names; the local executor owns the
motion parameters. The client permits one tool call per instruction. The Qt
window remembers its last successful pick until placement succeeds. For a model-only check, run
`./run_qwen_robot_client.sh --plan-only --once '抓取香蕉'`; this sends text to
Qwen but does not capture an image or move the robot. Without `--plan-only`,
the command runs the complete live pick. Client records are saved in
`artifacts/qwen_robot_client/`.

For a one-shot CLI placement after a previous pick, pass
`--held-pick-result /path/to/result.json`. Placement takes a new aligned RGB-D
observation, localizes the named destination with Qwen, back-projects its
bbox centre with depth, transforms it into `base`, and releases the held object
at the configured height above that point. It saves `target_bbox.png` and
`place_target_plan.json` in the new observation directory. Placement does not
call GraspNet; the pick pose supplies the release orientation.

For a combined instruction such as `把香蕉放到盘子里`, the robot captures **one**
initial RGB-D frame. Qwen locates both objects in that frame, and the
destination point is transformed into `base` before the arm moves. GraspNet
uses the same frame for the pick; the place uses the already measured base
point, so it does not capture again after picking. The observation stores
separate `pick_target_bbox.png` and `place_target_bbox.png` previews.

`lab_control_gui.robot_skills` exposes `TOOL_SCHEMAS` and `call_tool(name, arguments)`
for a model host. The model-facing `pick_target(target_label, ...)` tool
captures one aligned RGB-D frame, sends its RGB image to DashScope/Qwen for
target localization, and passes the returned pixel bounding box with that
**same frame's depth** to GraspNet. The tools also expose `observe`,
`locate_target`, and `pick` separately for inspection and testing. `place` uses
MoveIt's Cartesian path service and the existing gripper action.

Set `DASHSCOPE_API_KEY` (or `DASHSCOPE_API_KEY_FILE`) and source the ROS/UR5
workspace before invoking these tools. `pick_target` performs the full pick in
one call; it has no stage argument. It checks the complete Cartesian path,
replans each leg and requires a fresh observation. The manual script retains
its staged test CLI.
Its target match must be unique; ambiguous or missing Qwen boxes stop before
GraspNet motion. `pick` loads the paired depth frame and uses the existing
GraspNet inference and motion code. The original
`run_ur5_graspnet_live_pick.sh` remains the manual ROI test entry point.

`pick` requires `observation_dir` from `observe` and the target's pixel
`bbox_xywh=[x,y,width,height]`. It executes a complete pick; the default
`gripper_open` is 0.12 m. Its return value includes `result_path` and
`execution_status`.

`place` requires that `pick_result` points to a `pick_complete` report. Supply
`tcp_xyz_base` (metres) and `tcp_quat_xyzw_base` (unit quaternion) for the
**gripper TCP release pose** in `base`, not the object centre. `place` plans
and executes the full Cartesian path in one call. A successful call returns
`execution_status="place_complete"` and writes
`place_result.json` beside the pick report. Aborted and failed stages have
distinct statuses; they are not task success.

The tool rejects unknown parameters. MoveIt must know the relevant
collision objects; a path accepted by MoveIt does not by itself prove table
clearance or that an object remains held.

## Wrist rotation

`rotate(angle_deg, held_result)` changes only `wrist_3_joint` by the
signed relative angle. `held_result` must be a completed pick or a completed
grasp without lift. The joint trajectory is sent to the UR scaled trajectory
controller with the selected speed fraction. It does not run a MoveIt
collision plan for that joint rotation.

`rotate_target(target_label, angle_deg)` takes one RGB-D observation, locates
the table object with Qwen, runs GraspNet, moves to the grasp pose, closes the
gripper **without lifting**, and then calls `rotate`. The target grasp
report has `execution_status="grasp_complete"`; the rotation writes
`rotate_result.json` beside it. In the Qt client, instructions such as
`把桌上的香蕉转 90 度` use this combined tool. After a successful pick, an
instruction such as `把手里的物体转 45 度` calls `rotate` directly. The
angle is relative to `wrist_3_joint`, so it does not guarantee rotation about
the object's centre.

## Press

`press_target(target_label, press_depth=0.005, approach_height=0.08)` takes a
new RGB-D image, locates the named target with Qwen, and maps its bbox centre
to a base-frame point. The executor orients the gripper TCP vertically down,
plans the complete Cartesian route, **closes the gripper**, then moves to the
approach, surface, pressed, and retreat poses. The gripper stays closed.
`press_depth` is the TCP travel below the measured surface point in metres;
it is position controlled and does not specify a force. The Qt client exposes
press depth and approach height, and saves the target bbox and
`press_result.json` in the observation directory. For example, enter
`按下按钮` and use **仅分析工具** to inspect the selected tool before execution.

## Push and pull

`push(target_label, ...)` moves horizontally **away from the base
origin**; `pull(target_label, ...)` moves horizontally **toward the base
origin**. Both use the target's measured RGB-D point in `base`. The executor
closes the gripper, moves above a precontact point, descends, approaches the
target, performs a straight Cartesian stroke, and retreats upward. The
direction ignores base Z. The contact point is offset from the detected
target centre by `contact_offset` on the near side for push or far side for
pull. `lead_distance` is the gap before that contact point, while
`travel_distance` is the stroke length. The Qt client exposes these distances
and `approach_height`; Qwen supplies only the target name. Reports and bbox
images are saved beside the observation as `push_result.json` or
`pull_result.json`. These are position-controlled contact motions; object
displacement depends on its shape, friction, and the chosen contact offset.
