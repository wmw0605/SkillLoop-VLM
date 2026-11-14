# 实验室控制面板

该 Qt 软件集中完成以下操作：

- 启动和关闭 UR5 ROS 2 驱动；
- 启动和关闭 Robotiq 2F 夹爪驱动；
- 打开、关闭夹爪；
- 使用自定义名称记录当前关节位置；
- 选择已记录的位置并设置 UR 速度滑块百分比后执行关节运动；
- 以厘米为单位沿机器人基座坐标 X/Y/Z 进行末端直线微调；
- 取消正在执行的轨迹。
- 在“Qwen 自然语言任务”页签执行抓取、放置、旋转、按压、推拉任务，并查看目标框与运行记录。

“UR5 手动控制”和“Qwen 自然语言任务”共用顶部的驱动、MoveIt、夹爪与 TF 状态。
一个页签正在执行运动或夹爪动作时，另一个页签的执行入口不可用。AI 任务运行期间，
“取消 AI 任务”会让 AI 子进程取消自己当前的 ROS 动作目标，并阻止后续动作；
等待任务结束后才能关闭面板。Qwen 的推理与执行仍由独立子进程运行。

## 启动

首次构建：

```bash
cd /home/rvl/wmw_ws
source /opt/ros/humble/setup.bash
source /home/rvl/collect_datasets_ws/install/setup.bash
colcon build --packages-select lab_control_gui --symlink-install
```

必须先加载 `collect_datasets_ws`，因为当前夹爪消息包
`robotiq_2f_gripper_msgs` 的已构建版本位于该工作区中。若省略这一行，
colcon 会发现 `wmw_ws/src` 下的夹爪源码，却找不到它在 `wmw_ws/install`
中的构建结果，从而报告缺少 `package.sh`。

之后使用工作区根目录的一键脚本：

```bash
/home/rvl/wmw_ws/run_control_gui.sh
```

## 末端笛卡尔微调

1. 在界面中启动 UR5 驱动；
2. 点击“运行 External Control”并等待轨迹可用；
3. 启动 MoveIt，等待显示“笛卡尔服务可用”；
4. 将单次距离先设为 `0.1 cm`，观察界面显示的 `tool0 / base` 坐标；
5. 确认路径安全后，使用 `X−/X+/Y−/Y+/Z−/Z+` 单次移动；
6. 到达目标后，在“点位记录”中输入名称，例如 `pour_pose`，再记录当前位置。

X/Y/Z 都是机器人 `base` 坐标方向，不是相机方向。Z+ 通常为向上，首次使用 X/Y
必须以 0.1 cm 实际确认。单次距离限制为 0.1～5.0 cm，并沿用“UR 速度上限”设置。

微调使用 MoveIt 计算保持 `tool0` 姿态不变的直线路径，只在完整路径计算成功后执行。
MoveIt 会检查机器人模型自碰撞，但当前规划场景不包含现场货架、容器、软管和人员，
因此每次仍需人工确认实际路径。

当前点位名称中，原 `bottle_pregrasp` 已改为 `bottle_safe`，原
`press_position` 已改为 `press_above`。`bottle_lift` 仅保留历史数据，
不进入当前流程。

## UR5 + RealSense D435i 眼在手上标定

相机必须刚性安装在末端，ArUco 标记必须固定在工作台上，并在整个标定过程中保持
不动。先通过控制面板启动 UR5 驱动并运行 External Control，然后构建并启动标定：

```bash
cd /home/rvl/wmw_ws
source /opt/ros/humble/setup.bash
source /home/rvl/ros2_ws/install/setup.bash
source /home/rvl/collect_datasets_ws/install/setup.bash
colcon build --packages-select lab_control_gui --symlink-install
source install/setup.bash

ros2 launch lab_control_gui ur5_d435i_handeye.launch.py \
  marker_id:=582 marker_size:=0.1
```

`marker_id` 必须改成标记上实际的编号；`marker_size` 是黑色方框外边缘的实测边长，
单位为米，不包含白色页边。当前启动文件默认值就是 ID `582` 和边长 `0.1 m`，因此
参数未变化时也可以省略命令行中的这两个参数。默认使用 D435i 的以下接口：

- 彩色图像：`/camera/camera/color/image_raw`
- 相机参数：`/camera/camera/color/camera_info`
- 光学坐标系：`camera_color_optical_frame`
- 机器人坐标系：`base` 到 `tool0`

`tool0` 是 UR 机器人法兰处的标准工具参考坐标系，不一定是夹爪尖端。本标定求解的
结果是 `tool0 -> camera_color_optical_frame`；若抓取任务要使用夹爪中心，应另外定义
夹爪 TCP，但不影响这里以 `tool0` 为基准进行手眼标定。

### 标定前检查

若相机已由其他程序启动，增加 `start_camera:=false`。启动后先确认 ArUco 检测图像：

```bash
ros2 run rqt_image_view rqt_image_view /handeye_aruco_single/result
```

再确认两条 TF 均能持续输出：

```bash
ros2 run tf2_ros tf2_echo base tool0
ros2 run tf2_ros tf2_echo camera_color_optical_frame aruco_marker_frame
```

第一条 TF 应随机器人运动变化，第二条 TF 应在标记可见时持续输出。若启动命令已经
运行但没有出现标定窗口，通常是 `easy_handeye2` 仍在等待上述 TF。特别是第二条 TF
不存在时，应检查检测图像中的标记是否完整、清晰，ID 是否为 `582`，以及黑框边长
是否正确；识别成功后窗口会继续初始化。

### 采样并保存

在标定界面中采集 15～30 个静止姿态：

1. 每次采样前等待机械臂和图像稳定；
2. 始终保持标记完整、清晰可见，避免反光和运动模糊；
3. 重点增加绕三个轴的正负旋转变化，不要只做平移；
4. 视野允许时同时覆盖不同距离和图像区域；
5. 避免机器人奇异位形、碰撞和线缆受力；
6. 单击 Compute 计算，结果稳定后单击 Save。

结果默认保存到：

```text
~/.ros2/easy_handeye2/calibrations/ur5_d435i_eih.calib
```

当前一次标定得到的结果为：

```text
tool0 -> camera_color_optical_frame
translation: [-0.128614, 0.023947, 0.011081] m
rotation xyzw: [-0.044934, 0.031954, -0.706838, 0.705223]
```

该结果表示相机彩色光学中心距离 `tool0` 约 `0.131 m`。它只能作为当前安装状态的
记录；相机或支架拆装、松动后必须重新标定。

### 发布并验证结果

先结束标定启动程序，避免其临时 TF 与正式标定结果冲突。当前可用值已集中到
`/home/rvl/wmw_ws/config/ur5_grasp_tf.yaml`：手眼取自保存的 easy_handeye2 结果，
夹爪 TCP 取自已发布的实测 `tool0 -> gripper_tcp`（Z=0.230 m、绕 Z=-90°）。
启动控制面板后，点击“准备抓取 TF 环境”即可同时发布这两条静态 TF；点击“关闭抓取 TF”
可停止。这个按钮不启动机械臂运动，UR 驱动、MoveIt 和夹爪驱动仍使用面板原有按钮。
修改相机或夹爪安装后，须重新标定并更新 YAML；不要沿用旧值。

```bash
/home/rvl/wmw_ws/run_control_gui.sh
```

启动面板发布前必须关闭旧的手动发布终端，包括 `easy_handeye2 publish.launch.py`
和 `static_transform_publisher ... gripper_tcp`。程序发现已有同名 TF 时会拒绝重复发布。
如需脱离面板手动发布同一 YAML，可运行：

```bash
source /opt/ros/humble/setup.bash
source /home/rvl/wmw_ws/install/setup.bash
PYTHONPATH=/home/rvl/wmw_ws/src/lab_control_gui \
  /home/rvl/wmw_ws/.venv/bin/python -m lab_control_gui.tf_environment \
  --config /home/rvl/wmw_ws/config/ur5_grasp_tf.yaml
```

旧的 easy_handeye2 发布命令仍可用于标定核验，但不要和面板发布同时运行：

```bash
ros2 launch easy_handeye2 publish.launch.py name:=ur5_d435i_eih
```

检查发布值是否与保存文件一致：

```bash
ros2 run tf2_ros tf2_echo tool0 camera_color_optical_frame
ros2 run tf2_ros tf2_echo tool0 gripper_tcp
```

随后将机械臂移动到多个**没有参与标定**的新姿态，并持续观察固定标记相对机器人
基座的位姿：

```bash
ros2 run tf2_ros tf2_echo base aruco_marker_frame
```

标记固定在桌面，因此机器人运动时 `base -> aruco_marker_frame` 理论上应保持不变。
可按位置波动粗略判断质量：

- 2～5 mm：较好；
- 5～10 mm：通常可用；
- 10～20 mm：精度一般，应检查应用是否能接受；
- 超过 20 mm：建议检查标记尺寸、相机内参、安装刚性和采样姿态后重新标定。

旋转波动最好小于约 `1°`，低精度应用可放宽至 `2°`。验证姿态应包括正对、左右
倾斜、前后倾斜、绕光轴旋转以及不同观察距离，不能只复查原采样点。

还可以打开 easy_handeye2 的评估界面：

```bash
ros2 launch easy_handeye2 evaluate.launch.py name:=ur5_d435i_eih
```

最后在 RViz 中将 Fixed Frame 设为 `base`，添加 `RobotModel` 和 `TF`，检查完整坐标链：

```text
base -> ... -> tool0 -> camera_color_optical_frame -> aruco_marker_frame
```

同时用尺子核对相机光心相对法兰的大致方向和距离。数值符合物理安装、固定标记在
`base` 中随机器人运动仍保持稳定，并且未参与计算的新姿态也通过验证，才可认为标定
结果可靠。

## 安全约束

- 速度默认 5%，界面限制为 1%～30%；
- 发送轨迹前必须勾选路径已清空，并进行确认；
- 点位回放使用关节轨迹；末端微调使用 MoveIt 直线路径和机器人模型自碰撞检查；
- 记录点位前要求 `/joint_states` 新鲜且机械臂已经静止；
- Qt 关闭时会停止由它启动的驱动进程，但不会打开夹爪；
- 急停、保护停止和示教器速度限制始终优先于本软件。

## SAM2 深度抓取（实验功能）

该功能使用腕部 D435i 的对齐彩色/深度图、SAM2 提示分割、深度反投影和手眼 TF，
计算目标在 `base` 坐标系中的位置，再通过 MoveIt 生成保持当前 `tool0` 姿态的
“预抓取→垂直下降→闭合→抬升”轨迹。默认只计算，不控制机械臂。

SAM2 已安装在工作区 `.venv` 中，默认模型为：

```text
/home/rvl/wmw_ws/models/sam2/sam2.1_hiera_tiny.pt
```

先启动 UR5、External Control、MoveIt、Robotiq 驱动，并发布已验证的手眼结果。不要
同时启动 `realsense2_camera`，因为该脚本会独占 D435i。第一次只采图：

```bash
/home/rvl/wmw_ws/run_ur5_sam2_pick.sh
```

查看最新目录中的 `rgb.png`，记录目标框像素坐标，再做分割和三维定位：

```bash
/home/rvl/wmw_ws/run_ur5_sam2_pick.sh --bbox 220,140,390,360
```

也可以直接打开 D435i 实时画面框选当前物体，避免沿用物体移动前的旧坐标：

```bash
/home/rvl/wmw_ws/run_ur5_sam2_pick.sh --select-roi
```

实时画面按空格冻结，用鼠标框住物体并按 Enter 或空格确认；选框时按 Esc 可重新预览，
预览时按 Esc 退出。框选后分割和深度反投影使用冻结瞬间同一组对齐彩色、深度帧。
默认仍是 dry-run；检查 `preview.png` 和 `result.json` 中的 `bbox_xyxy`、掩码及
`workspace_violations` 后，才考虑分阶段真机执行。`--select-roi` 与 `--bbox` 不可同时使用。
若物体表面的深度大量缺失（掩码内部有效深度低于 40%），程序会保存
`status: invalid_depth` 的诊断结果并阻止真机规划；此时需改善拍摄条件，不能通过
放宽工作空间边界来继续抓取。

若阴影或背景被包含进黄色掩码，可把红色正点放在物体内部，并用一个或多个蓝色负点
排除背景。例如当前橙色目标可先只做 dry-run：

```bash
/home/rvl/wmw_ws/run_ur5_sam2_pick.sh \
  --bbox 220,140,410,360 --point 350,225 --negative-point 250,260
```

结果保存在 `artifacts/ur5_sam2_pick/<时间>/`。必须人工检查 `preview.png` 中掩码、
`result.json` 中的 `target_base_m`，并确认 TF 和工作空间合理。真机执行还必须显式提供
实测的 `tool0` 到夹爪抓取中心偏移，例如：

```bash
/home/rvl/wmw_ws/run_ur5_sam2_pick.sh \
  --bbox 220,140,390,360 \
  --tcp-offset X,Y,Z \
  --tcp-calibrated \
  --execute
```

`X,Y,Z` 单位为米、表达在 `tool0` 坐标系中，不能照抄示例或猜测。程序执行前会检查
目标工作空间、当前工具朝下角度、MoveIt 完整路径、轨迹控制器和夹爪 action。速度默认
为 5%，抓取完成后只抬升，不自动前往放置区。零偏移或长度小于 50 mm 的 TCP 会被
拒绝；`--tcp-calibrated` 只表示操作者确认已经完成尺量和下述分阶段验证，并不会自动
标定 TCP。

### 分阶段试探 TCP Z 偏移

未知 TCP 偏移时禁止直接使用 `--stage pick`。固定同一个目标框和候选
`--tcp-offset X,Y,Z`，先到目标上方 120 mm：

```bash
TCP_Z_M=0.250  # 示例初值；运行前必须替换成尺量得到的保守值
/home/rvl/wmw_ws/run_ur5_sam2_pick.sh \
  --bbox 220,140,390,360 --tcp-offset "0.000,0.000,${TCP_Z_M}" --stage approach
```

推荐在一次感知后使用 `calibrate-z` 逐级减小安全间隙，避免眼在手相机移动后需要重新
选择目标框。默认按 80、60、40、30、20 mm 下降，每一步都会重新规划并等待输入大写
`MOVE`，其他任意输入都会停止，夹爪始终保持打开：

```bash
/home/rvl/wmw_ws/run_ur5_sam2_pick.sh \
  --bbox 220,140,390,360 --tcp-offset "0.000,0.000,${TCP_Z_M}" \
  --stage calibrate-z
```

也可以使用 `--probe-heights 0.10,0.08,0.06` 指定更保守的序列；单步验证则使用
`--stage probe --probe-height 0.08`，但相机或机械臂位置变化后必须重新采图并更新 bbox。

夹爪 `--gripper-speed` 和 `--gripper-force` 都是 0～1 的比例，不是 m/s 或牛顿；默认值
与控制面板一致，分别为 `0.10` 和 `0.20`。超出范围时程序会在采图和规划之前终止。

使用尺或塞尺测量“实际夹爪中心到目标表面间隙”。对于工具 Z 轴朝下且 TCP 偏移主要沿
`tool0 +Z` 的安装，候选 Z 可按 `新 Z = 旧 Z + 期望间隙 - 实测间隙` 修正；每次修改
不超过 5 mm，并重新从 80 mm 间隙开始验证。接近 20 mm 后不要继续自动试探，先确认
XY、掩码、深度和 TCP 定义均正确。最终才执行 `--stage pick --tcp-calibrated`。

点位文件默认为 `/home/rvl/wmw_ws/config/waypoints.yaml`，可在界面中修改。

### 当前 GraspNet 真机抓取

保留的实时抓取入口为 `/home/rvl/wmw_ws/run_ur5_graspnet_live_pick.sh`，默认只预测，
不发送运动指令。完整使用说明与 `upright`、`6d`、`fixed` 姿态模式见
`graspnet-baseline/README.md`。运行前须发布并确认 `tool0 -> gripper_tcp` TF。

```bash
# 只预测与查看位姿：
/home/rvl/wmw_ws/run_ur5_graspnet_live_pick.sh

# 在当前 upright 模式下，经预抓取和探针位验证后执行抓取：
/home/rvl/wmw_ws/run_ur5_graspnet_live_pick.sh --stage pick \
  --gripper-open "$OPEN_WIDTH_M" --verified-approach --verified-probe
```

之前的 SAM2 抓取入口 `/home/rvl/wmw_ws/run_ur5_sam2_pick.sh` 仍保留。
