# 真机实验复现说明

本目录保存 UR5、Robotiq 2F 夹爪及 Intel RealSense D435i 相关的 ROS 2 代码、标定配置、抓取程序和控制界面。**当前仓库尚不能独立复现完整的 SkillLoop-VLM 真机闭环实验**：部分自研程序仍引用未提交的 `mujoco_fr3/scripts` 模块，启动脚本也绑定原实验机的绝对路径。本说明区分已提供的组件、可执行的检查，以及需要补齐的依赖。

## 已提供的内容

| 路径 | 用途 |
| --- | --- |
| `src/lab_control_gui/` | 控制面板、自然语言客户端、技能执行、任务验证、SAM2 抓取及手眼标定 launch |
| `src/Universal_Robots_ROS2_Driver/` | UR ROS 2 驱动 |
| `src/robotiq_2f_gripper_ros2/` | Robotiq 夹爪接口 |
| `src/aruco_ros/`、`src/easy_handeye2/` | ArUco 检测与手眼标定 |
| `graspnet-baseline/` | GraspNet 基线及真机抓取脚本 |
| `config/` | UR5 标定、抓取变换与实验航点 |
| `run_*.sh` | 原实验机使用的启动入口 |

## 硬件与软件前提

- 原实验平台使用 UR5、Robotiq 2F 夹爪和 D435i；更换硬件需重新确认驱动、坐标系与抓取参数。
- 启动脚本使用 Linux、ROS 2 Humble，以及原实验机上的 `/home/rvl/collect_datasets_ws`、`/home/rvl/wmw_ws` 和 Python 虚拟环境。
- 使用视觉语言模型时需要可用的 DashScope 凭据及对应模型访问权限；不要将密钥写入仓库。
- GraspNet、SAM2、RealSense 和 ROS 包还需要各自的运行依赖与模型资源。仓库没有提供一份覆盖全部真机组件的锁定环境文件。

## 建议的核查顺序

以下命令用于确认已安装的 ROS 环境与工作空间内容，**不驱动机械臂运动**。在自己的工作空间编译前，先检查各包的 `package.xml` 和本机所需的系统依赖。

```bash
source /opt/ros/humble/setup.bash
cd /path/to/SkillLoop-VLM/realrobot
colcon list --base-paths src
```

将 `src/` 放入自己的 ROS 2 工作空间后，可以按本机依赖情况编译并检查包是否可见：

```bash
cd /path/to/your_ros2_workspace
colcon build --symlink-install --packages-select lab_control_gui
source install/setup.bash
ros2 pkg prefix lab_control_gui
```

手眼标定入口位于 `src/lab_control_gui/launch/ur5_d435i_handeye.launch.py`。它默认使用 `base`、`tool0`、`camera_color_optical_frame` 和 ArUco 标记 ID `582`；这些默认值必须与现场配置核对。标定输出应在使用抓取程序前与 `config/ur5_calibration.yaml`、`config/ur5_grasp_tf.yaml` 一起核验。

## 原实验机的程序入口

| 脚本 | 启动对象 |
| --- | --- |
| `run_control_gui.sh` | ROS 2 控制面板 |
| `run_qwen_robot_client.sh` | 命令行自然语言客户端 |
| `run_qwen_robot_gui.sh` | Qt 自然语言界面 |
| `run_ur5_graspnet_live_pick.sh` | GraspNet 实时抓取 |
| `run_ur5_sam2_pick.sh` | SAM2 抓取 |

这些脚本在执行前需要把 `/home/rvl/...` 路径替换为本机路径，并确保相关 ROS 节点、相机、夹爪与模型依赖已就绪。命令行客户端支持 `--once` 和 `--plan-only`，但其模块导入阶段依赖缺失的 `mujoco_fr3/scripts/dashscope_client.py`；`robot_skills.py` 还引用 `mujoco_fr3/scripts/vlm_perception_qwen3.py`。因此，在补齐这两项依赖或改为仓库内可用实现之前，不能把它作为完整复现入口。

## 现场参数与限制

- `config/waypoints.yaml` 中的航点来自原设备。文件已注明部分 TCP 定义尚未确认，不能直接移植到另一台机械臂执行贴近物体的运动。
- 运动前需在现场确认 UR 型号与 IP、夹爪连接、相机内外参、手眼变换、活动 TCP、桌面位置、工作空间边界和急停状态。
- 论文级真机复现还需要补充缺失的模型调用与感知模块、可移植的依赖清单、设备启动顺序，以及实验任务和指标的逐项记录。当前仓库可用于检查各组件实现，但不能据此声称已复现论文真机结果。

仿真实验的完整运行步骤见 [仿真复现指南](../simulation/README.md)。
