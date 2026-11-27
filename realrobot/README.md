# 真机复现

本目录提供 SkillLoop-VLM 的真机实验代码，包含 UR5 控制、Robotiq 2F 夹爪、D435i 相机、视觉抓取与自然语言任务执行。

## 环境

实验使用 Linux、ROS 2 Humble 和 Python 环境。先安装各 ROS 包及所用视觉模型的依赖，并将 `realrobot/src/` 放入 ROS 2 工作空间：

```bash
source /opt/ros/humble/setup.bash
cd <ros2_workspace>
colcon build --symlink-install
source install/setup.bash
```

按实际设备配置 `config/` 中的标定、抓取变换与航点；使用模型服务时设置对应的 API Key。启动脚本中的工作空间和 Python 路径应改为本机路径。

## 运行入口

| 脚本 | 功能 |
| --- | --- |
| `run_control_gui.sh` | 机械臂控制界面 |
| `run_qwen_robot_client.sh` | 自然语言命令行客户端 |
| `run_qwen_robot_gui.sh` | 自然语言图形界面 |
| `run_ur5_graspnet_live_pick.sh` | GraspNet 实时抓取 |
| `run_ur5_sam2_pick.sh` | SAM2 抓取 |

在 `realrobot/` 目录中运行所需入口，例如：

```bash
bash run_qwen_robot_gui.sh
```

手眼标定入口为 `src/lab_control_gui/launch/ur5_d435i_handeye.launch.py`。仿真复现步骤见 [`simulation/README.md`](../simulation/README.md)。
