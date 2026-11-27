# SkillLoop-VLM

SkillLoop-VLM 是面向语言指令驱动机器人操作的小论文代码仓库，包含 UR5e 仿真实验与真实机器人相关代码。项目围绕视觉语言模型、可复用技能与执行反馈组织抓取和放置任务；具体实验设置和可复现命令见 [仿真指南](simulation/README.md)。

> 仓库目前未提供论文正文或正式引用信息。本页依据已公开的代码和实验脚本整理，论文标题、作者、发表信息及定量结果请以论文最终版本为准。

## 视频讲解

本文工作的视频讲解即将上传，届时将在这里添加观看链接。

## 仓库结构

| 路径 | 内容 |
| --- | --- |
| [`simulation/`](simulation/) | MuJoCo 场景、技能卡、感知与执行脚本、闭环实验和测试 |
| [`simulation/README.md`](simulation/README.md) | 仿真环境、运行命令、六项基准任务及复现注意事项 |
| [`realrobot/`](realrobot/) | ROS 2 真机代码、配置、控制界面及启动脚本 |

仿真部分提供两类 UR5e 场景：五色方块、二维码目标和按钮任务，以及苹果、盘子和干扰物体任务。实验脚本覆盖六项基准任务，并提供实验日程生成与结果分析工具。真实机器人目录包含 UR5 控制、夹爪、标定与界面相关组件；其中部分启动脚本使用特定机器上的绝对路径，迁移到其他设备前需调整 ROS 工作空间和配置。

## 快速开始：仿真

要求 Linux、Python 3.10 或更高版本。基础 MuJoCo 与离线测试可在 CPU 上运行；调用在线视觉语言模型时需要配置 DashScope API Key。

```bash
cd simulation
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

运行一个点抓取后端的闭环示例：

```bash
export DASHSCOPE_API_KEY="your_api_key"
python scripts/integrated_grasp_pipeline.py \
  --xml ur5e_robotiq_table_five_cubes.xml \
  --task "将绿色方块放到黄色方块上。" \
  --grasp-backend point \
  --seed 0
```

默认输出位于 `simulation/captures/integration_runs/`。如需使用 SAM2 或 GraspNet 后端、查看六项任务、配置离屏渲染或生成配对实验日程，请阅读 [完整仿真复现指南](simulation/README.md)。

## 真机代码

`realrobot/` 保存 ROS 2 相关代码和启动脚本，包括 UR 控制、Robotiq 夹爪、标定与操作界面。启动脚本引用本地 ROS Humble 安装、工作空间和虚拟环境路径，不能直接作为跨机器的一键安装命令。运行前应检查 [启动脚本](realrobot/) 和 [配置文件](realrobot/config/)，根据实际机械臂、相机、网络及标定结果调整参数。

## 复现与引用

- 仿真依赖及运行方式以 [`simulation/README.md`](simulation/README.md) 为准。
- 在线模型输出可能随服务端版本变化；复现实验时请记录随机种子、模型版本和原始响应。
- `trial_schedule.csv` 是实验日程；其中的 `pending` 不代表已完成的实验结果。
- 论文引用信息待论文正式发布后补充。
