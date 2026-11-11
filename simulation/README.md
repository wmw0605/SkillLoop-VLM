# SkillLoop-VLM：UR5e 仿真实验复现指南

本目录提供 SkillLoop-VLM 的 UR5e 仿真代码、MuJoCo 场景、技能库、闭环实验脚本及运行所需模型资源。FR3 相关代码、模型权重、API 密钥和历史运行结果未包含在内。

## 1. 环境要求

- Linux
- Python 3.10 或更高版本
- 建议使用 NVIDIA GPU；基础 MuJoCo 与离线测试可在 CPU 上运行
- 如需调用规划与视觉语言模型，需要可用的 DashScope API Key

在本目录创建虚拟环境并安装基础依赖：

```bash
cd simulation
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

如需使用 SAM2 或 GraspNet 后端，再安装可选依赖：

```bash
pip install -r requirements-optional.txt
```

## 2. 目录结构

```text
simulation/
├── assets/                         # 二维目标纹理
├── experiments/closed_loop/        # 实验日程生成与结果分析
├── official_assets/                # UR5e、Robotiq、D435i 和物体模型
├── scripts/                        # 感知、规划、执行与扰动核心代码
├── skills/                         # 原子技能卡及恢复模板
├── tests/                          # 离线与 MuJoCo 测试
├── ur5e_robotiq_table_five_cubes.xml
└── ur5e_robotiq_table_grasp_robust.xml
```

两套主要场景分别用于：

- `ur5e_robotiq_table_five_cubes.xml`：五色方块、二维码目标和按钮任务。
- `ur5e_robotiq_table_grasp_robust.xml`：苹果、盘子及多种干扰物体任务。

## 3. 验证安装

从 `simulation/` 目录运行：

```bash
python -m unittest discover -s tests -v
```

在无显示器的服务器上，可按系统支持情况选择离屏渲染后端：

```bash
MUJOCO_GL=egl python -m unittest discover -s tests -v
```

任务 5 的遮挡初始化需要可用的 OpenGL/EGL 渲染设备。如果服务器不支持 EGL，对应渲染测试可能失败，但其余离线规划、技能契约和 MuJoCo 动力学测试仍可运行。

## 4. 配置模型 API

推荐通过环境变量配置，不要把密钥提交到 Git：

```bash
export DASHSCOPE_API_KEY="your_api_key"
```

也可以在 `simulation/api.key` 中写入单行密钥；该文件已被 `.gitignore` 排除。

默认模型为 `qwen3.7-flash`。如需覆盖，可设置：

```bash
export DASHSCOPE_MODEL="qwen3.7-flash"
```

## 5. 运行最小闭环示例

以下命令使用点抓取后端，不依赖 SAM2 或 GraspNet：

```bash
python scripts/integrated_grasp_pipeline.py \
  --xml ur5e_robotiq_table_five_cubes.xml \
  --task "将绿色方块放到黄色方块上。" \
  --grasp-backend point \
  --seed 0
```

显示 MuJoCo 窗口：

```bash
python scripts/integrated_grasp_pipeline.py \
  --xml ur5e_robotiq_table_five_cubes.xml \
  --task "将绿色方块放到黄色方块上。" \
  --grasp-backend point \
  --viewer
```

默认运行产物保存到 `captures/integration_runs/`，包括场景配置、感知结果、规划结果、执行记录和闭环评估。该目录不会被 Git 跟踪。

## 6. 六项基准任务

| ID | 场景 | 指令 |
|---:|---|---|
| 1 | five cubes | 将绿色方块放到黄色方块上。 |
| 2 | five cubes | 将绿色方块放到距离其最远的方块上。 |
| 3 | robust grasp | 将苹果放到盘子里。 |
| 4 | five cubes | 按照红黄蓝绿的顺序将方块堆叠到二维码上。 |
| 5 | robust grasp | 将苹果放到盘子里（含受控遮挡）。 |
| 6 | robust grasp | 将盘子清空然后将苹果放到盘子里。 |

例如运行任务 1：

```bash
python scripts/integrated_grasp_pipeline.py \
  --benchmark-task-id 1 \
  --xml ur5e_robotiq_table_five_cubes.xml \
  --task "将绿色方块放到黄色方块上。" \
  --grasp-backend point \
  --seed 0
```

## 7. 生成实验日程

生成六项任务、六种条件、40 个随机种子的配对实验日程：

```bash
python experiments/closed_loop/prepare.py --seeds 40
```

该命令只生成待运行的 `trial_schedule.csv`，不会调用模型或启动仿真。仓库中已提供一份完整日程作为实验协议记录。

## 8. SAM2 与 GraspNet（可选）

外部仓库和模型权重未打包上传。建议放在被 Git 忽略的 `external/` 下，并通过命令行参数显式传入位置。启用完整抓取后端时使用：

```bash
python scripts/integrated_grasp_pipeline.py \
  --xml ur5e_robotiq_table_grasp_robust.xml \
  --task "将苹果放到盘子里。" \
  --grasp-backend graspnet_sam2 \
  --sam2-repo external/sam2 \
  --sam2-checkpoint external/sam2/checkpoints/sam2.1_hiera_large.pt \
  --graspnet-checkpoint-path external/graspnet/checkpoints/checkpoint-rs.tar \
  --graspnet-fallback-to-point
```

具体外部命令模板可通过以下命令查看：

```bash
python scripts/integrated_grasp_pipeline.py --help
```

## 9. 复现注意事项

- 固定 `--seed`，并记录 Python、MuJoCo、NumPy、模型名称及 API 返回版本。
- 在线模型结果可能受服务端版本、排队和网络延迟影响；严格复现时应保留原始模型响应。
- `trial_schedule.csv` 中的 `pending` 表示尚未执行，不能当作实验结果。
- `official_assets/` 中的第三方资源保留了各自的 `LICENSE` 文件。
- 请勿提交 `api.key`、模型权重、运行截图、视频或其他大体积实验产物。
