# FR3 桌面抓取仿真 — MuJoCo + GraspNet

基于 MuJoCo 仿真的 **Franka FR3 机械臂** 视觉抓取与放置系统。将真实硬件管线（RealSense D435i → GraspNet → franky）完整映射到纯仿真环境（MuJoCo 渲染 → GraspNet 推理 → FrankaSimController）。

---

## 目录结构

```
mujoco_fr3/
├── fr3_table_grasp.xml          # 主 MuJoCo 场景
├── requirements.txt             # Python 依赖
├── franka_fr3/assets/           # 28 OBJ 视觉 mesh + 8 STL 碰撞 mesh (Menagerie)
├── captures/                    # D435i 捕获的 RGB / Depth (.npy + .png)
│   └── global_sequence/         # 全局相机周期捕获序列 (按 cycle 编号)
├── scripts/
│   ├── fr3_controller.py        # FrankaSimController — 核心控制器
│   ├── sim_graspnet_demo.py     # GraspNet 视觉抓取-放置完整管线
│   ├── demo_pick_place.py       # 硬编码关节位置 pick-and-place 演示
│   ├── capture_d435i.py         # D435i 仿真相机 RGB-D 采集
│   ├── capture_global.py        # 全局 D435i 相机 RGB-D 采集
│   └── view_scene.py            # MuJoCo 原生 viewer
└── franka-graspnet/             # GraspNet 子项目
    ├── checkpoints/graspnet/    # 预训练权重 (checkpoint-rs.tar)
    ├── franka_graspnet/         # 推理 & 真实机器人控制
    ├── models/                  # 网络模型定义
    ├── pointnet2/               # PointNet++ CUDA 扩展
    └── scripts/                 # 真实机器人演示脚本
```

---

## 仿真场景

`fr3_table_grasp.xml` 包含以下内容：

| 组件           | 说明                                                                                                                             |
| -------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| **FR3 机械臂** | 7-DOF，MuJoCo Menagerie 官方 mesh、惯性参数与关节参数                                                                            |
| **双指夹爪**   | 平行夹爪（Franka Hand），slide joint × 2，range 0–0.04m，高摩擦力防滑（friction 5.0），防抖优化（damping=30, kv=60） |
| **D435i 相机** | eye-in-hand 安装，RGB (fovy=42.5°) + Depth (fovy=58°)，640×480；全局相机 `d435i_global`（fovy=58°）俯视桌面              |
| **桌子**       | 桌面高度 z≈0.76m                                                                                                                 |
| **可抓取物体** | `lemon`、`bread`、`can`、`knife`、`apple`，并包含 `cereal_box`、`milk_carton`、`bottle`、`cardboard_box` 等遮挡/干扰日用品 |
| **放置目标**   | `plate`，日常餐盘目标；pipeline 会把 `plate` / `盘子` 识别为放置目标而不是待抓取物体                                      |
| **执行器**     | 9 个位置 PD 控制器（7 关节 + 2 夹爪）                                                                                            |
| **固定相机**   | `overview`（全景）、`grasp_close`（近景）、`d435i_global_rgb` / `d435i_global_depth`（全局俯视）                                 |

---

## 安装

### 基础依赖

```bash
pip install mujoco numpy scipy
```

### GraspNet 依赖（视觉抓取管线）

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install open3d graspnetAPI

# 编译 PointNet++ CUDA 扩展
cd franka-graspnet/pointnet2
pip install .
```

> **注意**：如 GPU 架构不是 sm_120 (RTX 5090)，需修改 `pointnet2/setup.py` 中的 `-gencode` 参数。

---

## 核心控制器 API — `FrankaSimController`

位于 `scripts/fr3_controller.py`，提供 franky 风格的仿真控制接口。

### 初始化

```python
from fr3_controller import FrankaSimController

# 带 viewer
robot = FrankaSimController(viewer=True, realtime=True)

# 无头模式
robot = FrankaSimController(viewer=False, realtime=False)

# 支持 with 语句
with FrankaSimController() as robot:
    ...
```

### 属性

| 属性               | 类型            | 说明                           |
| ------------------ | --------------- | ------------------------------ |
| `joint_positions`  | `ndarray (7,)`  | 7 个关节角度 (rad)             |
| `joint_velocities` | `ndarray (7,)`  | 7 个关节速度 (rad/s)           |
| `ee_position`      | `ndarray (3,)`  | 末端 pinch_site 位置 [x, y, z] |
| `ee_orientation`   | `ndarray (3,3)` | 末端旋转矩阵                   |
| `gripper_width`    | `float`         | 夹爪总开合宽度 (m)             |
| `sim_time`         | `float`         | 仿真时间 (s)                   |
| `global_capture_frames` | `list[dict]` | 全局相机已捕获帧列表          |

### 方法

```python
# 关节空间运动（线性插值）
robot.move_to_joint_position(target=[0, 0, 0, -1.57, 0, 1.57, -0.78], duration=2.0)

# 笛卡尔空间运动（阻尼最小二乘 IK）
robot.move_to_ee_position(
    target_pos=[0.28, 0, 0.77],    # 目标位置
    duration=2.0,                   # 运动时间
    damping=0.01,                   # 阻尼系数
    target_quat=[0, 1, 0, 0],      # 可选：目标姿态四元数 (w,x,y,z)
)

# 夹爪控制
robot.gripper_open(width=0.04, duration=0.5)
robot.gripper_close(width=0.0, duration=0.5)
robot.gripper_grasp(width=0.0, force=40.0, duration=0.5)

# D435i 相机图像
images = robot.get_camera_images(width=640, height=480)
# images['rgb']   — (480, 640, 3) uint8
# images['depth'] — (480, 640) float32, 单位 m

# 全局相机周期捕获（每秒 1 帧 RGB）
robot.start_global_capture(interval=1.0)  # 开始录制
# ... 执行运动 ...
frames = robot.stop_global_capture()       # 停止，返回帧列表
# frames = [{idx: 0, sim_time: 0.00, rgb: ndarray}, ...]
robot.save_global_captures(output_dir="captures/global_sequence/cycle_000")
# 保存为 frame_0000_t0.00.png, frame_0001_t1.00.png, ...

# 重置到 home 位
robot.reset()

# 关闭
robot.close()
```

---

## 脚本使用

### UR5e + Robotiq 2F-85 官方资产场景

官方资产已放在 `official_assets/mujoco_menagerie/`：

- `universal_robots_ur5e/`
- `robotiq_2f85/`
- `realsense_d435i/`
- `official_assets/robosuite_objects/`：robosuite 日用品资产（lemon、bread、can、cereal、milk、bottle、plate-with-hole 等）

### UR5e 五色方块场景

`ur5e_robotiq_table_five_cubes.xml` 保留相同的 UR5e、Robotiq 2F-85、D435i 和桌子配置，桌面上放置红、黄、蓝、绿、黑五个可抓取方块，以及带滑动关节的红色按钮。

预览场景：

```bash
python scripts/view_scene.py \
  --xml ur5e_robotiq_table_five_cubes.xml
```

使用仿真 body 坐标执行颜色顺序任务：

```bash
python scripts/integrated_grasp_pipeline.py \
  --task "将红黄蓝绿黑五个方块从左到右排列" \
  --xml ur5e_robotiq_table_five_cubes.xml \
  --use-xml-targets \
  --xml-bodies red_cube yellow_cube blue_cube green_cube black_cube \
  --star-x 0.24 --star-y -0.20 --star-z 0.80 \
  --viewer
```

演示“按按钮、抓蓝块、放到绿块旁边”的三步任务：

```bash
DISPLAY=:1 MUJOCO_GL=glfw \
python scripts/integrated_grasp_pipeline.py \
  --task "先按下按钮，再拿起蓝色方块并放到绿色方块旁边" \
  --xml ur5e_robotiq_table_five_cubes.xml \
  --use-xml-targets \
  --xml-bodies red_button blue_cube green_cube \
  --retrieval-mode topk \
  --skill-top-k 3 \
  --recovery-top-k 2 \
  --viewer \
  --global-capture-fps 15 \
  --global-capture-dir captures/topk_demo
```

`red_button` 的规划坐标取自按钮帽顶面的 `red_button_top` site；任务中“旁边”的放置中心距在执行前检查为 0.06–0.105 m。运行前确认 `DISPLAY=:1` 可连接；截图会按序保存为 PNG 帧。

### 推荐入口：集成抓取管线

集成管线入口统一使用 `scripts/integrated_grasp_pipeline.py`。它会完成：

```
腕部 RGB-D 采集 -> 2D 目标检测 -> 深度反投影到世界坐标 -> 规划 pick/place -> 执行 -> 可选 VLM 结果检查
```

### 六类原子动作执行器

`scripts/skill_executors.py` 在统一控制器接口上实现了六类可执行动作。规划器使用的项目内技能目录位于 `skills/atomic_skills.json`。

每张技能卡包含别名、适用场景、参数、前置条件、成功条件、禁止条件、易混淆技能区别、执行器映射、示例和可用恢复模板。规划器会把这些字段作为动作选择和参数生成的依据。

| 动作 | 必要字段 | 执行语义 |
|---|---|---|
| `pick` | `target_label` | 抓取视觉目标并抬升到运输高度 |
| `place` | `place_xyz` | 将当前夹持目标放到世界坐标并释放，必须跟在 `pick` 后 |
| `push` | `target_label`, `direction`, `distance` | 闭合夹爪接触目标并沿桌面推动 |
| `press` | `target_label` 或 `target_point` | 垂直接近、下压、保持并撤离 |
| `pull` | `target_label`, `direction`, `distance` | 夹持目标后沿桌面拖动并释放 |
| `rotate` | `target_label`, `angle_degrees` | 夹持目标并绕世界 Z 轴旋转后释放 |

#### 闭环恢复模板

项目内恢复模板位于 `skills/recovery_templates.json`，用于 VLM 验收失败后的重新规划。模板只提供规划指导，不会绕过计划校验或直接执行底层控制命令。

| 失败类型 | 模板 ID | 恢复方式 |
|---|---|---|
| 目标不可达 | `recover_unreachable_target` | 退回安全位、重新感知、修正接近位姿、重试一次 |
| 抓取失败 | `recover_grasp_failure` | 张开夹爪、重新定位、修正抓取位姿、重试一次 |
| 状态未按预期变化 | `recover_no_expected_state_change` | 重新观测、修正方向/距离/角度/行程、重试一次 |
| 前置条件不满足 | `recover_unsatisfied_precondition` | 识别缺失条件、插入必要技能、重新校验计划 |

所有恢复模板的 `max_retries` 均为 1。启用 `--vlm-eval-cmd` 后，集成管线通过 `--max-replans 1` 使用一次纠错重规划。

#### Top-k 技能检索与静态提示基线

规划器默认使用本地字符 n-gram TF-IDF 检索，结合动作名和别名精确命中加权。默认选择 4 张技能卡，并自动补全 Place 所需的 Pick 前置依赖；只有收到上一轮失败反馈时，才选择 2 张恢复模板。每次规划会在计划文件旁保存 `*_retrieval.json`，记录候选分数、入选条目和上下文字符数。

```bash
# 默认检索增强模式
python scripts/integrated_grasp_pipeline.py \
  --task "抓起红色方块并放到绿色区域" \
  --retrieval-mode topk --skill-top-k 4 --recovery-top-k 2

# 全量静态提示基线
python scripts/integrated_grasp_pipeline.py \
  --task "抓起红色方块并放到绿色区域" \
  --retrieval-mode all
```

`topk` 与 `all` 使用相同技能卡、恢复模板、模型和计划校验逻辑，便于比较计划成功率、输入上下文长度和推理延迟。

`pick_and_place` 组合动作继续保留，用于兼容已有抓放任务。六类动作的确定性接口测试和 MuJoCo 物理效果测试可以通过以下命令运行：

```bash
python -m unittest discover -s tests -p 'test_skill_executors.py' -v
```

#### 方式 A：原始 2D/点抓取（默认）

这是默认抓取方式，不需要 GraspNet。系统使用感知结果中的 `point_2d/bbox_2d` 和深度图得到目标 3D 坐标，然后用固定 top-down 姿态抓取。

大模型调用默认使用 DashScope 的 OpenAI 兼容接口，模型名为 `qwen3.8-flash`。项目会优先读取环境变量 `DASHSCOPE_API_KEY`；未设置时读取项目根目录下被 Git 忽略的单行 `api.key` 文件。

```bash
export DASHSCOPE_API_KEY='<your-api-key>'
export DASHSCOPE_BASE_URL='https://dashscope.aliyuncs.com/compatible-mode/v1'
export DASHSCOPE_MODEL='qwen3.8-flash'
```

API Key 不会写入运行产物、源码或日志，`api.key` 已加入 `.gitignore`。视觉感知、规划、计划复审和任务验收都使用该云端模型；本地检索器负责从技能卡和恢复模板中选择 Top-k 上下文。

```bash
python scripts/integrated_grasp_pipeline.py \
  --task "将红色物体放到绿色物体上" \
  --xml ur5e_robotiq_table_five_cubes.xml \
  --viewer \
  --global-capture-fps 1
```

显式写出 backend 也可以：

```bash
--grasp-backend point
```

加入 VLM 检查抓取/放置是否成功：

```bash
python scripts/integrated_grasp_pipeline.py \
  --task "将红色物体放到绿色物体上，然后将红色物体放到黑色物体上" \
  --xml ur5e_robotiq_table_five_cubes.xml \
  --viewer \
  --max-replans 2 \
  --vlm-eval-cmd 'python scripts/vlm_eval_qwen3.py --image "{image_path}" --task "{task}" --output "{output_json}"'
```

任务级动作序列完全由云端模型推理生成。抓取感知默认使用机械臂腕部的 eye-in-hand 相机 `d435i_depth` 光学帧（58° 视场），RGB 与深度均从同一腕部光学坐标系渲染以保证像素对齐；拍摄瞬间的相机外参会随观测保存，供后续 GraspNet 相机坐标到世界坐标变换使用。感知输出会先去除重叠重复框，并为目标标注 `inside_container` / `container_label` / `container_radius_m` 空间关系。首轮模型计划保存为 `plan_draft.json`，随后默认由同一个云端模型执行一次计划审查，并收到确定性语义校验发现的具体问题。最终模型输出保存为 `plan_raw.json` 并原样执行。pipeline 不会按关键词补步骤、重排步骤或生成语义放置点。

闭环重规划会按照当前场景状态处理：如果苹果已经在盘子里，则保留苹果，只清理其他盘内物体。只有草案存在确定性语义错误时才调用计划复审；草案正确时会直接跳过复审。

执行层不再根据“苹果”等标签读取 MuJoCo body 真值坐标，抓取目标严格使用视觉反投影坐标。模型给出的 `place_xyz` 可表示盘面等语义目标表面；执行层只保持 XY 并将夹爪释放 Z 抬到安全高度，这属于低层运动安全处理，不改变任务序列。

主要输出保存在 `captures/integration_runs/<时间戳>/`：

- `perception_rgb.png`、`perception_depth.npy`：默认腕部相机的对齐 RGB-D 观测
- `detections_raw.json`、`detections.json`：VLM 原始检测与去重后的检测结果
- `world_targets.json`：深度反投影后的世界坐标目标
- `plan_draft.json`：大模型首轮候选计划
- `plan_raw.json`、`plan.json`：模型原始规划和执行规划；两者的任务步骤保持一致
- `plan_provenance.json`：规划器源码、LLM 生成路径校验、原始/执行步骤 SHA-256 和“未重排/未补步骤”审计信息
- `vlm_eval.png`、`vlm_eval.json`：启用 VLM 检查时保存

任务执行期间启用全局相机照片流：

```bash
python scripts/integrated_grasp_pipeline.py \
  --task "将红色物体放到绿色物体上，然后将红色物体放到黑色物体上" \
  --xml ur5e_robotiq_table_five_cubes.xml \
  --viewer \
  --max-replans 2 \
  --global-capture-fps 1 \
  --vlm-eval-cmd 'python scripts/vlm_eval_qwen3.py --image "{image_path}" --task "{task}" --output "{output_json}"'
```

`--global-capture-fps 1` 表示按照仿真时间每秒捕获一张 `d435i_global_rgb` 图像。每个执行 attempt 会自动保存到下一个可用目录：

```text
captures/global_sequence/cycle_000/0000.png
captures/global_sequence/cycle_000/0001.png
...
```

可用参数：

- `--global-capture-fps 2`：每秒两帧；设为 `0` 关闭
- `--global-capture-dir captures/global_sequence`：修改输出根目录
- `--global-capture-width 640 --global-capture-height 480`：修改保存分辨率

#### 方式 B：SAM2 + GraspNet 6D 抓取

启用 `--grasp-backend graspnet_sam2` 后，系统仍先使用原 2D 感知找到目标，再用目标的 `bbox_2d/point_2d` 调用 SAM2 分割物体 mask，最后把 mask 限定的 RGB-D 点云输入 GraspNet 预测 6D 夹爪姿态。

```bash
python scripts/integrated_grasp_pipeline.py \
  --task "将苹果放到盘子里" \
  --xml ur5e_robotiq_table_grasp_robust.xml \
  --viewer \
  --grasp-backend graspnet_sam2 \
  --graspnet-output-top-k 8 \
  --max-replans 2 \
  --vlm-eval-cmd 'python scripts/vlm_eval_qwen3.py --image "{image_path}" --task "{task}" --output "{output_json}"'
```

SAM2 默认使用：

- repo：`/home/user/Desktop/Grounded-SAM-2`
- conda 环境：`sam2`
- helper：`scripts/sam2_segment_from_prompt.py`

GraspNet 的 PointNet2 扩展需要 CUDA 版环境；如果 GraspNet 装在其他 conda 环境里，用 `--graspnet-cmd` 指定。例如：

```bash
--graspnet-cmd '/home/user/anaconda3/bin/conda run -n mujoco --no-capture-output python scripts/graspnet_predict_from_mask.py --rgb "{rgb_path}" --depth "{depth_path}" --mask "{mask_path}" --output "{output_json}" --checkpoint-path "{checkpoint_path}" --fx "{fx}" --fy "{fy}" --cx "{cx}" --cy "{cy}" --num-view "{num_view}" --num-point "{num_point}" --voxel-size "{voxel_size}" --collision-thresh "{collision_thresh}" --angle-threshold-deg "{angle_threshold_deg}" --output-top-k "{output_top_k}" --target-label "{label}" --attempt "{attempt}"'
```

GraspNet 模式额外输出：

- `<目标>_sam2_mask.npy`、`<目标>_sam2_mask.png`、`<目标>_sam2_mask.json`：SAM2 mask
- `<目标>_graspnet_grasp.json`：GraspNet top-K 候选和最终执行姿态
- `<目标>_graspnet_grasp_label.png`：GraspNetAPI 官方 `GraspGroup.to_open3d_geometry_list()` + Open3D 渲染的夹爪可视化
- `<目标>_graspnet_grasp_label.json`：被选中抓取的标签/score/width/depth

执行端会从 top-K 候选中重排，优先选择分数高、预抓取方向合理且腕部旋转更少的姿态；最终选择只写回 `<目标>_graspnet_grasp.json` 的 `execution_selected_grasp`，不会额外保存 execution selection 的 PNG/JSON。

如果在无显示环境里渲染失败，优先在带桌面/显卡上下文的终端运行；viewer 模式通常会创建所需 OpenGL 上下文。

### 1. 启动 Viewer

```bash
python scripts/view_scene.py                        # 默认 overview 相机
python scripts/view_scene.py --camera grasp_close    # 近景相机
python scripts/view_scene.py --xml my_scene.xml      # 自定义场景
```

### 2. 采集 D435i 图像

```bash
python scripts/capture_d435i.py              # 保存到 captures/
python scripts/capture_d435i.py --show       # 保存并 matplotlib 显示
python scripts/capture_d435i.py --out imgs/  # 自定义输出目录
```

输出文件：`rgb_YYYYMMDD_HHMMSS.npy`、`depth_YYYYMMDD_HHMMSS.npy`、可选 preview PNG。

### 3. 采集全局相机图像

```bash
python scripts/capture_global.py             # 保存到 captures/
python scripts/capture_global.py --show      # 保存并 matplotlib 显示
```

输出文件：`d435i_global_rgb.npy`、`d435i_global_depth.npy`、可选 `d435i_global_preview.png`。

### 4. 硬编码 Pick-and-Place 演示

```bash
python scripts/demo_pick_place.py
```

使用预定义关节位置的 9 步演示：张开夹爪 → 预抓取 → 下降 → 闭合 → 提升 → 相机拍照 → 放置 → 释放 → 回 home。

### 5. GraspNet 视觉抓取-放置（核心功能）

```bash
# 带可视化窗口（交互式，按 Enter 触发每次抓取）
python scripts/sim_graspnet_demo.py

# 无头模式
echo "" | python scripts/sim_graspnet_demo.py --no-viewer

# 可视化 GraspNet 预测的抓取
python scripts/sim_graspnet_demo.py --vis-grasps
```

**CLI 参数：**

| 参数                    | 默认值                                  | 说明                  |
| ----------------------- | --------------------------------------- | --------------------- |
| `--checkpoint_path`     | `franka-graspnet/.../checkpoint-rs.tar` | GraspNet 权重路径     |
| `--num_point`           | `20000`                                 | 输入点云采样数        |
| `--num_view`            | `300`                                   | GraspNet 视图数       |
| `--collision_thresh`    | `0.01`                                  | 碰撞检测阈值          |
| `--angle_threshold_deg` | `60`                                    | 垂直方向角度阈值      |
| `--voxel_size`          | `0.01`                                  | 体素下采样大小        |
| `--width` / `--height`  | `640` / `480`                           | 相机分辨率            |
| `--no-viewer`           | —                                       | 无头模式              |
| `--vis-grasps`          | —                                       | Open3D 可视化抓取预测 |

**管线流程：**

```
1. 初始化 MuJoCo 仿真 + 加载 GraspNet 模型
2. 回 home 位，张开夹爪
3. 循环抓取：
   a. 检测桌面剩余物体
   b. 渲染 D435i RGB-D 图像
   c. GraspNet 推理 → 预测抓取位姿
   d. 最佳抓取位姿变换到世界坐标系 → IK 目标
   e. 启动全局相机录制（1 FPS）
   f. IK 运动：预抓取位 → 下降 → 闭合夹爪 → 提升
   g. 检测已抓取物体 → 运动到五角星上方 → 放入 → 释放
   h. 停止录制，保存帧序列至 captures/global_sequence/cycle_NNN/
   i. 回 home 位，继续下一个物体
4. 所有物体放入五角星后自动结束
```

---

## 坐标系约定

| 坐标系          | 说明                        |
| --------------- | --------------------------- |
| MuJoCo 相机     | OpenGL：X 右, Y 上, -Z 前   |
| GraspNet / 点云 | OpenCV：X 右, Y 下, Z 前    |
| 变换矩阵        | `T_cv2gl = diag(1, -1, -1)` |

---

## 技术要点

- **IK**：阻尼最小二乘法 (DLS)，支持 6-DOF（位置+姿态）控制，姿态基于四元数误差，SVD 自适应阻尼防奇异，max_dq=0.1 rad/step 限速平稳运动
- **抓取定位**：集成管线支持默认 2D/点抓取（`point_2d` + 深度反投影 + top-down 姿态）和 SAM2+GraspNet 6D 抓取（OpenCV→OpenGL→World 坐标变换后用于 IK）
- **夹爪防抖**：finger joint damping=30, armature=0.02, frictionloss=0.2, actuator kv=60，抓取时振幅 < 0.03mm
- **高摩擦力抓取**：手指垫与物体 friction 均设为 5.0 0.5 0.1，防止抓取搬运过程中打滑
- **全局相机录制**：`start_global_capture()` / `stop_global_capture()` 自动每秒捕获 1 帧 RGB，帧带序号+时间戳，支持后续视觉模型判断抓取成败
- **物体检测**：深度点云反投影 → 预过滤盒子区域 → 桌面上方点过滤 → `scipy.ndimage.label` 2D 网格聚类
- **多物体抓取**：自动循环检测-抓取-放置，直到所有物体放入五角星；失败自动重试
- **top-down 抓取**：`QUAT_DOWN = [0, 1, 0, 0]`（绕 X 轴旋转 180°），夹爪垂直向下
python scripts/integrated_grasp_pipeline.py \
  --task "将柠檬放到红色物体上" \
  --xml ur5e_robotiq_table_grasp_robust.xml \
  --viewer \
  --max-replans 2 \
  --global-capture-fps 0.5 \
  --vlm-eval-cmd 'python scripts/vlm_eval_qwen3.py --image "{image_path}" --task "{task}" --output "{output_json}"'
