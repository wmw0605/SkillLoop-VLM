# 六任务 VLM 闭环单次试跑（seed 0）

每个任务独立初始化并调用 Qwen 视觉识别、SAM2 分割、RAG 技能检索与 Qwen 规划；执行后调用 Qwen 图像评估，同时记录仿真物理判定。每段 MP4 为真实仿真动作帧，5 fps。失败任务允许一次反馈重规划，因此视频含两次尝试。结果以物理判定为准。

| 任务 | 物理结果 | MP4 | 报告 | 关键检查 |
|---|---|---|---|---|
| 1 绿块放黄块上 | 成功 | [视频](full_vlm_task1/20261014_105346/task.mp4) | [报告](full_vlm_task1/20261014_105346/closed_loop_report.json) | 水平对齐、堆叠高度、黄色支撑均通过 |
| 2 绿块放最远方块上 | 失败 | [视频](full_vlm_task2/20261014_105524/task.mp4) | [报告](full_vlm_task2/20261014_105524/closed_loop_report.json) | 两次尝试均未水平对齐目标方块 |
| 3 苹果放盘内 | 成功 | [视频](full_vlm_single/20261014_105146/task.mp4) | [报告](full_vlm_single/20261014_105146/closed_loop_report.json) | 苹果进入盘内；VLM 图像评估误判失败 |
| 4 按红黄蓝绿堆到二维码 | 失败 | [视频](full_vlm_task4/20261014_110944/task.mp4) | [报告](full_vlm_task4/20261014_110944/closed_loop_report.json) | 两次尝试均未形成二维码上的有序堆叠 |
| 5 遮挡下苹果放盘内 | 成功 | [视频](full_vlm_task5/20261014_110340/task.mp4) | [报告](full_vlm_task5/20261014_110340/closed_loop_report.json) | 遮挡初始化及苹果入盘通过；VLM 图像评估误判失败 |
| 6 先清盘再放苹果 | 成功 | [视频](full_vlm_task6/20261014_110534/task.mp4) | [报告](full_vlm_task6/20261014_110534/closed_loop_report.json) | 19.616 s 清盘，36.156 s 苹果入盘，顺序通过 |

这些试跑使用 `--grasp-backend point --sam2-refine-perception`。当前机器的 PyTorch 没有可用 CUDA，仓库现有 GraspNet 6D 推理脚本不能运行；因此这些结果不能称为 GraspNet 6D 抓取实验。未做批量统计，4/6 只是本次六个单次试跑的计数，不是成功率估计。
