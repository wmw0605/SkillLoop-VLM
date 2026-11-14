"""Live D435i RGB-D inference with the upstream GraspNet Baseline model.

This is visualization only: no ROS, TF lookup, or robot command is used.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import pyrealsense2 as rs
import torch
from graspnetAPI import GraspGroup


ROOT = Path(__file__).resolve().parent
for folder in ("models", "utils", "pointnet2", "knn"):
    sys.path.insert(0, str(ROOT / folder))

from collision_detector import ModelFreeCollisionDetector  # noqa: E402
from graspnet import GraspNet, pred_decode  # noqa: E402


def capture(serial, width, height, fps):
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device(serial)
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
    profile = pipeline.start(config)
    align = rs.align(rs.stream.color)
    scale = profile.get_device().first_depth_sensor().get_depth_scale()
    try:
        for _ in range(20):
            align.process(pipeline.wait_for_frames(5000))
        print("[CAMERA] 实时预览：空格冻结并框选目标；Esc 退出。")
        while True:
            frames = align.process(pipeline.wait_for_frames(5000))
            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()
            if not color_frame or not depth_frame:
                continue
            color = np.asanyarray(color_frame.get_data()).copy()
            depth = np.asanyarray(depth_frame.get_data()).astype(np.float32) * scale
            intr = color_frame.profile.as_video_stream_profile().intrinsics
            preview = color.copy()
            cv2.putText(preview, "SPACE: freeze / ESC: cancel", (8, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
            cv2.imshow("GraspNet D435i live", preview)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                raise KeyboardInterrupt
            if key == 32:
                bbox = cv2.selectROI("GraspNet D435i live", color,
                                     showCrosshair=True, fromCenter=False)
                if bbox[2] > 0 and bbox[3] > 0:
                    return color, depth, intr, tuple(map(int, bbox))
                print("[ROI] 未选择目标，继续实时预览。")
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


def capture_once(serial, width, height, fps):
    """Capture one aligned RGB-D frame without opening the manual ROI UI."""
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device(serial)
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
    profile = pipeline.start(config)
    align = rs.align(rs.stream.color)
    scale = profile.get_device().first_depth_sensor().get_depth_scale()
    try:
        frames = None
        for _ in range(20):
            frames = align.process(pipeline.wait_for_frames(5000))
        color_frame, depth_frame = frames.get_color_frame(), frames.get_depth_frame()
        if not color_frame or not depth_frame:
            raise RuntimeError("D435i 未返回对齐的 RGB-D 帧")
        return (np.asanyarray(color_frame.get_data()).copy(),
                np.asanyarray(depth_frame.get_data()).astype(np.float32) * scale,
                color_frame.profile.as_video_stream_profile().intrinsics)
    finally:
        pipeline.stop()


def clouds_from_frame(color, depth, intr, bbox, min_depth, max_depth, num_points):
    h, w = depth.shape
    x0, y0, bw, bh = bbox
    roi = np.zeros((h, w), dtype=bool)
    roi[y0:y0 + bh, x0:x0 + bw] = True
    valid = np.isfinite(depth) & (depth >= min_depth) & (depth <= max_depth)
    target = roi & valid
    count = int(target.sum())
    coverage = count / max(1, bw * bh)
    if count == 0:
        roi_depth = depth[roi]
        raise ValueError(
            f"目标框没有可用于 GraspNet 的深度点（ROI {bw}×{bh}，"
            f"非零深度 {np.count_nonzero(roi_depth)}，"
            f"整帧有效深度 {np.count_nonzero(valid)}/{h * w}）。"
            "本次未生成抓取点云，也未发送机械臂动作。"
        )
    if coverage < 0.40:
        print(f"[DEPTH WARNING] ROI 有效深度仅 {coverage:.1%} "
              f"({count}/{bw * bh})；将重复采样已有点，预测可能不可靠。")
    yy, xx = np.indices((h, w))
    points = np.stack(((xx - intr.ppx) * depth / intr.fx,
                       (yy - intr.ppy) * depth / intr.fy,
                       depth), axis=-1)
    scene = points[valid].astype(np.float32)
    scene_colors = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)[valid].astype(np.float32) / 255.0
    target_points = points[target].astype(np.float32)
    indices = np.random.default_rng(0).choice(
        len(target_points), num_points, replace=len(target_points) < num_points
    )
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(scene)
    cloud.colors = o3d.utility.Vector3dVector(scene_colors)
    print(f"[DEPTH] ROI {count}/{bw * bh} = {coverage:.1%}; scene {len(scene)} points")
    return target_points[indices], scene, cloud


def infer(points, checkpoint):
    if not torch.cuda.is_available():
        raise RuntimeError("当前 .venv 未检测到 CUDA；GraspNet 的 PointNet2 算子需要 GPU")
    model = GraspNet(input_feature_dim=0, num_view=300, num_angle=12, num_depth=4,
                     cylinder_radius=0.05, hmin=-0.02,
                     hmax_list=[0.01, 0.02, 0.03, 0.04], is_training=False).cuda().eval()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model_state_dict"])
    print(f"[MODEL] loaded {checkpoint}; epoch {state.get('epoch', '?')}")
    with torch.inference_mode():
        inputs = {"point_clouds": torch.from_numpy(points[None]).cuda()}
        rows = pred_decode(model(inputs))[0].cpu().numpy()
    return GraspGroup(rows)


def main():
    parser = argparse.ArgumentParser(description="D435i live GraspNet Baseline + Open3D; visualization only")
    parser.add_argument("--serial", default="231522070265")
    parser.add_argument("--checkpoint-path", type=Path,
                        default=ROOT / "checkpoints/checkpoint-rs.tar")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--num-point", type=int, default=20000)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--min-depth", type=float, default=0.15)
    parser.add_argument("--max-depth", type=float, default=1.20)
    parser.add_argument("--collision-thresh", type=float, default=-1,
                        help="<=0 disables upstream model-free collision filter")
    args = parser.parse_args()
    if not args.checkpoint_path.is_file():
        parser.error(f"缺少权重 {args.checkpoint_path}")
    if args.num_point < 2048 or args.top_k < 1 or not 0 < args.min_depth < args.max_depth:
        parser.error("num-point >= 2048、top-k >= 1 且深度范围有效")

    try:
        color, depth, intr, bbox = capture(args.serial, args.width, args.height, args.fps)
    except KeyboardInterrupt:
        print("[CANCEL] 未进行推理。")
        return
    points, scene, cloud = clouds_from_frame(
        color, depth, intr, bbox, args.min_depth, args.max_depth, args.num_point
    )
    grasps = infer(points, args.checkpoint_path)
    grasps.nms()
    grasps.sort_by_score()
    grasps = grasps[:max(args.top_k, 100) if args.collision_thresh > 0 else args.top_k]
    if args.collision_thresh > 0:
        detector = ModelFreeCollisionDetector(scene, voxel_size=0.01)
        grasps = grasps[~detector.detect(grasps, approach_dist=0.05,
                                         collision_thresh=args.collision_thresh)]
        grasps = grasps[:args.top_k]
    print(f"[GRASPNET] showing {len(grasps)} grasps in camera optical frame; no robot motion")
    o3d.visualization.draw_geometries([cloud, *grasps.to_open3d_geometry_list()])


if __name__ == "__main__":
    main()
