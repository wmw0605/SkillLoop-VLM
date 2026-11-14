# GraspNet Baseline
Baseline model for "GraspNet-1Billion: A Large-Scale Benchmark for General Object Grasping" (CVPR 2020).

[[paper](https://openaccess.thecvf.com/content_CVPR_2020/papers/Fang_GraspNet-1Billion_A_Large-Scale_Benchmark_for_General_Object_Grasping_CVPR_2020_paper.pdf)]
[[dataset](https://graspnet.net/)]
[[API](https://github.com/graspnet/graspnetAPI)]
[[doc](https://graspnetapi.readthedocs.io/en/latest/index.html)]

<div align="center">    
    <img src="https://github.com/chenxi-wang/materials/blob/master/graspnet-baseline/doc/gifs/scene_0114.gif", width="240", alt="scene_0114" />
    <img src="https://github.com/chenxi-wang/materials/blob/master/graspnet-baseline/doc/gifs/scene_0116.gif", width="240", alt="scene_0116" />
    <img src="https://github.com/chenxi-wang/materials/blob/master/graspnet-baseline/doc/gifs/scene_0117.gif", width="240", alt="scene_0117" />
    <br> Top 50 grasps detected by our baseline model.
</div>

![teaser](doc/teaser.png)

## Requirements
- Python 3
- PyTorch 1.6
- Open3d >=0.8
- TensorBoard 2.3
- NumPy
- SciPy
- Pillow
- tqdm

## Installation
Get the code.
```bash
git clone https://github.com/graspnet/graspnet-baseline.git
cd graspnet-baseline
```
Install packages via Pip.
```bash
pip install -r requirements.txt
```
Compile and install pointnet2 operators (code adapted from [votenet](https://github.com/facebookresearch/votenet)).
```bash
cd pointnet2
python setup.py install
```
Compile and install knn operator (code adapted from [pytorch_knn_cuda](https://github.com/chrischoy/pytorch_knn_cuda)).
```bash
cd knn
python setup.py install
```
Install graspnetAPI for evaluation.
```bash
git clone https://github.com/graspnet/graspnetAPI.git
cd graspnetAPI
pip install .
```

## Tolerance Label Generation
Tolerance labels are not included in the original dataset, and need additional generation. Make sure you have downloaded the orginal dataset from [GraspNet](https://graspnet.net/). The generation code is in [dataset/generate_tolerance_label.py](dataset/generate_tolerance_label.py). You can simply generate tolerance label by running the script: (`--dataset_root` and `--num_workers` should be specified according to your settings)
```bash
cd dataset
sh command_generate_tolerance_label.sh
```

Or you can download the tolerance labels from [Google Drive](https://drive.google.com/file/d/1DcjGGhZIJsxd61719N0iWA7L6vNEK0ci/view?usp=sharing)/[Baidu Pan](https://pan.baidu.com/s/1HN29P-csHavJF-R_wec6SQ) and run:
```bash
mv tolerance.tar dataset/
cd dataset
tar -xvf tolerance.tar
```

## Training and Testing
Training examples are shown in [command_train.sh](command_train.sh). `--dataset_root`, `--camera` and `--log_dir` should be specified according to your settings. You can use TensorBoard to visualize training process.

Testing examples are shown in [command_test.sh](command_test.sh), which contains inference and result evaluation. `--dataset_root`, `--camera`, `--checkpoint_path` and `--dump_dir` should be specified according to your settings. Set `--collision_thresh` to -1 for fast inference.

The pretrained weights can be downloaded from:

- `checkpoint-rs.tar`
[[Google Drive](https://drive.google.com/file/d/1hd0G8LN6tRpi4742XOTEisbTXNZ-1jmk/view?usp=sharing)]
[[Baidu Pan](https://pan.baidu.com/s/1Eme60l39tTZrilF0I86R5A)]
- `checkpoint-kn.tar`
[[Google Drive](https://drive.google.com/file/d/1vK-d0yxwyJwXHYWOtH1bDMoe--uZ2oLX/view?usp=sharing)]
[[Baidu Pan](https://pan.baidu.com/s/1QpYzzyID-aG5CgHjPFNB9g)]

`checkpoint-rs.tar` and `checkpoint-kn.tar` are trained using RealSense data and Kinect data respectively.

## Demo

### Live D435i inference in this workspace (visualization only)

From `/home/rvl/wmw_ws`, run the separate live-camera entry point:

```bash
.venv/bin/python graspnet-baseline/live_camera.py
```

Press Space to freeze the aligned RGB-D frame, draw a box around the target,
then press Enter/Space. The script runs this repository's `GraspNet` model,
`pred_decode`, and `GraspGroup`, and opens an Open3D window with the camera
point cloud and predicted grippers. Esc cancels. The default checkpoint is
`graspnet-baseline/checkpoints/checkpoint-rs.tar` and the default D435i serial is
`231522070265`; use `--help` to override either. This entry point does not use
ROS or command the UR5. It does not replace the upstream example-data `demo.py`.

### Live D435i to staged UR5 pick (experimental)

The separate `live_ur5_pick.py` uses live RGB-D and upstream GraspNet inference,
then displays the highest candidate in Open3D. The default `upright` mode keeps
the real TCP `+Z` axis vertically down in `base`, projects the GraspNet finger-
opening `+Y` direction into the horizontal plane, and maps it to TCP `+X` for
yaw. It selects the equivalent 180-degree yaw closest to the current TCP.
Pregrasp/probe/grasp then approach vertically. The target point is the virtual
fingertip midpoint (`translation + depth * GraspNet +X`). If the opening axis
projects poorly into the horizontal plane, motion is rejected. This assumes
the physically verified TCP convention `+Z` toward fingertips and `+X` along
finger opening.

`--orientation-mode 6d` retains the model's full predicted rotation and
retreat along GraspNet `-X`; it requires an explicit model-to-TCP axis mapping
for real motion. `--orientation-mode fixed` preserves the current TCP pose.
The published `tool0 -> gripper_tcp` TF supplies the physical TCP mount; it
does **not** establish the GraspNet-to-TCP axis convention. `--grasp-from-tcp`
is a quaternion (xyzw) for the TCP axes expressed in the GraspNet frame and is
mandatory only for real `6d` motion. For the stated TCP convention (`+Z` tips,
`+X` finger opening), that mapping is `--grasp-from-tcp 0.5,0.5,0.5,0.5`.
`grasp-clearance` defaults to 0.015 m vertically in `upright` mode.

The hand-entered rectangular workspace filter is disabled in this live entry
point; coordinates and minimum TCP height are printed and saved. MoveIt must
still plan the actual `tool0` path before any motion, but it may not include
the real gripper or table as collision objects. The model-free collision filter
checks the original predicted gripper orientation, not the modified `upright`
orientation; it does not model the full physical
gripper, table, or camera. Default `dry-run` never plans or moves the robot. Verify the
`tool0 -> gripper_tcp` TF (in a separate terminal) and from the workspace run:

```bash
ros2 run tf2_ros tf2_echo tool0 gripper_tcp
```

```bash
./run_ur5_graspnet_live_pick.sh --tcp-frame gripper_tcp
```

Only after checking the saved `artifacts/graspnet_live_pick/<time>/result.json`
and actual TCP location should `--stage approach --gripper-open MEASURED_OPENING`
be used. `upright` does not need `--grasp-from-tcp`, but its TCP axis convention
must be verified physically.
`probe` additionally requires `--verified-approach`; `grasp` moves
to the grasp point and stops with the gripper open, requiring both
`--verified-approach` and `--verified-probe`. For example:

```bash
./run_ur5_graspnet_live_pick.sh --stage grasp --gripper-open MEASURED_OPENING \
  --verified-approach --verified-probe
```

The default grasp-point clearance is 15 mm vertically in `upright` mode (`--grasp-clearance 0.015`).
`pick` closes and lifts after further confirmation and requires both verification flags.
Each stage re-captures the
object, runs MoveIt planning, and asks for explicit operator confirmation.
This ROI-only selection does not prove that the highest-score grasp belongs to
the object or that its predicted width matches the real gripper geometry.
Do not use a dry-run result to infer physical collision clearance.

A demo program is provided for grasp detection and visualization using RGB-D images. You can refer to [command_demo.sh](command_demo.sh) to run the program. `--checkpoint_path` should be specified according to your settings (make sure you have downloaded the pretrained weights, we recommend the realsense model since it might transfer better). The output should be similar to the following example:

<div align="center">    
    <img src="doc/example_data/demo_result.png", width="480", alt="demo_result" />
</div>

__Try your own data__ by modifying `get_and_process_data()` in [demo.py](demo.py). Refer to [doc/example_data/](doc/example_data/) for data preparation. RGB-D images and camera intrinsics are required for inference. `factor_depth` stands for the scale for depth value to be transformed into meters. You can also add a workspace mask for denser output.

## Results
Results "In repo" report the model performance with single-view collision detection as post-processing. In evaluation we set `--collision_thresh` to 0.01.

Evaluation results on RealSense camera:
|          |        | Seen             |                  |        | Similar          |                  |        | Novel            |                  | 
|:--------:|:------:|:----------------:|:----------------:|:------:|:----------------:|:----------------:|:------:|:----------------:|:----------------:|
|          | __AP__ | AP<sub>0.8</sub> | AP<sub>0.4</sub> | __AP__ | AP<sub>0.8</sub> | AP<sub>0.4</sub> | __AP__ | AP<sub>0.8</sub> | AP<sub>0.4</sub> |
| In paper | 27.56  | 33.43            | 16.95            | 26.11  | 34.18            | 14.23            | 10.55  | 11.25            | 3.98             |
| In repo  | 47.47  | 55.90            | 41.33            | 42.27  | 51.01            | 35.40            | 16.61  | 20.84            | 8.30             |

Evaluation results on Kinect camera:
|          |        | Seen             |                  |        | Similar          |                  |        | Novel            |                  | 
|:--------:|:------:|:----------------:|:----------------:|:------:|:----------------:|:----------------:|:------:|:----------------:|:----------------:|
|          | __AP__ | AP<sub>0.8</sub> | AP<sub>0.4</sub> | __AP__ | AP<sub>0.8</sub> | AP<sub>0.4</sub> | __AP__ | AP<sub>0.8</sub> | AP<sub>0.4</sub> |
| In paper | 29.88  | 36.19            | 19.31            | 27.84  | 33.19            | 16.62            | 11.51  | 12.92            | 3.56             |
| In repo  | 42.02  | 49.91            | 35.34            | 37.35  | 44.82            | 30.40            | 12.17  | 15.17            | 5.51             |

## Citation
Please cite our paper in your publications if it helps your research:
```
@article{fang2023robust,
  title={Robust grasping across diverse sensor qualities: The GraspNet-1Billion dataset},
  author={Fang, Hao-Shu and Gou, Minghao and Wang, Chenxi and Lu, Cewu},
  journal={The International Journal of Robotics Research},
  year={2023},
  publisher={SAGE Publications Sage UK: London, England}
}

@inproceedings{fang2020graspnet,
  title={GraspNet-1Billion: A Large-Scale Benchmark for General Object Grasping},
  author={Fang, Hao-Shu and Wang, Chenxi and Gou, Minghao and Lu, Cewu},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition(CVPR)},
  pages={11444--11453},
  year={2020}
}
```

## License
All data, labels, code and models belong to the graspnet team, MVIG, SJTU and are freely available for free non-commercial use, and may be redistributed under these conditions. For commercial queries, please drop an email at fhaoshu at gmail_dot_com and cc lucewu at sjtu.edu.cn .
