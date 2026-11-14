#!/usr/bin/env bash
set -e

source /opt/ros/humble/setup.bash
source /home/rvl/collect_datasets_ws/install/setup.bash
source /home/rvl/wmw_ws/install/setup.bash

export ROS_LOG_DIR=/tmp/wmw_sam2_pick_ros_logs
mkdir -p "$ROS_LOG_DIR"

exec /home/rvl/wmw_ws/.venv/bin/python -m lab_control_gui.sam2_pick "$@"
