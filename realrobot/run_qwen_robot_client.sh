#!/usr/bin/env bash
set -e

source /opt/ros/humble/setup.bash
source /home/rvl/collect_datasets_ws/install/setup.bash
source /home/rvl/wmw_ws/install/setup.bash

export ROS_LOG_DIR=/tmp/wmw_qwen_robot_client_ros_logs
mkdir -p "$ROS_LOG_DIR"
export PYTHONPATH="/home/rvl/wmw_ws/src/lab_control_gui:${PYTHONPATH:-}"

exec /home/rvl/wmw_ws/.venv/bin/python -m lab_control_gui.qwen_robot_client "$@"
