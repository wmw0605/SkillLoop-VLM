#!/usr/bin/env bash
set -e

source /opt/ros/humble/setup.bash
source /home/rvl/collect_datasets_ws/install/setup.bash
source /home/rvl/wmw_ws/install/setup.bash

export ROS_LOG_DIR=/tmp/wmw_qwen_robot_gui_ros_logs
mkdir -p "$ROS_LOG_DIR"
export PYTHONPATH="/home/rvl/wmw_ws/src/lab_control_gui:${PYTHONPATH:-}"
export QT_QPA_PLATFORM_PLUGIN_PATH=/usr/lib/x86_64-linux-gnu/qt5/plugins
unset QT_QPA_FONTDIR

exec /home/rvl/wmw_ws/.venv/bin/python -m lab_control_gui.qwen_robot_gui "$@"
