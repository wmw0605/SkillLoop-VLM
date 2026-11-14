#!/usr/bin/env bash
set -e

source /opt/ros/humble/setup.bash
source /home/rvl/collect_datasets_ws/install/setup.bash
source /home/rvl/wmw_ws/install/setup.bash

export ROS_LOG_DIR=/tmp/wmw_control_gui_logs
mkdir -p "$ROS_LOG_DIR"

exec ros2 run lab_control_gui control_panel "$@"
