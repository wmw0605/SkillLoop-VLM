source /opt/ros/humble/setup.bash
source /home/rvl/wmw_ws/install/setup.bash
ros2 launch easy_handeye2 publish.launch.py name:=ur5_d435i_eih




cd /home/rvl/wmw_ws
source /opt/ros/humble/setup.bash
source install/setup.bash

ros2 launch ur_robot_driver ur5.launch.py \
  robot_ip:=192.168.1.211 \
  activate_joint_controller:=false \
  launch_rviz:=true

ros2 run tf2_ros static_transform_publisher \
  --x 0 --y 0 --z <实测d米> \
  --roll 0 --pitch 0 --yaw -1.5707963268 \
  --frame-id flange --child-frame-id gripper

/home/rvl/wmw_ws/run_ur5_graspnet_live_pick.sh \
  --stage pick \
  --gripper-open 0.12 \
  --verified-approach --verified-probe

  cd /home/rvl/wmw_ws
./run_qwen_robot_gui.sh