"""Launch D435i tracking and easy_handeye2 for UR5 eye-in-hand calibration."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    start_camera = LaunchConfiguration("start_camera")
    marker_id = LaunchConfiguration("marker_id")
    marker_size = LaunchConfiguration("marker_size")
    robot_base_frame = LaunchConfiguration("robot_base_frame")
    robot_effector_frame = LaunchConfiguration("robot_effector_frame")
    camera_frame = LaunchConfiguration("camera_frame")
    marker_frame = LaunchConfiguration("marker_frame")
    image_topic = LaunchConfiguration("image_topic")
    camera_info_topic = LaunchConfiguration("camera_info_topic")
    calibration_name = LaunchConfiguration("calibration_name")

    realsense = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [FindPackageShare("realsense2_camera"), "launch", "rs_launch.py"]
            )
        ),
        condition=IfCondition(start_camera),
        launch_arguments={
            "camera_name": "camera",
            "camera_namespace": "camera",
            "device_type": "d435i",
            "enable_color": "true",
            "enable_depth": "false",
            "enable_infra1": "false",
            "enable_infra2": "false",
            "enable_gyro": "false",
            "enable_accel": "false",
            "publish_tf": "true",
        }.items(),
    )

    aruco = Node(
        package="aruco_ros",
        executable="single",
        name="handeye_aruco_single",
        output="screen",
        parameters=[{
            "image_is_rectified": True,
            "marker_size": marker_size,
            "marker_id": marker_id,
            "reference_frame": camera_frame,
            "camera_frame": camera_frame,
            "marker_frame": marker_frame,
            "corner_refinement": "SUBPIX",
        }],
        remappings=[
            ("/image", image_topic),
            ("/camera_info", camera_info_topic),
        ],
    )

    handeye = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [FindPackageShare("easy_handeye2"), "launch", "calibrate.launch.py"]
            )
        ),
        launch_arguments={
            "name": calibration_name,
            "calibration_type": "eye_in_hand",
            "robot_base_frame": robot_base_frame,
            "robot_effector_frame": robot_effector_frame,
            "tracking_base_frame": camera_frame,
            "tracking_marker_frame": marker_frame,
        }.items(),
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            "start_camera",
            default_value="true",
            description="Start the RealSense driver; set false if it is already running.",
        ),
        DeclareLaunchArgument(
            "marker_id",
            default_value="582",
            description="Numeric ID printed on the ArUco marker.",
        ),
        DeclareLaunchArgument(
            "marker_size",
            default_value="0.1",
            description="Measured black-square side length in metres.",
        ),
        DeclareLaunchArgument("robot_base_frame", default_value="base"),
        DeclareLaunchArgument("robot_effector_frame", default_value="tool0"),
        DeclareLaunchArgument(
            "camera_frame", default_value="camera_color_optical_frame"
        ),
        DeclareLaunchArgument("marker_frame", default_value="aruco_marker_frame"),
        DeclareLaunchArgument(
            "image_topic", default_value="/camera/camera/color/image_raw"
        ),
        DeclareLaunchArgument(
            "camera_info_topic", default_value="/camera/camera/color/camera_info"
        ),
        DeclareLaunchArgument("calibration_name", default_value="ur5_d435i_eih"),
        realsense,
        aruco,
        handeye,
    ])
