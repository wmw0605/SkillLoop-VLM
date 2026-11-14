from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "params_file",
                default_value=PathJoinSubstitution(
                    [FindPackageShare("lfp101st_pump"), "config", "pump.yaml"]
                ),
                description="Absolute path to the pump parameter YAML file",
            ),
            Node(
                package="lfp101st_pump",
                executable="pump_node",
                name="lfp101st_pump",
                output="screen",
                parameters=[LaunchConfiguration("params_file")],
            ),
        ]
    )
