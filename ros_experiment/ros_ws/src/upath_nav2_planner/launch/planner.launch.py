"""Planner only: an external map and map->base_link TF are required."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    default = os.path.join(get_package_share_directory('upath_nav2_planner'), 'config', 'planner.yaml')
    return LaunchDescription([
        DeclareLaunchArgument('params_file', default_value=default),
        Node(package='nav2_planner', executable='planner_server', name='planner_server',
             output='screen', parameters=[LaunchConfiguration('params_file')]),
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager',
             name='lifecycle_manager_planner', output='screen',
             parameters=[{'autostart': True, 'node_names': ['planner_server']}]),
    ])
