import os
import json
from pathlib import Path
from ament_index_python.packages import get_package_share_directory as share
from launch import LaunchDescription
from launch.actions import ExecuteProcess, IncludeLaunchDescription, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.conditions import IfCondition
from launch_ros.actions import Node

def generate_launch_description():
    b=Path(os.environ.get('BASELINE_DIR','/baseline'))
    start=json.loads((b/'goal.json').read_text())['start']
    sim=Path(share('nav2_minimal_tb3_sim'))
    nav=Path(share('nav2_bringup'))
    lidar_mapping=os.environ.get('BASELINE_LIDAR_MAPPING','False')=='True'
    if lidar_mapping and len(os.sched_getaffinity(0))>=4:
        available=sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0,available[:-2])
    return LaunchDescription([
        SetEnvironmentVariable('GZ_SIM_RESOURCE_PATH', str(sim.parent)+':'+str(sim/'models')),
        ExecuteProcess(cmd=['gz','sim','-r','-s','--headless-rendering',
            *(['--seed',os.environ['SIM_SEED']] if 'SIM_SEED' in os.environ else []),str(b/'world.sdf')],output='screen'),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(str(sim/'launch/spawn_tb3.launch.py')),
            launch_arguments={'x_pose':str(start['x']),'y_pose':str(start['y']),'yaw':str(start['yaw']),'use_sim_time':'True',
              'robot_sdf':str(b/'robot.sdf.xacro') if (b/'robot.sdf.xacro').exists() else str(sim/'urdf/gz_waffle.sdf.xacro')}.items()),
        Node(package='robot_state_publisher',executable='robot_state_publisher',
            parameters=[{'use_sim_time':True,'robot_description':(sim/'urdf/turtlebot3_waffle.urdf').read_text().replace('package://nav2_minimal_tb3_sim/models/', 'package://nav2_minimal_tb3_sim/models/turtlebot3_model/meshes/')}],output='screen'),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(str(b/'navigation.launch.py' if lidar_mapping else nav/'launch/bringup_launch.py')),
            launch_arguments={'map':str(b/'map.yaml'),'params_file':str(b/'nav2_params.yaml'),
              'use_sim_time':'True','autostart':os.environ.get('BASELINE_AUTOSTART','True'),'use_composition':os.environ.get('NAV2_COMPOSITION','True'),
              'slam':os.environ.get('BASELINE_USE_SLAM','False')}.items()),
        Node(package='foxglove_bridge',executable='foxglove_bridge',name='foxglove_bridge',
            condition=IfCondition(os.environ.get('ENABLE_FOXGLOVE','True')),
            parameters=[{'address':'127.0.0.1','port':int(os.environ.get('FOXGLOVE_PORT','8765')),'use_sim_time':True}],output='screen'),
    ])
