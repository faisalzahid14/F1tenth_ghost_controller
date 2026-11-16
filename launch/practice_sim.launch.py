"""Unscored obstacle practice: separate launch, official files remain untouched."""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def generate_launch_description():
    own = get_package_share_directory('faisal_obs_mpc')
    gym = get_package_share_directory('f1tenth_gym_ros')
    bringup = get_package_share_directory('competition_bringup')
    monitor = get_package_share_directory('race_monitor')
    return LaunchDescription([
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(gym,'launch','gym_bridge_launch.py')),
            launch_arguments={'config':os.path.join(own,'config','obstacle_practice.yaml'),
                              'map_path':'maps/levine_obs','num_agents':'1',
                              'open_foxglove':'false'}.items()),
        Node(package='rviz2',executable='rviz2',name='rviz2',output='screen',
             arguments=['-d',os.path.join(bringup,'config','competition.rviz')]),
        Node(package='race_monitor',executable='race_monitor',name='race_monitor',
             parameters=[os.path.join(monitor,'config','levine.yaml')],output='screen'),
    ])
