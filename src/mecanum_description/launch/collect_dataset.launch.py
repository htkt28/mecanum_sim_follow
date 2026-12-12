"""Launch Orbbec Astra Pro + 4-Color Dataset Collector & Auto-Prelabeler in one command."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import AnyLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    """Start Astra Pro RGB-D camera (if installed) and interactive dataset collector GUI."""
    try:
        astra_pkg = get_package_share_directory('astra_camera')
        astra_launch_file = os.path.join(astra_pkg, 'launch', 'astra_pro.launch.xml')
        has_astra_pkg = True
    except Exception:
        astra_launch_file = ''
        has_astra_pkg = False

    camera_mode = LaunchConfiguration('camera_mode')
    target_per_class = LaunchConfiguration('target_per_class')
    auto_prelabel = LaunchConfiguration('auto_prelabel')

    declare_camera_mode = DeclareLaunchArgument(
        'camera_mode',
        default_value='astra',
        description="Camera source: 'astra' (Orbbec Astra Pro) or 'webcam'",
    )
    declare_target = DeclareLaunchArgument(
        'target_per_class',
        default_value='500',
        description='Target image count per color class before auto-pausing',
    )
    declare_prelabel = DeclareLaunchArgument(
        'auto_prelabel',
        default_value='true',
        description='Automatically generate draft YOLO .txt bounding boxes while capturing',
    )

    actions = [
        declare_camera_mode,
        declare_target,
        declare_prelabel,
    ]

    if has_astra_pkg:
        start_astra = PythonExpression(["'", camera_mode, "' == 'astra'"])
        actions.append(
            IncludeLaunchDescription(
                AnyLaunchDescriptionSource(astra_launch_file),
                launch_arguments={
                    'depth_registration': 'true',
                    'enable_depth': 'true',
                    'enable_point_cloud': 'false',
                    'enable_colored_point_cloud': 'false',
                    'color_fps': '30',
                    'depth_fps': '30',
                    'enable_ir': 'false',
                    'publish_tf': 'false',
                }.items(),
                condition=IfCondition(start_astra),
            )
        )

    collector_node = Node(
        package='mecanum_description',
        executable='astra_dataset_collector.py',
        name='astra_dataset_collector',
        output='screen',
        parameters=[{
            'camera_mode': camera_mode,
            'target_per_class': ParameterValue(target_per_class, value_type=int),
            'auto_prelabel': ParameterValue(auto_prelabel, value_type=bool),
        }],
    )

    actions.append(collector_node)
    return LaunchDescription(actions)
