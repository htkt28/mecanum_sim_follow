"""Launch Option 2: Custom-Trained YOLO11n Object Tracker + 3-DOF Mecanum Follower."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import AnyLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    """Generate launch description for Option 2 Custom YOLO Object Following."""
    try:
        astra_pkg = get_package_share_directory('astra_camera')
        astra_launch_file = os.path.join(astra_pkg, 'launch', 'astra_pro.launch.xml')
        has_astra_pkg = True
    except Exception:
        astra_launch_file = ''
        has_astra_pkg = False

    camera_mode = LaunchConfiguration('camera_mode')
    use_compressed = LaunchConfiguration('use_compressed')
    show_gui = LaunchConfiguration('show_gui')
    model_path = LaunchConfiguration('model_path')
    classes_path = LaunchConfiguration('classes_path')
    target_class = LaunchConfiguration('target_class')
    target_color = LaunchConfiguration('target_color')
    auto_lock_moving = LaunchConfiguration('auto_lock_moving')
    enable_follower = LaunchConfiguration('enable_follower')
    target_dist = LaunchConfiguration('target_dist')
    fps = LaunchConfiguration('fps')

    declare_args = [
        DeclareLaunchArgument(
            'camera_mode',
            default_value='astra',
            description="Camera source: 'astra', 'remote_astra', or 'webcam'",
        ),
        DeclareLaunchArgument(
            'use_compressed',
            default_value='false',
            description='Use /camera/color/image_raw/compressed over Wi-Fi',
        ),
        DeclareLaunchArgument(
            'show_gui',
            default_value='true',
            description='Show interactive OpenCV window (Click: Lock | M: AutoMotion | F: Color)',
        ),
        DeclareLaunchArgument(
            'model_path',
            default_value='',
            description='Optional path to custom_objects.onnx (auto-detected in models/ if empty)',
        ),
        DeclareLaunchArgument(
            'classes_path',
            default_value='',
            description='Optional path to custom_classes.txt (auto-detected in models/ if empty)',
        ),
        DeclareLaunchArgument(
            'target_class',
            default_value='ANY',
            description='Filter by custom class name (e.g. hop_vuong, hop_chu_nhat, or ANY)',
        ),
        DeclareLaunchArgument(
            'target_color',
            default_value='ANY',
            description='Filter by HSV color: ANY, DO, VANG, XANH_LA, XANH_DUONG, TRANG',
        ),
        DeclareLaunchArgument(
            'auto_lock_moving',
            default_value='true',
            description='Auto-lock onto matching object that starts moving',
        ),
        DeclareLaunchArgument(
            'enable_follower',
            default_value='false',
            description='Enable 3-DOF Mecanum /cmd_vel follower + LiDAR shield',
        ),
        DeclareLaunchArgument(
            'target_dist',
            default_value='0.80',
            description='Desired standoff distance (meters) from target object',
        ),
        DeclareLaunchArgument(
            'fps',
            default_value='15',
            description='Astra Pro RGB and Depth frame rate',
        ),
    ]

    actions = list(declare_args)
    if has_astra_pkg:
        start_local_astra = PythonExpression(["'", camera_mode, "' == 'astra'"])
        actions.append(
            IncludeLaunchDescription(
                AnyLaunchDescriptionSource(astra_launch_file),
                launch_arguments={
                    'depth_registration': 'true',
                    'enable_point_cloud': 'false',
                    'enable_colored_point_cloud': 'false',
                    'color_fps': fps,
                    'depth_fps': fps,
                    'enable_ir': 'false',
                }.items(),
                condition=IfCondition(start_local_astra),
            )
        )

    node_yolo_obj_tracker = Node(
        package='mecanum_description',
        executable='astra_yolo_object_tracker.py',
        name='astra_yolo_object_tracker',
        output='screen',
        parameters=[{
            'camera_mode': camera_mode,
            'use_compressed': use_compressed,
            'show_gui': show_gui,
            'model_path': model_path,
            'classes_path': classes_path,
            'target_class': target_class,
            'target_color': target_color,
            'auto_lock_moving': auto_lock_moving,
        }],
    )

    node_object_follower = Node(
        package='mecanum_description',
        executable='astra_object_follower.py',
        name='astra_custom_object_follower',
        output='screen',
        parameters=[{'target_dist_m': target_dist}],
        condition=IfCondition(enable_follower),
    )

    return LaunchDescription(actions + [node_yolo_obj_tracker, node_object_follower])
