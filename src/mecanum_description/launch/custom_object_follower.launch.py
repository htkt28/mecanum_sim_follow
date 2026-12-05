"""Launch Option 2 (Armless 2-Tier Mecanum): YOLO11n Tracker + 3-DOF DWB / Nav2-DWB Follower."""

import os
import sys

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    LogInfo,
    OpaqueFunction,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import (
    AnyLaunchDescriptionSource,
    PythonLaunchDescriptionSource,
)
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _fastdds_unicast import (  # noqa: E402, I100
    setup_fastdds_wifi_unicast,
    setup_virtualbox_gui_env,
)


def generate_launch_description():
    """Generate launch description for Armless Option 2 Custom YOLO Object Following with DWB."""
    pkg_path = get_package_share_directory('mecanum_description')
    default_dwb_params = os.path.join(pkg_path, 'config', 'nav2_params_dwb.yaml')
    default_map = os.path.join(pkg_path, 'maps', 'my_gazebo_map.yaml')
    nav_launch_file = os.path.join(pkg_path, 'launch', 'navigation.launch.py')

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
    controller_mode = LaunchConfiguration('controller_mode')
    launch_nav2_dwb = LaunchConfiguration('launch_nav2_dwb')
    nav2_params_file = LaunchConfiguration('nav2_params_file')
    nav2_global_frame = LaunchConfiguration('nav2_global_frame')
    use_sim_time = LaunchConfiguration('use_sim_time')
    slam = LaunchConfiguration('slam')
    map_yaml = LaunchConfiguration('map')
    rviz = LaunchConfiguration('rviz')
    target_dist = LaunchConfiguration('target_dist')
    max_detect_dist = LaunchConfiguration('max_detect_dist')
    fallback_box_diag_m = LaunchConfiguration('fallback_box_diag_m')
    flip_camera_180 = LaunchConfiguration('flip_camera_180')
    fps = LaunchConfiguration('fps')

    declare_args = [
        DeclareLaunchArgument(
            'camera_mode',
            default_value='astra',
            description="Camera source: 'astra', 'remote_astra', 'gazebo', or 'webcam'",
        ),
        DeclareLaunchArgument(
            'use_compressed',
            default_value='false',
            description='Use compressed RGB + 16-bit PNG Depth topics over Wi-Fi',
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
            'controller_mode',
            default_value='dwb',
            description="Local controller: 'dwb' (built-in 3-DOF DWB), 'nav2_dwb', or 'astar_pid'",
        ),
        DeclareLaunchArgument(
            'launch_nav2_dwb',
            default_value='false',
            description='Also launch Nav2 stack with nav2_params_dwb.yaml for nav2_dwb mode',
        ),
        DeclareLaunchArgument(
            'nav2_params_file',
            default_value=default_dwb_params,
            description='Nav2 DWB parameters YAML file used when launch_nav2_dwb:=true',
        ),
        DeclareLaunchArgument(
            'nav2_global_frame',
            default_value='map',
            description='Global frame for nav2_dwb standoff goals (map with odom fallback)',
        ),
        DeclareLaunchArgument(
            'use_sim_time',
            default_value='false',
            description='Use simulation clock (true for Gazebo, false for real robot)',
        ),
        DeclareLaunchArgument(
            'slam',
            default_value='true',
            description='Run SLAM alongside Nav2 when launch_nav2_dwb:=true',
        ),
        DeclareLaunchArgument(
            'map',
            default_value=default_map,
            description='Map YAML path when launch_nav2_dwb:=true and slam:=false',
        ),
        DeclareLaunchArgument(
            'rviz',
            default_value='true',
            description='Launch RViz2 when launch_nav2_dwb:=true',
        ),
        DeclareLaunchArgument(
            'target_dist',
            default_value='0.55',
            description='Desired standoff distance (m) from rear-mast camera (~28cm from nose)',
        ),
        DeclareLaunchArgument(
            'max_detect_dist',
            default_value='1.60',
            description='Maximum detection distance (meters) so far clutter is ignored',
        ),
        DeclareLaunchArgument(
            'cam_x_offset_m',
            default_value='-0.113',
            description='Camera RGB lens X in base_link (-0.113m horizontal on 30cm rear mast)',
        ),
        DeclareLaunchArgument(
            'cam_y_offset_m',
            default_value='auto',
            description="Camera RGB lens Y in base_link ('auto': +0.0125 upright, -0.0125 flip)",
        ),
        DeclareLaunchArgument(
            'cam_pitch_deg',
            default_value='0.0',
            description='Downward camera pitch angle (degrees, 0.0 deg parallel to ground)',
        ),
        DeclareLaunchArgument(
            'fallback_box_diag_m',
            default_value='0.065',
            description='Fallback target diagonal (m, 0.065m for 4x4x4cm cube) when no Depth',
        ),
        DeclareLaunchArgument(
            'flip_camera_180',
            default_value='false',
            description='Keep false for upright Astra Pro camera on rear 30cm mast',
        ),
        DeclareLaunchArgument(
            'fps',
            default_value='15',
            description='Astra Pro RGB and Depth frame rate',
        ),
        DeclareLaunchArgument(
            'pi_ip',
            default_value='auto',
            description="Optional explicit Raspberry Pi 5 IP (or 'auto' discovery)",
        ),
    ]

    def _build_nodes(context, *_a, **_k):
        raw_flip = flip_camera_180.perform(context).strip().lower()
        resolved_flip = raw_flip in ('true', '1', 'yes')
        cam_x = float(LaunchConfiguration('cam_x_offset_m').perform(context).strip())
        raw_y = LaunchConfiguration('cam_y_offset_m').perform(context).strip().lower()
        cam_y = (-0.0125 if resolved_flip else 0.0125) if raw_y in ('', 'auto') else float(raw_y)
        cam_pitch = float(LaunchConfiguration('cam_pitch_deg').perform(context).strip())
        cmode_val = camera_mode.perform(context).strip().lower()
        foll_val = enable_follower.perform(context).strip().lower() in ('true', '1', 'yes')
        sim_val = (
            use_sim_time.perform(context).strip().lower() in ('true', '1', 'yes')
            or cmode_val == 'gazebo'
        )
        explicit_pi = LaunchConfiguration('pi_ip').perform(context).strip()
        vbox_gui_actions = list(setup_virtualbox_gui_env())
        dds_actions = (
            list(setup_fastdds_wifi_unicast(explicit_peer_ip=explicit_pi))
            if (not sim_val and (cmode_val == 'remote_astra' or foll_val))
            else []
        )

        return vbox_gui_actions + dds_actions + [
            LogInfo(
                msg=(
                    f'[Option2 Armless Rear-Mast] cam_x={cam_x:+.3f}m cam_y={cam_y:+.4f}m '
                    f'pitch={cam_pitch:.1f}deg flip180={resolved_flip} sim={sim_val}'
                )
            ),
            Node(
                package='mecanum_description',
                executable='astra_yolo_object_tracker.py',
                name='astra_yolo_object_tracker',
                output='screen',
                parameters=[{
                    'use_sim_time': sim_val,
                    'camera_mode': camera_mode,
                    'use_compressed': use_compressed,
                    'show_gui': show_gui,
                    'model_path': model_path,
                    'classes_path': classes_path,
                    'target_class': target_class,
                    'target_color': target_color,
                    'auto_lock_moving': auto_lock_moving,
                    'max_depth_m': ParameterValue(max_detect_dist, value_type=float),
                    'fallback_box_diag_m': fallback_box_diag_m,
                    'flip_camera_180': resolved_flip,
                    'cam_x_offset_m': cam_x,
                    'cam_y_offset_m': cam_y,
                    'cam_pitch_deg': cam_pitch,
                }],
            ),
            Node(
                package='mecanum_description',
                executable='astra_object_follower.py',
                name='astra_custom_object_follower',
                output='screen',
                parameters=[{
                    'use_sim_time': sim_val,
                    'controller_mode': controller_mode,
                    'nav2_global_frame': nav2_global_frame,
                    'target_dist_m': target_dist,
                    'cam_x_offset_m': cam_x,
                    'cam_y_offset_m': cam_y,
                    'cam_pitch_deg': cam_pitch,
                }],
                condition=IfCondition(enable_follower),
            ),
        ]

    actions = list(declare_args) + [OpaqueFunction(function=_build_nodes)]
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

    actions.append(
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(nav_launch_file),
            launch_arguments={
                'use_sim_time': use_sim_time,
                'slam': slam,
                'map': map_yaml,
                'params_file': nav2_params_file,
                'rviz': rviz,
            }.items(),
            condition=IfCondition(launch_nav2_dwb),
        )
    )

    return LaunchDescription(actions)
