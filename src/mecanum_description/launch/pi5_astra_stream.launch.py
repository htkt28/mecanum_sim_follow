"""Launch Orbbec Astra Pro + Compressed RGB-D (JPEG + 16-bit PNG Depth) Streamer on Pi 5."""

import os
import sys

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, LogInfo, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import AnyLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _fastdds_unicast import setup_fastdds_wifi_unicast  # noqa: E402, I100


def generate_launch_description():
    """Start Astra Pro driver (if available) and compressed RGB-D streamer for Wi-Fi remote AI."""
    try:
        astra_pkg = get_package_share_directory('astra_camera')
        astra_launch_file = os.path.join(astra_pkg, 'launch', 'astra_pro.launch.xml')
        has_astra_pkg = True
    except Exception:
        astra_launch_file = ''
        has_astra_pkg = False

    mode = LaunchConfiguration('mode')
    fps = LaunchConfiguration('fps')
    jpeg_quality = LaunchConfiguration('jpeg_quality')
    png_compression = LaunchConfiguration('png_compression')
    video_device = LaunchConfiguration('video_device')

    actions = [
        DeclareLaunchArgument(
            'mode',
            default_value='astra_republish' if has_astra_pkg else 'v4l2_rgb',
            description="Streaming mode: 'astra_republish' (RGB + 16-bit Depth) or 'v4l2_rgb'",
        ),
        DeclareLaunchArgument(
            'fps',
            default_value='15',
            description='Target RGB-D capture and Wi-Fi stream frame rate',
        ),
        DeclareLaunchArgument(
            'jpeg_quality',
            default_value='78',
            description='JPEG quality (1-100) for /camera/color/image_raw/compressed',
        ),
        DeclareLaunchArgument(
            'png_compression',
            default_value='1',
            description='Lossless PNG compression level (0-9) for 16-bit depth',
        ),
        DeclareLaunchArgument(
            'video_device',
            default_value='0',
            description='V4L2 video index when mode:=v4l2_rgb',
        ),
    ]

    if has_astra_pkg:
        start_astra = PythonExpression(["'", mode, "' == 'astra_republish'"])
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
                condition=IfCondition(start_astra),
            )
        )
    else:
        actions.append(
            LogInfo(
                msg='[pi5_astra_stream] astra_camera package not installed -> using v4l2_rgb mode'
            )
        )

    streamer_node = Node(
        package='mecanum_description',
        executable='pi5_astra_rgbd_streamer.py',
        name='pi5_astra_rgbd_streamer',
        output='screen',
        parameters=[{
            'mode': mode,
            'max_fps': ParameterValue(fps, value_type=float),
            'jpeg_quality': ParameterValue(jpeg_quality, value_type=int),
            'png_compression': ParameterValue(png_compression, value_type=int),
            'video_device': ParameterValue(video_device, value_type=int),
        }],
    )
    actions.append(OpaqueFunction(function=lambda _ctx, *_a, **_k: setup_fastdds_wifi_unicast()))
    actions.append(streamer_node)
    return LaunchDescription(actions)
