"""Launch Orbbec Astra Pro + Compressed RGB-D (JPEG + 16-bit PNG Depth) Streamer on Pi 5."""

import glob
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


def _inject_local_openni2_env() -> None:
    """Expose user-space OpenNI2 / libuvc / ROS Jazzy shared libraries under .local_deps."""
    for base in (
        os.path.expanduser('~/mecanum_sim_ws/.local_deps'),
        os.path.expanduser('~/mecanum_box_follower_ws/.local_deps'),
    ):
        for lib_dir in (
            os.path.join(base, 'usr', 'lib', 'aarch64-linux-gnu'),
            os.path.join(base, 'opt', 'ros', 'jazzy', 'lib'),
        ):
            if os.path.isdir(lib_dir):
                cur_ld = os.environ.get('LD_LIBRARY_PATH', '')
                if lib_dir not in cur_ld.split(':'):
                    os.environ['LD_LIBRARY_PATH'] = f'{lib_dir}:{cur_ld}' if cur_ld else lib_dir
        redist = os.path.join(base, 'usr', 'lib', 'aarch64-linux-gnu', 'OpenNI2', 'Drivers')
        if os.path.isdir(redist) and not os.environ.get('OPENNI2_REDIST'):
            os.environ['OPENNI2_REDIST'] = redist


def _astra_ir_usb_ready() -> bool:
    """Return False only when an Orbbec 2bc5:04xx IR Depth USB exists without write access."""
    for dev_dir in glob.glob('/sys/bus/usb/devices/*'):
        vid_f = os.path.join(dev_dir, 'idVendor')
        pid_f = os.path.join(dev_dir, 'idProduct')
        if not (os.path.isfile(vid_f) and os.path.isfile(pid_f)):
            continue
        try:
            with open(vid_f, encoding='utf-8') as fv, open(pid_f, encoding='utf-8') as fp:
                vid = fv.read().strip().lower()
                pid = fp.read().strip().lower()
            if vid == '2bc5' and pid.startswith('04'):
                with open(os.path.join(dev_dir, 'busnum'), encoding='utf-8') as fb:
                    bus = int(fb.read().strip())
                with open(os.path.join(dev_dir, 'devnum'), encoding='utf-8') as fd:
                    dev = int(fd.read().strip())
                return os.access(f'/dev/bus/usb/{bus:03d}/{dev:03d}', os.R_OK | os.W_OK)
        except Exception:
            continue
    return True


def generate_launch_description():
    """Start Astra Pro driver (if available) and compressed RGB-D streamer for Wi-Fi remote AI."""
    _inject_local_openni2_env()
    astra_launch_file = ''
    has_astra_pkg = False
    try:
        astra_pkg = get_package_share_directory('astra_camera')
        cand_xml = os.path.join(astra_pkg, 'launch', 'astra_pro.launch.xml')
        if os.path.isfile(cand_xml):
            astra_launch_file = cand_xml
            has_astra_pkg = True
    except Exception:
        pass
    if not has_astra_pkg:
        cand_prefixes = [
            os.path.expanduser('~/mecanum_box_follower_ws/install/astra_camera'),
            os.path.expanduser('~/mecanum_sim_ws/install/astra_camera'),
            os.path.expanduser('~/mecanum_sim_follow/install/astra_camera'),
        ]
        for pref in cand_prefixes:
            fallback_xml = os.path.join(
                pref, 'share', 'astra_camera', 'launch', 'astra_pro.launch.xml'
            )
            if os.path.isfile(fallback_xml):
                msgs_pref = os.path.join(os.path.dirname(pref), 'astra_camera_msgs')
                for p_entry in (pref, msgs_pref):
                    if not os.path.isdir(p_entry):
                        continue
                    cur_ament = os.environ.get('AMENT_PREFIX_PATH', '')
                    if p_entry not in cur_ament.split(':'):
                        os.environ['AMENT_PREFIX_PATH'] = (
                            f'{p_entry}:{cur_ament}' if cur_ament else p_entry
                        )
                    p_lib = os.path.join(p_entry, 'lib')
                    cur_ld = os.environ.get('LD_LIBRARY_PATH', '')
                    if os.path.isdir(p_lib) and p_lib not in cur_ld.split(':'):
                        os.environ['LD_LIBRARY_PATH'] = f'{p_lib}:{cur_ld}' if cur_ld else p_lib
                astra_launch_file = fallback_xml
                has_astra_pkg = True
                break
    else:
        astra_share = get_package_share_directory('astra_camera')
        astra_pref = os.path.dirname(os.path.dirname(astra_share))
        astra_lib = os.path.join(astra_pref, 'lib')
        cur_ld = os.environ.get('LD_LIBRARY_PATH', '')
        if os.path.isdir(astra_lib) and astra_lib not in cur_ld.split(':'):
            os.environ['LD_LIBRARY_PATH'] = f'{astra_lib}:{cur_ld}' if cur_ld else astra_lib

    if has_astra_pkg and not _astra_ir_usb_ready():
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

    actions.append(OpaqueFunction(function=lambda _ctx, *_a, **_k: setup_fastdds_wifi_unicast()))

    if has_astra_pkg:
        start_astra = PythonExpression(["'", mode, "' == 'astra_republish'"])
        actions.append(
            IncludeLaunchDescription(
                AnyLaunchDescriptionSource(astra_launch_file),
                launch_arguments={
                    'depth_registration': 'true',
                    'enable_depth': 'true',
                    'enable_color': 'true',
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
    actions.append(streamer_node)
    return LaunchDescription(actions)
