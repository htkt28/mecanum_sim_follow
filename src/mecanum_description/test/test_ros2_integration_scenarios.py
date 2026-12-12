"""Comprehensive ROS 2 node, closed-loop scenario, edge-case, launch, and URDF tests."""

import importlib.util
import math
import os
import pty
import subprocess
import xml.etree.ElementTree as ET

import cv2
from cv_bridge import CvBridge
from geometry_msgs.msg import Point, PoseStamped, Twist
from nav_msgs.msg import Odometry
import numpy as np
import pytest
import rclpy
from rclpy.parameter import Parameter
from sensor_msgs.msg import CameraInfo, CompressedImage, LaserScan
from std_msgs.msg import String


PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(PKG_ROOT, 'scripts')
LAUNCH_DIR = os.path.join(PKG_ROOT, 'launch')
URDF_DIR = os.path.join(PKG_ROOT, 'urdf')


def _load_module(path: str, alias: str):
    """Load a Python module from an explicit file path."""
    spec = importlib.util.spec_from_file_location(alias, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


esp32_bridge = _load_module(os.path.join(SCRIPTS_DIR, 'esp32_bridge.py'), 'it_esp32_bridge')
follower = _load_module(os.path.join(SCRIPTS_DIR, 'astra_object_follower.py'), 'it_follower')
lidar_filter = _load_module(os.path.join(SCRIPTS_DIR, 'lidar_scan_filter.py'), 'it_lidar')
tracker = _load_module(os.path.join(SCRIPTS_DIR, 'astra_yolo_object_tracker.py'), 'it_tracker')
streamer = _load_module(os.path.join(SCRIPTS_DIR, 'pi5_astra_rgbd_streamer.py'), 'it_streamer')


@pytest.fixture(scope='module', autouse=True)
def _rclpy_session():
    """Initialize and tear down rclpy once for all integration tests in this module."""
    if not rclpy.ok():
        rclpy.init()
    yield
    if rclpy.ok():
        rclpy.shutdown()


def _make_odom_msg(x: float, y: float, yaw: float) -> Odometry:
    """Create a planar Odometry message."""
    msg = Odometry()
    msg.pose.pose.position.x = float(x)
    msg.pose.pose.position.y = float(y)
    msg.pose.pose.orientation.z = math.sin(yaw * 0.5)
    msg.pose.pose.orientation.w = math.cos(yaw * 0.5)
    return msg


def _make_scan_from_world_obs(
    robot_x: float,
    robot_y: float,
    robot_yaw: float,
    world_obs: list[tuple[float, float]],
    n_rays: int = 360,
    laser_x_offset: float = -0.01,
    laser_yaw: float = math.pi,
) -> LaserScan:
    """Synthesize a 360-deg LD14 LaserScan in laser_frame from world obstacle points."""
    msg = LaserScan()
    msg.angle_min = -math.pi
    msg.angle_increment = (2.0 * math.pi) / float(n_rays)
    msg.range_min = 0.15
    msg.range_max = 8.0
    ranges = [float('inf')] * n_rays

    cy = math.cos(robot_yaw)
    sy = math.sin(robot_yaw)
    for ox, oy in world_obs:
        dx = ox - robot_x
        dy = oy - robot_y
        xb = dx * cy + dy * sy
        yb = -dx * sy + dy * cy
        lx_b = xb - laser_x_offset
        ly_b = yb
        r = math.hypot(lx_b, ly_b)
        if not (0.15 <= r <= 8.0):
            continue
        ang_base = math.atan2(ly_b, lx_b)
        ang_laser = math.atan2(math.sin(ang_base - laser_yaw), math.cos(ang_base - laser_yaw))
        idx = int(round((ang_laser - msg.angle_min) / msg.angle_increment)) % n_rays
        if r < ranges[idx]:
            ranges[idx] = r

    msg.ranges = ranges
    return msg


# ============================================================================
# 1. ESP32 Bridge PTY Serial Integration, Burst, Reset, Watchdog & ZUPT
# ============================================================================

def test_esp32_bridge_pty_burst_reset_zupt_and_watchdog(monkeypatch):
    """Exercise Esp32MecanumBridge end-to-end over a real POSIX PTY serial device."""
    master_fd, slave_fd = pty.openpty()
    slave_name = os.ttyname(slave_fd)

    fake_now = [100.0]
    monkeypatch.setattr(esp32_bridge.time, 'monotonic', lambda: fake_now[0])

    node = None
    try:
        orig_init = esp32_bridge.Esp32MecanumBridge.__init__

        def _patched_init(self):
            orig_init(self)

        monkeypatch.setattr(esp32_bridge.Esp32MecanumBridge, '__init__', _patched_init)
        node = esp32_bridge.Esp32MecanumBridge()
        # Reconnect onto our real PTY slave path
        node._close_fd()
        node.port_name = slave_name
        node.last_reconnect_attempt = 0.0
        node.connect_serial()
        assert node.ser_fd is not None

        # A. Calibrate ZUPT bias over 40 stationary frames with +0.03 rad/s gyro drift
        frame_0 = 'D,0.000,0.000,0.000,0.000,0.030,0.0,0.0,9.81,0.000,0.000,0.000,0.000\n'
        for _ in range(42):
            fake_now[0] += 0.025
            os.write(master_fd, frame_0.encode('ascii'))
            node.read_serial_loop()
        assert node.bias_samples == 40
        assert node.gyro_bias_z == pytest.approx(0.030, abs=1e-4)
        assert node.yaw_imu == pytest.approx(0.0, abs=1e-5)

        # B. Gentle manual twist (+0.15 rad/s, delta=0.12 > 0.08 ZUPT cap) must NOT corrupt bias
        fake_now[0] += 0.05
        os.write(
            master_fd,
            b'D,0.000,0.000,0.000,0.000,0.150,0.0,0.0,9.81,0.000,0.000,0.000,0.000\n',
        )
        node.read_serial_loop()
        assert node.gyro_bias_z == pytest.approx(0.030, abs=1e-4)
        assert node.yaw_imu == pytest.approx((0.150 - 0.030) * 0.05, abs=1e-4)

        # C. Burst of 4 valid frames + malformed garbage in a single OS read buffer
        # Each frame rotates all 4 wheels by +0.5 rad (dx = 4 * 0.5 * 0.0485 = 0.097m)
        # while gz = 0.230 (gz_clean = 0.200) over total 0.10s -> 0.025s per frame
        fake_now[0] += 0.10
        burst = (
            b'CORRUPT_LINE\n'
            b'D,bad,data,here\n'
            b'D,0.1,0.0,0.0,0.0,0.230,0,0,9.81,0.5,0.5,0.5,0.5\n'
            b'D,0.1,0.0,0.0,0.0,0.230,0,0,9.81,1.0,1.0,1.0,1.0\n'
            b'D,0.1,0.0,0.0,0.0,0.230,0,0,9.81,1.5,1.5,1.5,1.5\n'
            b'D,0.1,0.0,0.0,0.0,0.230,0,0,9.81,2.0,2.0,2.0,2.0\n'
        )
        yaw_before = node.yaw_imu
        os.write(master_fd, burst)
        node.read_serial_loop()
        assert node.x == pytest.approx(2.0 * 0.0485, abs=1e-4)
        assert node.yaw_imu == pytest.approx(yaw_before + 0.200 * 0.10, abs=1e-4)

        # D. Unannounced encoder reset jump (2.0 -> 20.0 rad) must NOT teleport odometry
        x_before = node.x
        fake_now[0] += 0.025
        os.write(
            master_fd,
            b'D,0.0,0.0,0.0,0.0,0.030,0,0,9.81,20.0,20.0,20.0,20.0\n',
        )
        node.read_serial_loop()
        assert node.x == pytest.approx(x_before, abs=1e-6)

        # E. #INFO,MPU6050_READY must reset pose/bias and transmit 'R\n' back to ESP32
        os.write(master_fd, b'#INFO,MPU6050_READY\n')
        node.read_serial_loop()
        assert node.x == 0.0 and node.y == 0.0 and node.yaw_odom == 0.0
        assert node.prev_wheel_pos is None
        tx_back = os.read(master_fd, 256)
        assert b'R\n' in tx_back

        # F. Watchdog timeout (0.45s): ramp up under /cmd_vel, then drop link -> smooth stop
        twist = Twist()
        twist.linear.x = 0.20
        twist.linear.y = -0.10
        node.last_ramp_time = fake_now[0]
        for _ in range(15):
            fake_now[0] += 0.05
            node.cmd_vel_callback(twist)
        assert node.cmd_active is True
        assert node.sent_cmd[0] > 0.15
        assert node.sent_cmd[1] < -0.05

        # Stop sending /cmd_vel and advance past 0.45s timeout
        fake_now[0] += 0.50
        for _ in range(25):
            node.send_cmd_keepalive()
            fake_now[0] += 0.05
        assert node.cmd_active is False
        assert node.sent_cmd == (0.0, 0.0, 0.0)
        # Drain PTY tx and confirm final zero command was transmitted
        tx_cmds = os.read(master_fd, 8192).decode('ascii', errors='ignore')
        assert 'V,0.000,0.000,0.000\n' in tx_cmds
    finally:
        if node is not None:
            node._close_fd()
            node.destroy_node()
        os.close(master_fd)
        os.close(slave_fd)


def test_delta_encoder_closed_square_and_circular_arc():
    """Verify RK2 delta-encoder integration returns to origin on square and tracks circular arc."""
    r = 0.0485
    lxy = 0.275
    x = y = yaw = 0.0

    # 1. Closed 1m x 1m holonomic square: +X, +Y, -X, -Y
    step_rad = 1.0 / r
    moves = [
        (step_rad, step_rad, step_rad, step_rad),
        (-step_rad, step_rad, step_rad, -step_rad),
        (-step_rad, -step_rad, -step_rad, -step_rad),
        (step_rad, -step_rad, -step_rad, step_rad),
    ]
    for dfl, dfr, drl, drr in moves:
        x, y, yaw = esp32_bridge.integrate_mecanum_wheel_delta(
            x, y, yaw, dfl, dfr, drl, drr, wheel_radius=r, lx_plus_ly=lxy
        )
    assert x == pytest.approx(0.0, abs=1e-6)
    assert y == pytest.approx(0.0, abs=1e-6)
    assert yaw == pytest.approx(0.0, abs=1e-6)

    # 2. Quarter-circle arc of radius R = 1.0m (vx=0.2 m/s, wz=0.2 rad/s over t = pi/0.4 s)
    vx, wz = 0.20, 0.20
    n_steps = 100
    dt = (math.pi / 2.0) / wz / n_steps
    for _ in range(n_steps):
        dfl = (vx - lxy * wz) * dt / r
        dfr = (vx + lxy * wz) * dt / r
        drl = (vx - lxy * wz) * dt / r
        drr = (vx + lxy * wz) * dt / r
        x, y, yaw = esp32_bridge.integrate_mecanum_wheel_delta(
            x, y, yaw, dfl, dfr, drl, drr, wheel_radius=r, lx_plus_ly=lxy
        )
    # Analytical endpoint of quarter circle of radius R=1.0 starting at (0,0) heading +X is (1, 1)
    assert x == pytest.approx(1.0, abs=1e-3)
    assert y == pytest.approx(1.0, abs=1e-3)
    assert yaw == pytest.approx(math.pi / 2.0, abs=1e-5)


# ============================================================================
# 2. AstraMecanumFollower Closed-Loop Simulation & Extreme Planner Edge Cases
# ============================================================================

def test_follower_closed_loop_clear_approach_and_unlock_braking(monkeypatch):
    """Simulate full 20Hz closed-loop approach to a stationary box then smooth unlock braking."""
    fake_now = [50.0]
    monkeypatch.setattr(follower.time, 'monotonic', lambda: fake_now[0])

    node = follower.AstraMecanumFollower()
    published_twists: list[Twist] = []
    node.cmd_pub.publish = lambda msg: published_twists.append(msg)

    try:
        rx, ry, ryaw = 0.0, 0.0, 0.0
        box_wx, box_wy = 2.0, 0.25
        dt = 0.05

        for _ in range(220):
            fake_now[0] += dt
            node.ekf_odom_cb(_make_odom_msg(rx, ry, ryaw))
            # Project box into 0-deg horizontal rear-mast camera (-0.113, +0.0125, 0.511)
            dx, dy = box_wx - rx, box_wy - ry
            cy, sy = math.cos(ryaw), math.sin(ryaw)
            xb = dx * cy + dy * sy
            yb = -dx * sy + dy * cy
            z_opt = xb - (-0.113)
            y_opt = 0.0
            x_opt = -(yb - 0.0125)
            if z_opt > 0.20:
                ps = PoseStamped()
                ps.pose.position.x = x_opt
                ps.pose.position.y = y_opt
                ps.pose.position.z = z_opt
                node.target_pose_cb(ps)

            node.scan_cb(_make_scan_from_world_obs(rx, ry, ryaw, []))
            node.control_loop()
            assert published_twists
            cmd = published_twists[-1]
            # Verify holonomic wheel cap never violated
            peak = abs(cmd.linear.x) + abs(cmd.linear.y) + 0.275 * abs(cmd.angular.z)
            assert peak <= 0.24 + 1e-4

            # Integrate robot kinematics
            rx += (cmd.linear.x * math.cos(ryaw) - cmd.linear.y * math.sin(ryaw)) * dt
            ry += (cmd.linear.x * math.sin(ryaw) + cmd.linear.y * math.cos(ryaw)) * dt
            ryaw = follower.wrap_angle(ryaw + cmd.angular.z * dt)

        # Robot must converge to standoff distance (0.85 - 0.113 = 0.737m from base_link)
        dist_final = math.hypot(box_wx - rx, box_wy - ry)
        bearing_final = follower.wrap_angle(math.atan2(box_wy - ry, box_wx - rx) - ryaw)
        assert dist_final == pytest.approx(0.737, abs=0.08)
        assert abs(bearing_final) < 0.08
        assert abs(published_twists[-1].linear.x) < 0.02
        assert abs(published_twists[-1].linear.y) < 0.02

        # Now accelerate toward a far target, then send unlock (z = -1.0) -> smooth braking to 0
        ps_far = PoseStamped()
        ps_far.pose.position.x = 0.0
        ps_far.pose.position.z = 2.5
        for _ in range(15):
            fake_now[0] += dt
            node.ekf_odom_cb(_make_odom_msg(rx, ry, ryaw))
            node.target_pose_cb(ps_far)
            node.control_loop()
        assert node.prev_vx > 0.10

        ps_stop = PoseStamped()
        ps_stop.pose.position.z = -1.0
        node.target_pose_cb(ps_stop)
        assert node.has_world_target is False
        # Must not drop instantly in 1 step, and must reach exact 0 within 0.6s
        fake_now[0] += dt
        node.control_loop()
        assert 0.0 < node.prev_vx < 0.18
        for _ in range(14):
            fake_now[0] += dt
            node.control_loop()
        assert node.prev_vx == 0.0 and node.prev_vy == 0.0 and node.prev_wz == 0.0
        assert node.was_moving is False
    finally:
        node.destroy_node()


def test_follower_closed_loop_occlusion_memory_and_astar_detour(monkeypatch):
    """Box becomes occluded behind a wall -> follower uses Odom memory + A* to route around."""
    fake_now = [200.0]
    monkeypatch.setattr(follower.time, 'monotonic', lambda: fake_now[0])

    node = follower.AstraMecanumFollower()
    published_twists: list[Twist] = []
    node.cmd_pub.publish = lambda msg: published_twists.append(msg)

    try:
        rx, ry, ryaw = 0.0, 0.0, 0.0
        box_wx = 2.3
        # Barrier wall at x=1.1, y in [-0.30, +0.30]
        wall_pts = [(1.1, y * 0.05) for y in range(-6, 7)]
        dt = 0.05

        # First 2 frames: box is visible before wall occludes it (0-deg horizontal rear mast)
        for _ in range(2):
            fake_now[0] += dt
            node.ekf_odom_cb(_make_odom_msg(rx, ry, ryaw))
            ps = PoseStamped()
            ps.pose.position.x = 0.0125
            ps.pose.position.y = 0.0
            ps.pose.position.z = box_wx - (-0.113)
            node.target_pose_cb(ps)
            node.scan_cb(_make_scan_from_world_obs(rx, ry, ryaw, wall_pts))
            node.control_loop()

        # Next 260 frames (13s < 18s memory): NO camera updates (occluded!), only LiDAR + Odom
        min_wall_dist = 999.0
        max_lat_disp = 0.0
        for _ in range(260):
            fake_now[0] += dt
            node.ekf_odom_cb(_make_odom_msg(rx, ry, ryaw))
            node.scan_cb(_make_scan_from_world_obs(rx, ry, ryaw, wall_pts))
            node.control_loop()
            cmd = published_twists[-1]
            rx += (cmd.linear.x * math.cos(ryaw) - cmd.linear.y * math.sin(ryaw)) * dt
            ry += (cmd.linear.x * math.sin(ryaw) + cmd.linear.y * math.cos(ryaw)) * dt
            ryaw = follower.wrap_angle(ryaw + cmd.angular.z * dt)

            d_wall = min(math.hypot(rx - wx, ry - wy) for wx, wy in wall_pts)
            min_wall_dist = min(min_wall_dist, d_wall)
            max_lat_disp = max(max_lat_disp, abs(ry))

        # Robot must detour laterally around wall without colliding and advance past wall
        assert max_lat_disp > 0.45
        assert min_wall_dist > 0.21
        assert rx > 1.25
    finally:
        node.destroy_node()


def test_planner_dead_end_and_invalid_lidar_edge_cases():
    """Verify A* survives total dead-ends, blocked goals, NaN/Inf scans, and min_points=2."""
    planner = follower.RollingGridAStarPlanner(res_m=0.05, hard_radius_m=0.23, soft_radius_m=0.40)

    # Completely enclose robot in a 1m x 1m box -> goal outside is unreachable (dead-end)
    cage = []
    for k in range(-10, 11):
        v = k * 0.05
        cage.extend([(0.5, v), (-0.5, v), (v, 0.5), (v, -0.5)])
    planner.update_from_points(cage, (2.0, 0.0))
    path = planner.plan(2.0, 0.0)
    assert len(path) >= 1
    assert path[0] == (0.0, 0.0)

    # Goal placed directly inside an obstacle cell -> snaps to nearest free cell
    obs = [(1.2, 0.0)]
    planner.update_from_points(obs, (2.5, 0.0))
    path2 = planner.plan(1.2, 0.0)
    assert len(path2) >= 2

    # Invalid LiDAR values (NaN, +/-Inf, self-hit <=0.14, far >=3.60) must produce 0 points
    bad_ranges = [float('nan'), float('inf'), float('-inf'), 0.0, 0.10, 0.14, 3.60, 12.0]
    pts, bf, br, bl, bri = follower.extract_scan_obstacles_and_bumpers(
        bad_ranges, angle_min=-math.pi, angle_increment=0.5
    )
    assert pts == []
    assert not any((bf, br, bl, bri))

    # All 4 sides bumper detection + safety_min_points=2 noise immunity
    # In base_link: front (+0.22,0.18), rear (-0.22,-0.18), left (0.18,0.22), right (-0.18,-0.22)
    def _to_laser(xb, yb):
        dx, dy = xb - (-0.01), yb
        r = math.hypot(dx, dy)
        ang = math.atan2(dy, dx) - math.pi
        return r, ang

    for side_idx, (xb, yb) in enumerate([
        (0.22, 0.18),   # front
        (-0.22, -0.18),  # rear
        (0.18, 0.22),   # left
        (-0.18, -0.22),  # right
    ]):
        r, ang = _to_laser(xb, yb)
        # 1 point with min_points=2 -> must NOT trigger
        _, *flags_1 = follower.extract_scan_obstacles_and_bumpers(
            [r], angle_min=ang, angle_increment=0.001, min_points=2
        )
        assert not any(flags_1)
        # 2 points with min_points=2 -> MUST trigger that exact side
        _, *flags_2 = follower.extract_scan_obstacles_and_bumpers(
            [r, r], angle_min=ang, angle_increment=0.001, min_points=2
        )
        assert flags_2[side_idx] is True

    # All 4 sides blocked -> zero linear output
    vx, vy, emerg = follower.apply_emergency_bumpers(0.15, -0.10, 0.2, True, True, True, True)
    assert emerg is True and vx == 0.0 and vy == 0.0


# ============================================================================
# 3. LiDAR Scan Filter Edge Cases (Wrap-around, Empty/NaN, Edge Preservation)
# ============================================================================

def test_lidar_filter_wraparound_nan_short_and_edge_preservation():
    """Verify seam wrap-around, NaN/short scans, and wall smoothing without edge blur."""
    node = object.__new__(lidar_filter.LidarScanFilter)
    params = {
        'min_range_m': 0.14,
        'max_range_m': 8.00,
        'min_intensity': 15.0,
        'isolated_speck_intensity': 40.0,
        'shadow_jump_m': 0.12,
        'planar_smooth_thresh_m': 0.055,
        'reinforce_thin_legs': True,
        'thin_leg_max_dist_m': 1.80,
        'thin_leg_bg_jump_m': 0.25,
    }

    class _P:
        def __init__(self, v):
            self.value = v

    node.get_parameter = lambda k: _P(params[k])

    # A. Very short scan (< 8 rays) and all-NaN scan must not crash
    short = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    assert np.array_equal(node.filter_ranges(short, None), short)
    all_nan = np.full(32, np.nan, dtype=np.float32)
    res_nan = node.filter_ranges(all_nan, None)
    assert np.all(np.isinf(res_nan))

    # B. Thin leg at wrap-around index 0 -> reinforces index n-1 and index 1
    n = 40
    wrap_r = np.full(n, 3.5, dtype=np.float32)
    wrap_i = np.full(n, 150.0, dtype=np.float32)
    wrap_r[0] = 0.90
    res_wrap = node.filter_ranges(wrap_r, wrap_i)
    assert float(res_wrap[0]) == pytest.approx(0.90, abs=0.02)
    assert float(res_wrap[n - 1]) == pytest.approx(0.91, abs=0.02)
    assert float(res_wrap[1]) == pytest.approx(0.91, abs=0.02)

    # C. Edge-preserving smoothing: noisy flat wall at 1.2m next to wall at 2.5m
    params['reinforce_thin_legs'] = False
    rng = np.random.default_rng(7)
    r_step = np.concatenate([
        1.20 + rng.normal(0.0, 0.015, 30),
        2.50 + rng.normal(0.0, 0.015, 30),
    ]).astype(np.float32)
    res_step = node.filter_ranges(r_step, None)
    # Interior variance on wall 1 drops significantly
    assert float(np.std(res_step[4:26])) < float(np.std(r_step[4:26]))
    # Sharp doorway boundary between index 29 (~1.2m) and index 30 (~2.5m) is NOT blurred!
    assert float(res_step[29]) < 1.26
    assert float(res_step[30]) > 2.44


def test_lidar_filter_rear_mast_mask_both_angle_conventions():
    """Verify rear camera-mast self-mask removes <=0.24m within +-12 deg around 0 deg."""
    node = object.__new__(lidar_filter.LidarScanFilter)
    params = {
        'min_range_m': 0.14,
        'max_range_m': 8.00,
        'min_intensity': 15.0,
        'isolated_speck_intensity': 40.0,
        'shadow_jump_m': 0.12,
        'planar_smooth_thresh_m': 0.055,
        'reinforce_thin_legs': True,
        'thin_leg_max_dist_m': 1.80,
        'thin_leg_bg_jump_m': 0.25,
        'rear_mast_mask_enable': True,
        'rear_mast_center_deg': 0.0,
        'rear_mast_half_angle_deg': 12.0,
        'rear_mast_max_dist_m': 0.24,
    }

    class _P:
        def __init__(self, v):
            self.value = v

    node.get_parameter = lambda k: _P(params[k])

    n = 360
    inc = (2.0 * math.pi) / n

    # Test BOTH [-pi, +pi] (Gazebo) and [0, 2*pi] (ldlidar_sl_ros2) angle conventions
    for angle_min, rear_idx, front_idx in ((-math.pi, 180, 0), (0.0, 0, 180)):
        ranges = np.full(n, 3.0, dtype=np.float32)
        intensities = np.full(n, 160.0, dtype=np.float32)

        # Close mast glare inside +-12 deg around rear (0 deg in laser_frame) -> MUST be masked
        for off in (-6, -2, 0, 2, 6):
            ranges[(rear_idx + off) % n] = 0.16
        # Real close obstacle in front of robot (180 deg in laser_frame) -> MUST survive!
        for off in (-2, -1, 0, 1, 2):
            ranges[(front_idx + off) % n] = 0.18

        out = node.filter_ranges(ranges, intensities, angle_min=angle_min, angle_increment=inc)
        for off in (-6, -2, 0, 2, 6):
            assert not math.isfinite(float(out[(rear_idx + off) % n]))
        assert float(out[front_idx]) == pytest.approx(0.18, abs=0.02)

        # Real wall behind mast at 0.80m (> 0.24m) at 0 deg -> MUST survive!
        ranges_far = np.full(n, 0.80, dtype=np.float32)
        out_far = node.filter_ranges(
            ranges_far, intensities, angle_min=angle_min, angle_increment=inc
        )
        assert float(out_far[rear_idx]) == pytest.approx(0.80, abs=0.02)


def test_rear_mast_camera_offset_and_pitch_projection():
    """Verify Option 2 rear-mast defaults (-0.113, +0.0125, 0 deg) & pitch projection."""
    tr_node = tracker.AstraYoloObjectTracker()
    fl_node = follower.AstraMecanumFollower()
    try:
        assert float(tr_node.get_parameter('cam_x_offset_m').value) == pytest.approx(-0.113)
        assert float(fl_node.get_parameter('cam_x_offset_m').value) == pytest.approx(-0.113)
        assert float(tr_node.get_parameter('cam_y_offset_m').value) == pytest.approx(0.0125)
        assert float(fl_node.get_parameter('cam_y_offset_m').value) == pytest.approx(0.0125)
        assert float(tr_node.get_parameter('cam_pitch_deg').value) == pytest.approx(0.0)
        assert float(fl_node.get_parameter('cam_pitch_deg').value) == pytest.approx(0.0)
        assert fl_node.controller_mode == 'dwb'

        # Default 0 deg horizontal: xb = 1.0 - 0.113 = 0.887, yb = -0.10 + 0.0125 = -0.0875
        exp_xb0 = 1.0 - 0.113
        exp_yb = -0.10 + 0.0125
        tr_node._ekf_odom_cb(_make_odom_msg(0.0, 0.0, 0.0))
        xw, yw = tr_node._cam_to_world_xy(np.array([0.10, 0.20, 1.00]))
        assert xw == pytest.approx(exp_xb0, abs=1e-5)
        assert yw == pytest.approx(exp_yb, abs=1e-5)

        # Custom pitch = 20 deg downward
        tr_node.set_parameters([Parameter('cam_pitch_deg', Parameter.Type.DOUBLE, 20.0)])
        fl_node.set_parameters([Parameter('cam_pitch_deg', Parameter.Type.DOUBLE, 20.0)])
        p_rad = math.radians(20.0)
        exp_xb = 1.0 * math.cos(p_rad) - 0.2 * math.sin(p_rad) - 0.113

        xw2, yw2 = tr_node._cam_to_world_xy(np.array([0.10, 0.20, 1.00]))
        assert xw2 == pytest.approx(exp_xb, abs=1e-5)
        assert yw2 == pytest.approx(exp_yb, abs=1e-5)

        fl_node.ekf_odom_cb(_make_odom_msg(0.0, 0.0, 0.0))
        ps = PoseStamped()
        ps.pose.position.x = 0.10
        ps.pose.position.y = 0.20
        ps.pose.position.z = 1.00
        fl_node.target_pose_cb(ps)
        assert fl_node.target_world_x == pytest.approx(exp_xb, abs=1e-5)
        assert fl_node.target_world_y == pytest.approx(exp_yb, abs=1e-5)
    finally:
        tr_node.destroy_node()
        fl_node.destroy_node()


# ============================================================================
# 4. YOLO Tracker + ONNX Inference + Click/Motion/Odom Re-ID + Compressed RGB-D
# ============================================================================

def test_tracker_onnx_inference_click_motion_reacquire_and_stale_depth(monkeypatch):
    """Run real ONNX model, Click-Lock, Odom occlusion re-acquire, AutoMotion, and stale depth."""
    fake_now = [300.0]
    monkeypatch.setattr(tracker.time, 'monotonic', lambda: fake_now[0])

    node = tracker.AstraYoloObjectTracker()
    node.set_parameters([
        Parameter('show_gui', Parameter.Type.BOOL, False),
        Parameter('camera_mode', Parameter.Type.STRING, 'remote_astra'),
        Parameter('use_compressed', Parameter.Type.BOOL, True),
    ])
    node.show_gui = False

    published_poses: list[PoseStamped] = []
    node.target_pub.publish = lambda msg: published_poses.append(msg)

    try:
        assert node.is_custom_model is True
        assert node.class_names == ['hop_do', 'hop_vang', 'hop_xanh_la', 'hop_xanh_bien']

        # A. Real ONNX inference sanity check across blank frame + non-640x480 resolutions
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        assert node._detect_yolo_objects(blank) == []

        for h, w in ((720, 1280), (240, 320)):
            synth = np.full((h, w, 3), 40, dtype=np.uint8)
            synth[h // 3:2 * h // 3, w // 3:2 * w // 3] = (30, 30, 230)
            hdr = PoseStamped().header
            node.process_frame(synth, hdr)

        # B. Compressed 16-bit PNG Depth + CameraInfo + Stale Depth expiry (> 1.5s)
        cinfo = CameraInfo()
        cinfo.k = [550.0, 0.0, 320.0, 0.0, 550.0, 240.0, 0.0, 0.0, 1.0]
        node.info_cb(cinfo)
        assert node.intrinsics_ready is True and node.fx == pytest.approx(550.0)

        depth_u16 = np.full((480, 640), 1200, dtype=np.uint16)
        png_bytes = streamer.encode_depth_png(depth_u16)
        assert png_bytes is not None
        d_msg = CompressedImage()
        d_msg.format = '16UC1; png'
        d_msg.data = png_bytes
        node.compressed_depth_cb(d_msg)

        box_a = np.array([260.0, 180.0, 380.0, 300.0], dtype=np.float32)
        pos_3d, _, _, _ = node._measure_object_3d(box_a, cls_id=0)
        assert node.depth_live is True
        assert pos_3d[2] == pytest.approx(1.20, abs=0.01)
        assert 0 in node.class_calib_diag_m

        # Advance clock > 1.5s without depth -> depth becomes stale, calibrated mono keeps ~1.20m
        fake_now[0] += 2.0
        pos_stale, _, _, _ = node._measure_object_3d(box_a, cls_id=0)
        assert node.depth_live is False
        assert pos_stale[2] == pytest.approx(1.20, abs=0.02)

        # C. Click-Lock + Odom-assisted Occlusion Re-Acquire + Timeout Unlock
        node._ekf_odom_cb(_make_odom_msg(0.0, 0.0, 0.0))
        feat_red = np.zeros(64, dtype=np.float32)
        feat_red[0] = 1.0
        feat_yel = np.zeros(64, dtype=np.float32)
        feat_yel[8] = 1.0

        det_red = {
            'box': np.array([80.0, 180.0, 180.0, 280.0], dtype=np.float32),
            'cls_id': 0, 'cls_name': 'hop_do', 'color_name': 'DO', 'conf': 0.92,
            'pos_3d': np.array([-0.40, 0.0, 1.40], dtype=np.float64),
            'center_px': (130, 230), 'w_m': 0.12, 'h_m': 0.12, 'feat': feat_red,
        }
        det_yel = {
            'box': np.array([420.0, 180.0, 520.0, 280.0], dtype=np.float32),
            'cls_id': 1, 'cls_name': 'hop_vang', 'color_name': 'VANG', 'conf': 0.95,
            'pos_3d': np.array([0.35, 0.0, 1.50], dtype=np.float64),
            'center_px': (470, 230), 'w_m': 0.12, 'h_m': 0.12, 'feat': feat_yel,
        }
        node._update_tracks([det_red, det_yel], fake_now[0])
        # Click on yellow box (470, 230)
        node.point_cb(Point(x=470.0, y=230.0, z=0.0))
        locked = node._resolve_target(fake_now[0])
        assert locked is not None and locked.cls_name == 'hop_vang'

        # Occlude yellow box for 3.0s while robot drives forward +0.40m in Odom
        fake_now[0] += 3.0
        node._ekf_odom_cb(_make_odom_msg(0.40, 0.0, 0.0))
        node._update_tracks([det_red], fake_now[0])
        # Still searching: must NOT switch lock to red!
        assert node._resolve_target(fake_now[0]) is None
        assert node.locked_active is True

        # Yellow box reappears at expected camera Z = 1.50 - 0.40 = 1.10m
        fake_now[0] += 0.1
        det_yel_re = dict(det_yel)
        det_yel_re['pos_3d'] = np.array([0.35, 0.0, 1.10], dtype=np.float64)
        node._update_tracks([det_red, det_yel_re], fake_now[0])
        reacq = node._resolve_target(fake_now[0])
        assert reacq is not None and reacq.cls_name == 'hop_vang'

        # Remote cmd 'unlock' clears lock, pauses AutoBox, and publishes stop PoseStamped(z=-1.0)
        node.cmd_cb(String(data='unlock'))
        assert node._resolve_target(fake_now[0]) is None
        assert node.locked_active is False
        assert node.auto_lock_box is False
        assert any(p.pose.position.z == -1.0 for p in published_poses)
        # Next frame MUST remain unlocked (no accidental immediate AutoBox re-lock!)
        fake_now[0] += 0.1
        node._update_tracks([det_red, det_yel_re], fake_now[0])
        assert node._resolve_target(fake_now[0]) is None

        # D. AutoMotion lock with ColorFilter='DO' locks moving red box and ignores yellow
        node.tracks.clear()
        node.auto_lock_box = False
        node.auto_lock_moving = True
        node.cmd_cb(String(data='color:DO'))
        for step in range(5):
            fake_now[0] += 0.10
            moving_red = dict(det_red)
            moving_red['pos_3d'] = np.array([-0.40 + 0.03 * step, 0.0, 1.40], dtype=np.float64)
            moving_yel = dict(det_yel)
            moving_yel['pos_3d'] = np.array([0.35 + 0.08 * step, 0.0, 1.50], dtype=np.float64)
            node._update_tracks([moving_red, moving_yel], fake_now[0])
            res = node._resolve_target(fake_now[0])
        assert res is not None and res.cls_name == 'hop_do'
    finally:
        node.destroy_node()


def test_compressed_depth_malformed_inputs_and_streamer_throttling(monkeypatch):
    """Verify corrupt depth bytes never crash and Pi5 streamer throttles & encodes accurately."""
    # Malformed compressed payloads
    assert tracker.decode_compressed_depth(b'') is None
    assert tracker.decode_compressed_depth(b'not a valid png payload') is None
    assert tracker.decode_compressed_depth(tracker.PNG_MAGIC + b'\x00\x01broken') is None
    # 3-channel RGB PNG must be rejected as 2D depth
    rgb_img = np.zeros((20, 20, 3), dtype=np.uint8)
    ok, rgb_png = cv2.imencode('.png', rgb_img)
    assert ok
    assert tracker.decode_compressed_depth(rgb_png.tobytes()) is None

    # Float depth with NaN, -Inf, negative, and >65.535m must clamp cleanly without overflow
    f_depth = np.array([
        [float('nan'), -1.0, 0.0, 1.25],
        [float('inf'), 99.0, 0.50, 2.00],
    ], dtype=np.float32)
    encoded = streamer.encode_depth_png(f_depth)
    assert encoded is not None
    dec = streamer.decode_depth_png(encoded)
    assert dec is not None
    assert int(dec[0, 0]) == 0
    assert int(dec[0, 1]) == 0
    assert int(dec[0, 3]) == 1250
    assert int(dec[1, 0]) == 0
    assert int(dec[1, 1]) == 65535
    assert int(dec[1, 2]) == 500

    # Test Pi5AstraRgbdStreamer throttling & roundtrip in astra_republish mode
    fake_now = [10.0]
    monkeypatch.setattr(streamer.time, 'monotonic', lambda: fake_now[0])

    node = streamer.Pi5AstraRgbdStreamer()
    pub_colors: list[CompressedImage] = []
    pub_depths: list[CompressedImage] = []
    node.color_comp_pub.publish = lambda m: pub_colors.append(m)
    node.depth_comp_pub.publish = lambda m: pub_depths.append(m)
    bridge = CvBridge()

    try:
        bgr = np.full((60, 80, 3), 128, dtype=np.uint8)
        d16 = np.full((60, 80), 950, dtype=np.uint16)
        c_msg = bridge.cv2_to_imgmsg(bgr, encoding='bgr8')
        d_msg = bridge.cv2_to_imgmsg(d16, encoding='passthrough')

        # 2 rapid calls within 10ms (< 66.7ms @ 15Hz) -> only 1 should publish
        node._color_cb(c_msg)
        node._depth_cb(d_msg)
        fake_now[0] += 0.01
        node._color_cb(c_msg)
        node._depth_cb(d_msg)
        assert len(pub_colors) == 1
        assert len(pub_depths) == 1

        # After 0.08s -> second frame publishes and decodes bit-exact
        fake_now[0] += 0.08
        node._depth_cb(d_msg)
        assert len(pub_depths) == 2
        d_out = tracker.decode_compressed_depth(pub_depths[-1].data)
        assert d_out is not None and np.array_equal(d_out, d16)
    finally:
        node.destroy_node()


# ============================================================================
# 5. Launch File Instantiation & URDF Xacro Geometric Consistency Checks
# ============================================================================

@pytest.mark.parametrize('launch_name', [
    'display.launch.py',
    'gazebo.launch.py',
    'slam.launch.py',
    'navigation.launch.py',
    'real_robot.launch.py',
    'custom_object_follower.launch.py',
    'collect_dataset.launch.py',
    'pi5_astra_stream.launch.py',
])
def test_all_launch_files_generate_valid_descriptions(launch_name):
    """Verify every launch file loads cleanly without missing-package or syntax errors."""
    lpath = os.path.join(LAUNCH_DIR, launch_name)
    mod = _load_module(lpath, f'launch_test_{launch_name.replace(".", "_")}')
    ld = mod.generate_launch_description()
    assert ld is not None
    assert len(ld.entities) > 0


def test_urdf_xacro_geometry_matches_control_and_lidar_clearance():
    """Expand robot_core.xacro and verify wheel kinematics, rear 28cm camera mast, and LiDAR."""
    xacro_path = os.path.join(URDF_DIR, 'robot_core.xacro')
    xml_text = subprocess.check_output(['xacro', xacro_path], text=True)
    root = ET.fromstring(xml_text)

    joints = {}
    for j in root.findall('joint'):
        origin = j.find('origin')
        xyz = [float(v) for v in origin.attrib['xyz'].split()] if origin is not None else [0, 0, 0]
        rpy = [float(v) for v in origin.attrib['rpy'].split()] if origin is not None else [0, 0, 0]
        joints[j.attrib['name']] = (xyz, rpy)

    # Wheel geometry matches Lx=0.125, Ly=0.150 (Lx+Ly=0.275), r=0.0485
    fl_xyz, _ = joints['front_left_wheel_joint']
    assert fl_xyz[0] == pytest.approx(0.125, abs=1e-5)
    assert fl_xyz[1] == pytest.approx(0.150, abs=1e-5)
    assert fl_xyz[2] == pytest.approx(0.0485, abs=1e-5)
    assert (fl_xyz[0] + fl_xyz[1]) == pytest.approx(0.275, abs=1e-5)

    # Real 30cm mast (z: 18->48cm) + 6x5.5x1.4cm base + 16.5x4x3cm Astra Pro horizontal (0 deg):
    # RGB optical frame at (-0.11288, +0.0125, 0.5110)m in base_link
    ch_xyz, _ = joints['chassis_joint']
    cam_xyz, cam_rpy = joints['camera_joint']
    opt_xyz, _ = joints['camera_optical_joint']

    assert cam_rpy[1] == pytest.approx(0.0, abs=1e-5)
    cp_c = math.cos(cam_rpy[1])
    sp_c = math.sin(cam_rpy[1])
    cam_opt_x = ch_xyz[0] + cam_xyz[0] + opt_xyz[0] * cp_c + opt_xyz[2] * sp_c
    cam_opt_y = ch_xyz[1] + cam_xyz[1] + opt_xyz[1]
    cam_opt_z = ch_xyz[2] + cam_xyz[2] - opt_xyz[0] * sp_c + opt_xyz[2] * cp_c
    assert cam_opt_x == pytest.approx(-0.11288, abs=5e-4)
    assert cam_opt_y == pytest.approx(0.0125, abs=1e-5)
    assert cam_opt_z == pytest.approx(0.511, abs=1e-3)

    # Camera bottom sits well above LiDAR LD14 scan plane
    lidar_xyz, _ = joints['laser_joint']
    lidar_z = ch_xyz[2] + lidar_xyz[2]
    assert (cam_opt_z - 0.015) > lidar_z + 0.20

    # LiDAR X offset must match follower default laser_x_offset_m (-0.01m)
    lidar_x = ch_xyz[0] + lidar_xyz[0]
    assert lidar_x == pytest.approx(-0.01, abs=1e-5)


def test_virtualbox_nat_skip_and_fastdds_interface_whitelist(monkeypatch):
    """Verify VirtualBox NAT (10.0.2.x) is skipped and FastDDS whitelists Bridged LAN IP."""
    find_pi5 = _load_module(os.path.join(SCRIPTS_DIR, 'find_pi5.py'), 'it_find_pi5')
    fdds = _load_module(os.path.join(LAUNCH_DIR, '_fastdds_unicast.py'), 'it_fdds')

    # Simulate VirtualBox VM with Adapter 1 = NAT (10.0.2.15) & Adapter 2 = Bridged (192.168.1.77)
    fake_ip_out = (
        '1: lo    inet 127.0.0.1/8 scope host lo\n'
        '2: enp0s3    inet 10.0.2.15/24 brd 10.0.2.255 scope global dynamic enp0s3\n'
        '3: enp0s8    inet 192.168.1.77/24 brd 192.168.1.255 scope global dynamic enp0s8\n'
    )
    monkeypatch.setattr(find_pi5.subprocess, 'check_output', lambda *_a, **_k: fake_ip_out)
    subs = find_pi5.get_active_subnets()
    assert subs == [('192.168.1', 77)]

    # Verify _find_matching_local_ip picks 192.168.1.77 and ignores VirtualBox NAT 10.0.2.15
    matched = fdds._find_matching_local_ip('192.168.1.42', ['10.0.2.15', '192.168.1.77'])
    assert matched == '192.168.1.77'

    # Verify VirtualBox NAT-only warning triggers when 10.0.2.15 is the sole adapter
    monkeypatch.setenv('ROS_AUTOMATIC_DISCOVERY_RANGE', 'SUBNET')
    monkeypatch.setenv('ROS_STATIC_PEERS', '')
    monkeypatch.setenv('PI5_IP', '')
    monkeypatch.setattr(fdds, 'is_virtualbox', lambda: True)
    monkeypatch.setattr(fdds, '_get_local_ipv4s', lambda: ['10.0.2.15'])
    monkeypatch.setattr(fdds, '_detect_ssh_remote_ipv4', lambda _s: '')
    monkeypatch.setattr(
        fdds.subprocess,
        'run',
        lambda *_a, **_k: type('R', (), {'stdout': '', 'returncode': 1})(),
    )
    acts_nat = fdds.setup_fastdds_wifi_unicast()
    assert len(acts_nat) == 1

    # Verify Bridged + NAT generates valid FastDDS interfaceWhiteList XML excluding 10.0.2.15
    monkeypatch.setattr(fdds, '_get_local_ipv4s', lambda: ['10.0.2.15', '192.168.1.77'])
    acts_br = fdds.setup_fastdds_wifi_unicast(explicit_peer_ip='192.168.1.42')
    assert len(acts_br) == 4
    xml_path = os.environ.get('FASTRTPS_DEFAULT_PROFILES_FILE', '')
    assert os.path.exists(xml_path)
    with open(xml_path, 'r', encoding='utf-8') as f:
        xml_txt = f.read()
    assert '<address>192.168.1.77</address>' in xml_txt
    assert '10.0.2.15' not in xml_txt


def test_rear_mast_echo_close_obstacle_detour_and_fast_turning(monkeypatch):
    """Verify rear-mast cable echoes never poison DWB detour and sideways box triggers fast wz."""
    fake_now = [600.0]
    monkeypatch.setattr(follower.time, 'monotonic', lambda: fake_now[0])

    # 1. Front obstacle at 0.42m with target box at 0.60m must NEVER be erased by clear_target_r
    front_obs = [(0.42, y * 0.04) for y in range(-4, 5)]
    kept = follower.filter_target_box_obstacles(front_obs, (0.60, 0.0))
    assert len(kept) == len(front_obs)

    # 2. Smooth DWB lookahead (0.95s) commands steady wz (0.35..0.55 rad/s) without hunting
    dwb = follower.HolonomicDWBController()
    gx, gy = 0.55, 0.26  # ~25.3 deg left
    pl = follower.RollingGridAStarPlanner()
    sx, sy = pl.select_standoff_goal(gx, gy, 0.50, [])
    _, _, wz_turn, _ = dwb.compute_velocity(
        0.0, 0.0, 0.25, (sx, sy), (gx, gy), [(0.0, 0.0), (sx, sy)],
        [], 0.18, 0.15, 0.55, 0.11, 0.24, True,
    )
    assert 0.35 <= wz_turn <= 0.55

    # 3. Closed-loop detour around close obstacle (x=0.45..0.75, y=-0.15..+0.15)
    #    even with raw rear-mast cable hits at +-14 deg (r=0.16m)
    node = follower.AstraMecanumFollower()
    node.set_parameters([
        Parameter('target_dist_m', Parameter.Type.DOUBLE, 0.60),
        Parameter('controller_mode', Parameter.Type.STRING, 'dwb'),
    ])
    twists: list[Twist] = []
    node.cmd_pub.publish = lambda m: twists.append(m)

    try:
        obs_world = []
        for i in range(16):
            ox = 0.45 + 0.02 * i
            obs_world.extend([(ox, -0.15), (ox, 0.15)])
            oy = -0.15 + 0.02 * i
            obs_world.extend([(0.45, oy), (0.75, oy)])

        rx = ry = ryaw = 0.0
        dt = 0.05
        for _ in range(180):
            fake_now[0] += dt
            node.ekf_odom_cb(_make_odom_msg(rx, ry, ryaw))
            sc = _make_scan_from_world_obs(rx, ry, ryaw, obs_world)
            # Inject rear-mast cable echoes around 0 deg in laser_frame (-pi + pi = 0 -> idx 180)
            for off in (-14, -13, -12, 12, 13, 14):
                sc.ranges[(180 + off) % 360] = 0.16
            node.scan_cb(sc)
            assert node.block_rear is False

            cy, sy_r = math.cos(ryaw), math.sin(ryaw)
            dx_b, dy_b = 1.15 - rx, 0.0 - ry
            xb_b = dx_b * cy + dy_b * sy_r
            yb_b = -dx_b * sy_r + dy_b * cy
            z_opt = xb_b + 0.113
            x_opt = -(yb_b - 0.0125)
            if z_opt > 0.20 and abs(math.atan2(x_opt, z_opt)) < math.radians(28.5):
                ps = PoseStamped()
                ps.pose.position.x = x_opt
                ps.pose.position.z = z_opt
                node.target_pose_cb(ps)

            node.control_loop()
            cmd = twists[-1]
            rx += (cmd.linear.x * cy - cmd.linear.y * sy_r) * dt
            ry += (cmd.linear.x * sy_r + cmd.linear.y * cy) * dt
            ryaw = follower.wrap_angle(ryaw + cmd.angular.z * dt)

        # Must detour cleanly around the obstacle (never stall at x~0.19m!)
        assert max(abs(ry), rx) > 0.55
        assert rx > 0.65
    finally:
        node.destroy_node()


def test_real_run_regressions_diverged_ekf_steering_and_anti_pingpong(monkeypatch):
    """Verify live camera lock ignores EKF yaw drift, turns right way, and blocks 0.1s ID jumps."""
    fake_now = [900.0]
    monkeypatch.setattr(follower.time, 'monotonic', lambda: fake_now[0])
    monkeypatch.setattr(tracker.time, 'monotonic', lambda: fake_now[0])

    # 1. Even with diverged EKF /odom (cov_yaw=30.6) or 75-deg odom offset,
    #    box on LEFT (x_opt=-0.174m, z_opt=1.334m) MUST command LEFT turn (wz > +0.20)!
    fl = follower.AstraMecanumFollower()
    fl.set_parameters([Parameter('controller_mode', Parameter.Type.STRING, 'dwb')])
    cmds: list[Twist] = []
    fl.cmd_pub.publish = lambda m: cmds.append(m)
    try:
        bad_odom = _make_odom_msg(1.25, 0.86, math.radians(-11.0))
        bad_odom.pose.covariance[35] = 30.63
        fl.ekf_odom_cb(bad_odom)
        fl.wheel_odom_cb(_make_odom_msg(1.90, -1.04, math.radians(64.4)))

        ps = PoseStamped()
        ps.pose.position.x = -0.174
        ps.pose.position.y = 0.092
        ps.pose.position.z = 1.334
        fl.target_pose_cb(ps)
        for _ in range(4):
            fake_now[0] += 0.05
            fl.control_loop()
        assert cmds[-1].angular.z > 0.20
        assert cmds[-1].linear.x > 0.05
    finally:
        fl.destroy_node()

    # 2. Tracker anti-ping-pong: 0.1s flicker of locked box must NOT jump to background HSV speck
    tr_node = tracker.AstraYoloObjectTracker()
    tr_node.set_parameters([Parameter('show_gui', Parameter.Type.BOOL, False)])
    try:
        feat_red = np.zeros(64, dtype=np.float32)
        feat_red[0] = 1.0
        real_box = {
            'box': np.array([280.0, 200.0, 330.0, 250.0], dtype=np.float32),
            'cls_id': 0, 'cls_name': 'hop_do', 'color_name': 'DO', 'conf': 0.88,
            'pos_3d': np.array([0.0, 0.0, 1.00], dtype=np.float64),
            'center_px': (305, 225), 'w_m': 0.04, 'h_m': 0.04,
            'feat': feat_red, 'used_depth': False,
        }
        bg_speck = {
            'box': np.array([390.0, 210.0, 408.0, 228.0], dtype=np.float32),
            'cls_id': 0, 'cls_name': 'hop_do', 'color_name': 'DO', 'conf': 0.52,
            'pos_3d': np.array([0.16, 0.0, 1.12], dtype=np.float64),
            'center_px': (399, 219), 'w_m': 0.04, 'h_m': 0.04,
            'feat': feat_red, 'used_depth': False,
        }
        tr_node._update_tracks([real_box, bg_speck], fake_now[0])
        fake_now[0] += 0.07
        tr_node._update_tracks([real_box, bg_speck], fake_now[0])
        locked = tr_node._resolve_target(fake_now[0])
        assert locked is not None
        orig_id = locked.id

        # Real box flickers out for 0.10s while background speck remains visible -> must NOT steal!
        fake_now[0] += 0.10
        tr_node._update_tracks([bg_speck], fake_now[0])
        res_flicker = tr_node._resolve_target(fake_now[0])
        assert res_flicker is None
        assert tr_node.locked_id == orig_id
    finally:
        tr_node.destroy_node()


def test_ninety_degree_sharp_corner_fov_exit_pursuit_and_reacquire(monkeypatch):
    """Box whips 90 deg left outside +-29 deg FOV -> robot continues turning and re-locks."""
    fake_now = [1200.0]
    monkeypatch.setattr(follower.time, 'monotonic', lambda: fake_now[0])

    fl = follower.AstraMecanumFollower()
    fl.set_parameters([
        Parameter('target_dist_m', Parameter.Type.DOUBLE, 0.55),
        Parameter('controller_mode', Parameter.Type.STRING, 'dwb'),
    ])
    twists: list[Twist] = []
    fl.cmd_pub.publish = lambda m: twists.append(m)
    try:
        rx = ry = ryaw = 0.0
        dt = 0.05
        # Box starts ahead (0.55, 0.0) then whips 90 deg left to (0.10, 0.70) at 0.75 m/s!
        bx, by = 0.55, 0.0
        for step in range(90):
            fake_now[0] += dt
            if step < 18:
                bx = max(0.10, bx - 0.025)
                by = min(0.70, by + 0.039)
            fl.ekf_odom_cb(_make_odom_msg(rx, ry, ryaw))
            cy, sy_r = math.cos(ryaw), math.sin(ryaw)
            dx_b, dy_b = bx - rx, by - ry
            xb_b = dx_b * cy + dy_b * sy_r
            yb_b = -dx_b * sy_r + dy_b * cy
            z_opt = xb_b + 0.113
            x_opt = -(yb_b - 0.0125)
            # Strict +-28.5 deg Astra Pro horizontal FOV!
            if z_opt > 0.20 and abs(math.atan2(x_opt, z_opt)) < math.radians(28.5):
                ps = PoseStamped()
                ps.pose.position.x = x_opt
                ps.pose.position.z = z_opt
                fl.target_pose_cb(ps)
            fl.control_loop()
            cmd = twists[-1]
            rx += (cmd.linear.x * cy - cmd.linear.y * sy_r) * dt
            ry += (cmd.linear.x * sy_r + cmd.linear.y * cy) * dt
            ryaw = follower.wrap_angle(ryaw + cmd.angular.z * dt)

        # Robot must turn ~80-95 deg left and face the box within 6 deg!
        final_heading_to_box = math.atan2(by - ry, bx - rx)
        yaw_err = abs(follower.wrap_angle(final_heading_to_box - ryaw))
        assert ryaw > math.radians(65.0)
        assert yaw_err < math.radians(6.0)
    finally:
        fl.destroy_node()


def test_pure_pursuit_lookahead_roi_blur_and_velocity_lead(monkeypatch):
    """Verify PP-ROI recovers dim motion-blurred locked cubes and PP lead turns ahead of motion."""
    fake_now = [1500.0]
    monkeypatch.setattr(tracker.time, 'monotonic', lambda: fake_now[0])
    monkeypatch.setattr(follower.time, 'monotonic', lambda: fake_now[0])

    # 1. Visual PP-ROI recovers dim elongated motion-blurred green box ONLY inside predicted ROI
    tr_node = tracker.AstraYoloObjectTracker()
    tr_node.set_parameters([Parameter('show_gui', Parameter.Type.BOOL, False)])
    try:
        feat_grn = np.zeros(64, dtype=np.float32)
        feat_grn[20] = 1.0
        det0 = {
            'box': np.array([300.0, 220.0, 330.0, 250.0], dtype=np.float32),
            'cls_id': 2, 'cls_name': 'hop_xanh_la', 'color_name': 'XANH_LA', 'conf': 0.85,
            'pos_3d': np.array([0.0, 0.0, 0.85], dtype=np.float64),
            'center_px': (315, 235), 'w_m': 0.045, 'h_m': 0.045,
            'feat': feat_grn, 'used_depth': False,
        }
        tr_node._update_tracks([det0], fake_now[0])
        fake_now[0] += 0.07
        det1 = dict(det0)
        det1['box'] = np.array([260.0, 220.0, 290.0, 250.0], dtype=np.float32)
        det1['center_px'] = (275, 235)
        tr_node._update_tracks([det1], fake_now[0])
        locked = tr_node._resolve_target(fake_now[0])
        assert locked is not None and locked.cls_id == 2

        fake_now[0] += 0.07
        roi = tr_node._compute_lookahead_roi(fake_now[0], d_yaw_frame=0.0)
        assert roi is not None
        # Predicted ROI center must shift left (< 275 px) following negative box_vel_x!
        assert 0.5 * (roi[0] + roi[2]) < 270.0

        # Dim indoor frame with two identical motion-blurred green streaks (54x22 px, aspect=2.45):
        # one inside PP-ROI around x=205..259, and one far outside PP-ROI at x=510..564.
        dim_bgr = np.full((480, 640, 3), 24, dtype=np.uint8)
        dim_bgr[224:246, 205:259] = (10, 34, 12)   # dim green (V=34, G-max(R,B)=22, aspect=2.45)
        dim_bgr[224:246, 510:564] = (10, 34, 12)   # identical dim streak outside PP-ROI

        # Global HSV fallback rejects elongated motion-blurred streaks (aspect 2.45 > 1.80)
        assert tr_node._detect_hsv_box_fallback(dim_bgr, []) == []

        # Lookahead PP-ROI recovers ONLY the streak inside ROI and de-smears width!
        roi_dets = tr_node._detect_lookahead_roi_blur_box(dim_bgr, roi, [])
        assert len(roi_dets) == 1
        r_box, r_cls, _ = roi_dets[0]
        assert r_cls == 2
        assert 200.0 <= 0.5 * float(r_box[0] + r_box[2]) <= 265.0
        assert float(r_box[2] - r_box[0]) <= 1.35 * 22.0 + 0.5
    finally:
        tr_node.destroy_node()

    # 2. Control PP velocity lead turns proactively BEFORE box leaves optical axis!
    fl_stat = follower.AstraMecanumFollower()
    fl_move = follower.AstraMecanumFollower()
    cmds_stat: list[Twist] = []
    cmds_move: list[Twist] = []
    fl_stat.cmd_pub.publish = lambda m: cmds_stat.append(m)
    fl_move.cmd_pub.publish = lambda m: cmds_move.append(m)
    try:
        for i in range(4):
            fake_now[0] += 0.06
            fl_stat.ekf_odom_cb(_make_odom_msg(0.0, 0.0, 0.0))
            fl_move.ekf_odom_cb(_make_odom_msg(0.0, 0.0, 0.0))

            ps_s = PoseStamped()
            ps_s.pose.position.x = 0.0125  # exact center (yb = 0.0)
            ps_s.pose.position.z = 0.963   # xb = 0.85m
            fl_stat.target_pose_cb(ps_s)

            # Moving box crosses center right-to-left at vy_w = +0.45 m/s, reaching yb=0 at i=3
            yb_m = -0.081 + 0.027 * i
            ps_m = PoseStamped()
            ps_m.pose.position.x = -(yb_m - 0.0125)
            ps_m.pose.position.z = 0.963
            fl_move.target_pose_cb(ps_m)

        fake_now[0] += 0.05
        fl_stat.control_loop()
        fl_move.control_loop()
        assert abs(cmds_stat[-1].angular.z) < 0.02
        assert cmds_move[-1].angular.z > 0.06
    finally:
        fl_stat.destroy_node()
        fl_move.destroy_node()


def test_full_pipeline_rgbd_large_box_bimodal_depth_obstacle_and_pty_bridge(monkeypatch):
    """Verify full closed loop: Streamer(16-bit IR) -> Tracker -> LiDAR -> Follower -> PTY."""
    fake_now = [2000.0]
    monkeypatch.setattr(streamer.time, 'monotonic', lambda: fake_now[0])
    monkeypatch.setattr(tracker.time, 'monotonic', lambda: fake_now[0])
    monkeypatch.setattr(follower.time, 'monotonic', lambda: fake_now[0])
    monkeypatch.setattr(esp32_bridge.time, 'monotonic', lambda: fake_now[0])

    # 1. Verify pi5_astra_stream.launch.py runs FastDDS OpaqueFunction BEFORE IncludeLaunch
    pi5_mod = _load_module(
        os.path.join(LAUNCH_DIR, 'pi5_astra_stream.launch.py'), 'audit_pi5_launch'
    )
    pi5_ld = pi5_mod.generate_launch_description()
    entity_types = [type(e).__name__ for e in pi5_ld.entities]
    assert 'OpaqueFunction' in entity_types
    if 'IncludeLaunchDescription' in entity_types:
        assert entity_types.index('OpaqueFunction') < entity_types.index(
            'IncludeLaunchDescription'
        )

    # 2. Verify bimodal IR depth (foreground 8cm box @ 0.85m + 55% background wall @ 2.20m)
    #    picks foreground 0.85m instead of jumping to 2.20m!
    bimodal_d = np.full((480, 640), 2200, dtype=np.uint16)
    bimodal_d[205:265, 292:332] = 850  # 8cm cube core @ 0.85m inside a slightly wider RGB box
    wide_box = np.array([278.0, 198.0, 362.0, 276.0], dtype=np.float32)
    z_bi, used_bi, diag_bi = tracker.estimate_object_depth_m(wide_box, bimodal_d, 570.34)
    assert used_bi is True
    assert z_bi == pytest.approx(0.85, abs=0.02)
    assert diag_bi is not None and 0.12 <= diag_bi <= 0.22

    # 3. Instantiate all 5 runtime nodes and wire topics directly in-process over a real PTY
    master_fd, slave_fd = pty.openpty()
    slave_name = os.ttyname(slave_fd)

    st_node = streamer.Pi5AstraRgbdStreamer()
    tr_node = tracker.AstraYoloObjectTracker()
    tr_node.set_parameters([
        Parameter('show_gui', Parameter.Type.BOOL, False),
        Parameter('camera_mode', Parameter.Type.STRING, 'remote_astra'),
        Parameter('use_compressed', Parameter.Type.BOOL, True),
    ])
    tr_node.show_gui = False
    lf_node = lidar_filter.LidarScanFilter()
    fl_node = follower.AstraMecanumFollower()
    br_node = esp32_bridge.Esp32MecanumBridge()
    br_node._close_fd()
    br_node.port_name = slave_name
    br_node.last_reconnect_attempt = 0.0
    br_node.connect_serial()
    assert br_node.ser_fd is not None

    bridge = CvBridge()
    st_node.color_comp_pub.publish = tr_node.compressed_cb
    st_node.depth_comp_pub.publish = tr_node.compressed_depth_cb
    tr_node.target_pub.publish = fl_node.target_pose_cb
    lf_node.pub.publish = fl_node.scan_cb
    fl_node.cmd_pub.publish = br_node.cmd_vel_callback

    try:
        cinfo = CameraInfo()
        cinfo.width = 640
        cinfo.height = 480
        cinfo.k = [570.34, 0.0, 319.5, 0.0, 570.34, 239.5, 0.0, 0.0, 1.0]
        tr_node.info_cb(cinfo)

        # Obstacle at (0.62, -0.05) forces smooth left detour while larger 9cm red box curves left!
        obs_world = [
            (0.58 + 0.03 * ix, -0.12 + 0.03 * iy)
            for ix in range(5)
            for iy in range(6)
        ]
        wheel_pos = [0.0, 0.0, 0.0, 0.0]
        r_w = 0.0485
        lxy = 0.275
        dt = 0.07

        for step in range(85):
            fake_now[0] += dt
            rx, ry, ryaw = br_node.x, br_node.y, br_node.yaw_odom
            odom_msg = _make_odom_msg(rx, ry, ryaw)
            tr_node._ekf_odom_cb(odom_msg)
            fl_node.ekf_odom_cb(odom_msg)

            # Feed filtered LD14 scan (with rear-mast self-glare injected at index 180)
            raw_scan = _make_scan_from_world_obs(rx, ry, ryaw, obs_world)
            for off in (-10, 0, 10):
                raw_scan.ranges[(180 + off) % 360] = 0.17
            lf_node.scan_cb(raw_scan)
            assert fl_node.block_rear is False

            # Larger 9x9cm red box starts at (1.35, 0.10) and curves left to (1.45, 0.65)
            frac = min(1.0, step / 55.0)
            bx = 1.35 + 0.10 * frac
            by = 0.10 + 0.55 * frac
            cy, sy = math.cos(ryaw), math.sin(ryaw)
            dx_w, dy_w = bx - rx, by - ry
            xb = dx_w * cy + dy_w * sy
            yb = -dx_w * sy + dy_w * cy
            z_true = xb + 0.113
            x_true = -(yb - 0.0125)

            bgr = np.full((480, 640, 3), 38, dtype=np.uint8)
            d16 = np.full((480, 640), 2600, dtype=np.uint16)
            if z_true > 0.28 and abs(math.atan2(x_true, z_true)) < math.radians(28.0):
                cu = int(round(319.5 + 570.34 * (x_true / z_true)))
                half_px = max(10, int(round(0.5 * 0.09 * 570.34 / z_true)))
                u1, u2 = max(0, cu - half_px), min(640, cu + half_px)
                v1, v2 = max(0, 240 - half_px), min(480, 240 + half_px)
                bgr[v1:v2, u1:u2] = (18, 18, 225)
                # Simulate 1-frame IR blind dropout at step 20 while depth stream stays live!
                if step != 20:
                    d16[v1:v2, u1:u2] = int(round(z_true * 1000.0))
                else:
                    d16[v1:v2, u1:u2] = 0

            st_node._depth_cb(bridge.cv2_to_imgmsg(d16, encoding='passthrough'))
            st_node._color_cb(bridge.cv2_to_imgmsg(bgr, encoding='bgr8'))
            if step == 20:
                assert tr_node.depth_live is True
                assert tr_node.last_box_used_depth is False

            fl_node.control_loop()
            vx_s, vy_s, wz_s = br_node.sent_cmd
            assert (abs(vx_s) + abs(vy_s) + lxy * abs(wz_s)) <= 0.24 + 1e-4

            # Simulate ESP32 wheel encoders + MPU6050 gyro feedback over PTY
            wheel_pos[0] += (vx_s - vy_s - lxy * wz_s) * dt / r_w
            wheel_pos[1] += (vx_s + vy_s + lxy * wz_s) * dt / r_w
            wheel_pos[2] += (vx_s + vy_s - lxy * wz_s) * dt / r_w
            wheel_pos[3] += (vx_s - vy_s + lxy * wz_s) * dt / r_w
            telem = (
                f'D,{vx_s:.4f},{vy_s:.4f},{wz_s:.4f},0.0,{wz_s:.4f},0.0,0.0,9.81,'
                f'{wheel_pos[0]:.3f},{wheel_pos[1]:.3f},{wheel_pos[2]:.3f},{wheel_pos[3]:.3f}\n'
            )
            os.write(master_fd, telem.encode('ascii'))
            br_node.read_serial_loop()

        # Verify robot locked via RGB-D, detoured safely around obstacle, and steered left!
        assert tr_node.locked_active is True
        assert 0 in tr_node.class_calib_diag_m
        assert br_node.x > 0.35
        assert br_node.y > 0.15
        assert br_node.yaw_odom > math.radians(12.0)
        for ox, oy in obs_world:
            assert math.hypot(br_node.x - ox, br_node.y - oy) > 0.20

        tx_out = os.read(master_fd, 65536).decode('ascii', errors='ignore')
        assert 'V,' in tx_out
    finally:
        br_node.write_line('V,0.000,0.000,0.000\n')
        br_node._close_fd()
        os.close(master_fd)
        os.close(slave_fd)
        st_node.destroy_node()
        tr_node.destroy_node()
        lf_node.destroy_node()
        fl_node.destroy_node()
        br_node.destroy_node()


def test_hud_start_stop_button_gating_and_3d_size_rejection(monkeypatch):
    """Verify robot holds still until Click-Lock + START, stops on STOP, and rejects big blobs."""
    fake_now = [3000.0]
    monkeypatch.setattr(tracker.time, 'monotonic', lambda: fake_now[0])

    tr_node = tracker.AstraYoloObjectTracker()
    tr_node.set_parameters([
        Parameter('show_gui', Parameter.Type.BOOL, False),
        Parameter('require_start_button', Parameter.Type.BOOL, True),
        Parameter('auto_lock_box', Parameter.Type.BOOL, False),
        Parameter('auto_lock_moving', Parameter.Type.BOOL, False),
        Parameter('max_box_size_m', Parameter.Type.DOUBLE, 0.24),
    ])
    tr_node.show_gui = False
    tr_node.auto_lock_box = False
    tr_node.auto_lock_moving = False
    tr_node.follow_started = False

    published: list[PoseStamped] = []
    tr_node.target_pub.publish = lambda m: published.append(m)

    try:
        hdr = PoseStamped().header
        # 1. Oversized 45cm red object at 1.50m (171x171 px) MUST be rejected by 3D size gate
        d_big = np.full((480, 640), 1500, dtype=np.uint16)
        tr_node.depth_img = d_big
        tr_node.last_depth_ts = fake_now[0]
        bgr_big = np.full((480, 640, 3), 35, dtype=np.uint8)
        bgr_big[155:326, 235:406] = (20, 20, 230)
        tr_node.process_frame(bgr_big, hdr)
        assert len(tr_node.tracks) == 0
        assert published == []

        # 2. Real 9cm red cube at 1.00m (52x52 px around center 320, 240) IS detected,
        #    but robot MUST stand still (not locked, follow_started=False)
        fake_now[0] += 0.06
        d_box = np.full((480, 640), 1000, dtype=np.uint16)
        tr_node.depth_img = d_box
        tr_node.last_depth_ts = fake_now[0]
        bgr_box = np.full((480, 640, 3), 35, dtype=np.uint8)
        bgr_box[214:266, 294:346] = (20, 20, 230)
        tr_node.process_frame(bgr_box, hdr)
        assert len(tr_node.tracks) == 1
        assert tr_node.locked_active is False
        assert published == []

        # 3. Clicking START button BEFORE locking any box MUST refuse to move
        sx1, sy1, sx2, sy2 = tracker.HUD_BTN_START
        tr_node._on_mouse(tracker.cv2.EVENT_LBUTTONDOWN, (sx1 + sx2) // 2, (sy1 + sy2) // 2, 0, 0)
        fake_now[0] += 0.06
        tr_node.process_frame(bgr_box, hdr)
        assert tr_node.follow_started is False
        assert published == []

        # 4. Left-click on box (320, 240) -> locks target, STILL stands still until START!
        tr_node._on_mouse(tracker.cv2.EVENT_LBUTTONDOWN, 320, 240, 0, 0)
        fake_now[0] += 0.06
        tr_node.process_frame(bgr_box, hdr)
        assert tr_node.locked_active is True
        assert tr_node.follow_started is False
        assert published == []

        # 5. Click START button on HUD -> follow_started=True -> publishes live 3D pose!
        tr_node._on_mouse(tracker.cv2.EVENT_LBUTTONDOWN, (sx1 + sx2) // 2, (sy1 + sy2) // 2, 0, 0)
        assert tr_node.follow_started is True
        fake_now[0] += 0.06
        tr_node.process_frame(bgr_box, hdr)
        assert len(published) == 1
        assert published[-1].pose.position.z == pytest.approx(1.0, abs=0.05)

        # 6. Click STOP button on HUD -> emits immediate stop (z = -1.0) & holds still thereafter
        tr_node._on_mouse(tracker.cv2.EVENT_LBUTTONDOWN, (sx1 + sx2) // 2, (sy1 + sy2) // 2, 0, 0)
        assert tr_node.follow_started is False
        assert published[-1].pose.position.z == -1.0
        n_after_stop = len(published)
        fake_now[0] += 0.06
        tr_node.process_frame(bgr_box, hdr)
        assert len(published) == n_after_stop
    finally:
        tr_node.destroy_node()
