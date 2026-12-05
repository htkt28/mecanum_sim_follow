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
        # Drain PTY tx completely and confirm final zero command was transmitted
        os.set_blocking(master_fd, False)
        tx_chunks = []
        while True:
            try:
                chunk = os.read(master_fd, 8192)
                if not chunk:
                    break
                tx_chunks.append(chunk)
            except BlockingIOError:
                break
        tx_cmds = b''.join(tx_chunks).decode('ascii', errors='ignore')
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

    # Gazebo RGB-D sensor must exist on camera_link and obstacles.sdf must have 4 target boxes
    assert 'name="astra_rgbd"' in xml_text and 'type="rgbd_camera"' in xml_text
    sdf_path = os.path.join(PKG_ROOT, 'worlds', 'obstacles.sdf')
    with open(sdf_path, 'r', encoding='utf-8') as f:
        sdf_txt = f.read()
    for box_link in ('box_hop_do', 'box_hop_vang', 'box_hop_xanh_la', 'box_hop_xanh_bien'):
        assert box_link in sdf_txt

    bridge_path = os.path.join(PKG_ROOT, 'config', 'gz_bridge.yaml')
    with open(bridge_path, 'r', encoding='utf-8') as f:
        bridge_txt = f.read()
    for req_topic in (
        '/camera/color/image_raw',
        '/camera/depth/image_raw',
        '/camera/depth/camera_info',
        '/scan_raw',
    ):
        assert req_topic in bridge_txt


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


def test_motion_lock_ignores_stationary_box_when_robot_drives(monkeypatch):
    """Verify ego-motion compensation prevents false MOTION-LOCK on static boxes while driving."""
    fake_now = [600.0]
    monkeypatch.setattr(tracker.time, 'monotonic', lambda: fake_now[0])

    node = tracker.AstraYoloObjectTracker()
    node.show_gui = False
    node.auto_lock_box = False
    node.auto_lock_moving = True

    try:
        feat = np.zeros(64, dtype=np.float32)
        feat[0] = 1.0
        box_wx, box_wy = 1.80, 0.20

        # 1. Robot drives & rotates past a STATIONARY world box -> must NOT trigger MOTION-LOCK
        for step in range(6):
            fake_now[0] += 0.10
            rx = 0.03 * step
            ry = -0.015 * step
            ryaw = 0.04 * step
            node._ekf_odom_cb(_make_odom_msg(rx, ry, ryaw))
            x_opt, z_opt = node._world_to_cam_xz(box_wx, box_wy)
            det = {
                'box': np.array([260.0, 180.0, 360.0, 280.0], dtype=np.float32),
                'cls_id': 0,
                'cls_name': 'hop_do',
                'color_name': 'DO',
                'conf': 0.91,
                'pos_3d': np.array([x_opt, 0.0, z_opt], dtype=np.float64),
                'center_px': (310, 230),
                'w_m': 0.10,
                'h_m': 0.10,
                'feat': feat.copy(),
            }
            node._update_tracks([det], fake_now[0])
            assert node._resolve_target(fake_now[0]) is None
            assert node.locked_active is False

        # 2. Now the box genuinely moves in world frame (+0.30 m/s in Y) -> MUST lock!
        locked = None
        for step in range(1, 6):
            fake_now[0] += 0.10
            rx = 0.18 + 0.02 * step
            ryaw = 0.20
            node._ekf_odom_cb(_make_odom_msg(rx, -0.075, ryaw))
            x_opt, z_opt = node._world_to_cam_xz(box_wx, box_wy + 0.03 * step)
            det = {
                'box': np.array([260.0, 180.0, 360.0, 280.0], dtype=np.float32),
                'cls_id': 0,
                'cls_name': 'hop_do',
                'color_name': 'DO',
                'conf': 0.93,
                'pos_3d': np.array([x_opt, 0.0, z_opt], dtype=np.float64),
                'center_px': (310, 230),
                'w_m': 0.10,
                'h_m': 0.10,
                'feat': feat.copy(),
            }
            node._update_tracks([det], fake_now[0])
            locked = node._resolve_target(fake_now[0])
        assert locked is not None and locked.cls_name == 'hop_do'
        assert node.locked_active is True
    finally:
        node.destroy_node()
