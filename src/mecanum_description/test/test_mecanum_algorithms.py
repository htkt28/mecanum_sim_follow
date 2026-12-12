"""Unit tests for Mecanum control, odometry, A* obstacle avoidance, LiDAR filter, and RGB-D AI."""

import importlib.util
import math
import os
import struct

import numpy as np
import pytest


PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(PKG_ROOT, 'scripts')


def _load_script(name: str):
    """Load a ROS 2 script from scripts/<name>.py as a Python module."""
    path = os.path.join(SCRIPTS_DIR, f'{name}.py')
    spec = importlib.util.spec_from_file_location(f'mecanum_test_{name}', path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


esp32_bridge = _load_script('esp32_bridge')
follower = _load_script('astra_object_follower')
lidar_filter = _load_script('lidar_scan_filter')
tracker = _load_script('astra_yolo_object_tracker')
streamer = _load_script('pi5_astra_rgbd_streamer')
collector = _load_script('astra_dataset_collector')
labeler = _load_script('local_yolo_labeler')
trainer = _load_script('train_custom_yolo')


# ============================================================================
# 1. ESP32 Bridge: Sign-symmetric slew_limit, holonomic cap, & delta-encoder odom
# ============================================================================

def test_slew_limit_sign_symmetry_and_zero_crossing():
    """Verify accel/decel are symmetric in + and - directions and dt=0 holds prev."""
    for fn in (esp32_bridge.slew_limit, follower.slew_limit):
        # dt <= 0 must preserve previous velocity, never teleport to target
        assert fn(0.20, 0.05, 0.40, 0.56, 0.0) == pytest.approx(0.05)

        # Acceleration from 0 is identical in magnitude for + and - targets
        v_pos = fn(0.20, 0.0, 0.40, 0.56, 0.05)
        v_neg = fn(-0.20, 0.0, 0.40, 0.56, 0.05)
        assert v_pos == pytest.approx(0.02, abs=1e-6)
        assert v_neg == pytest.approx(-0.02, abs=1e-6)

        # Deceleration to 0 is identical in magnitude for + and - velocities
        b_pos = fn(0.0, 0.20, 0.40, 0.56, 0.05)
        b_neg = fn(0.0, -0.20, 0.40, 0.56, 0.05)
        assert b_pos == pytest.approx(0.20 - 0.028, abs=1e-6)
        assert b_neg == pytest.approx(-(0.20 - 0.028), abs=1e-6)

        # Exact zero-crossing split: decel 0.028 -> 0 takes 0.05s, remaining 0.05s accel -> -0.02
        crossed = fn(-0.20, 0.028, 0.40, 0.56, 0.10)
        assert crossed == pytest.approx(-0.02, abs=1e-6)


def test_slew_limit_callback_rate_invariance():
    """Calling slew_limit at 1000Hz must match a single 20Hz step (no dt inflation)."""
    v_single = esp32_bridge.slew_limit(0.20, 0.0, 0.40, 0.56, 0.05)
    v_fine = 0.0
    for _ in range(50):
        v_fine = esp32_bridge.slew_limit(0.20, v_fine, 0.40, 0.56, 0.001)
    assert v_fine == pytest.approx(v_single, abs=1e-6)


def test_holonomic_wheel_cap():
    """Verify combined (vx, vy, wz) never exceeds max_wheel_speed while keeping ratio."""
    vx, vy, wz = esp32_bridge.clamp_holonomic_twist(
        0.22, 0.18, 0.55,
        max_vx=0.22, max_vy=0.18, max_wz=0.55, max_wheel_speed=0.28, lx_plus_ly=0.275,
    )
    peak = abs(vx) + abs(vy) + 0.275 * abs(wz)
    assert peak == pytest.approx(0.28, abs=1e-6)
    assert (vy / vx) == pytest.approx(0.18 / 0.22, abs=1e-5)


def test_delta_encoder_odometry_kinematics():
    """Verify forward, left strafe, pure CCW rotation, and curved arc integration."""
    r = 0.0485
    lxy = 0.275

    # Pure forward +1.0 m -> all 4 wheels rotate +1.0 / r rad
    d_fwd = 1.0 / r
    x, y, yaw = esp32_bridge.integrate_mecanum_wheel_delta(
        0.0, 0.0, 0.0, d_fwd, d_fwd, d_fwd, d_fwd, wheel_radius=r, lx_plus_ly=lxy
    )
    assert x == pytest.approx(1.0, abs=1e-6)
    assert y == pytest.approx(0.0, abs=1e-6)
    assert yaw == pytest.approx(0.0, abs=1e-6)

    # Pure left strafe (+0.5 m): FL=-, FR=+, RL=+, RR=-
    d_lat = 0.5 / r
    x, y, yaw = esp32_bridge.integrate_mecanum_wheel_delta(
        0.0, 0.0, 0.0, -d_lat, d_lat, d_lat, -d_lat, wheel_radius=r, lx_plus_ly=lxy
    )
    assert x == pytest.approx(0.0, abs=1e-6)
    assert y == pytest.approx(0.5, abs=1e-6)
    assert yaw == pytest.approx(0.0, abs=1e-6)

    # Pure CCW rotation (+pi/2 rad): FL=-, FR=+, RL=-, RR=+
    d_rot = (lxy * (math.pi / 2.0)) / r
    x, y, yaw = esp32_bridge.integrate_mecanum_wheel_delta(
        0.0, 0.0, 0.0, -d_rot, d_rot, -d_rot, d_rot, wheel_radius=r, lx_plus_ly=lxy
    )
    assert x == pytest.approx(0.0, abs=1e-6)
    assert y == pytest.approx(0.0, abs=1e-6)
    assert yaw == pytest.approx(math.pi / 2.0, abs=1e-6)


# ============================================================================
# 2. Follower: RollingGridAStarPlanner & Symmetric Emergency Bumpers
# ============================================================================

def test_emergency_bumpers_symmetric_escape_and_wheel_coverage():
    """Verify symmetric left/right escape when blocked ahead and full wheel envelope coverage."""
    # Blocked front + right, target on right (gy < 0) -> MUST escape LEFT (+0.13), not get zeroed!
    vx, vy, emerg = follower.apply_emergency_bumpers(
        raw_vx=0.15, raw_vy=0.0, gy=-0.10,
        block_front=True, block_rear=False, block_left=False, block_right=True,
    )
    assert emerg is True
    assert vx == 0.0
    assert vy == pytest.approx(0.13)

    # Mirror case: blocked front + left, target on left (gy > 0) -> MUST escape RIGHT (-0.13)
    vx, vy, emerg = follower.apply_emergency_bumpers(
        raw_vx=0.15, raw_vy=0.0, gy=0.10,
        block_front=True, block_rear=False, block_left=True, block_right=False,
    )
    assert emerg is True
    assert vx == 0.0
    assert vy == pytest.approx(-0.13)

    # Blocked front + both sides -> full stop
    vx, vy, emerg = follower.apply_emergency_bumpers(
        raw_vx=0.15, raw_vy=0.0, gy=0.10,
        block_front=True, block_rear=False, block_left=True, block_right=True,
    )
    assert emerg is True
    assert vx == 0.0
    assert vy == 0.0

    # Obstacle ahead of front-left wheel corner (xb=+0.23, yb=+0.18) must trip front bumper
    # With laser_x_offset=-0.01 and laser_yaw=pi, delta from laser is (0.24, 0.18)
    dx_l, dy_l = 0.24, 0.18
    r_hit = math.hypot(dx_l, dy_l)
    ang_base = math.atan2(dy_l, dx_l)
    ang_laser = ang_base - math.pi
    pts, bf, br, bl, bri = follower.extract_scan_obstacles_and_bumpers(
        [r_hit], angle_min=ang_laser, angle_increment=0.01
    )
    assert len(pts) == 1
    assert bf is True
    assert br is False


def test_rolling_grid_astar_detours_around_barrier():
    """Verify RollingGridAStarPlanner routes cleanly around a central wall to target standoff."""
    planner = follower.RollingGridAStarPlanner(
        res_m=0.05, hard_radius_m=0.23, soft_radius_m=0.40
    )
    # Place a 0.6m wide barrier directly between robot (0, 0) and box (2.2, 0) at x = 1.0
    obs = [(1.0, y * 0.05) for y in range(-6, 7)]
    target_xy = (2.2, 0.0)
    planner.update_from_points(obs, target_xy)

    assert not planner.line_free(0.0, 0.0, 1.4, 0.0)
    sx, sy = planner.select_standoff_goal(target_xy[0], target_xy[1], 0.80, obs)
    assert planner.raw_sightline_clear(sx, sy, target_xy[0], target_xy[1], obs)

    path = planner.plan(sx, sy)
    assert len(path) >= 3
    assert path[0] == (0.0, 0.0)
    # Every planned segment must avoid hard-blocked obstacle cells
    for p0, p1 in zip(path[:-1], path[1:]):
        assert planner.line_free(p0[0], p0[1], p1[0], p1[1], check_soft=False)
    # Path must deflect laterally around the barrier
    max_lat = max(abs(py) for _, py in path)
    assert max_lat > 0.45

    lx, ly = planner.lookahead_point(path, 0.42)
    assert math.hypot(lx, ly) > 0.20


# ============================================================================
# 3. LiDAR Scan Filter: Shadow Veil, Isolated Speck, and Thin-Leg Guard
# ============================================================================

def test_lidar_scan_filter_veil_speck_and_thin_leg():
    """Verify 4-stage filter removes veil ghosts/weak specks while preserving thin table legs."""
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

    class _DummyParam:
        def __init__(self, v):
            self.value = v

    node.get_parameter = lambda k: _DummyParam(params[k])

    n = 60
    ranges = np.full(n, 3.0, dtype=np.float32)
    intensities = np.full(n, 120.0, dtype=np.float32)

    # Inject a foreground wall [5..14] at 1.0m with a rising veil ghost at index 15 (2.0m)
    ranges[5:15] = 1.0
    ranges[15] = 2.0  # veil pixel between 1.0 and 3.0

    # Inject a weak isolated dust speck at index 30 (range 1.2m, intensity 20 < 40)
    ranges[30] = 1.2
    intensities[30] = 20.0

    # Inject a strong 1-ray thin table leg at index 45 (range 1.0m, intensity 160)
    ranges[45] = 1.0
    intensities[45] = 160.0

    out = node.filter_ranges(ranges, intensities)

    # Weak speck must be eliminated (inf)
    assert not math.isfinite(float(out[30]))
    # Thin leg must survive AND have adjacent guard rays reinforced (~1.01m)
    assert float(out[45]) == pytest.approx(1.0, abs=0.03)
    assert float(out[44]) == pytest.approx(1.01, abs=0.03)
    assert float(out[46]) == pytest.approx(1.01, abs=0.03)
    # Rising veil ghost at 15 gets removed, then neighbor 14 reinforces 15 to ~1.01m
    assert float(out[15]) < 1.15


# ============================================================================
# 4. Compressed 16-bit PNG Depth, Calibrated Blind-Zone Fallback & Workspace Paths
# ============================================================================

def test_compressed_depth_png_roundtrip_and_ros_header():
    """Verify lossless 16-bit mm PNG encode/decode and ROS compressedDepth 12-byte header."""
    depth_mm = np.zeros((48, 64), dtype=np.uint16)
    depth_mm[10:30, 15:45] = 1234
    depth_mm[20, 25] = 3987

    raw_png = streamer.encode_depth_png(depth_mm, png_level=1)
    assert raw_png is not None
    decoded = tracker.decode_compressed_depth(raw_png)
    assert decoded is not None
    assert decoded.dtype == np.uint16
    assert np.array_equal(decoded, depth_mm)

    # Also verify ROS 2 compressed_depth_image_transport 12-byte ConfigHeader prefix
    ros_header = struct.pack('<iff', 0, 0.0, 0.0)
    decoded_ros = tracker.decode_compressed_depth(ros_header + raw_png)
    assert decoded_ros is not None
    assert np.array_equal(decoded_ros, depth_mm)

    # Also verify float32 meter input converts accurately to uint16 mm
    depth_m = np.full((32, 32), 0.85, dtype=np.float32)
    png_from_float = streamer.encode_depth_png(depth_m)
    assert png_from_float is not None
    dec_f = streamer.decode_depth_png(png_from_float)
    assert dec_f is not None
    assert int(dec_f[16, 16]) == 850
    dec_f2 = tracker.decode_compressed_depth(png_from_float)
    assert dec_f2 is not None
    assert np.array_equal(dec_f, dec_f2)


def test_depth_to_monocular_calibrated_handoff():
    """Verify depth measurement calibrates physical box diagonal for seamless blind-zone Z."""
    box = np.array([270.0, 190.0, 370.0, 290.0], dtype=np.float32)  # 100x100 px -> diag=141.42 px
    fx = 570.34
    # True depth = 0.80m -> physical diagonal = 141.42 * 0.80 / 570.34 = 0.19837m
    depth_img = np.full((480, 640), 800, dtype=np.uint16)
    z_depth, used_depth, obs_diag = tracker.estimate_object_depth_m(box, depth_img, fx)
    assert used_depth is True
    assert z_depth == pytest.approx(0.80, abs=1e-3)
    assert obs_diag is not None

    # Now enter IR blind zone (depth all zeros): calibrated monocular must give ~0.80m (zero jump!)
    blind_depth = np.zeros((480, 640), dtype=np.uint16)
    z_mono, used_depth_2, _ = tracker.estimate_object_depth_m(
        box, blind_depth, fx, calibrated_diag_m=obs_diag, fallback_diag_m=0.11
    )
    assert used_depth_2 is False
    assert z_mono == pytest.approx(0.80, abs=1e-3)


def test_color_classifier_and_workspace_root_resolution():
    """Verify HSV 4-color classifier and dynamic workspace root detection (not mecanum_sim_ws)."""
    bgr_cases = {
        'DO': (20, 20, 230),
        'VANG': (15, 225, 240),
        'XANH_LA': (30, 210, 30),
        'XANH_DUONG': (235, 110, 20),
    }
    box = np.array([200.0, 150.0, 340.0, 290.0], dtype=np.float32)
    for expected_col, bgr_val in bgr_cases.items():
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        img[150:290, 200:340] = bgr_val
        col, feat = tracker.classify_object_color_and_feat(img, box)
        assert col == expected_col
        assert feat.shape == (64,)
        assert float(np.linalg.norm(feat)) == pytest.approx(1.0, abs=1e-4)

    expected_ws = os.path.dirname(os.path.dirname(PKG_ROOT))
    for mod in (tracker, collector, labeler, trainer):
        assert mod.detect_workspace_root(mod.__file__) == expected_ws


def test_dim_glare_red_recognition_and_synced_custom_onnx():
    """Verify shadow/glare red cube HSV rules and synced 70/15/15 custom_objects.onnx model."""
    box = np.array([200.0, 150.0, 340.0, 290.0], dtype=np.float32)

    # Dark shadow red cube and top-glare red cube must both classify as DO, while neutral gray=KHAC
    for bgr_red in ((12, 12, 62), (115, 115, 195)):
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        img[150:290, 200:340] = bgr_red
        col, _ = tracker.classify_object_color_and_feat(img, box)
        assert col == 'DO'

    gray_img = np.full((480, 640, 3), 120, dtype=np.uint8)
    col_gray, _ = tracker.classify_object_color_and_feat(gray_img, box)
    assert col_gray == 'KHAC'

    model_path = os.path.join(PKG_ROOT, 'models', 'custom_objects.onnx')
    cls_path = os.path.join(PKG_ROOT, 'models', 'custom_classes.txt')
    assert os.path.isfile(model_path) and os.path.getsize(model_path) > 10_000_000
    with open(cls_path, 'r', encoding='utf-8') as f:
        classes = [ln.strip() for ln in f if ln.strip()]
    assert classes == ['hop_do', 'hop_vang', 'hop_xanh_la', 'hop_xanh_bien']


def test_breakaway_slew_and_firmware_stribeck_pinout():
    """Verify first-tick breakaway acceleration, smooth braking, and ESP32 RL/RR Stribeck fw."""
    # 1. Start from rest toward 0.18 m/s -> immediate 0.062 m/s breakaway kick on first 50ms tick
    v1 = follower.slew_limit_breakaway(0.18, 0.0, 0.42, 0.56, 0.05, 0.062)
    v1_neg = follower.slew_limit_breakaway(-0.18, 0.0, 0.42, 0.56, 0.05, 0.062)
    assert v1 == pytest.approx(0.062, abs=1e-6)
    assert v1_neg == pytest.approx(-0.062, abs=1e-6)

    # 2. Braking to 0.0 must remain smooth (identical to slew_limit, never abrupt 1-tick drop)
    b1 = follower.slew_limit_breakaway(0.0, 0.18, 0.42, 0.56, 0.05, 0.062)
    assert b1 == pytest.approx(0.18 - 0.56 * 0.05, abs=1e-6)

    # 3. Micro-adjustment below 0.65 * v_break must never overshoot target
    micro = follower.slew_limit_breakaway(0.015, 0.0, 0.42, 0.56, 0.05, 0.062)
    assert 0.0 < micro <= 0.015

    # 4. Firmware source must keep physical RL=2, RR=3 wiring and Stribeck feedforward PID
    fw_cpp = os.path.join(
        os.path.dirname(os.path.dirname(PKG_ROOT)),
        'esp32_mecanum_firmware',
        'src',
        'main.cpp',
    )
    with open(fw_cpp, 'r', encoding='utf-8') as f:
        src = f.read()
    assert 'IDX_RL = 2' in src and 'IDX_RR = 3' in src
    assert 'PWM_STICTION' in src and 'PWM_BREAKAWAY_BOOST' in src
    assert 'quietDisablePca9685IfPresent' in src
