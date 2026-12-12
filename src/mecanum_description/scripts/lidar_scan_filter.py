#!/usr/bin/env python3
"""Edge-Preserving LiDAR Filter & Thin-Obstacle (Table-Leg) Enhancer for LDobot LD14."""

import math

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import LaserScan


class LidarScanFilter(Node):
    """Clean LD14 triangulation noise/ghosts, sharpen walls, and stabilize thin table legs."""

    def __init__(self) -> None:
        """Initialize filter parameters, /scan_raw subscriber, and /scan publisher."""
        super().__init__('lidar_scan_filter')

        self.declare_parameter('input_topic', '/scan_raw')
        self.declare_parameter('output_topic', '/scan')
        self.declare_parameter('min_range_m', 0.14)
        self.declare_parameter('max_range_m', 8.00)
        self.declare_parameter('min_intensity', 15.0)
        self.declare_parameter('isolated_speck_intensity', 40.0)
        self.declare_parameter('shadow_jump_m', 0.12)
        self.declare_parameter('planar_smooth_thresh_m', 0.055)
        self.declare_parameter('reinforce_thin_legs', True)
        self.declare_parameter('thin_leg_max_dist_m', 1.80)
        self.declare_parameter('thin_leg_bg_jump_m', 0.25)
        # Che phản xạ sát đuôi xe của cột Camera 2x2cm (0° trong laser_frame = phía sau xe)
        self.declare_parameter('rear_mast_mask_enable', True)
        self.declare_parameter('rear_mast_center_deg', 0.0)
        self.declare_parameter('rear_mast_half_angle_deg', 18.0)
        self.declare_parameter('rear_mast_max_dist_m', 0.25)

        in_topic = self.get_parameter('input_topic').value
        out_topic = self.get_parameter('output_topic').value

        out_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self.sub = self.create_subscription(
            LaserScan, in_topic, self.scan_cb, qos_profile_sensor_data
        )
        self.pub = self.create_publisher(LaserScan, out_topic, out_qos)

        self.get_logger().info(
            f'LidarScanFilter active: {in_topic} -> {out_topic} '
            '(RearMastMask + ShadowRemoval + PlanarSmooth + ThinLegGuard)'
        )

    def _get_param_or(self, name: str, default):
        """Read parameter value with safe fallback for lightweight unit-test mocks."""
        try:
            return self.get_parameter(name).value
        except Exception:
            return default

    def filter_ranges(
        self,
        raw_ranges: np.ndarray,
        raw_intensities: np.ndarray | None,
        angle_min: float | None = None,
        angle_increment: float | None = None,
    ) -> np.ndarray:
        """Apply 4-stage vectorized filtering + rear camera-mast self-mask to LaserScan."""
        n = raw_ranges.size
        if n < 8:
            return raw_ranges

        min_r = float(self.get_parameter('min_range_m').value)
        max_r = float(self.get_parameter('max_range_m').value)
        min_int = float(self.get_parameter('min_intensity').value)
        speck_int = float(self.get_parameter('isolated_speck_intensity').value)
        shadow_jump = float(self.get_parameter('shadow_jump_m').value)
        smooth_th = float(self.get_parameter('planar_smooth_thresh_m').value)
        reinforce = bool(self.get_parameter('reinforce_thin_legs').value)
        leg_max_d = float(self.get_parameter('thin_leg_max_dist_m').value)
        leg_jump = float(self.get_parameter('thin_leg_bg_jump_m').value)
        mask_mast = bool(self._get_param_or('rear_mast_mask_enable', True))
        mast_center_rad = math.radians(float(self._get_param_or('rear_mast_center_deg', 0.0)))
        mast_half_rad = math.radians(float(self._get_param_or('rear_mast_half_angle_deg', 18.0)))
        mast_max_d = float(self._get_param_or('rear_mast_max_dist_m', 0.25))

        r = raw_ranges.astype(np.float64, copy=True)

        # 1. Cổng lọc cự ly hợp lệ, che phản xạ cột Camera sau đuôi & lọc cường độ bụi
        valid = np.isfinite(r) & (r >= min_r) & (r <= max_r)
        mast_masked = np.zeros(n, dtype=bool)
        if mask_mast and angle_min is not None and angle_increment is not None:
            angles = float(angle_min) + np.arange(n, dtype=np.float64) * float(angle_increment)
            ang_diff = np.abs(
                np.arctan2(
                    np.sin(angles - mast_center_rad),
                    np.cos(angles - mast_center_rad),
                )
            )
            mast_masked = (ang_diff <= mast_half_rad) & (r <= mast_max_d)
            valid &= ~mast_masked
        has_int = (
            raw_intensities is not None
            and raw_intensities.size == n
            and float(np.max(raw_intensities)) > 1.0
        )
        if has_int:
            valid &= raw_intensities >= min_int
        r[~valid] = np.inf

        with np.errstate(invalid='ignore'):
            r_prev = np.roll(r, 1)
            r_next = np.roll(r, -1)
            both_neighbors_valid = np.isfinite(r_prev) & np.isfinite(r_next)

            rising_veil = (
                both_neighbors_valid
                & (r > r_prev + shadow_jump)
                & (r < r_next - shadow_jump)
            )
            falling_veil = (
                both_neighbors_valid
                & (r > r_next + shadow_jump)
                & (r < r_prev - shadow_jump)
            )
            r[rising_veil | falling_veil] = np.inf

            r_prev = np.roll(r, 1)
            r_next = np.roll(r, -1)
            isolated_single = (
                np.isfinite(r)
                & (np.abs(r - r_prev) > 0.12)
                & (np.abs(r - r_next) > 0.12)
            )
            if has_int:
                weak_speck = isolated_single & (raw_intensities < speck_int)
            else:
                weak_speck = isolated_single & (r > 1.50)
            r[weak_speck] = np.inf

            weights = (0.12, 0.24, 0.28, 0.24, 0.12)
            shifts = (-2, -1, 0, 1, 2)
            w_sum = np.zeros(n, dtype=np.float64)
            r_sum = np.zeros(n, dtype=np.float64)
            base_valid = np.isfinite(r)

            for sh, wt in zip(shifts, weights):
                rs = np.roll(r, sh)
                coplanar = base_valid & np.isfinite(rs) & (np.abs(rs - r) <= smooth_th)
                w_sum += np.where(coplanar, wt, 0.0)
                r_sum += np.where(coplanar, wt * rs, 0.0)

            smoothed = np.where(
                base_valid & (w_sum > 0.0), r_sum / np.maximum(w_sum, 1e-6), np.inf
            )

        # 4. Gia cố cụm vật cản mảnh (chân bàn / chân ghế 1-3 tia ở cự ly gần < 1.8m)
        #    Ngăn tia nền hai bên xóa mất chân bàn trên local_costmap (Raytrace Clearing)
        if reinforce:
            out = smoothed.copy()
            s_prev = np.roll(smoothed, 1)
            s_next = np.roll(smoothed, -1)
            for i in range(n):
                ri = smoothed[i]
                if not (math.isfinite(ri) and ri <= leg_max_d):
                    continue
                # Nếu tia bên trái nhảy vọt ra nền xa (> ri + 0.25m) -> đệm 1 tia bảo vệ sườn trái
                if (not math.isfinite(s_prev[i])) or (s_prev[i] > ri + leg_jump):
                    left_idx = (i - 1) % n
                    if not mast_masked[left_idx] and out[left_idx] > ri + leg_jump:
                        out[left_idx] = ri + 0.01
                # Nếu tia bên phải nhảy vọt ra nền xa (> ri + 0.25m) -> đệm 1 tia bảo vệ sườn phải
                if (not math.isfinite(s_next[i])) or (s_next[i] > ri + leg_jump):
                    right_idx = (i + 1) % n
                    if not mast_masked[right_idx] and out[right_idx] > ri + leg_jump:
                        out[right_idx] = ri + 0.01
            smoothed = out

        return smoothed.astype(np.float32)

    def scan_cb(self, msg: LaserScan) -> None:
        """Filter incoming raw scan and republish cleaned scan with identical header."""
        raw_r = np.asarray(msg.ranges, dtype=np.float32)
        raw_i = (
            np.asarray(msg.intensities, dtype=np.float32)
            if len(msg.intensities) == len(msg.ranges)
            else None
        )
        clean_r = self.filter_ranges(
            raw_r,
            raw_i,
            angle_min=float(msg.angle_min),
            angle_increment=float(msg.angle_increment),
        )

        out = LaserScan()
        out.header = msg.header
        out.angle_min = msg.angle_min
        out.angle_max = msg.angle_max
        out.angle_increment = msg.angle_increment
        out.time_increment = msg.time_increment
        out.scan_time = msg.scan_time
        out.range_min = msg.range_min
        out.range_max = msg.range_max
        out.ranges = clean_r.tolist()
        out.intensities = msg.intensities
        self.pub.publish(out)


def main(args=None) -> None:
    """Run Edge-Preserving LiDAR Scan Filter node."""
    rclpy.init(args=args)
    node = LidarScanFilter()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
