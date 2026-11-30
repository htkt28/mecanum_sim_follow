#!/usr/bin/env python3
"""3-DOF Holonomic Mecanum Visual-Servoing Follower with 360-deg LiDAR Safety Shield."""

import math
import time

from geometry_msgs.msg import PoseStamped, Twist
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan


def clamp(val: float, low: float, high: float) -> float:
    """Clamp value into [low, high]."""
    return max(low, min(high, val))


class AstraMecanumFollower(Node):
    """Control vx, vy, wz to follow the locked 3D target at a safe standoff distance."""

    def __init__(self) -> None:
        """Initialize parameters, subscribers (/target_object_pose, /scan), and /cmd_vel."""
        super().__init__('astra_object_follower')

        self.declare_parameter('target_dist_m', 0.85)
        self.declare_parameter('dist_deadband_m', 0.05)
        self.declare_parameter('lat_deadband_m', 0.035)
        self.declare_parameter('yaw_deadband_rad', 0.05)
        self.declare_parameter('kp_vx', 0.85)
        self.declare_parameter('kp_vy', 0.70)
        self.declare_parameter('kp_wz', 1.35)
        self.declare_parameter('max_vx', 0.30)
        self.declare_parameter('max_vy', 0.25)
        self.declare_parameter('max_wz', 0.85)
        self.declare_parameter('safety_stop_dist_m', 0.32)
        self.declare_parameter('target_timeout_sec', 0.35)

        self.last_target_time = 0.0
        self.target_x_opt = 0.0
        self.target_z_opt = 0.85

        self.block_front = False
        self.block_rear = False
        self.block_left = False
        self.block_right = False

        self.prev_vx = 0.0
        self.prev_vy = 0.0
        self.prev_wz = 0.0
        self.was_moving = False

        self.pose_sub = self.create_subscription(
            PoseStamped,
            '/target_object_pose',
            self.target_pose_cb,
            10,
        )
        self.scan_sub = self.create_subscription(
            LaserScan,
            '/scan',
            self.scan_cb,
            10,
        )
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.ctrl_timer = self.create_timer(0.05, self.control_loop)

        self.get_logger().info(
            'AstraMecanumFollower ready: 3-DOF Holonomic tracking @ 0.85m + LiDAR Shield'
        )

    def target_pose_cb(self, msg: PoseStamped) -> None:
        """Receive locked 3D target coordinates in camera optical frame (X right, Z forward)."""
        self.target_x_opt = float(msg.pose.position.x)
        self.target_z_opt = float(msg.pose.position.z)
        self.last_target_time = time.monotonic()

    def scan_cb(self, msg: LaserScan) -> None:
        """Check 4 directional collision zones around chassis from 360-deg LD14 /scan."""
        stop_d = self.get_parameter('safety_stop_dist_m').value
        b_front = b_rear = b_left = b_right = False

        angle = msg.angle_min
        inc = msg.angle_increment
        for r in msg.ranges:
            if 0.14 < r < stop_d and math.isfinite(r):
                # laser_frame xoay 180 do (yaw = pi) so voi base_link
                xb = -r * math.cos(angle)
                yb = -r * math.sin(angle)
                if xb > 0.15 and abs(yb) < 0.18:
                    b_front = True
                elif xb < -0.15 and abs(yb) < 0.18:
                    b_rear = True
                if yb > 0.15 and abs(xb) < 0.18:
                    b_left = True
                elif yb < -0.15 and abs(xb) < 0.18:
                    b_right = True
            angle += inc

        self.block_front = b_front
        self.block_rear = b_rear
        self.block_left = b_left
        self.block_right = b_right

    def control_loop(self) -> None:
        """Compute smooth 3-DOF (vx, vy, wz) Twist command at 20 Hz."""
        now = time.monotonic()
        timeout = self.get_parameter('target_timeout_sec').value

        if (now - self.last_target_time) > timeout or self.target_z_opt <= 0.1:
            if self.was_moving:
                self.prev_vx = 0.0
                self.prev_vy = 0.0
                self.prev_wz = 0.0
                self.cmd_pub.publish(Twist())
                self.was_moving = False
            return

        d_des = self.get_parameter('target_dist_m').value
        d_dead = self.get_parameter('dist_deadband_m').value
        lat_dead = self.get_parameter('lat_deadband_m').value
        yaw_dead = self.get_parameter('yaw_deadband_rad').value

        kp_vx = self.get_parameter('kp_vx').value
        kp_vy = self.get_parameter('kp_vy').value
        kp_wz = self.get_parameter('kp_wz').value

        max_vx = self.get_parameter('max_vx').value
        max_vy = self.get_parameter('max_vy').value
        max_wz = self.get_parameter('max_wz').value

        # 1. Sai số khoảng cách dọc trục Z (Z > d_des -> tiến tới vx > 0; Z < d_des -> lùi vx < 0)
        err_dist = self.target_z_opt - d_des
        raw_vx = 0.0 if abs(err_dist) < d_dead else clamp(kp_vx * err_dist, -max_vx, max_vx)

        # 2. Sai số lệch ngang X (+X là bên Phải -> trượt Phải vy < 0, xoay Phải wz < 0)
        raw_vy = (
            0.0
            if abs(self.target_x_opt) < lat_dead
            else clamp(-kp_vy * self.target_x_opt, -max_vy, max_vy)
        )

        yaw_err = -math.atan2(self.target_x_opt, self.target_z_opt)
        raw_wz = 0.0 if abs(yaw_err) < yaw_dead else clamp(kp_wz * yaw_err, -max_wz, max_wz)

        # 3. Khiên an toàn 360 độ từ LiDAR LD14 chống lùi/trượt đâm tường
        if raw_vx > 0.0 and self.block_front:
            raw_vx = 0.0
        elif raw_vx < 0.0 and self.block_rear:
            raw_vx = 0.0
        if raw_vy > 0.0 and self.block_left:
            raw_vy = 0.0
        elif raw_vy < 0.0 and self.block_right:
            raw_vy = 0.0

        # 4. Làm mượt gia tốc (Exponential smoothing)
        vx = 0.65 * raw_vx + 0.35 * self.prev_vx
        vy = 0.65 * raw_vy + 0.35 * self.prev_vy
        wz = 0.65 * raw_wz + 0.35 * self.prev_wz
        if abs(vx) < 0.01:
            vx = 0.0
        if abs(vy) < 0.01:
            vy = 0.0
        if abs(wz) < 0.01:
            wz = 0.0

        self.prev_vx, self.prev_vy, self.prev_wz = vx, vy, wz

        cmd = Twist()
        cmd.linear.x = vx
        cmd.linear.y = vy
        cmd.angular.z = wz
        self.cmd_pub.publish(cmd)
        self.was_moving = (vx != 0.0 or vy != 0.0 or wz != 0.0)


def main(args=None) -> None:
    """Run the 3-DOF Mecanum visual-servoing object follower node."""
    rclpy.init(args=args)
    node = AstraMecanumFollower()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.cmd_pub.publish(Twist())
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
