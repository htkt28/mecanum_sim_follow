#!/usr/bin/env python3
"""ROS 2 Serial Bridge Node connecting Raspberry Pi 5 to ESP32 Mecanum + MPU6050 controller."""

import math
import os
import termios
import time

from geometry_msgs.msg import Quaternion, Twist
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu, JointState


def clamp(val: float, low: float, high: float) -> float:
    """Clamp value into [low, high]."""
    return max(low, min(high, val))


def wrap_angle(angle: float) -> float:
    """Normalize planar angle in radians into [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def slew_limit(
    target: float, prev: float, max_acc: float, max_dec: float, dt: float
) -> float:
    """Apply sign-symmetric accel/decel rate limit with exact zero-crossing split."""
    if dt <= 0.0:
        return prev
    if prev != 0.0 and (target * prev) < 0.0:
        t_zero = abs(prev) / max(1e-4, max_dec)
        if t_zero >= dt:
            return prev + (-max_dec * dt if prev > 0.0 else max_dec * dt)
        step_acc = max_acc * (dt - t_zero)
        return clamp(target, -step_acc, step_acc)
    rate = max_acc if abs(target) > abs(prev) else max_dec
    max_step = max(0.0, rate * dt)
    return prev + clamp(target - prev, -max_step, max_step)


def clamp_holonomic_twist(
    vx: float,
    vy: float,
    wz: float,
    max_vx: float,
    max_vy: float,
    max_wz: float,
    max_wheel_speed: float,
    lx_plus_ly: float = 0.275,
) -> tuple[float, float, float]:
    """Clamp body twist and scale proportionally so no Mecanum wheel exceeds max_wheel_speed."""
    vx = clamp(vx, -max_vx, max_vx)
    vy = clamp(vy, -max_vy, max_vy)
    wz = clamp(wz, -max_wz, max_wz)
    peak = abs(vx) + abs(vy) + lx_plus_ly * abs(wz)
    if peak > max_wheel_speed and peak > 1e-6:
        sc = max_wheel_speed / peak
        vx, vy, wz = vx * sc, vy * sc, wz * sc
    return vx, vy, wz


def integrate_mecanum_wheel_delta(
    x: float,
    y: float,
    yaw: float,
    d_fl: float,
    d_fr: float,
    d_rl: float,
    d_rr: float,
    wheel_radius: float = 0.0485,
    lx_plus_ly: float = 0.275,
) -> tuple[float, float, float]:
    """Integrate 2D odometry pose from incremental Mecanum wheel angles (radians) via RK2."""
    ds_fl = d_fl * wheel_radius
    ds_fr = d_fr * wheel_radius
    ds_rl = d_rl * wheel_radius
    ds_rr = d_rr * wheel_radius

    dx_b = 0.25 * (ds_fl + ds_fr + ds_rl + ds_rr)
    dy_b = 0.25 * (-ds_fl + ds_fr + ds_rl - ds_rr)
    d_yaw = (-ds_fl + ds_fr - ds_rl + ds_rr) / (4.0 * lx_plus_ly)

    yaw_mid = yaw + 0.5 * d_yaw
    cos_y = math.cos(yaw_mid)
    sin_y = math.sin(yaw_mid)
    new_x = x + (dx_b * cos_y - dy_b * sin_y)
    new_y = y + (dx_b * sin_y + dy_b * cos_y)
    new_yaw = wrap_angle(yaw + d_yaw)
    return new_x, new_y, new_yaw


def yaw_to_quaternion(yaw: float) -> Quaternion:
    """Convert planar yaw angle (radians) into a ROS geometry_msgs/Quaternion."""
    q = Quaternion()
    q.x = 0.0
    q.y = 0.0
    q.z = math.sin(yaw * 0.5)
    q.w = math.cos(yaw * 0.5)
    return q


class Esp32MecanumBridge(Node):
    """Bidirectional USB-Serial bridge between ROS 2 and ESP32 motor/IMU controller."""

    def __init__(self) -> None:
        """Initialize ROS 2 publishers, subscribers, parameters, and serial port."""
        super().__init__('esp32_mecanum_bridge')

        self.declare_parameter('serial_port', '/dev/esp32')
        self.declare_parameter('baudrate', 115200)
        self.declare_parameter('odom_frame_id', 'odom')
        self.declare_parameter('base_frame_id', 'base_link')
        self.declare_parameter('imu_frame_id', 'imu_link')
        self.declare_parameter('cmd_timeout_sec', 0.45)
        self.declare_parameter('max_vx', 0.22)
        self.declare_parameter('max_vy', 0.18)
        self.declare_parameter('max_wz', 0.62)
        self.declare_parameter('max_wheel_speed', 0.28)
        self.declare_parameter('max_accel_xy', 0.48)
        self.declare_parameter('max_decel_xy', 0.68)
        self.declare_parameter('max_accel_y_ratio', 0.88)
        self.declare_parameter('max_accel_wz', 1.65)
        self.declare_parameter('max_decel_wz', 2.10)
        self.declare_parameter('wheel_radius', 0.0485)
        self.declare_parameter('lx_plus_ly', 0.275)
        self.declare_parameter('zupt_max_gyro_rad_s', 0.08)
        self.declare_parameter('enable_breakaway_pass', True)
        self.declare_parameter('cardinal_only', False)

        self.port_name = self.get_parameter('serial_port').get_parameter_value().string_value
        self.baudrate = self.get_parameter('baudrate').get_parameter_value().integer_value
        self.odom_frame = self.get_parameter('odom_frame_id').get_parameter_value().string_value
        self.base_frame = self.get_parameter('base_frame_id').get_parameter_value().string_value
        self.imu_frame = self.get_parameter('imu_frame_id').get_parameter_value().string_value
        self.cmd_timeout = self.get_parameter('cmd_timeout_sec').get_parameter_value().double_value

        self.odom_pub = self.create_publisher(Odometry, '/wheel/odom', 20)
        self.imu_pub = self.create_publisher(Imu, '/imu/data', 20)
        self.joint_pub = self.create_publisher(JointState, '/joint_states', 20)

        self.cmd_sub = self.create_subscription(Twist, '/cmd_vel', self.cmd_vel_callback, 10)

        self.ser_fd: int | None = None
        self.rx_buf = b''
        self.last_reconnect_attempt = 0.0

        self.x = 0.0
        self.y = 0.0
        self.yaw_odom = 0.0
        self.yaw_imu = 0.0
        self.gyro_bias_z = 0.0
        self.bias_samples = 0
        self.last_odom_time: float | None = None
        self.prev_wheel_pos: tuple[float, float, float, float] | None = None

        self.latest_cmd = (0.0, 0.0, 0.0)
        self.sent_cmd = (0.0, 0.0, 0.0)
        self.last_cmd_msg_time = 0.0
        self.last_ramp_time = time.monotonic()
        self.cmd_active = False

        self.wheel_joints = [
            'front_left_wheel_joint',
            'front_right_wheel_joint',
            'rear_left_wheel_joint',
            'rear_right_wheel_joint',
        ]

        self.connect_serial()
        self.read_timer = self.create_timer(0.01, self.read_serial_loop)
        self.cmd_timer = self.create_timer(0.05, self.send_cmd_keepalive)

    def _close_fd(self) -> None:
        """Close raw POSIX serial fd without toggling DTR/RTS."""
        if self.ser_fd is not None:
            try:
                os.close(self.ser_fd)
            except Exception:
                pass
            self.ser_fd = None

    def connect_serial(self) -> None:
        """Open USB serial link to ESP32 via TCSANOW/-HUPCL (no reset, no CP210X_PURGE)."""
        now = time.monotonic()
        if now - self.last_reconnect_attempt < 2.0:
            return
        self.last_reconnect_attempt = now
        try:
            fd = os.open(self.port_name, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
            baud_map = {
                9600: termios.B9600,
                57600: termios.B57600,
                115200: termios.B115200,
                230400: termios.B230400,
            }
            b_const = baud_map.get(self.baudrate, termios.B115200)
            attrs = termios.tcgetattr(fd)
            attrs[0] = 0
            attrs[1] = 0
            attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL | b_const
            attrs[3] = 0
            attrs[4] = b_const
            attrs[5] = b_const
            attrs[6][termios.VMIN] = 0
            attrs[6][termios.VTIME] = 0
            termios.tcsetattr(fd, termios.TCSANOW, attrs)
            try:
                while os.read(fd, 4096):
                    pass
            except BlockingIOError:
                pass
            self.ser_fd = fd
            self.rx_buf = b''
            self.get_logger().info(
                f'Connected to ESP32 on {self.port_name} @ {self.baudrate} baud (no-reset)'
            )
        except OSError as exc:
            self.ser_fd = None
            self.get_logger().warn(
                f'Waiting for ESP32 on {self.port_name}: {exc}',
                throttle_duration_sec=5.0,
            )

    def write_line(self, text: str) -> None:
        """Write an ASCII command line safely to the ESP32 serial port."""
        if self.ser_fd is None:
            return
        try:
            os.write(self.ser_fd, text.encode('ascii'))
        except OSError as exc:
            self.get_logger().error(f'ESP32 serial write error: {exc}')
            self._close_fd()

    def _clamp_anti_slip(self, vx: float, vy: float, wz: float) -> tuple[float, float, float]:
        """Clamp body twist and scale proportionally so no Mecanum wheel slips."""
        return clamp_holonomic_twist(
            vx,
            vy,
            wz,
            max_vx=float(self.get_parameter('max_vx').value),
            max_vy=float(self.get_parameter('max_vy').value),
            max_wz=float(self.get_parameter('max_wz').value),
            max_wheel_speed=float(self.get_parameter('max_wheel_speed').value),
            lx_plus_ly=float(self.get_parameter('lx_plus_ly').value),
        )

    def _step_ramped_cmd(
        self, target: tuple[float, float, float], now: float
    ) -> tuple[float, float, float]:
        """Apply sign-symmetric slew-rate acceleration limit before sending V,vx,vy,wz."""
        dt = clamp(now - self.last_ramp_time, 0.0, 0.15)
        self.last_ramp_time = now
        if dt <= 0.0:
            return self.sent_cmd

        acc_x = float(self.get_parameter('max_accel_xy').value)
        dec_xy = float(self.get_parameter('max_decel_xy').value)
        acc_y = acc_x * float(self.get_parameter('max_accel_y_ratio').value)
        acc_wz = float(self.get_parameter('max_accel_wz').value)
        dec_wz = float(self.get_parameter('max_decel_wz').value)

        pvx, pvy, pwz = self.sent_cmd
        tvx, tvy, twz = target
        if bool(self.get_parameter('cardinal_only').value):
            ex, ey, ez = abs(tvx), abs(tvy), 0.275 * abs(twz)
            if ez >= ex and ez >= ey and abs(twz) >= 1e-4:
                tvx, tvy = 0.0, 0.0
            elif ey >= ex and abs(tvy) >= 1e-4:
                tvx, twz = 0.0, 0.0
            else:
                tvy, twz = 0.0, 0.0

        nvx = slew_limit(tvx, pvx, acc_x, dec_xy, dt)
        nvy = slew_limit(tvy, pvy, acc_y, dec_xy, dt)
        nwz = slew_limit(twz, pwz, acc_wz, dec_wz, dt)
        lxy = float(self.get_parameter('lx_plus_ly').value)
        p_peak = abs(pvx) + abs(pvy) + lxy * abs(pwz)
        t_peak = abs(tvx) + abs(tvy) + lxy * abs(twz)
        if bool(self.get_parameter('enable_breakaway_pass').value) and p_peak < 0.055:
            if abs(tvx) >= 0.045 and abs(nvx) < 0.062 and (tvx * pvx) >= -1e-6:
                nvx = math.copysign(min(abs(tvx), 0.062), tvx)
            if abs(tvy) >= 0.048 and abs(nvy) < 0.068 and (tvy * pvy) >= -1e-6:
                nvy = math.copysign(min(abs(tvy), 0.068), tvy)
            if abs(twz) >= 0.12 and abs(nwz) < 0.16 and (twz * pwz) >= -1e-6:
                nwz = math.copysign(min(abs(twz), 0.16), twz)
        if abs(tvx) < 1e-4 and abs(nvx) < 0.006:
            nvx = 0.0
        if abs(tvy) < 1e-4 and abs(nvy) < 0.006:
            nvy = 0.0
        if abs(twz) < 1e-4 and abs(nwz) < 0.008:
            nwz = 0.0
        env_cap = min(float(self.get_parameter('max_wheel_speed').value), max(p_peak, t_peak))
        n_peak = abs(nvx) + abs(nvy) + lxy * abs(nwz)
        if n_peak > env_cap and n_peak > 1e-6:
            sc = env_cap / n_peak
            nvx, nvy, nwz = nvx * sc, nvy * sc, nwz * sc
        self.sent_cmd = (nvx, nvy, nwz)
        return self.sent_cmd

    def cmd_vel_callback(self, msg: Twist) -> None:
        """Clamp incoming /cmd_vel Twist with anti-slip limits and send ramped update."""
        vx, vy, wz = self._clamp_anti_slip(
            float(msg.linear.x), float(msg.linear.y), float(msg.angular.z)
        )
        now = time.monotonic()
        self.latest_cmd = (vx, vy, wz)
        self.last_cmd_msg_time = now
        rvx, rvy, rwz = self._step_ramped_cmd(self.latest_cmd, now)
        self.cmd_active = (
            abs(vx) > 1e-4
            or abs(vy) > 1e-4
            or abs(wz) > 1e-4
            or abs(rvx) > 1e-4
            or abs(rvy) > 1e-4
            or abs(rwz) > 1e-4
        )
        self.write_line(f'V,{rvx:.3f},{rvy:.3f},{rwz:.3f}\n')

    def send_cmd_keepalive(self) -> None:
        """Ramp and refresh /cmd_vel at 20Hz or decelerate cleanly on timeout."""
        if not self.cmd_active:
            self.last_ramp_time = time.monotonic()
            return
        now = time.monotonic()
        elapsed = now - self.last_cmd_msg_time
        if elapsed > self.cmd_timeout:
            self.latest_cmd = (0.0, 0.0, 0.0)
            rvx, rvy, rwz = self._step_ramped_cmd((0.0, 0.0, 0.0), now)
            self.write_line(f'V,{rvx:.3f},{rvy:.3f},{rwz:.3f}\n')
            if abs(rvx) < 1e-4 and abs(rvy) < 1e-4 and abs(rwz) < 1e-4:
                self.cmd_active = False
        else:
            rvx, rvy, rwz = self._step_ramped_cmd(self.latest_cmd, now)
            self.write_line(f'V,{rvx:.3f},{rvy:.3f},{rwz:.3f}\n')
            if (
                abs(self.latest_cmd[0]) < 1e-4
                and abs(self.latest_cmd[1]) < 1e-4
                and abs(self.latest_cmd[2]) < 1e-4
                and abs(rvx) < 1e-4
                and abs(rvy) < 1e-4
                and abs(rwz) < 1e-4
            ):
                self.cmd_active = False

    def read_serial_loop(self) -> None:
        """Read and parse all pending telemetry lines from the ESP32."""
        if self.ser_fd is None:
            self.connect_serial()
            return

        try:
            while True:
                chunk = os.read(self.ser_fd, 8192)
                if not chunk:
                    break
                self.rx_buf += chunk
                if len(self.rx_buf) > 16384:
                    self.rx_buf = self.rx_buf[-4096:]
        except BlockingIOError:
            pass
        except OSError as exc:
            self.get_logger().error(f'ESP32 serial read error: {exc}')
            self._close_fd()
            return

        pending_lines: list[str] = []
        while b'\n' in self.rx_buf:
            raw, self.rx_buf = self.rx_buf.split(b'\n', 1)
            line = raw.decode('ascii', errors='ignore').strip()
            if line:
                pending_lines.append(line)

        if not pending_lines:
            return

        now_mono = time.monotonic()
        parsed_entries: list[tuple[str, list[float] | None]] = [
            (ln, self._parse_telemetry(ln)) for ln in pending_lines
        ]
        n_data = sum(1 for _, vals in parsed_entries if vals is not None)
        dt_per_frame: float | None = None
        if n_data > 0:
            if self.last_odom_time is not None:
                dt_total = clamp(now_mono - self.last_odom_time, 0.0, 0.25)
                dt_per_frame = dt_total / float(n_data)
            else:
                dt_per_frame = 0.0
            self.last_odom_time = now_mono

        for line, vals in parsed_entries:
            self.handle_line(line, dt_override=dt_per_frame, parsed_vals=vals)

    @staticmethod
    def _parse_telemetry(line: str) -> list[float] | None:
        """Parse D,vx,vy,wz,yaw,gz,ax,ay,az,fl,fr,rl,rr into 12 finite floats or None."""
        if not line.startswith('D,'):
            return None
        parts = line.split(',')
        if len(parts) != 13:
            return None
        try:
            vals = [float(x) for x in parts[1:]]
        except ValueError:
            return None
        if not all(math.isfinite(v) for v in vals):
            return None
        return vals

    def handle_line(
        self,
        line: str,
        dt_override: float | None = None,
        parsed_vals: list[float] | None = None,
    ) -> None:
        """Parse a telemetry frame D,vx,vy,wz,yaw,gz,ax,ay,az,fl,fr,rl,rr."""
        if line.startswith('#'):
            self.get_logger().info(f'ESP32: {line}')
            if 'MPU6050_READY' in line:
                self.x = 0.0
                self.y = 0.0
                self.yaw_odom = 0.0
                self.yaw_imu = 0.0
                self.gyro_bias_z = 0.0
                self.bias_samples = 0
                self.last_odom_time = None
                self.prev_wheel_pos = None
                self.write_line('R\n')
            return

        vals = parsed_vals if parsed_vals is not None else self._parse_telemetry(line)
        if vals is None:
            return

        vx, vy, wz = vals[0], vals[1], vals[2]
        _, gz_rad_s = vals[3], vals[4]
        ax, ay, az = vals[5], vals[6], vals[7]
        pos_fl, pos_fr, pos_rl, pos_rr = vals[8], vals[9], vals[10], vals[11]

        now_msg = self.get_clock().now().to_msg()
        if dt_override is not None:
            dt = max(0.0, min(0.25, float(dt_override)))
        else:
            now_mono = time.monotonic()
            dt = 0.0
            if self.last_odom_time is not None:
                dt = max(0.0, min(0.25, now_mono - self.last_odom_time))
            self.last_odom_time = now_mono

        # Tích phân Odometry từ biến thiên góc encoder (miễn nhiễm jitter serial/EMA)
        cur_wheel_pos = (pos_fl, pos_fr, pos_rl, pos_rr)
        if self.prev_wheel_pos is not None:
            d_fl = pos_fl - self.prev_wheel_pos[0]
            d_fr = pos_fr - self.prev_wheel_pos[1]
            d_rl = pos_rl - self.prev_wheel_pos[2]
            d_rr = pos_rr - self.prev_wheel_pos[3]
            if max(abs(d_fl), abs(d_fr), abs(d_rl), abs(d_rr)) < 3.0:
                self.x, self.y, self.yaw_odom = integrate_mecanum_wheel_delta(
                    self.x,
                    self.y,
                    self.yaw_odom,
                    d_fl,
                    d_fr,
                    d_rl,
                    d_rr,
                    wheel_radius=float(self.get_parameter('wheel_radius').value),
                    lx_plus_ly=float(self.get_parameter('lx_plus_ly').value),
                )
            else:
                self.get_logger().warn(
                    'Large encoder jump (possible ESP32 reset) -> resyncing wheel baseline'
                )
        self.prev_wheel_pos = cur_wheel_pos

        # Thuật toán ZUPT (Zero-Velocity Update) khử trôi Gyro MPU6050 khi xe đứng yên
        zupt_max_gz = float(self.get_parameter('zupt_max_gyro_rad_s').value)
        wheels_stationary = (
            not self.cmd_active
            and abs(vx) < 0.002
            and abs(vy) < 0.002
            and abs(wz) < 0.005
        )
        if wheels_stationary and self.bias_samples < 40:
            self.gyro_bias_z = (
                (self.gyro_bias_z * self.bias_samples) + gz_rad_s
            ) / (self.bias_samples + 1)
            self.bias_samples += 1
            gz_clean = 0.0
        elif wheels_stationary and abs(gz_rad_s - self.gyro_bias_z) < zupt_max_gz:
            self.gyro_bias_z = 0.95 * self.gyro_bias_z + 0.05 * gz_rad_s
            gz_clean = 0.0
        else:
            gz_clean = gz_rad_s - self.gyro_bias_z
            if abs(gz_clean) < 0.008:
                gz_clean = 0.0
            self.yaw_imu = wrap_angle(self.yaw_imu + gz_clean * dt)

        odom = Odometry()
        odom.header.stamp = now_msg
        odom.header.frame_id = self.odom_frame
        odom.child_frame_id = self.base_frame
        odom.pose.pose.position.x = self.x
        odom.pose.pose.position.y = self.y
        odom.pose.pose.orientation = yaw_to_quaternion(self.yaw_odom)
        odom.pose.covariance[0] = 0.01
        odom.pose.covariance[7] = 0.03
        odom.pose.covariance[35] = 0.05
        odom.twist.twist.linear.x = vx
        odom.twist.twist.linear.y = vy
        odom.twist.twist.angular.z = wz
        odom.twist.covariance[0] = 0.005
        odom.twist.covariance[7] = 0.02
        odom.twist.covariance[35] = 0.05
        self.odom_pub.publish(odom)

        imu = Imu()
        imu.header.stamp = now_msg
        imu.header.frame_id = self.imu_frame
        imu.orientation = yaw_to_quaternion(self.yaw_imu)
        imu.orientation_covariance[0] = 0.01
        imu.orientation_covariance[4] = 0.01
        imu.orientation_covariance[8] = 0.005
        imu.angular_velocity.z = gz_clean
        imu.angular_velocity_covariance[8] = 0.001
        imu.linear_acceleration.x = ax
        imu.linear_acceleration.y = ay
        imu.linear_acceleration.z = az
        imu.linear_acceleration_covariance[0] = 0.05
        imu.linear_acceleration_covariance[4] = 0.05
        imu.linear_acceleration_covariance[8] = 0.05
        self.imu_pub.publish(imu)

        js = JointState()
        js.header.stamp = now_msg
        js.name = self.wheel_joints
        js.position = [pos_fl, pos_fr, pos_rl, pos_rr]
        self.joint_pub.publish(js)


def main(args=None) -> None:
    """Entry point for esp32_mecanum_bridge node."""
    rclpy.init(args=args)
    node = Esp32MecanumBridge()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.write_line('V,0.000,0.000,0.000\n')
        node._close_fd()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
