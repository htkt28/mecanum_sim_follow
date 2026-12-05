#!/usr/bin/env python3
"""Bandwidth-friendly RGB-D (JPEG + 16-bit PNG Depth) Streamer for Raspberry Pi 5."""

import time

import cv2
from cv_bridge import CvBridge
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage, Image


PNG_MAGIC = b'\x89PNG\r\n\x1a\n'


def encode_depth_png(depth_img: np.ndarray, png_level: int = 1) -> bytes | None:
    """Encode a 16-bit mm (uint16) or float meter depth image into lossless 16-bit PNG bytes."""
    if depth_img is None or depth_img.ndim != 2:
        return None
    if depth_img.dtype == np.uint16:
        u16 = depth_img
    else:
        valid = np.isfinite(depth_img) & (depth_img > 0.0)
        mm = np.where(valid, np.clip(np.round(depth_img * 1000.0), 0.0, 65535.0), 0.0)
        u16 = mm.astype(np.uint16)
    ok, buf = cv2.imencode('.png', u16, [int(cv2.IMWRITE_PNG_COMPRESSION), int(png_level)])
    return buf.tobytes() if ok else None


def decode_depth_png(raw_bytes: bytes | bytearray | memoryview) -> np.ndarray | None:
    """Decode raw 16-bit PNG or ROS compressedDepth (12-byte header + PNG) into uint16 depth."""
    data = bytes(raw_bytes)
    if not data:
        return None
    idx = data.find(PNG_MAGIC)
    if idx < 0:
        return None
    arr = np.frombuffer(data[idx:], dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None or img.ndim != 2:
        return None
    return img


class Pi5AstraRgbdStreamer(Node):
    """Stream compressed JPEG Color + lossless 16-bit PNG Depth over Wi-Fi from Raspberry Pi 5."""

    def __init__(self) -> None:
        """Initialize ROS 2 publishers and either astra_republish subscribers or V4L2 fallback."""
        super().__init__('pi5_astra_rgbd_streamer')

        self.declare_parameter('mode', 'astra_republish')
        self.declare_parameter('max_fps', 15.0)
        self.declare_parameter('jpeg_quality', 78)
        self.declare_parameter('png_compression', 1)
        self.declare_parameter('video_device', 0)
        self.declare_parameter('width', 640)
        self.declare_parameter('height', 480)
        self.declare_parameter('optical_frame', 'camera_color_optical_frame')

        self.mode = str(self.get_parameter('mode').value).strip().lower()
        self.min_period = 1.0 / max(1.0, float(self.get_parameter('max_fps').value))
        self.jpeg_quality = int(self.get_parameter('jpeg_quality').value)
        self.png_level = int(self.get_parameter('png_compression').value)
        self.optical_frame = str(self.get_parameter('optical_frame').value)

        self.bridge = CvBridge()
        self.last_color_ts = 0.0
        self.last_depth_ts = 0.0

        self.color_comp_pub = self.create_publisher(
            CompressedImage,
            '/camera/color/image_raw/compressed',
            qos_profile_sensor_data,
        )
        self.depth_comp_pub = self.create_publisher(
            CompressedImage,
            '/camera/depth/image_raw/compressed',
            qos_profile_sensor_data,
        )

        self.cap = None
        self.v4l2_w = 640
        self.v4l2_h = 480
        self.info_pub = None
        if self.mode == 'v4l2_rgb':
            dev = int(self.get_parameter('video_device').value)
            w = int(self.get_parameter('width').value)
            h = int(self.get_parameter('height').value)
            self.v4l2_w = w
            self.v4l2_h = h
            self.info_pub = self.create_publisher(
                CameraInfo, '/camera/depth/camera_info', qos_profile_sensor_data
            )
            self.cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(dev)
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.timer = self.create_timer(self.min_period, self._v4l2_tick)
            self.get_logger().info(
                f'Pi5AstraRgbdStreamer [v4l2_rgb] streaming /dev/video{dev} @ '
                f'{1.0 / self.min_period:.1f} Hz (RGB-only fallback)'
            )
        else:
            self.color_sub = self.create_subscription(
                Image, '/camera/color/image_raw', self._color_cb, qos_profile_sensor_data
            )
            self.depth_sub = self.create_subscription(
                Image, '/camera/depth/image_raw', self._depth_cb, qos_profile_sensor_data
            )
            self.get_logger().info(
                f'Pi5AstraRgbdStreamer [astra_republish] RGB (JPEG Q={self.jpeg_quality})'
                f' + 16-bit Depth (PNG L={self.png_level}) @ <= {1.0 / self.min_period:.1f} Hz'
            )

    def _color_cb(self, msg: Image) -> None:
        """Throttle and JPEG-compress incoming raw color frames."""
        now = time.monotonic()
        if (now - self.last_color_ts) < self.min_period:
            return
        self.last_color_ts = now
        try:
            bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as exc:
            self.get_logger().warn(f'Color convert error: {exc}', throttle_duration_sec=5.0)
            return
        ok, buf = cv2.imencode('.jpg', bgr, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if not ok:
            return
        out = CompressedImage()
        out.header = msg.header
        out.format = 'jpeg'
        out.data = buf.tobytes()
        self.color_comp_pub.publish(out)

    def _depth_cb(self, msg: Image) -> None:
        """Throttle and losslessly 16-bit PNG-compress incoming raw Astra depth frames."""
        now = time.monotonic()
        if (now - self.last_depth_ts) < self.min_period:
            return
        self.last_depth_ts = now
        try:
            depth_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
        except Exception as exc:
            self.get_logger().warn(f'Depth convert error: {exc}', throttle_duration_sec=5.0)
            return
        payload = encode_depth_png(depth_img, png_level=self.png_level)
        if payload is None:
            return
        out = CompressedImage()
        out.header = msg.header
        out.format = '16UC1; png'
        out.data = payload
        self.depth_comp_pub.publish(out)

    def _v4l2_tick(self) -> None:
        """Capture and publish JPEG-compressed RGB frame in V4L2 fallback mode."""
        if self.cap is None or not self.cap.isOpened():
            return
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return
        ok_j, buf = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if not ok_j:
            return
        stamp = self.get_clock().now().to_msg()
        out = CompressedImage()
        out.header.stamp = stamp
        out.header.frame_id = self.optical_frame
        out.format = 'jpeg'
        out.data = buf.tobytes()
        self.color_comp_pub.publish(out)
        if self.info_pub is not None:
            sx = float(self.v4l2_w) / 640.0
            sy = float(self.v4l2_h) / 480.0
            cinfo = CameraInfo()
            cinfo.header = out.header
            cinfo.width = self.v4l2_w
            cinfo.height = self.v4l2_h
            cinfo.k = [
                570.34 * sx, 0.0, 319.5 * sx,
                0.0, 570.34 * sy, 239.5 * sy,
                0.0, 0.0, 1.0,
            ]
            self.info_pub.publish(cinfo)


def main(args=None) -> None:
    """Run Pi5 Astra RGB-D compressed streamer node."""
    rclpy.init(args=args)
    node = Pi5AstraRgbdStreamer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node.cap is not None:
            node.cap.release()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
