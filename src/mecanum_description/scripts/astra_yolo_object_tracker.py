#!/usr/bin/env python3
"""Option 2: Custom-Trained YOLO11n 3D Object Detector, Click/Motion Lock & Mecanum Tracker."""

import math
import os
import time
import urllib.request

from ament_index_python.packages import get_package_share_directory
import cv2
from cv_bridge import CvBridge
from geometry_msgs.msg import Point, PoseStamped, TransformStamped
from nav_msgs.msg import Odometry
import numpy as np
import onnxruntime as ort
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_msgs.msg import String
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray


FALLBACK_YOLO_URL = (
    'https://huggingface.co/unileon-robotics/YOLO11-ONNX/resolve/main/yolo11n.onnx'
)

COCO_80_NAMES = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
    'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
    'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
    'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
    'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
    'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
    'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier',
    'toothbrush',
]

COLOR_FILTERS = ['ANY', 'DO', 'VANG', 'XANH_LA', 'XANH_DUONG', 'TRANG']

PNG_MAGIC = b'\x89PNG\r\n\x1a\n'


def detect_workspace_root(script_path: str = __file__) -> str:
    """Resolve enclosing ROS 2 workspace root from either src/ or install/ layout."""
    cur = os.path.dirname(os.path.abspath(script_path))
    for _ in range(6):
        if os.path.isdir(os.path.join(cur, 'src', 'mecanum_description')):
            return cur
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return os.path.expanduser('~/mecanum_box_follower_ws')


def decode_compressed_depth(raw_bytes: bytes | bytearray | memoryview) -> np.ndarray | None:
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


def estimate_object_depth_m(
    box: np.ndarray,
    depth_img: np.ndarray | None,
    fx: float,
    min_depth_m: float = 0.40,
    max_depth_m: float = 4.00,
    calibrated_diag_m: float | None = None,
    fallback_diag_m: float = 0.11,
) -> tuple[float, bool, float | None]:
    """Measure object depth from Astra Depth ROI or seamlessly fall back to calibrated pinhole."""
    x1, y1, x2, y2 = [float(v) for v in box]
    cu = int(0.5 * (x1 + x2))
    cv = int(0.5 * (y1 + y2))
    bw_px = max(4.0, x2 - x1)
    bh_px = max(4.0, y2 - y1)
    clipped = (x1 <= 6.0) or (x2 >= 633.0) or (y1 <= 6.0) or (y2 >= 473.0)
    diag_px = (
        max(16.0, 1.4142 * max(bw_px, bh_px))
        if clipped
        else max(16.0, math.hypot(bw_px, bh_px))
    )

    z_m: float | None = None
    if depth_img is not None and depth_img.ndim == 2:
        dh, dw = depth_img.shape[:2]
        if dw > 8 and dh > 8:
            su = int(np.clip(cu * dw / 640.0, 4, dw - 5))
            sv = int(np.clip(cv * dh / 480.0, 4, dh - 5))
            for ratio in (0.22, 0.42):
                rx = max(4, int((x2 - x1) * ratio * dw / 640.0))
                ry = max(4, int((y2 - y1) * ratio * dh / 480.0))
                roi = depth_img[
                    max(0, sv - ry):min(dh, sv + ry),
                    max(0, su - rx):min(dw, su + rx),
                ]
                if roi.dtype == np.uint16:
                    valid = roi[(roi > int(min_depth_m * 1000)) & (roi < int(max_depth_m * 1000))]
                    if valid.size >= 6:
                        z_m = float(np.median(valid)) * 0.001
                        break
                else:
                    valid = roi[np.isfinite(roi) & (roi > min_depth_m) & (roi < max_depth_m)]
                    if valid.size >= 6:
                        z_m = float(np.median(valid))
                        break

    if z_m is not None:
        obs_diag_m = float(np.clip(diag_px * z_m / max(1.0, fx), 0.03, 0.80))
        return z_m, True, obs_diag_m

    ref_diag = (
        float(calibrated_diag_m)
        if (calibrated_diag_m is not None and 0.03 <= calibrated_diag_m <= 0.80)
        else float(fallback_diag_m)
    )
    z_mono = float(np.clip(ref_diag * fx / diag_px, 0.18, 3.5))
    return z_mono, False, None


# Bảng màu hiển thị khớp đúng màu vật thể: (BGR khung, BGR chữ nhãn, RGB Marker 3D)
BOX_COLOR_THEME = {
    'DO': ((35, 35, 245), (255, 255, 255), (0.96, 0.14, 0.14)),
    'VANG': ((0, 215, 255), (15, 15, 15), (1.00, 0.84, 0.00)),
    'XANH_LA': ((45, 210, 45), (255, 255, 255), (0.18, 0.84, 0.18)),
    'XANH_DUONG': ((255, 130, 20), (255, 255, 255), (0.08, 0.52, 1.00)),
    'TRANG': ((240, 240, 240), (15, 15, 15), (0.94, 0.94, 0.94)),
    'KHAC': ((210, 195, 40), (15, 15, 15), (0.16, 0.78, 0.82)),
}


def box_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Compute 2D IoU between two [x1, y1, x2, y2] boxes."""
    ix1 = max(float(box_a[0]), float(box_b[0]))
    iy1 = max(float(box_a[1]), float(box_b[1]))
    ix2 = min(float(box_a[2]), float(box_b[2]))
    iy2 = min(float(box_a[3]), float(box_b[3]))
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, float(box_a[2] - box_a[0]) * float(box_a[3] - box_a[1]))
    area_b = max(1.0, float(box_b[2] - box_b[0]) * float(box_b[3] - box_b[1]))
    return inter / (area_a + area_b - inter)


def classify_object_color_and_feat(
    bgr: np.ndarray, box: np.ndarray
) -> tuple[str, np.ndarray]:
    """Identify dominant HSV color name AND extract 64-D spatial HSV appearance vector."""
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(640, max(x1 + 4, x2)), min(480, max(y1 + 4, y2))
    crop = bgr[y1:y2, x1:x2]
    h, w = crop.shape[:2]

    # Chỉ lấy lõi 55% bên trong vật thể để tránh lẫn màu sàn/nền xung quanh
    mx, my = max(1, int(w * 0.22)), max(1, int(h * 0.22))
    core = crop[my:max(my + 2, h - my), mx:max(mx + 2, w - mx)]
    if core.size == 0:
        core = crop

    hsv_core = cv2.cvtColor(core, cv2.COLOR_BGR2HSV)
    total_px = max(1, hsv_core.shape[0] * hsv_core.shape[1])

    h_ch = hsv_core[:, :, 0]
    s_ch = hsv_core[:, :, 1]
    v_ch = hsv_core[:, :, 2]
    b_c = core[:, :, 0].astype(np.int16)
    g_c = core[:, :, 1].astype(np.int16)
    r_c = core[:, :, 2].astype(np.int16)

    counts = {
        'DO': int(
            np.sum((s_ch >= 90) & (v_ch >= 45) & ((h_ch <= 10) | (h_ch >= 166)))
        ),
        'VANG': int(
            np.sum((s_ch >= 95) & (v_ch >= 65) & (h_ch >= 16) & (h_ch <= 36))
        ),
        'XANH_LA': int(
            np.sum(
                (s_ch >= 90) & (v_ch >= 20) & (h_ch >= 37) & (h_ch <= 86)
                & ((g_c - np.maximum(r_c, b_c)) >= 8)
            )
        ),
        'XANH_DUONG': int(
            np.sum(
                (s_ch >= 85) & (v_ch >= 14) & (h_ch >= 88) & (h_ch <= 136)
                & ((b_c - r_c) >= 6)
            )
        ),
        'TRANG': int(np.sum((s_ch < 48) & (v_ch >= 185))),
    }
    best_col, best_cnt = max(counts.items(), key=lambda kv: kv[1])
    color_name = best_col if (best_cnt / total_px) >= 0.26 else 'KHAC'

    # Vector đặc trưng không gian 2x2 chia 4 góc hộp (tổng 64 chiều)
    resized = cv2.resize(crop, (32, 32), interpolation=cv2.INTER_AREA)
    hsv_32 = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    quads = [
        hsv_32[:16, :16], hsv_32[:16, 16:],
        hsv_32[16:, :16], hsv_32[16:, 16:],
    ]
    sub_vecs = []
    for q in quads:
        hh = cv2.calcHist([q], [0], None, [8], [0, 180]).flatten()
        hs = cv2.calcHist([q], [1], None, [4], [0, 256]).flatten()
        hv = cv2.calcHist([q], [2], None, [4], [0, 256]).flatten()
        sub_vecs.append(np.concatenate([hh, hs, hv]))
    feat = np.concatenate(sub_vecs).astype(np.float32)
    nrm = float(np.linalg.norm(feat))
    if nrm > 1e-6:
        feat /= nrm

    return color_name, feat


def infer_expected_color_from_class(cls_name: str) -> str | None:
    """Infer canonical HSV color label from a custom class name if color-coded."""
    low = cls_name.strip().lower()
    if 'do' in low:
        return 'DO'
    if 'vang' in low:
        return 'VANG'
    if 'xanh_la' in low:
        return 'XANH_LA'
    if 'bien' in low or 'duong' in low:
        return 'XANH_DUONG'
    return None


def reconcile_color_coded_class(
    cls_id: int, cls_name: str, col_name: str, class_names: list[str]
) -> tuple[int, str, str]:
    """Reconcile YOLO cube class with verified core HSV color under white-balance shifts."""
    exp_col = infer_expected_color_from_class(cls_name)
    if col_name == 'KHAC':
        return cls_id, cls_name, (exp_col if exp_col is not None else col_name)
    if exp_col is not None and exp_col != col_name:
        for idx, cand_name in enumerate(class_names):
            if infer_expected_color_from_class(cand_name) == col_name:
                return idx, cand_name, col_name
    return cls_id, cls_name, col_name


class ObjectTrack3D:
    """Maintain 3D trajectory, velocity, YOLO class, color, and appearance of an object."""

    def __init__(
        self,
        track_id: int,
        det: dict,
        now: float,
        world_xy: tuple[float, float] | None = None,
    ) -> None:
        """Create a new tracked 3D object."""
        self.id = track_id
        self.cls_id = det['cls_id']
        self.cls_name = det['cls_name']
        self.color_name = det['color_name']
        self.conf = det['conf']
        self.box = det['box'].copy()
        self.box_vel = np.zeros(2, dtype=np.float32)
        self.pos = det['pos_3d'].copy()
        self.vel = np.zeros(3, dtype=np.float64)
        self.world_xy: tuple[float, float] | None = (
            world_xy if world_xy is not None else det.get('world_xy')
        )
        self.world_vel = np.zeros(2, dtype=np.float64)
        self.w_m = det['w_m']
        self.h_m = det['h_m']
        self.feat = det['feat'].copy()
        self.center_px = det['center_px']
        self.speed_3d = 0.0
        self.moving_hits = 0
        self.last_seen = now
        self.matched_this_frame = True
        self.hits = 1

    def predict(self, now: float) -> tuple[np.ndarray, np.ndarray]:
        """Predict 3D coordinates and 2D box using constant-velocity kinematics."""
        dt = max(0.0, min(0.35, now - self.last_seen))
        pred_3d = self.pos + self.vel * dt
        dx, dy = float(self.box_vel[0] * dt), float(self.box_vel[1] * dt)
        pred_box = self.box + np.array([dx, dy, dx, dy], dtype=np.float32)
        return pred_3d, pred_box

    def update(
        self,
        det: dict,
        now: float,
        motion_thresh: float,
        world_xy: tuple[float, float] | None = None,
    ) -> None:
        """Update filtered 3D pose, ego-motion-compensated velocity, and appearance."""
        dt = now - self.last_seen
        new_pos = det['pos_3d']
        new_box = det['box']
        new_wxy = world_xy if world_xy is not None else det.get('world_xy')

        if 0.01 < dt < 0.6:
            inst_vel = (new_pos - self.pos) / dt
            self.vel = 0.60 * self.vel + 0.40 * inst_vel
            if self.world_xy is not None and new_wxy is not None:
                inst_wvel = np.array(
                    [
                        (float(new_wxy[0]) - float(self.world_xy[0])) / dt,
                        (float(new_wxy[1]) - float(self.world_xy[1])) / dt,
                    ],
                    dtype=np.float64,
                )
                self.world_vel = 0.60 * self.world_vel + 0.40 * inst_wvel
                self.speed_3d = float(
                    math.hypot(self.world_vel[0], self.world_vel[1], self.vel[1])
                )
            else:
                self.speed_3d = float(np.linalg.norm(self.vel))
            if self.speed_3d >= motion_thresh:
                self.moving_hits = min(12, self.moving_hits + 1)
            else:
                self.moving_hits = max(0, self.moving_hits - 1)

            old_c = np.array([
                0.5 * (self.box[0] + self.box[2]),
                0.5 * (self.box[1] + self.box[3]),
            ])
            new_c = np.array([
                0.5 * (new_box[0] + new_box[2]),
                0.5 * (new_box[1] + new_box[3]),
            ])
            self.box_vel = 0.60 * self.box_vel + 0.40 * ((new_c - old_c) / dt).astype(np.float32)

        self.pos = 0.30 * self.pos + 0.70 * new_pos
        if new_wxy is not None:
            if self.world_xy is None:
                self.world_xy = (float(new_wxy[0]), float(new_wxy[1]))
            else:
                self.world_xy = (
                    0.30 * float(self.world_xy[0]) + 0.70 * float(new_wxy[0]),
                    0.30 * float(self.world_xy[1]) + 0.70 * float(new_wxy[1]),
                )
        self.box = 0.25 * self.box + 0.75 * new_box
        self.w_m = 0.5 * self.w_m + 0.5 * det['w_m']
        self.h_m = 0.5 * self.h_m + 0.5 * det['h_m']
        self.conf = det['conf']
        self.center_px = det['center_px']
        if det['color_name'] != 'KHAC':
            self.color_name = det['color_name']

        blended = 0.75 * self.feat + 0.25 * det['feat']
        nrm = float(np.linalg.norm(blended))
        if nrm > 1e-6:
            self.feat = blended / nrm

        self.last_seen = now
        self.matched_this_frame = True
        self.hits += 1


class AstraYoloObjectTracker(Node):
    """Run Custom-Trained YOLO11n ONNX + HSV Color + 3D Depth with Click & Motion Locking."""

    def __init__(self) -> None:
        """Initialize ONNX object model, parameters, subscribers, and publishers."""
        super().__init__('astra_yolo_object_tracker')

        self.declare_parameter('camera_mode', 'astra')
        self.declare_parameter('use_compressed', False)
        self.declare_parameter('webcam_index', 0)
        self.declare_parameter('show_gui', True)
        self.declare_parameter('model_path', '')
        self.declare_parameter('classes_path', '')
        self.declare_parameter('conf_thresh', 0.40)
        self.declare_parameter('low_conf_thresh', 0.18)
        self.declare_parameter('enable_hsv_fallback', True)
        self.declare_parameter('nms_thresh', 0.45)
        self.declare_parameter('target_class', 'ANY')
        self.declare_parameter('target_color', 'ANY')
        self.declare_parameter('auto_lock_moving', True)
        self.declare_parameter('auto_lock_box', True)
        self.declare_parameter('motion_speed_thresh', 0.065)
        self.declare_parameter('min_depth_m', 0.18)
        self.declare_parameter('max_depth_m', 1.65)
        self.declare_parameter('fallback_box_diag_m', 0.065)
        self.declare_parameter('optical_frame', 'camera_color_optical_frame')
        self.declare_parameter('flip_camera_180', False)
        self.declare_parameter('reacquire_timeout_sec', 25.0)
        self.declare_parameter('cam_x_offset_m', -0.113)
        self.declare_parameter('cam_y_offset_m', 0.0125)
        self.declare_parameter('cam_pitch_deg', 0.0)

        self.camera_mode = self.get_parameter('camera_mode').value
        self.use_compressed = self.get_parameter('use_compressed').value
        self.show_gui = bool(self.get_parameter('show_gui').value)
        if (
            self.show_gui
            and not os.environ.get('DISPLAY')
            and not os.environ.get('WAYLAND_DISPLAY')
        ):
            self.show_gui = False
            self.get_logger().info(
                'Headless Pi 5 detected -> GUI disabled locally; publishing debug_image topics!'
            )
        self.target_class = str(self.get_parameter('target_class').value).strip()
        self.target_color = str(self.get_parameter('target_color').value).strip().upper()
        self.auto_lock_moving = bool(self.get_parameter('auto_lock_moving').value)
        self.auto_lock_box = bool(self.get_parameter('auto_lock_box').value)

        self.bridge = CvBridge()
        self.depth_img: np.ndarray | None = None
        self.last_depth_ts = 0.0
        self.depth_live = False
        self.class_calib_diag_m: dict[int, float] = {}
        self.fx = 570.34
        self.fy = 570.34
        self.cx = 319.5
        self.cy = 239.5
        self.intrinsics_ready = False

        model_file, self.class_names, self.is_custom_model = self._resolve_custom_or_fallback()
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.intra_op_num_threads = min(4, max(1, (os.cpu_count() or 2) - 1))
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(
            model_file, sess_options=opts, providers=['CPUExecutionProvider']
        )
        in_meta = self.sess.get_inputs()[0]
        self.input_name = in_meta.name
        self.inp_h = int(in_meta.shape[2]) if isinstance(in_meta.shape[2], int) else 640
        self.inp_w = int(in_meta.shape[3]) if isinstance(in_meta.shape[3], int) else 640

        self.tracks: dict[int, ObjectTrack3D] = {}
        self.next_id = 1

        # Bộ nhớ vật thể đang khóa + tọa độ thế giới Odom để bắt lại sau khi vòng qua vật cản
        self.locked_active = False
        self.locked_id = -1
        self.locked_cls_id = -1
        self.locked_color = 'ANY'
        self.locked_feat: np.ndarray | None = None
        self.locked_size_m: tuple[float, float] = (0.0, 0.0)
        self.locked_last_pos: np.ndarray | None = None
        self.locked_last_vel = np.zeros(3, dtype=np.float64)
        self.locked_last_seen = 0.0
        self.locked_world_xy: tuple[float, float] | None = None
        self.odom_x = 0.0
        self.odom_y = 0.0
        self.odom_yaw = 0.0
        self.odom_ready = False
        self.last_ekf_t = 0.0

        self.window_name = (
            'Option 2: Custom YOLO Object Tracker '
            '(Click: Lock | A: AutoBox | M: Motion | F: Color | U: Unlock | Q/ESC: Quit)'
        )
        self.pending_click: tuple[int, int] | None = None
        self.pending_unlock = False
        self.gui_ready = False
        self.fps_ema = 0.0
        self.last_ts = time.monotonic()

        self.target_pub = self.create_publisher(PoseStamped, '/target_object_pose', 10)
        self.debug_pub = self.create_publisher(Image, '/custom_object_tracker/debug_image', 5)
        self.debug_comp_pub = self.create_publisher(
            CompressedImage, '/custom_object_tracker/debug_image/compressed', 5
        )
        self.marker_pub = self.create_publisher(MarkerArray, '/custom_object_tracker/markers', 5)
        self.status_pub = self.create_publisher(String, '/custom_object_tracker/status', 5)
        self.tf_broadcaster = TransformBroadcaster(self)

        self.odom_sub = self.create_subscription(Odometry, '/odom', self._ekf_odom_cb, 20)
        self.wheel_odom_sub = self.create_subscription(
            Odometry, '/wheel/odom', self._wheel_odom_cb, 20
        )

        self.cmd_sub = self.create_subscription(
            String, '/custom_object_tracker/cmd', self.cmd_cb, 10
        )
        self.click_sub = self.create_subscription(
            Point, '/custom_object_tracker/select_point', self.point_cb, 10
        )

        self.cap = None
        if self.camera_mode == 'webcam':
            cam_idx = int(self.get_parameter('webcam_index').value)
            self.cap = cv2.VideoCapture(cam_idx)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.timer = self.create_timer(1.0 / 20.0, self.webcam_loop)
        else:
            self.info_sub = self.create_subscription(
                CameraInfo, '/camera/depth/camera_info', self.info_cb, qos_profile_sensor_data
            )
            self.depth_sub = self.create_subscription(
                Image, '/camera/depth/image_raw', self.depth_cb, qos_profile_sensor_data
            )
            self.depth_comp_sub = self.create_subscription(
                CompressedImage,
                '/camera/depth/image_raw/compressed',
                self.compressed_depth_cb,
                qos_profile_sensor_data,
            )
            self.depth_comp_std_sub = self.create_subscription(
                CompressedImage,
                '/camera/depth/image_raw/compressedDepth',
                self.compressed_depth_cb,
                qos_profile_sensor_data,
            )
            if self.use_compressed:
                self.color_sub = self.create_subscription(
                    CompressedImage,
                    '/camera/color/image_raw/compressed',
                    self.compressed_cb,
                    qos_profile_sensor_data,
                )
            else:
                self.color_sub = self.create_subscription(
                    Image, '/camera/color/image_raw', self.color_cb, qos_profile_sensor_data
                )

        tag = 'CUSTOM MODEL' if self.is_custom_model else 'PRETRAINED DEMO (yolo11n.onnx)'
        self.get_logger().info(
            f'Loaded [{tag}] ({self.inp_w}x{self.inp_h}, {len(self.class_names)} classes)'
        )

    def _resolve_custom_or_fallback(self) -> tuple[str, list[str], bool]:
        """Load user custom_objects.onnx if available, else fallback to yolo11n.onnx."""
        try:
            share_dir = get_package_share_directory('mecanum_description')
            default_dir = os.path.join(share_dir, 'models')
        except Exception:
            default_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
        os.makedirs(default_dir, exist_ok=True)

        user_model = str(self.get_parameter('model_path').value).strip()
        user_cls = str(self.get_parameter('classes_path').value).strip()

        ws_src = os.path.join(
            detect_workspace_root(__file__), 'src', 'mecanum_description', 'models'
        )
        box_src = os.path.expanduser('~/mecanum_box_follower_ws/src/mecanum_description/models')
        sim_src = os.path.expanduser('~/mecanum_sim_ws/src/mecanum_description/models')
        candidates = [
            (user_model, user_cls),
            (
                os.path.join(ws_src, 'custom_objects.onnx'),
                os.path.join(ws_src, 'custom_classes.txt'),
            ),
            (
                os.path.join(default_dir, 'custom_objects.onnx'),
                os.path.join(default_dir, 'custom_classes.txt'),
            ),
            (
                os.path.join(box_src, 'custom_objects.onnx'),
                os.path.join(box_src, 'custom_classes.txt'),
            ),
            (
                os.path.join(sim_src, 'custom_objects.onnx'),
                os.path.join(sim_src, 'custom_classes.txt'),
            ),
        ]
        for m_path, c_path in candidates:
            if m_path and os.path.isfile(m_path) and os.path.getsize(m_path) > 50_000:
                names = []
                if c_path and os.path.isfile(c_path):
                    with open(c_path, 'r', encoding='utf-8') as f:
                        names = [ln.strip() for ln in f if ln.strip()]
                return m_path, (names or [f'class_{i}' for i in range(32)]), True

        fallback = os.path.join(default_dir, 'yolo11n.onnx')
        if not os.path.isfile(fallback) or os.path.getsize(fallback) < 100_000:
            self.get_logger().info('Downloading fallback yolo11n.onnx object model...')
            urllib.request.urlretrieve(FALLBACK_YOLO_URL, fallback)
        return fallback, COCO_80_NAMES, False

    def _on_mouse(self, event: int, x: int, y: int, _flags: int, _param) -> None:
        """Handle Left-Click (lock object) and Right-Click (unlock)."""
        if event == cv2.EVENT_LBUTTONDOWN:
            self.pending_click = (int(x), int(y))
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.pending_unlock = True

    def cmd_cb(self, msg: String) -> None:
        """Accept remote lock/unlock/filter commands over ROS 2 topic."""
        cmd = msg.data.strip()
        low = cmd.lower()
        if low == 'unlock':
            self.pending_unlock = True
        elif low == 'toggle_autobox':
            self.auto_lock_box = not self.auto_lock_box
        elif low == 'toggle_motion':
            self.auto_lock_moving = not self.auto_lock_moving
        elif low.startswith('color:'):
            self.target_color = cmd.split(':', 1)[1].strip().upper()
        elif low.startswith('class:'):
            self.target_class = cmd.split(':', 1)[1].strip()

    def point_cb(self, msg: Point) -> None:
        """Select object containing pixel (x, y)."""
        self.pending_click = (int(msg.x), int(msg.y))

    def info_cb(self, msg: CameraInfo) -> None:
        """Store Astra camera intrinsics scaled to 640x480 and mirrored if flipped 180 deg."""
        if not self.intrinsics_ready and len(msg.k) >= 6 and msg.k[0] > 0.0:
            w_ref = float(msg.width) if msg.width > 0 else 640.0
            h_ref = float(msg.height) if msg.height > 0 else 480.0
            sx = 640.0 / w_ref
            sy = 480.0 / h_ref
            self.fx = float(msg.k[0]) * sx
            self.fy = float(msg.k[4]) * sy
            cx_s = float(msg.k[2]) * sx
            cy_s = float(msg.k[5]) * sy
            if bool(self.get_parameter('flip_camera_180').value):
                cx_s = 639.0 - cx_s
                cy_s = 479.0 - cy_s
            self.cx = cx_s
            self.cy = cy_s
            self.intrinsics_ready = True

    def _ekf_odom_cb(self, msg: Odometry) -> None:
        """Store latest robot pose from /odom for occlusion re-identification."""
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self.odom_x = float(p.x)
        self.odom_y = float(p.y)
        self.odom_yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        )
        self.odom_ready = True
        self.last_ekf_t = time.monotonic()

    def _wheel_odom_cb(self, msg: Odometry) -> None:
        """Fallback to /wheel/odom when /odom is inactive."""
        if (time.monotonic() - self.last_ekf_t) < 0.45:
            return
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self.odom_x = float(p.x)
        self.odom_y = float(p.y)
        self.odom_yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        )
        self.odom_ready = True

    def _cam_to_world_xy(self, pos_opt: np.ndarray) -> tuple[float, float]:
        """Convert camera optical (X right, Y down, Z forward) with pitch into world (Xw, Yw)."""
        cam_dx = float(self.get_parameter('cam_x_offset_m').value)
        cam_dy = float(self.get_parameter('cam_y_offset_m').value)
        pitch = math.radians(float(self.get_parameter('cam_pitch_deg').value))
        xb = float(pos_opt[2]) * math.cos(pitch) - float(pos_opt[1]) * math.sin(pitch) + cam_dx
        yb = -float(pos_opt[0]) + cam_dy
        cy = math.cos(self.odom_yaw)
        sy = math.sin(self.odom_yaw)
        return (self.odom_x + xb * cy - yb * sy, self.odom_y + xb * sy + yb * cy)

    def _world_to_cam_xz(self, xw: float, yw: float) -> tuple[float, float]:
        """Project remembered world (Xw, Yw) back into expected camera (X_opt, Z_opt)."""
        cam_dx = float(self.get_parameter('cam_x_offset_m').value)
        cam_dy = float(self.get_parameter('cam_y_offset_m').value)
        pitch = math.radians(float(self.get_parameter('cam_pitch_deg').value))
        dx = xw - self.odom_x
        dy = yw - self.odom_y
        cy = math.cos(self.odom_yaw)
        sy = math.sin(self.odom_yaw)
        xb = dx * cy + dy * sy
        yb = -dx * sy + dy * cy
        z_est = (xb - cam_dx) / max(0.25, math.cos(pitch))
        return (-(yb - cam_dy), z_est)

    def depth_cb(self, msg: Image) -> None:
        """Store latest raw depth image (rotating 180 deg if configured)."""
        try:
            d_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
            if bool(self.get_parameter('flip_camera_180').value):
                d_img = cv2.rotate(d_img, cv2.ROTATE_180)
            self.depth_img = d_img
            self.last_depth_ts = time.monotonic()
        except Exception as exc:
            self.get_logger().warn(f'Depth error: {exc}', throttle_duration_sec=5.0)

    def compressed_depth_cb(self, msg: CompressedImage) -> None:
        """Decode lossless 16-bit PNG compressed depth stream over Wi-Fi."""
        try:
            d_img = decode_compressed_depth(msg.data)
            if d_img is None:
                return
            if bool(self.get_parameter('flip_camera_180').value):
                d_img = cv2.rotate(d_img, cv2.ROTATE_180)
            self.depth_img = d_img
            self.last_depth_ts = time.monotonic()
        except Exception as exc:
            self.get_logger().warn(
                f'Compressed depth decode error: {exc}', throttle_duration_sec=5.0
            )

    def compressed_cb(self, msg: CompressedImage) -> None:
        """Decode compressed RGB stream."""
        arr = np.frombuffer(msg.data, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is not None:
            self.process_frame(bgr, msg.header)

    def color_cb(self, msg: Image) -> None:
        """Decode raw RGB stream."""
        try:
            bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as exc:
            self.get_logger().warn(f'RGB error: {exc}', throttle_duration_sec=5.0)
            return
        self.process_frame(bgr, msg.header)

    def webcam_loop(self) -> None:
        """Grab webcam frame."""
        if self.cap is not None and self.cap.isOpened():
            ok, bgr = self.cap.read()
            if ok and bgr is not None:
                hdr = PoseStamped().header
                hdr.stamp = self.get_clock().now().to_msg()
                hdr.frame_id = self.get_parameter('optical_frame').value
                self.process_frame(bgr, hdr)

    def _detect_yolo_objects(self, bgr_640x480: np.ndarray) -> list[tuple[np.ndarray, int, float]]:
        """Run arbitrary-class YOLO11/YOLOv8 ONNX with letterbox mapping back to 640x480."""
        scale = min(self.inp_w / 640.0, self.inp_h / 480.0)
        nw, nh = int(round(640 * scale)), int(round(480 * scale))
        px, py = (self.inp_w - nw) // 2, (self.inp_h - nh) // 2

        if nw == self.inp_w and nh == self.inp_h:
            inp_bgr = bgr_640x480 if (nw == 640 and nh == 480) else cv2.resize(
                bgr_640x480, (nw, nh)
            )
        else:
            inp_bgr = np.full((self.inp_h, self.inp_w, 3), 114, dtype=np.uint8)
            inp_bgr[py:py + nh, px:px + nw] = cv2.resize(bgr_640x480, (nw, nh))

        rgb = cv2.cvtColor(inp_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(rgb, (2, 0, 1))[None]
        out = self.sess.run(None, {self.input_name: blob})[0][0]  # (4 + nc, anchors)
        pred = out.T

        conf_th = float(self.get_parameter('conf_thresh').value)
        low_th = (
            min(conf_th, float(self.get_parameter('low_conf_thresh').value))
            if self.is_custom_model
            else conf_th
        )
        nms_th = float(self.get_parameter('nms_thresh').value)

        cls_scores = pred[:, 4:]
        cls_ids = np.argmax(cls_scores, axis=1)
        confs = cls_scores[np.arange(len(pred)), cls_ids]

        # Ở chế độ model demo COCO, bỏ qua lớp 'person' (id=0) để tập trung bắt đồ vật/hộp
        if not self.is_custom_model:
            mask = (confs >= low_th) & (cls_ids != 0)
        else:
            mask = confs >= low_th

        if not np.any(mask):
            return []

        cand_boxes = pred[mask, :4]
        cand_cls = cls_ids[mask]
        cand_conf = confs[mask]

        cx = (cand_boxes[:, 0] - px) / scale
        cy = (cand_boxes[:, 1] - py) / scale
        bw = cand_boxes[:, 2] / scale
        bh = cand_boxes[:, 3] / scale

        x1 = np.clip(cx - bw * 0.5, 0.0, 639.0)
        y1 = np.clip(cy - bh * 0.5, 0.0, 479.0)
        x2 = np.clip(cx + bw * 0.5, 0.0, 639.0)
        y2 = np.clip(cy + bh * 0.5, 0.0, 479.0)

        nms_in = [
            [float(x1[i]), float(y1[i]), float(x2[i] - x1[i]), float(y2[i] - y1[i])]
            for i in range(len(cand_conf))
        ]
        idxs = cv2.dnn.NMSBoxes(nms_in, cand_conf.tolist(), low_th, nms_th)
        if len(idxs) == 0:
            return []

        results = []
        for i in np.array(idxs).flatten():
            wi = float(x2[i] - x1[i])
            hi = float(y2[i] - y1[i])
            clipped = (x1[i] <= 8.0) or (x2[i] >= 631.0) or (y1[i] <= 8.0) or (y2[i] >= 471.0)
            min_sz_ok = (wi >= 8.0 and hi >= 8.0 and max(wi, hi) >= 12.0) if clipped else (
                wi >= 10.0 and hi >= 10.0
            )
            if not min_sz_ok:
                continue
            box = np.array([x1[i], y1[i], x2[i], y2[i]], dtype=np.float32)
            cf = float(cand_conf[i])
            ci = int(cand_cls[i])
            if cf < conf_th:
                det_col, _ = classify_object_color_and_feat(bgr_640x480, box)
                cls_lbl = self.class_names[ci] if 0 <= ci < len(self.class_names) else ''
                exp_col = infer_expected_color_from_class(cls_lbl)
                if det_col == 'KHAC' or (exp_col is not None and det_col != exp_col):
                    continue
            results.append((box, ci, cf))
        return results

    def _detect_hsv_box_fallback(
        self, bgr: np.ndarray, existing: list[tuple[np.ndarray, int, float]]
    ) -> list[tuple[np.ndarray, int, float]]:
        """Detect compact saturated colored cubes in dim indoor lighting when ONNX dips low."""
        if not self.is_custom_model or not bool(self.get_parameter('enable_hsv_fallback').value):
            return []
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        b_ch = bgr[:, :, 0].astype(np.int16)
        g_ch = bgr[:, :, 1].astype(np.int16)
        r_ch = bgr[:, :, 2].astype(np.int16)
        kern = np.ones((3, 3), dtype=np.uint8)
        specs = [
            (
                0,
                [((0, 125, 50), (10, 255, 255)), ((166, 125, 50), (179, 255, 255))],
                (r_ch - np.maximum(g_ch, b_ch)) >= 25,
            ),
            (
                1,
                [((17, 135, 90), (34, 255, 255))],
                (np.minimum(r_ch, g_ch) - b_ch) >= 35,
            ),
            (
                2,
                [((40, 105, 22), (85, 255, 255))],
                (g_ch - np.maximum(r_ch, b_ch)) >= 10,
            ),
            (
                3,
                [((88, 95, 15), (135, 255, 255))],
                (b_ch - r_ch) >= 7,
            ),
        ]
        added: list[tuple[np.ndarray, int, float]] = []
        for cls_id, ranges, dom_mask in specs:
            if cls_id >= len(self.class_names):
                continue
            mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
            for lo, hi in ranges:
                mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
            mask &= dom_mask.astype(np.uint8) * 255
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kern)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kern)
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in cnts:
                area = float(cv2.contourArea(cnt))
                if not (160.0 <= area <= 28000.0):
                    continue
                bx, by, bw, bh = cv2.boundingRect(cnt)
                if (by + bh) < 130:
                    continue
                clipped = (bx <= 4) or (bx + bw >= 635) or (by <= 4) or (by + bh >= 475)
                if not clipped and (bw < 13 or bh < 13):
                    continue
                if clipped and max(bw, bh) < 14:
                    continue
                if bw > 230 or bh > 230:
                    continue
                aspect = float(bw) / max(1.0, float(bh))
                min_asp, max_asp = (0.32, 3.0) if clipped else (0.48, 2.10)
                if not (min_asp <= aspect <= max_asp):
                    continue
                solidity = area / max(1.0, float(bw * bh))
                if solidity < 0.54:
                    continue
                cand_box = np.array(
                    [float(bx), float(by), float(bx + bw), float(by + bh)], dtype=np.float32
                )
                if any(box_iou(cand_box, ex[0]) > 0.22 for ex in existing + added):
                    continue
                col_chk, _ = classify_object_color_and_feat(bgr, cand_box)
                if col_chk == 'KHAC':
                    continue
                added.append((cand_box, cls_id, min(0.62, 0.35 + 0.30 * solidity)))
        return added

    def _measure_object_3d(
        self, box: np.ndarray, cls_id: int | None = None
    ) -> tuple[np.ndarray | None, tuple[int, int], float, float]:
        """Compute 3D center (X, Y, Z) and physical size (W, H in meters) of object."""
        x1, y1, x2, y2 = box
        cu, cv = int(0.5 * (x1 + x2)), int(0.5 * (y1 + y2))
        min_d = float(self.get_parameter('min_depth_m').value)
        max_d = float(self.get_parameter('max_depth_m').value)
        fb_diag = float(self.get_parameter('fallback_box_diag_m').value)

        active_depth = (
            self.depth_img
            if (self.depth_img is not None and (time.monotonic() - self.last_depth_ts) <= 1.5)
            else None
        )
        self.depth_live = active_depth is not None
        cal_diag = self.class_calib_diag_m.get(cls_id) if cls_id is not None else None

        z_m, used_depth, obs_diag_m = estimate_object_depth_m(
            box,
            active_depth,
            self.fx,
            min_depth_m=min_d,
            max_depth_m=max_d,
            calibrated_diag_m=cal_diag,
            fallback_diag_m=fb_diag,
        )
        if used_depth and cls_id is not None and obs_diag_m is not None:
            prev_diag = self.class_calib_diag_m.get(cls_id)
            self.class_calib_diag_m[cls_id] = (
                obs_diag_m if prev_diag is None else (0.80 * prev_diag + 0.20 * obs_diag_m)
            )

        x_m = (float(cu) - self.cx) * z_m / self.fx
        y_m = (float(cv) - self.cy) * z_m / self.fy
        w_m = float(x2 - x1) * z_m / self.fx
        h_m = float(y2 - y1) * z_m / self.fy
        return np.array([x_m, y_m, z_m], dtype=np.float64), (cu, cv), w_m, h_m

    def _matches_filter(self, tr: ObjectTrack3D) -> bool:
        """Check if object matches active class and color filters."""
        if self.target_class.upper() != 'ANY':
            if tr.cls_name.lower() != self.target_class.lower():
                return False
        if self.target_color != 'ANY':
            if tr.color_name != self.target_color:
                return False
        return True

    def _lock_onto_track(self, tr: ObjectTrack3D, now: float, reason: str) -> None:
        """Lock onto a specific 3D object track and store its Odom world position."""
        self.locked_active = True
        self.locked_id = tr.id
        self.locked_cls_id = tr.cls_id
        self.locked_color = tr.color_name
        self.locked_feat = tr.feat.copy()
        self.locked_size_m = (tr.w_m, tr.h_m)
        self.locked_last_pos = tr.pos.copy()
        self.locked_last_vel = tr.vel.copy()
        self.locked_last_seen = now
        self.locked_world_xy = self._cam_to_world_xy(tr.pos)
        self.get_logger().info(
            f'[{reason}] LOCKED #{tr.id} ({tr.cls_name} - {tr.color_name}) @ Z={tr.pos[2]:.2f}m'
        )

    def _unlock_target(self) -> None:
        """Clear active object lock and notify follower to stop immediately."""
        if self.locked_active:
            self.get_logger().info('Object target UNLOCKED.')
            stop_msg = PoseStamped()
            stop_msg.header.stamp = self.get_clock().now().to_msg()
            stop_msg.header.frame_id = str(self.get_parameter('optical_frame').value)
            stop_msg.pose.position.z = -1.0
            self.target_pub.publish(stop_msg)
        self.locked_active = False
        self.locked_id = -1
        self.locked_feat = None
        self.locked_last_pos = None
        self.locked_world_xy = None

    def _update_tracks(self, detections: list[dict], now: float) -> None:
        """Associate current YOLO object detections to 3D ObjectTracks."""
        det_world_xys: list[tuple[float, float] | None] = [
            det['world_xy']
            if 'world_xy' in det
            else (self._cam_to_world_xy(det['pos_3d']) if self.odom_ready else None)
            for det in detections
        ]
        motion_th = float(self.get_parameter('motion_speed_thresh').value)
        stale = [tid for tid, tr in self.tracks.items() if (now - tr.last_seen) > 1.0]
        for tid in stale:
            del self.tracks[tid]
        for tr in self.tracks.values():
            tr.matched_this_frame = False

        unmatched_tr = set(self.tracks.keys())
        unmatched_det = set(range(len(detections)))
        pairs = []

        for tid in unmatched_tr:
            tr = self.tracks[tid]
            pred_3d, pred_box = tr.predict(now)
            for di in unmatched_det:
                det = detections[di]
                if det['cls_id'] != tr.cls_id:
                    continue
                dist_3d = float(np.linalg.norm(pred_3d - det['pos_3d']))
                iou = box_iou(pred_box, det['box'])
                feat_sim = float(np.dot(tr.feat, det['feat']))
                if dist_3d < 0.45 or iou > 0.25:
                    cost = 0.50 * dist_3d + 0.30 * (1.0 - iou) + 0.20 * (1.0 - feat_sim)
                    if cost < 0.58:
                        pairs.append((cost, tid, di))

        pairs.sort(key=lambda x: x[0])
        for _, tid, di in pairs:
            if tid in unmatched_tr and di in unmatched_det:
                self.tracks[tid].update(
                    detections[di], now, motion_th, world_xy=det_world_xys[di]
                )
                unmatched_tr.remove(tid)
                unmatched_det.remove(di)

        for di in sorted(unmatched_det):
            tid = self.next_id
            self.next_id += 1
            self.tracks[tid] = ObjectTrack3D(
                tid, detections[di], now, world_xy=det_world_xys[di]
            )

    def _resolve_target(self, now: float) -> ObjectTrack3D | None:
        """Handle Click-Lock, Strict 3D Track Ownership, and Auto Motion-Lock."""
        if self.pending_unlock:
            self.pending_unlock = False
            self._unlock_target()
            if self.auto_lock_box:
                self.auto_lock_box = False
                self.get_logger().info(
                    'AutoBox paused after manual UNLOCK (press A or click a box to resume).'
                )
            return None

        visible = [tr for tr in self.tracks.values() if tr.matched_this_frame]

        # 1. Xử lý người dùng Click chuột chọn trực tiếp 1 vật
        if self.pending_click is not None:
            px, py = self.pending_click
            self.pending_click = None
            best_tr = None
            best_d = 1e9
            for tr in visible:
                x1, y1, x2, y2 = tr.box
                if x1 <= px <= x2 and y1 <= py <= y2:
                    d = math.hypot(px - 0.5 * (x1 + x2), py - 0.5 * (y1 + y2))
                    if d < best_d:
                        best_d = d
                        best_tr = tr
            if best_tr is not None:
                self._lock_onto_track(best_tr, now, 'CLICK-LOCK')

        # 2. Nếu đã khóa mục tiêu -> Giữ quyền sở hữu & tự bắt lại sau khi vòng tránh vật cản
        if self.locked_active:
            dt_lost = now - self.locked_last_seen
            reacq_lim = float(self.get_parameter('reacquire_timeout_sec').value)
            if self.locked_id in self.tracks and self.tracks[self.locked_id].matched_this_frame:
                cur = self.tracks[self.locked_id]
                pred_p = self.locked_last_pos + self.locked_last_vel * min(0.35, dt_lost)
                if float(np.linalg.norm(cur.pos - pred_p)) < 0.55:
                    self.locked_last_pos = cur.pos.copy()
                    self.locked_last_vel = cur.vel.copy()
                    self.locked_last_seen = now
                    self.locked_world_xy = self._cam_to_world_xy(cur.pos)
                    return cur

            # Tìm lại vật thể khuất sau vật cản (tới 25s nhờ dự đoán Odom + màu + đặc trưng)
            if dt_lost <= reacq_lim and self.locked_feat is not None:
                best_re = None
                best_sc = -1e9
                pred_xz = (
                    self._world_to_cam_xz(*self.locked_world_xy)
                    if (self.odom_ready and self.locked_world_xy is not None)
                    else None
                )
                for tr in visible:
                    same_cls = (tr.cls_id == self.locked_cls_id)
                    same_col = (
                        self.locked_color == 'KHAC'
                        or tr.color_name == self.locked_color
                        or (dt_lost < 1.5 and tr.color_name == 'KHAC')
                    )
                    if not (same_cls or (self.is_custom_model and same_col)):
                        continue
                    if not same_col:
                        continue
                    f_sim = float(np.dot(self.locked_feat, tr.feat))
                    if dt_lost < 1.5 and self.locked_last_pos is not None:
                        dist = float(np.linalg.norm(tr.pos - self.locked_last_pos))
                        if dist < 0.55 and f_sim >= 0.65:
                            sc = f_sim - 0.45 * dist
                            if sc > best_sc:
                                best_sc = sc
                                best_re = tr
                    else:
                        if pred_xz is not None:
                            d_odom = math.hypot(
                                float(tr.pos[0]) - pred_xz[0], float(tr.pos[2]) - pred_xz[1]
                            )
                        else:
                            d_odom = 0.40
                        if (d_odom < 1.35 and f_sim >= 0.52) or f_sim >= 0.64:
                            sc = f_sim - 0.25 * min(1.5, d_odom)
                            if sc > best_sc:
                                best_sc = sc
                                best_re = tr
                if best_re is not None:
                    self.locked_id = best_re.id
                    self.locked_last_pos = best_re.pos.copy()
                    self.locked_last_vel = best_re.vel.copy()
                    self.locked_last_seen = now
                    self.locked_world_xy = self._cam_to_world_xy(best_re.pos)
                    self.get_logger().info(
                        f'[RE-ACQUIRED after {dt_lost:.1f}s] #{best_re.id} '
                        f'({best_re.cls_name}) @ Z={best_re.pos[2]:.2f}m'
                    )
                    return best_re
            elif dt_lost > reacq_lim:
                self._unlock_target()
            return None

        # 3. Nếu chưa khóa & bật Auto-Motion -> Tự động bắt hộp phù hợp bộ lọc bắt đầu di chuyển!
        if self.auto_lock_moving:
            moving_cands = [
                tr for tr in visible
                if tr.moving_hits >= 3 and self._matches_filter(tr)
            ]
            if moving_cands:
                moving_cands.sort(key=lambda t: t.speed_3d, reverse=True)
                self._lock_onto_track(moving_cands[0], now, 'MOTION-LOCK')
                return moving_cands[0]

        # 4. Với mô hình hộp chuyên dụng & bật Auto-Box -> Tự bắt hộp gần nhất phù hợp màu lọc!
        if self.is_custom_model and self.auto_lock_box:
            box_cands = [tr for tr in visible if tr.hits >= 2 and self._matches_filter(tr)]
            if box_cands:
                box_cands.sort(key=lambda t: float(t.pos[2]))
                self._lock_onto_track(box_cands[0], now, 'AUTO-BOX')
                return box_cands[0]

        return None

    def process_frame(self, raw_bgr: np.ndarray, header) -> None:
        """Run Custom YOLO -> HSV Color + 3D Depth -> Multi-Track -> Target Pose."""
        now = time.monotonic()
        dt = max(1e-3, now - self.last_ts)
        self.last_ts = now
        fps = 1.0 / dt
        self.fps_ema = fps if self.fps_ema <= 0.0 else (0.85 * self.fps_ema + 0.15 * fps)

        bgr = cv2.resize(raw_bgr, (640, 480)) if (
            raw_bgr.shape[1] != 640 or raw_bgr.shape[0] != 480
        ) else raw_bgr
        if bool(self.get_parameter('flip_camera_180').value):
            bgr = cv2.rotate(bgr, cv2.ROTATE_180)

        self.depth_live = (
            self.depth_img is not None and (now - self.last_depth_ts) <= 1.5
        )
        yolo_dets = self._detect_yolo_objects(bgr)
        yolo_dets.extend(self._detect_hsv_box_fallback(bgr, yolo_dets))
        max_det_z = float(self.get_parameter('max_depth_m').value)
        detections = []
        for box, cls_id, conf in yolo_dets:
            pos_3d, c_px, w_m, h_m = self._measure_object_3d(box, cls_id=cls_id)
            if pos_3d is None or float(pos_3d[2]) > max_det_z:
                continue
            cls_name = (
                self.class_names[cls_id]
                if 0 <= cls_id < len(self.class_names)
                else f'cls_{cls_id}'
            )
            col_name, feat = classify_object_color_and_feat(bgr, box)
            if self.is_custom_model:
                cls_id, cls_name, col_name = reconcile_color_coded_class(
                    cls_id, cls_name, col_name, self.class_names
                )
            detections.append({
                'box': box,
                'cls_id': cls_id,
                'cls_name': cls_name,
                'color_name': col_name,
                'conf': conf,
                'pos_3d': pos_3d,
                'center_px': c_px,
                'w_m': w_m,
                'h_m': h_m,
                'feat': feat,
            })

        self._update_tracks(detections, now)
        locked_tr = self._resolve_target(now)

        opt_frame = header.frame_id or self.get_parameter('optical_frame').value
        stamp = header.stamp

        if locked_tr is not None:
            p_msg = PoseStamped()
            p_msg.header.stamp = stamp
            p_msg.header.frame_id = opt_frame
            p_msg.pose.position.x = float(locked_tr.pos[0])
            p_msg.pose.position.y = float(locked_tr.pos[1])
            p_msg.pose.position.z = float(locked_tr.pos[2])
            p_msg.pose.orientation.w = 1.0
            self.target_pub.publish(p_msg)

            tf_msg = TransformStamped()
            tf_msg.header = p_msg.header
            tf_msg.child_frame_id = 'locked_custom_object'
            tf_msg.transform.translation.x = float(locked_tr.pos[0])
            tf_msg.transform.translation.y = float(locked_tr.pos[1])
            tf_msg.transform.translation.z = float(locked_tr.pos[2])
            tf_msg.transform.rotation.w = 1.0
            self.tf_broadcaster.sendTransform(tf_msg)

        self._render_hud(bgr, locked_tr, stamp, opt_frame)

    def _render_hud(
        self,
        bgr: np.ndarray,
        locked_tr: ObjectTrack3D | None,
        stamp,
        opt_frame: str,
    ) -> None:
        """Draw bounding boxes, colors, 3D sizes, and interactive controls."""
        vis = bgr.copy()
        visible = sorted(
            [tr for tr in self.tracks.values() if tr.matched_this_frame],
            key=lambda t: t.id,
        )

        markers = MarkerArray()
        clr = Marker()
        clr.action = Marker.DELETEALL
        markers.markers.append(clr)

        visible_sorted = sorted(visible, key=lambda t: float(t.box[0]))
        for vis_idx, tr in enumerate(visible_sorted):
            is_locked = locked_tr is not None and tr.id == locked_tr.id
            x1, y1, x2, y2 = [int(round(v)) for v in tr.box]
            col, txt_col, rgb_3d = BOX_COLOR_THEME.get(
                tr.color_name, BOX_COLOR_THEME['KHAC']
            )
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, 4 if is_locked else 2)
            cv2.circle(vis, tr.center_px, 4, col, -1)

            if is_locked:
                # Vẽ thêm 4 ngoặc góc trắng nổi bật cho hộp đang LOCKED mà vẫn giữ nguyên màu hộp
                clen = max(8, min(18, (x2 - x1) // 4, (y2 - y1) // 4))
                for gx, gy, sx, sy in [
                    (x1, y1, 1, 1), (x2, y1, -1, 1),
                    (x1, y2, 1, -1), (x2, y2, -1, -1),
                ]:
                    cv2.line(vis, (gx, gy), (gx + sx * clen, gy), (255, 255, 255), 2)
                    cv2.line(vis, (gx, gy), (gx, gy + sy * clen), (255, 255, 255), 2)
                cx_i, cy_i = tr.center_px
                cv2.circle(vis, (cx_i, cy_i), 8, (255, 255, 255), 2)

            if is_locked:
                conf_pct = int(round(tr.conf * 100.0))
                lbl = f'LOCKED {tr.cls_name} ({conf_pct}%) | {tr.pos[2]:.2f}m'
            else:
                lbl = f'#{tr.id} {tr.color_name} {tr.pos[2]:.2f}m'
            (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 2)
            stagger = (vis_idx % 2) * (th + 10) if not is_locked else (2 * (th + 10))
            ly = max(th + 8, y1 - stagger)
            lx = int(np.clip(x1, 2, max(2, 636 - tw - 8)))
            cv2.rectangle(vis, (lx, ly - th - 6), (lx + tw + 8, ly), col, -1)
            cv2.putText(
                vis, lbl, (lx + 4, ly - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, txt_col, 2,
            )

            mk = Marker()
            mk.header.stamp = stamp
            mk.header.frame_id = opt_frame
            mk.ns = 'custom_objects'
            mk.id = tr.id
            mk.type = Marker.CUBE
            mk.action = Marker.ADD
            mk.pose.position.x = float(tr.pos[0])
            mk.pose.position.y = float(tr.pos[1])
            mk.pose.position.z = float(tr.pos[2])
            mk.pose.orientation.w = 1.0
            mk.scale.x = max(0.05, float(tr.w_m))
            mk.scale.y = max(0.05, float(tr.h_m))
            mk.scale.z = max(0.05, float(tr.w_m))
            mk.color.r = rgb_3d[0]
            mk.color.g = rgb_3d[1]
            mk.color.b = rgb_3d[2]
            mk.color.a = 0.95 if is_locked else 0.72
            markers.markers.append(mk)

        cv2.rectangle(vis, (0, 0), (640, 36), (22, 22, 22), -1)
        m_tag = 'CUSTOM' if self.is_custom_model else 'DEMO-YOLO11n'
        d_tag = 'RGB-D' if self.depth_live else 'MONO'
        mot_tag = 'ON' if self.auto_lock_moving else 'OFF'
        box_tag = 'ON' if self.auto_lock_box else 'OFF'
        if locked_tr is not None:
            obj_lbl = f'{locked_tr.cls_name}[{locked_tr.color_name}]'
            bar_txt = (
                f'[{m_tag}|{d_tag}] FOLLOW #{locked_tr.id} {obj_lbl} '
                f'Z={locked_tr.pos[2]:.2f}m | {self.fps_ema:.1f} FPS'
            )
            bar_col = (80, 180, 255)
        elif self.locked_active:
            bar_txt = f'[{m_tag}|{d_tag}] SEARCHING LOCKED OBJECT... (RClick/U unlock | Q quit)'
            bar_col = (0, 190, 255)
        else:
            bar_txt = (
                f'[{m_tag}|{d_tag}] Col:{self.target_color}[F] Box[A]:{box_tag} '
                f'Mot[M]:{mot_tag} | {self.fps_ema:.1f} FPS'
            )
            bar_col = (120, 240, 120)

        cv2.putText(vis, bar_txt, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.44, bar_col, 2)

        st = String()
        st.data = bar_txt
        self.status_pub.publish(st)
        self.marker_pub.publish(markers)

        if self.debug_pub.get_subscription_count() > 0:
            out_img = self.bridge.cv2_to_imgmsg(vis, encoding='bgr8')
            out_img.header.stamp = stamp
            out_img.header.frame_id = opt_frame
            self.debug_pub.publish(out_img)

        if self.debug_comp_pub.get_subscription_count() > 0:
            ok_jpg, buf_jpg = cv2.imencode('.jpg', vis, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
            if ok_jpg:
                comp = CompressedImage()
                comp.header.stamp = stamp
                comp.header.frame_id = opt_frame
                comp.format = 'jpeg'
                comp.data = buf_jpg.tobytes()
                self.debug_comp_pub.publish(comp)

        if self.show_gui:
            if not self.gui_ready:
                cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(self.window_name, 800, 600)
                cv2.setMouseCallback(self.window_name, self._on_mouse)
                self.gui_ready = True
            cv2.imshow(self.window_name, vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('u'), ord('U')):
                self.pending_unlock = True
            elif key in (ord('a'), ord('A')):
                self.auto_lock_box = not self.auto_lock_box
            elif key in (ord('m'), ord('M')):
                self.auto_lock_moving = not self.auto_lock_moving
            elif key in (ord('f'), ord('F')):
                idx = (
                    (COLOR_FILTERS.index(self.target_color) + 1) % len(COLOR_FILTERS)
                    if self.target_color in COLOR_FILTERS else 0
                )
                self.target_color = COLOR_FILTERS[idx]
            elif key in (ord('q'), ord('Q'), 27):
                self._unlock_target()
                raise SystemExit(0)


def main(args=None) -> None:
    """Run Option 2 Custom YOLO11n Object Tracker node."""
    rclpy.init(args=args)
    node = AstraYoloObjectTracker()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        node._unlock_target()
        if node.cap is not None:
            node.cap.release()
        if node.gui_ready:
            cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
