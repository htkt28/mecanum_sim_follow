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

    colored = (s_ch >= 75) & (v_ch >= 55)
    counts = {
        'DO': int(np.sum(colored & ((h_ch <= 10) | (h_ch >= 166)))),
        'VANG': int(np.sum(colored & (h_ch >= 16) & (h_ch <= 36))),
        'XANH_LA': int(np.sum(colored & (h_ch >= 37) & (h_ch <= 86))),
        'XANH_DUONG': int(np.sum(colored & (h_ch >= 92) & (h_ch <= 136))),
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


class ObjectTrack3D:
    """Maintain 3D trajectory, velocity, YOLO class, color, and appearance of an object."""

    def __init__(self, track_id: int, det: dict, now: float) -> None:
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

    def update(self, det: dict, now: float, motion_thresh: float) -> None:
        """Update filtered 3D pose, velocity, and appearance."""
        dt = now - self.last_seen
        new_pos = det['pos_3d']
        new_box = det['box']

        if 0.01 < dt < 0.6:
            inst_vel = (new_pos - self.pos) / dt
            self.vel = 0.60 * self.vel + 0.40 * inst_vel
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
        self.declare_parameter('conf_thresh', 0.55)
        self.declare_parameter('nms_thresh', 0.45)
        self.declare_parameter('target_class', 'ANY')
        self.declare_parameter('target_color', 'ANY')
        self.declare_parameter('auto_lock_moving', True)
        self.declare_parameter('motion_speed_thresh', 0.065)
        self.declare_parameter('min_depth_m', 0.40)
        self.declare_parameter('max_depth_m', 4.00)
        self.declare_parameter('optical_frame', 'camera_color_optical_frame')

        self.camera_mode = self.get_parameter('camera_mode').value
        self.use_compressed = self.get_parameter('use_compressed').value
        self.show_gui = self.get_parameter('show_gui').value
        self.target_class = str(self.get_parameter('target_class').value).strip()
        self.target_color = str(self.get_parameter('target_color').value).strip().upper()
        self.auto_lock_moving = bool(self.get_parameter('auto_lock_moving').value)

        self.bridge = CvBridge()
        self.depth_img: np.ndarray | None = None
        self.fx = 570.34
        self.fy = 570.34
        self.cx = 319.5
        self.cy = 239.5
        self.intrinsics_ready = False

        model_file, self.class_names, self.is_custom_model = self._resolve_custom_or_fallback()
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.intra_op_num_threads = 4
        self.sess = ort.InferenceSession(
            model_file, sess_options=opts, providers=['CPUExecutionProvider']
        )
        in_meta = self.sess.get_inputs()[0]
        self.input_name = in_meta.name
        self.inp_h = int(in_meta.shape[2]) if isinstance(in_meta.shape[2], int) else 640
        self.inp_w = int(in_meta.shape[3]) if isinstance(in_meta.shape[3], int) else 640

        self.tracks: dict[int, ObjectTrack3D] = {}
        self.next_id = 1

        # Bộ nhớ vật thể đang khóa (chống nhảy sang các hộp giống nhau nằm cạnh)
        self.locked_active = False
        self.locked_id = -1
        self.locked_cls_id = -1
        self.locked_color = 'ANY'
        self.locked_feat: np.ndarray | None = None
        self.locked_size_m: tuple[float, float] = (0.0, 0.0)
        self.locked_last_pos: np.ndarray | None = None
        self.locked_last_vel = np.zeros(3, dtype=np.float64)
        self.locked_last_seen = 0.0

        self.window_name = (
            'Option 2: Custom YOLO Object Tracker '
            '(Click: Lock | M: AutoMotion | F: Color | U: Unlock)'
        )
        self.pending_click: tuple[int, int] | None = None
        self.pending_unlock = False
        self.gui_ready = False
        self.fps_ema = 0.0
        self.last_ts = time.monotonic()

        self.target_pub = self.create_publisher(PoseStamped, '/target_object_pose', 10)
        self.debug_pub = self.create_publisher(Image, '/custom_object_tracker/debug_image', 5)
        self.marker_pub = self.create_publisher(MarkerArray, '/custom_object_tracker/markers', 5)
        self.status_pub = self.create_publisher(String, '/custom_object_tracker/status', 5)
        self.tf_broadcaster = TransformBroadcaster(self)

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

        src_dir = os.path.expanduser('~/mecanum_sim_ws/src/mecanum_description/models')
        candidates = [
            (user_model, user_cls),
            (
                os.path.join(src_dir, 'custom_objects.onnx'),
                os.path.join(src_dir, 'custom_classes.txt'),
            ),
            (
                os.path.join(default_dir, 'custom_objects.onnx'),
                os.path.join(default_dir, 'custom_classes.txt'),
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
        """Store Astra camera intrinsics."""
        if not self.intrinsics_ready and len(msg.k) >= 6 and msg.k[0] > 0.0:
            self.fx = float(msg.k[0])
            self.fy = float(msg.k[4])
            self.cx = float(msg.k[2])
            self.cy = float(msg.k[5])
            self.intrinsics_ready = True

    def depth_cb(self, msg: Image) -> None:
        """Store latest depth image."""
        try:
            self.depth_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
        except Exception as exc:
            self.get_logger().warn(f'Depth error: {exc}', throttle_duration_sec=5.0)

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
        nms_th = float(self.get_parameter('nms_thresh').value)

        cls_scores = pred[:, 4:]
        cls_ids = np.argmax(cls_scores, axis=1)
        confs = cls_scores[np.arange(len(pred)), cls_ids]

        # Ở chế độ model demo COCO, bỏ qua lớp 'person' (id=0) để tập trung bắt đồ vật/hộp
        if not self.is_custom_model:
            mask = (confs >= conf_th) & (cls_ids != 0)
        else:
            mask = confs >= conf_th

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
        idxs = cv2.dnn.NMSBoxes(nms_in, cand_conf.tolist(), conf_th, nms_th)
        if len(idxs) == 0:
            return []

        results = []
        for i in np.array(idxs).flatten():
            if (x2[i] - x1[i]) < 16.0 or (y2[i] - y1[i]) < 16.0:
                continue
            box = np.array([x1[i], y1[i], x2[i], y2[i]], dtype=np.float32)
            results.append((box, int(cand_cls[i]), float(cand_conf[i])))
        return results

    def _measure_object_3d(
        self, box: np.ndarray
    ) -> tuple[np.ndarray | None, tuple[int, int], float, float]:
        """Compute 3D center (X, Y, Z) and physical size (W, H in meters) of object."""
        x1, y1, x2, y2 = box
        cu, cv = int(0.5 * (x1 + x2)), int(0.5 * (y1 + y2))
        min_d = float(self.get_parameter('min_depth_m').value)
        max_d = float(self.get_parameter('max_depth_m').value)

        z_m = None
        if self.depth_img is not None:
            dh, dw = self.depth_img.shape[:2]
            su = int(np.clip(cu * dw / 640.0, 4, dw - 5))
            sv = int(np.clip(cv * dh / 480.0, 4, dh - 5))
            for ratio in (0.22, 0.42):
                rx = max(4, int((x2 - x1) * ratio * dw / 640.0))
                ry = max(4, int((y2 - y1) * ratio * dh / 480.0))
                roi = self.depth_img[
                    max(0, sv - ry):min(dh, sv + ry),
                    max(0, su - rx):min(dw, su + rx),
                ]
                if roi.dtype == np.uint16:
                    valid = roi[(roi > int(min_d * 1000)) & (roi < int(max_d * 1000))]
                    if valid.size >= 6:
                        z_m = float(np.median(valid)) * 0.001
                        break
                else:
                    valid = roi[np.isfinite(roi) & (roi > min_d) & (roi < max_d)]
                    if valid.size >= 6:
                        z_m = float(np.median(valid))
                        break

        # Dự phòng vùng mù cự ly gần (< 0.58m) của cảm biến hồng ngoại Astra Pro hoặc chế độ Webcam
        if z_m is None:
            diag_px = max(20.0, math.hypot(float(x2 - x1), float(y2 - y1)))
            z_m = float(np.clip(0.11 * self.fx / diag_px, 0.25, 3.5))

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
        """Lock onto a specific 3D object track."""
        self.locked_active = True
        self.locked_id = tr.id
        self.locked_cls_id = tr.cls_id
        self.locked_color = tr.color_name
        self.locked_feat = tr.feat.copy()
        self.locked_size_m = (tr.w_m, tr.h_m)
        self.locked_last_pos = tr.pos.copy()
        self.locked_last_vel = tr.vel.copy()
        self.locked_last_seen = now
        self.get_logger().info(
            f'[{reason}] LOCKED #{tr.id} ({tr.cls_name} - {tr.color_name}) @ Z={tr.pos[2]:.2f}m'
        )

    def _unlock_target(self) -> None:
        """Clear active object lock."""
        if self.locked_active:
            self.get_logger().info('Object target UNLOCKED.')
        self.locked_active = False
        self.locked_id = -1
        self.locked_feat = None
        self.locked_last_pos = None

    def _update_tracks(self, detections: list[dict], now: float) -> None:
        """Associate current YOLO object detections to 3D ObjectTracks."""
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
                self.tracks[tid].update(detections[di], now, motion_th)
                unmatched_tr.remove(tid)
                unmatched_det.remove(di)

        for di in sorted(unmatched_det):
            tid = self.next_id
            self.next_id += 1
            self.tracks[tid] = ObjectTrack3D(tid, detections[di], now)

    def _resolve_target(self, now: float) -> ObjectTrack3D | None:
        """Handle Click-Lock, Strict 3D Track Ownership, and Auto Motion-Lock."""
        if self.pending_unlock:
            self.pending_unlock = False
            self._unlock_target()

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

        # 2. Nếu đã khóa mục tiêu -> Giữ chặt quyền sở hữu quỹ đạo 3D (không nhảy sang hộp cạnh)
        if self.locked_active:
            dt_lost = now - self.locked_last_seen
            if self.locked_id in self.tracks and self.tracks[self.locked_id].matched_this_frame:
                cur = self.tracks[self.locked_id]
                pred_p = self.locked_last_pos + self.locked_last_vel * min(0.35, dt_lost)
                if float(np.linalg.norm(cur.pos - pred_p)) < 0.50:
                    self.locked_last_pos = cur.pos.copy()
                    self.locked_last_vel = cur.vel.copy()
                    self.locked_last_seen = now
                    return cur

            # Tìm lại trong vùng lân cận nếu bị che khuất ngắn (< 1.5s)
            if dt_lost < 1.5 and self.locked_last_pos is not None and self.locked_feat is not None:
                best_re = None
                best_sc = -1.0
                for tr in visible:
                    if tr.cls_id != self.locked_cls_id:
                        continue
                    if self.locked_color != 'KHAC' and tr.color_name not in (
                        self.locked_color, 'KHAC'
                    ):
                        continue
                    dist = float(np.linalg.norm(tr.pos - self.locked_last_pos))
                    f_sim = float(np.dot(self.locked_feat, tr.feat))
                    if dist < 0.45 and f_sim >= 0.72:
                        sc = f_sim - 0.5 * dist
                        if sc > best_sc:
                            best_sc = sc
                            best_re = tr
                if best_re is not None:
                    self.locked_id = best_re.id
                    self.locked_last_pos = best_re.pos.copy()
                    self.locked_last_seen = now
                    return best_re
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

        yolo_dets = self._detect_yolo_objects(bgr)
        detections = []
        for box, cls_id, conf in yolo_dets:
            pos_3d, c_px, w_m, h_m = self._measure_object_3d(box)
            if pos_3d is None:
                continue
            cls_name = (
                self.class_names[cls_id]
                if 0 <= cls_id < len(self.class_names)
                else f'cls_{cls_id}'
            )
            col_name, feat = classify_object_color_and_feat(bgr, box)
            low_cls = cls_name.lower()
            if 'do' in low_cls:
                col_name = 'DO'
            elif 'vang' in low_cls:
                col_name = 'VANG'
            elif 'xanh_la' in low_cls:
                col_name = 'XANH_LA'
            elif 'bien' in low_cls or 'duong' in low_cls:
                col_name = 'XANH_DUONG'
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

        for tr in visible:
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

            prefix = 'LOCKED' if is_locked else f'#{tr.id}'
            conf_pct = int(round(tr.conf * 100.0))
            lbl = f'{prefix} {tr.cls_name} ({conf_pct}%) | {tr.pos[2]:.2f}m'
            (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 2)
            ly = max(th + 8, y1)
            cv2.rectangle(vis, (x1, ly - th - 8), (x1 + tw + 8, ly), col, -1)
            cv2.putText(
                vis, lbl, (x1 + 4, ly - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, txt_col, 2,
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
        mot_tag = 'ON' if self.auto_lock_moving else 'OFF'
        if locked_tr is not None:
            obj_lbl = f'{locked_tr.cls_name}[{locked_tr.color_name}]'
            bar_txt = (
                f'[{m_tag}] FOLLOWING #{locked_tr.id} {obj_lbl} '
                f'Z={locked_tr.pos[2]:.2f}m | {self.fps_ema:.1f} FPS'
            )
            bar_col = (80, 180, 255)
        elif self.locked_active:
            bar_txt = f'[{m_tag}] SEARCHING LOCKED OBJECT... (Right-Click/U unlock)'
            bar_col = (0, 190, 255)
        else:
            bar_txt = (
                f'[{m_tag}] Color:{self.target_color} | AutoMotion[M]:{mot_tag} | '
                f'Click box to Lock | {self.fps_ema:.1f} FPS'
            )
            bar_col = (120, 240, 120)

        cv2.putText(vis, bar_txt, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.46, bar_col, 2)

        st = String()
        st.data = bar_txt
        self.status_pub.publish(st)
        self.marker_pub.publish(markers)

        out_img = self.bridge.cv2_to_imgmsg(vis, encoding='bgr8')
        out_img.header.stamp = stamp
        out_img.header.frame_id = opt_frame
        self.debug_pub.publish(out_img)

        if self.show_gui:
            if not self.gui_ready:
                cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(self.window_name, 800, 600)
                cv2.setMouseCallback(self.window_name, self._on_mouse)
                self.gui_ready = True
            cv2.imshow(self.window_name, vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('u'), ord('U'), 27):
                self.pending_unlock = True
            elif key in (ord('m'), ord('M')):
                self.auto_lock_moving = not self.auto_lock_moving
            elif key in (ord('f'), ord('F')):
                idx = (
                    (COLOR_FILTERS.index(self.target_color) + 1) % len(COLOR_FILTERS)
                    if self.target_color in COLOR_FILTERS else 0
                )
                self.target_color = COLOR_FILTERS[idx]


def main(args=None) -> None:
    """Run Option 2 Custom YOLO11n Object Tracker node."""
    rclpy.init(args=args)
    node = AstraYoloObjectTracker()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node.cap is not None:
            node.cap.release()
        if node.gui_ready:
            cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
