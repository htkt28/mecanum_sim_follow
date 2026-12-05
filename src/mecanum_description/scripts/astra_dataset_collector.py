#!/usr/bin/env python3
"""4-Color Dataset Collector + Auto-Prelabeler for Astra Pro (hop_do, hop_vang, xanh_la, bien)."""

import os
import time

import cv2
from cv_bridge import CvBridge
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, Image


CLASSES = ['hop_do', 'hop_vang', 'hop_xanh_la', 'hop_xanh_bien']

CLASS_SPECS = [
    {
        'id': 0,
        'name': 'hop_do',
        'bgr': (40, 40, 245),
        'hsv': [((0, 95, 60), (10, 255, 255)), ((166, 95, 60), (179, 255, 255))],
    },
    {
        'id': 1,
        'name': 'hop_vang',
        'bgr': (0, 215, 255),
        'hsv': [((16, 90, 75), (36, 255, 255))],
    },
    {
        'id': 2,
        'name': 'hop_xanh_la',
        'bgr': (40, 215, 40),
        'hsv': [((37, 70, 50), (86, 255, 255))],
    },
    {
        'id': 3,
        'name': 'hop_xanh_bien',
        'bgr': (255, 135, 25),
        'hsv': [((92, 85, 50), (136, 255, 255))],
    },
]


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


class AstraDatasetCollector(Node):
    """Collect 640x480 images per color up to target_per_class with optional auto-box draft."""

    def __init__(self) -> None:
        """Initialize camera streams, dataset folders, and per-class counters."""
        super().__init__('astra_dataset_collector')

        ws_root = detect_workspace_root(__file__)
        default_root = os.path.join(ws_root, 'custom_yolo_dataset', 'raw')
        self.declare_parameter('camera_mode', 'astra')
        self.declare_parameter('use_compressed', False)
        self.declare_parameter('webcam_index', 0)
        self.declare_parameter('dataset_dir', default_root)
        self.declare_parameter('target_per_class', 500)
        self.declare_parameter('auto_interval_sec', 0.45)
        self.declare_parameter('auto_prelabel', True)

        self.camera_mode = self.get_parameter('camera_mode').value
        self.use_compressed = self.get_parameter('use_compressed').value
        self.dataset_dir = self.get_parameter('dataset_dir').value
        self.target_per_class = int(self.get_parameter('target_per_class').value)
        self.auto_interval = float(self.get_parameter('auto_interval_sec').value)
        self.auto_prelabel = bool(self.get_parameter('auto_prelabel').value)

        self.img_dir = os.path.join(self.dataset_dir, 'images')
        self.lbl_dir = os.path.join(self.dataset_dir, 'labels')
        os.makedirs(self.img_dir, exist_ok=True)
        os.makedirs(self.lbl_dir, exist_ok=True)

        cls_file = os.path.join(self.dataset_dir, 'classes.txt')
        with open(cls_file, 'w', encoding='utf-8') as f:
            for cname in CLASSES:
                f.write(f'{cname}\n')

        # Chế độ đang chụp: 0..3 = 4 màu hộp, 4 = hon_hop / background (nhiều hộp hoặc nền trống)
        self.active_mode = 0
        self.counts = self._scan_existing_counts()
        self.auto_capture = False
        self.pending_manual_save = False
        self.last_save_time = 0.0
        self.last_saved_gray: np.ndarray | None = None
        self.flash_until = 0.0
        self.depth_img: np.ndarray | None = None

        self.bridge = CvBridge()
        self.window_name = (
            'Dataset Collector [1:Do 2:Vang 3:XanhLa 4:XanhBien 5:HonHop | A:Auto Space:Snap]'
        )
        self.gui_ready = False

        self.cap = None
        if self.camera_mode == 'webcam':
            cam_idx = int(self.get_parameter('webcam_index').value)
            self.cap = cv2.VideoCapture(cam_idx)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.timer = self.create_timer(1.0 / 20.0, self.webcam_loop)
        else:
            self.depth_sub = self.create_subscription(
                Image, '/camera/depth/image_raw', self.depth_cb, qos_profile_sensor_data
            )
            if self.use_compressed:
                self.sub = self.create_subscription(
                    CompressedImage,
                    '/camera/color/image_raw/compressed',
                    self.compressed_cb,
                    qos_profile_sensor_data,
                )
            else:
                self.sub = self.create_subscription(
                    Image, '/camera/color/image_raw', self.color_cb, qos_profile_sensor_data
                )

        self.get_logger().info(
            f'Dataset Collector ready -> {self.dataset_dir} (Target={self.target_per_class}/color)'
        )

    def _scan_existing_counts(self) -> dict[str, int]:
        """Count already collected images per prefix."""
        prefixes = CLASSES + ['hon_hop']
        res = {p: 0 for p in prefixes}
        for fn in os.listdir(self.img_dir):
            if not fn.lower().endswith(('.jpg', '.png')):
                continue
            for p in prefixes:
                if fn.startswith(f'{p}_'):
                    res[p] += 1
                    break
        return res

    def _mode_prefix(self) -> str:
        """Return filename prefix for active capture mode."""
        return CLASSES[self.active_mode] if self.active_mode < 4 else 'hon_hop'

    def _on_mouse(self, event: int, _x: int, _y: int, _flags: int, _param) -> None:
        """Left-click saves 1 frame; Right-click toggles auto-capture."""
        if event == cv2.EVENT_LBUTTONDOWN:
            self.pending_manual_save = True
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.auto_capture = not self.auto_capture

    def depth_cb(self, msg: Image) -> None:
        """Cache latest Astra depth frame to filter foreground object during pre-labeling."""
        try:
            self.depth_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
        except Exception:
            pass

    def compressed_cb(self, msg: CompressedImage) -> None:
        """Decode compressed RGB stream."""
        arr = np.frombuffer(msg.data, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is not None:
            self.handle_frame(bgr)

    def color_cb(self, msg: Image) -> None:
        """Decode raw RGB stream."""
        try:
            bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self.handle_frame(bgr)
        except Exception as exc:
            self.get_logger().warn(f'Decode error: {exc}', throttle_duration_sec=5.0)

    def webcam_loop(self) -> None:
        """Read webcam frame."""
        if self.cap is not None and self.cap.isOpened():
            ok, bgr = self.cap.read()
            if ok and bgr is not None:
                self.handle_frame(bgr)

    def _detect_draft_box(self, bgr: np.ndarray) -> tuple[int, int, int, int] | None:
        """Auto-detect dominant box of the active color for instant draft YOLO annotation."""
        if not self.auto_prelabel or self.active_mode >= 4:
            return None

        spec = CLASS_SPECS[self.active_mode]
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        mask = np.zeros((480, 640), dtype=np.uint8)
        for lo, hi in spec['hsv']:
            mask |= cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))

        # Lọc bỏ nền tường ở xa (> 2.8m) nếu có kênh Depth từ Astra Pro
        if self.depth_img is not None:
            dh, dw = self.depth_img.shape[:2]
            d_640 = (
                self.depth_img
                if (dw == 640 and dh == 480)
                else cv2.resize(self.depth_img, (640, 480), interpolation=cv2.INTER_NEAREST)
            )
            if d_640.dtype == np.uint16:
                fg = (d_640 == 0) | ((d_640 >= 380) & (d_640 <= 2800))
            else:
                fg = (~np.isfinite(d_640)) | ((d_640 >= 0.38) & (d_640 <= 2.80))
            mask &= (fg.astype(np.uint8) * 255)

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_box = None
        best_area = 900.0
        for c in cnts:
            area = cv2.contourArea(c)
            if area > best_area:
                x, y, w, h = cv2.boundingRect(c)
                if w >= 24 and h >= 24 and (w * h) < (640 * 480 * 0.75):
                    best_area = area
                    best_box = (x, y, x + w, y + h)
        return best_box

    def _save_sample(
        self,
        clean_bgr: np.ndarray,
        gray_small: np.ndarray,
        draft_box: tuple[int, int, int, int] | None,
        now: float,
    ) -> None:
        """Write clean JPEG + optional draft YOLO .txt label file."""
        prefix = self._mode_prefix()
        self.counts[prefix] += 1
        idx = self.counts[prefix]
        ts = int(time.time() * 1000) % 1_000_000
        stem = f'{prefix}_{idx:04d}_{ts}'

        img_path = os.path.join(self.img_dir, f'{stem}.jpg')
        lbl_path = os.path.join(self.lbl_dir, f'{stem}.txt')
        cv2.imwrite(img_path, clean_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])

        if draft_box is not None and self.active_mode < 4:
            x1, y1, x2, y2 = draft_box
            cx = 0.5 * (x1 + x2) / 640.0
            cy = 0.5 * (y1 + y2) / 480.0
            bw = (x2 - x1) / 640.0
            bh = (y2 - y1) / 480.0
            with open(lbl_path, 'w', encoding='utf-8') as f:
                f.write(f'{self.active_mode} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n')

        self.last_saved_gray = gray_small
        self.last_save_time = now
        self.flash_until = now + 0.10

        if self.active_mode < 4 and idx >= self.target_per_class and self.auto_capture:
            self.auto_capture = False
            self.get_logger().info(
                f'DA DU {self.target_per_class} ANH CHO [{prefix}]! Tu dong tam dung.'
            )

    def handle_frame(self, raw_bgr: np.ndarray) -> None:
        """Process incoming frame, auto-capture if active, and render progress HUD."""
        now = time.monotonic()
        clean = (
            cv2.resize(raw_bgr, (640, 480))
            if (raw_bgr.shape[1] != 640 or raw_bgr.shape[0] != 480)
            else raw_bgr
        )
        gray_small = cv2.resize(cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY), (80, 60))
        draft_box = self._detect_draft_box(clean)

        prefix = self._mode_prefix()
        cur_cnt = self.counts[prefix]

        if self.pending_manual_save:
            self.pending_manual_save = False
            self._save_sample(clean, gray_small, draft_box, now)
        elif self.auto_capture and (now - self.last_save_time) >= self.auto_interval:
            if self.active_mode < 4 and cur_cnt >= self.target_per_class:
                self.auto_capture = False
            else:
                diff = (
                    99.0
                    if self.last_saved_gray is None
                    else float(np.mean(cv2.absdiff(gray_small, self.last_saved_gray)))
                )
                if diff >= 3.8:
                    self._save_sample(clean, gray_small, draft_box, now)

        vis = clean.copy()
        if draft_box is not None:
            x1, y1, x2, y2 = draft_box
            b_col = CLASS_SPECS[self.active_mode]['bgr']
            cv2.rectangle(vis, (x1, y1), (x2, y2), b_col, 2)
            cv2.putText(
                vis, f'AutoBox: {prefix}', (x1, max(58, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, b_col, 2,
            )

        if now < self.flash_until:
            cv2.rectangle(vis, (0, 0), (639, 479), (255, 255, 255), 8)

        # Thanh HUD 2 dòng hiển thị tiến độ cả 4 màu + hỗn hợp
        cv2.rectangle(vis, (0, 0), (640, 54), (20, 20, 20), -1)
        cap_str = 'AUTO ON' if self.auto_capture else 'PAUSED'
        pre_str = 'ON' if self.auto_prelabel else 'OFF'
        goal_str = f'/{self.target_per_class}' if self.active_mode < 4 else ''
        line1 = (
            f'Mode [{self.active_mode + 1}]: {prefix} ({self.counts[prefix]}{goal_str}) | '
            f'{cap_str} [A] | AutoLabel [P]:{pre_str}'
        )
        line2 = (
            f'1:Do({self.counts["hop_do"]})  2:Vang({self.counts["hop_vang"]})  '
            f'3:XLa({self.counts["hop_xanh_la"]})  4:XBien({self.counts["hop_xanh_bien"]})  '
            f'5:Mix({self.counts["hon_hop"]})'
        )
        top_col = (50, 210, 255) if self.auto_capture else (120, 245, 120)
        cv2.putText(vis, line1, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.48, top_col, 2)
        cv2.putText(vis, line2, (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (215, 215, 215), 1)

        if not self.gui_ready:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window_name, 840, 630)
            cv2.setMouseCallback(self.window_name, self._on_mouse)
            self.gui_ready = True

        cv2.imshow(self.window_name, vis)
        key = cv2.waitKey(1) & 0xFF
        if key == 32:
            self.pending_manual_save = True
        elif key in (ord('a'), ord('A')):
            self.auto_capture = not self.auto_capture
        elif key in (ord('p'), ord('P')):
            self.auto_prelabel = not self.auto_prelabel
        elif ord('1') <= key <= ord('5'):
            self.active_mode = key - ord('1')
            self.auto_capture = False
            self.get_logger().info(f'Switched capture class -> {self._mode_prefix()}')
        elif key in (ord('q'), ord('Q'), 27):
            raise SystemExit(0)


def main(args=None) -> None:
    """Run 4-color dataset collector node."""
    rclpy.init(args=args)
    node = AstraDatasetCollector()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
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
