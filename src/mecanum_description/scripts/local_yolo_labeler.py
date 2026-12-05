#!/usr/bin/env python3
"""Local OpenCV YOLO Bounding-Box Labeler & Reviewer (Zero PyQt/Cloud dependencies)."""

import argparse
import os

import cv2


CLASSES = ['hop_do', 'hop_vang', 'hop_xanh_la', 'hop_xanh_bien']
COLORS = [
    (40, 40, 245),   # 0: hop_do
    (0, 215, 255),   # 1: hop_vang
    (40, 215, 40),   # 2: hop_xanh_la
    (255, 135, 25),  # 3: hop_xanh_bien
]


class LocalYoloLabeler:
    """Fast mouse-driven bounding box editor saving directly in YOLO format."""

    def __init__(self, raw_dir: str) -> None:
        """Load dataset directory and image list."""
        self.raw_dir = os.path.expanduser(raw_dir)
        self.img_dir = os.path.join(self.raw_dir, 'images')
        self.lbl_dir = os.path.join(self.raw_dir, 'labels')
        os.makedirs(self.img_dir, exist_ok=True)
        os.makedirs(self.lbl_dir, exist_ok=True)

        self.images = sorted(
            f for f in os.listdir(self.img_dir) if f.lower().endswith(('.jpg', '.png'))
        )
        if not self.images:
            raise SystemExit(
                f'Chua co anh nao trong {self.img_dir}!\n'
                'Hay chay collect_dataset.launch.py de chup anh truoc.'
            )

        self.idx = 0
        self.active_cls = 0
        self.boxes: list[tuple[int, int, int, int, int]] = []
        self.cur_img = None
        self.img_w = 640
        self.img_h = 480

        self.drawing = False
        self.start_pt = (0, 0)
        self.mouse_pt = (320, 240)
        self.win = (
            'Local YOLO Labeler '
            '[1-4:Class | Drag:Draw | RClick:Del | D/Space:Next | A:Prev | Q:Exit]'
        )

    def _lbl_path(self, img_name: str) -> str:
        """Return label .txt path corresponding to image filename."""
        stem = os.path.splitext(img_name)[0]
        return os.path.join(self.lbl_dir, f'{stem}.txt')

    def _load_current(self) -> None:
        """Load image and parse existing YOLO normalized labels into pixel boxes."""
        fname = self.images[self.idx]
        fpath = os.path.join(self.img_dir, fname)
        self.cur_img = cv2.imread(fpath)
        self.img_h, self.img_w = self.cur_img.shape[:2]

        # Tự gợi ý sẵn lớp bút vẽ dựa theo tên file ảnh (hop_do_..., hop_vang_...)
        for cid, cname in enumerate(CLASSES):
            if fname.startswith(f'{cname}_'):
                self.active_cls = cid
                break

        self.boxes.clear()
        lpath = self._lbl_path(fname)
        if os.path.isfile(lpath):
            with open(lpath, 'r', encoding='utf-8') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue
                    cid = int(parts[0])
                    cx, cy, bw, bh = [float(v) for v in parts[1:]]
                    x1 = int(round((cx - 0.5 * bw) * self.img_w))
                    y1 = int(round((cy - 0.5 * bh) * self.img_h))
                    x2 = int(round((cx + 0.5 * bw) * self.img_w))
                    y2 = int(round((cy + 0.5 * bh) * self.img_h))
                    self.boxes.append((cid, x1, y1, x2, y2))

    def _save_current(self) -> None:
        """Write current pixel boxes to YOLO normalized .txt file."""
        lpath = self._lbl_path(self.images[self.idx])
        with open(lpath, 'w', encoding='utf-8') as f:
            for cid, x1, y1, x2, y2 in self.boxes:
                cx = max(0.0, min(1.0, 0.5 * (x1 + x2) / self.img_w))
                cy = max(0.0, min(1.0, 0.5 * (y1 + y2) / self.img_h))
                bw = max(0.002, min(1.0, abs(x2 - x1) / self.img_w))
                bh = max(0.002, min(1.0, abs(y2 - y1) / self.img_h))
                f.write(f'{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n')

    def _on_mouse(self, event: int, x: int, y: int, _flags: int, _param) -> None:
        """Handle mouse box drawing and right-click box deletion."""
        x = max(0, min(self.img_w - 1, x))
        y = max(0, min(self.img_h - 1, y))
        self.mouse_pt = (x, y)

        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start_pt = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.drawing:
            self.drawing = False
            x1, x2 = sorted([self.start_pt[0], x])
            y1, y2 = sorted([self.start_pt[1], y])
            if (x2 - x1) >= 10 and (y2 - y1) >= 10:
                self.boxes.append((self.active_cls, x1, y1, x2, y2))
                self._save_current()
        elif event == cv2.EVENT_RBUTTONDOWN:
            # Xóa khung chứa điểm click chuột phải
            for i in range(len(self.boxes) - 1, -1, -1):
                _, bx1, by1, bx2, by2 = self.boxes[i]
                if bx1 <= x <= bx2 and by1 <= y <= by2:
                    self.boxes.pop(i)
                    self._save_current()
                    break

    def run(self) -> None:
        """Start interactive OpenCV annotation loop."""
        cv2.namedWindow(self.win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.win, 920, 690)
        cv2.setMouseCallback(self.win, self._on_mouse)
        self._load_current()

        while True:
            vis = self.cur_img.copy()

            # Vẽ tia ngắm chữ thập mảnh hỗ trợ căn sát mép hộp
            mx, my = self.mouse_pt
            cv2.line(vis, (mx, 0), (mx, self.img_h), (150, 150, 150), 1)
            cv2.line(vis, (0, my), (self.img_w, my), (150, 150, 150), 1)

            for cid, x1, y1, x2, y2 in self.boxes:
                col = COLORS[cid % len(COLORS)]
                cname = CLASSES[cid] if cid < len(CLASSES) else f'cls_{cid}'
                cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
                cv2.putText(
                    vis, cname, (x1 + 2, max(54, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 2,
                )

            if self.drawing:
                col = COLORS[self.active_cls]
                cv2.rectangle(vis, self.start_pt, self.mouse_pt, col, 2)

            cv2.rectangle(vis, (0, 0), (self.img_w, 48), (20, 20, 20), -1)
            b_col = COLORS[self.active_cls]
            cur_cname = CLASSES[self.active_cls]
            hdr1 = (
                f'[{self.idx + 1}/{len(self.images)}] {self.images[self.idx]} | '
                f'Boxes: {len(self.boxes)} | Brush [{self.active_cls + 1}]: {cur_cname}'
            )
            hdr2 = (
                '[1]hop_do [2]hop_vang [3]hop_xanh_la [4]hop_xanh_bien | '
                '[X]Clear(Bg) [U]NextUnlabeled [A/D]Prev/Next [Q]Quit'
            )
            cv2.putText(vis, hdr1, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, b_col, 2)
            cv2.putText(vis, hdr2, (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (215, 215, 215), 1)

            cv2.imshow(self.win, vis)
            key = cv2.waitKey(15) & 0xFF

            if key in (ord('q'), ord('Q'), 27):
                self._save_current()
                break
            if ord('1') <= key <= ord('4'):
                self.active_cls = key - ord('1')
            elif key in (ord('d'), ord('D'), 32, 83):
                if os.path.isfile(self._lbl_path(self.images[self.idx])) or self.boxes:
                    self._save_current()
                self.idx = (self.idx + 1) % len(self.images)
                self._load_current()
            elif key in (ord('a'), ord('A'), 81):
                self.idx = (self.idx - 1) % len(self.images)
                self._load_current()
            elif key in (ord('x'), ord('X')):
                self.boxes.clear()
                self._save_current()
            elif key in (ord('u'), ord('U')):
                for step in range(1, len(self.images) + 1):
                    cand = (self.idx + step) % len(self.images)
                    if not os.path.isfile(self._lbl_path(self.images[cand])):
                        self.idx = cand
                        self._load_current()
                        break

        cv2.destroyAllWindows()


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


def main() -> None:
    """Parse CLI options and launch Local YOLO Labeler."""
    default_raw_dir = os.path.join(detect_workspace_root(__file__), 'custom_yolo_dataset', 'raw')
    parser = argparse.ArgumentParser(description='Local OpenCV YOLO Labeler')
    parser.add_argument(
        '--dir',
        default=default_raw_dir,
        help='Raw dataset folder containing images/ and labels/',
    )
    args = parser.parse_args()
    LocalYoloLabeler(args.dir).run()


if __name__ == '__main__':
    main()
