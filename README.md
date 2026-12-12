# 🤖 Mecanum Autonomous Mobile Robot & AI Colored-Box Follower — ROS 2 Jazzy

[![ROS 2 Distro](https://img.shields.io/badge/ROS_2-Jazzy_Jalisco-blue.svg)](https://docs.ros.org/en/jazzy/)
[![Simulator](https://img.shields.io/badge/Gazebo-Harmonic_(gz--sim8)-orange.svg)](https://gazebosim.org/)
[![Hardware](https://img.shields.io/badge/Hardware-Raspberry_Pi_5_%2B_ESP32_%2B_Astra_Pro-crimson.svg)](https://www.raspberrypi.com/)
[![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](https://opensource.org/licenses/Apache-2.0)

Dự án **Robot tự hành đa hướng 4 bánh Mecanum (2 tầng không tay máy) ứng dụng Thị giác AI (`YOLO11n`) nhận diện & bám theo khối hộp màu kết hợp tránh vật cản `Holonomic DWB / Nav2-DWB / Inflated A*`**, triển khai đồng bộ từ **Mô phỏng Gazebo Harmonic** đến **Phần cứng thực tế** (`Raspberry Pi 5` + `ESP32` + `4× BTS7960` + `LiDAR LDobot LD14` + `IMU MPU6050` + `Camera RGB-D Orbbec Astra Pro` đặt ngửa thuận chiều **không lật `180°`**, **phương song song mặt đất `0°`** trên cột sau `2×2×30 cm`).

---

## ✨ Tính năng nổi bật

* **Mô hình 3D URDF 2 Tầng Không Tay Máy Chuẩn Số Đo Thực Tế (`robot_core.xacro`):**
  * **Tầng 1:** `30 × 24 × 2 cm` (`z: 8.0 → 10.0 cm`) · **4 trụ chống:** cao `8.0 cm` · **Tầng 2:** `20 × 24 × 3.0 cm` (`z: 18.0 → 21.0 cm`, lùi sát đuôi xe `x: -15.0 → +5.0 cm`, đặt LiDAR `LD14` tại `x = -1.0 cm`).
  * **Cụm Camera cột sau (thuận chiều `0°`):** Cột vuông `2.0 × 2.0 × 30.0 cm` ốp sát mặt sau Tầng 2 (`x: -17.0 → -15.0 cm`, `z: 18.0 → 48.0 cm`), đế chữ nhật `6.0 × 5.5 × 1.4 cm` (`z: 48.0 → 49.4 cm`) và thân **Orbbec Astra Pro (`16.5 × 4.0 × 3.0 cm`)** đặt ngửa thuận chiều (`flip_camera_180 = false`), **song song mặt đất (`pitch = 0.0°`)** với tâm quang học RGB tại `(x = -0.113 m, y = +0.0125 m, z = 0.511 m)` trong `base_link`; đi kèm bộ lọc che phản xạ cột sau (`lidar_scan_filter.py`).
* **Thị giác AI `YOLO11n` (`70/15/15`) & Lọc 4 Tầng Chống Nhận Nhầm Vật Cùng Màu (`astra_yolo_object_tracker.py`):**
  * Mô hình tự huấn luyện **`custom_objects.onnx` (`YOLO11n`, chia tách cố định chống rò rỉ dữ liệu `70% Train / 15% Val / 15% Test`, `mAP@0.5 = 96.73%`, `Precision = 96.29%`, `Recall = 95.47%`)** cho 4 lớp hộp màu (`hop_do`, `hop_vang`, `hop_xanh_la`, `hop_xanh_bien`), tối ưu luồng suy luận `onnx_threads=2` và hàng đợi khung hình mới nhất `KEEP_LAST (depth=1)` kết hợp tự nâng sáng phần cứng UVC (`Gamma = 155`).
  * **4 lớp lọc triệt tiêu báo giả trên đồ vật nền cùng màu ở góc nhìn ngang `0°`:** (1) Tắt quét contour màu thô toàn khung (`enable_hsv_fallback:=false`, `conf_thresh:=0.56`); (2) Bắt buộc kiểm chứng chéo sắc độ lõi `55%` (`RGB dominance + HSV`, bao gồm hộp đỏ bóng râm / lóa sáng); (3) Lọc tỷ lệ cạnh khối hộp `0.45 <= w/h <= 2.25`; (4) **Lọc kích thước vật lý 3D thực (`max_box_size_m:=0.24 m`)** từ kênh Depth `16-bit` để loại bỏ ghế, áo, balo, mảng tường cùng màu.
* **Khóa An Toàn 2 Bước & Thanh Nút Bấm `START / STOP / BỎ KHÓA` Trực Tiếp Trên HUD:**
  * Mở ngay cửa sổ HUD sau `0.1 giây` (hiển thị bảng trạng thái chờ kết nối ngay cả khi Pi 5 chưa phát ảnh, tương thích cả Wayland & X11).
  * **Mặc định xe đứng im hoàn toàn (`XE: DUNG`):** Khi có hộp xuất hiện, HUD chỉ vẽ khung nhận diện và cự ly. Chỉ khi người dùng **(1) Click chuột trái khóa hộp (`LOCKED`)** và **(2) Ấn nút `START CHAY [Space]`** dưới đáy HUD thì xe mới di chuyển; ấn **`STOP DUNG [Space]`** hoặc **`BO KHOA [U]`** xe phanh dừng ngay lập tức.
* **Điều Khiển Động Cơ Stribeck/Breakaway 40 Hz & Bám Quỹ Đạo 3-DOF DWB:**
  * **Firmware ESP32 (`esp32_mecanum_firmware/src/main.cpp`):** Chuẩn hóa thứ tự bánh sau (`IDX_RL = 2`, `IDX_RR = 3`), nâng cấp lên **PID + Feedforward bù ma sát Stribeck + Derivative-on-Measurement + Anti-Windup** (`Kp=220, Ki=680, Kd=4.5, Kf=280, Stic=28, Boost=18`), xung đề-pa `25 ms` đầu tiên (`kick_v = 0.065 m/s`), phanh dứt điểm không trôi quán tính và **tự động ngắt an toàn 16 kênh xung `PCA9685 (0x40)`** nếu tay máy vẫn cắm trên xe.
  * **3 chế độ điều khiển bám mục tiêu đa hướng 3 bậc tự do `(vx, vy, wz)`** (tích hợp `slew_limit_breakaway` vượt ma sát tĩnh khi khởi hành và khóa bao vận tốc từng bánh `<= 0.24 m/s`):
    * `controller_mode:=dwb` *(mặc định)*: **3-DOF Holonomic DWB (`HolonomicDWBController`)** + **Pure-Pursuit Curvature & Lookahead ROI** + **Rolling-Grid Inflated A\*** + **Bộ nhớ Odometry 18s xuyên che khuất** + **Khiên an toàn LiDAR 360°**.
    * `controller_mode:=nav2_dwb`: Điều khiển qua Nav2 C++ `dwb_core::DWBLocalPlanner` (`config/nav2_params_dwb.yaml`).
    * `controller_mode:=astar_pid`: Bộ bám đường dẫn Inflated A\* + PID đa hướng nhẹ.
  * Tự động khám phá & lưu nhớ IP Raspberry Pi 5, cấu hình **26-port Unicast FastDDS** xuyên Wi-Fi / Hotspot (`_fastdds_unicast.py`) + stream **RGB JPEG (Gamma=155) + Depth 16-bit PNG không mất dữ liệu** (`pi5_astra_stream.launch.py`).

---

## 🛠️ 1. Cài đặt trên máy mới (Ubuntu 24.04 + ROS 2 Jazzy)

```bash
# 1. Cài đặt các gói ROS 2 Jazzy & thư viện chạy ONNX / OpenCV
sudo apt update
sudo apt install -y \
  ros-jazzy-desktop \
  ros-jazzy-xacro \
  ros-jazzy-joint-state-publisher-gui \
  ros-jazzy-ros-gz \
  ros-jazzy-gz-ros2-control \
  ros-jazzy-ros2-control \
  ros-jazzy-ros2-controllers \
  ros-jazzy-mecanum-drive-controller \
  ros-jazzy-twist-stamper \
  ros-jazzy-robot-localization \
  ros-jazzy-slam-toolbox \
  ros-jazzy-navigation2 \
  ros-jazzy-nav2-bringup \
  python3-opencv python3-numpy python3-yaml python3-pytest python3-pip python3-serial

pip3 install --user --break-system-packages onnxruntime

# 2. Clone kho mã nguồn & biên dịch gói chính mecanum_description
git clone https://github.com/htkt28/mecanum_sim_follow.git ~/mecanum_box_follower_ws
cd ~/mecanum_box_follower_ws
source /opt/ros/jazzy/setup.bash
rosdep install --from-paths src/mecanum_description --ignore-src -r -y
colcon build --packages-select mecanum_description
source install/setup.bash
```

*(Ghi chú: Trên Laptop nhận luồng ảnh từ xa qua Wi-Fi hoặc dùng Webcam/Gazebo chỉ cần biên dịch `--packages-select mecanum_description` như trên. Trên Raspberry Pi 5 cắm trực tiếp USB Astra Pro, chạy 1 lần `bash src/mecanum_description/scripts/setup_pi5_astra_depth.sh` để mở quyền udev cho kênh Depth `16-bit` `2bc5:0403`.)*

---

## 💻 Lưu ý Quan trọng nếu chạy trên Máy ảo VirtualBox

Nếu máy chạy Ubuntu 24.04 bên trong **Oracle VirtualBox** trên nền Windows, hãy thiết lập đúng 4 mục sau (code đã tích hợp sẵn `QT_QPA_PLATFORM=xcb` + `LIBGL_ALWAYS_SOFTWARE=1` và tự lọc bỏ card NAT `10.0.2.x`):

1. **Card mạng (`Settings -> Network -> Adapter 1`):** Đổi từ `NAT` sang **`Bridged Adapter`**, chọn đúng card Wi-Fi đang bắt chung mạng với Raspberry Pi 5 và đặt **`Promiscuous Mode: Allow All`**.
2. **CPU & RAM (`Settings -> System`):** Cấp tối thiểu `4 CPU` và `4–8 GB RAM` (node AI YOLO tự giới hạn `onnx_threads:=2` không gây nghẽn giao diện).
3. **Đồ họa (`Settings -> Display`):** Kéo `Video Memory` lên `128 MB`, chọn `VMSVGA` và **bỏ tích `Enable 3D Acceleration`**.
4. **Camera Orbbec Astra Pro:** Cắm trực tiếp vào cổng USB 3.0 của Raspberry Pi 5 và truyền nén qua Wi-Fi (`camera_mode:=remote_astra use_compressed:=true`).

---

## 🚀 2. Hướng dẫn Đồng bộ, Nạp Firmware & Khởi chạy các Chế độ

### A. Đồng bộ sang Raspberry Pi 5 & Nạp Firmware ESP32 chỉ bằng 1 lệnh
Khi Raspberry Pi 5 đã bật cùng mạng Wi-Fi và cắm sẵn cáp USB ESP32 + LiDAR trên Pi 5, chạy trên Laptop:
```bash
bash ~/mecanum_box_follower_ws/deploy_pi5_follower.sh
```
*(Kịch bản tự động biên dịch firmware ESP32 Stribeck 40 Hz, dò IP của Pi 5, `rsync` mã nguồn + mô hình `custom_objects.onnx`, chạy `colcon build` trên Pi 5, tự né cổng LiDAR LD14 và nạp thẳng firmware mới vào ESP32).*

### B. Xem mô hình 3D URDF (2 tầng không tay máy + cột sau 30 cm + cam ngang 0°) trên RViz2
```bash
source /opt/ros/jazzy/setup.bash
source ~/mecanum_box_follower_ws/install/setup.bash
ros2 launch mecanum_description display.launch.py
```

### C. Chạy Mô phỏng Vật lý Gazebo Harmonic + SLAM / Nav2 / Bám 4 Hộp Màu Ảo
* **Terminal 1 — Mở thế giới vật cản Gazebo Harmonic (4 hộp màu + RGB-D + LiDAR + EKF):**
  ```bash
  source /opt/ros/jazzy/setup.bash
  source ~/mecanum_box_follower_ws/install/setup.bash
  ros2 launch mecanum_description gazebo.launch.py
  # (Thêm headless:=true nếu chạy trên máy cấu hình thấp để tăng gấp đôi FPS)
  ```
* **Terminal 2 (Lựa chọn 1) — Chạy SLAM + Tự hành đa hướng Nav2 DWB Omni trên RViz2:**
  ```bash
  source /opt/ros/jazzy/setup.bash
  source ~/mecanum_box_follower_ws/install/setup.bash
  ros2 launch mecanum_description navigation.launch.py use_sim_time:=true slam:=true
  ```
* **Terminal 2 (Lựa chọn 2) — Chạy AI YOLO11n + 3-DOF Holonomic DWB bám hộp màu trên Gazebo:**
  ```bash
  source /opt/ros/jazzy/setup.bash
  source ~/mecanum_box_follower_ws/install/setup.bash
  ros2 launch mecanum_description custom_object_follower.launch.py \
    camera_mode:=gazebo use_sim_time:=true enable_follower:=true controller_mode:=dwb
  ```

### D. Test nhanh AI Nhận diện Hộp Màu & Nút HUD bằng Webcam Laptop
```bash
source /opt/ros/jazzy/setup.bash
source ~/mecanum_box_follower_ws/install/setup.bash
ros2 launch mecanum_description custom_object_follower.launch.py \
  camera_mode:=webcam enable_follower:=false
```

### E. Chạy Robot Thực Tế (`Raspberry Pi 5` + `Laptop` cùng mạng Wi-Fi / Hotspot)
Đặt chung `export ROS_DOMAIN_ID=10` trên cả Pi 5 và Laptop (hệ thống tự động dò & lưu nhớ IP Pi 5, mở kênh Unicast FastDDS 26 cổng):

* **Trên Raspberry Pi 5 (Terminal 1 — Phần cứng ESP32 + EKF + LiDAR LD14):**
  ```bash
  export ROS_DOMAIN_ID=10
  source /opt/ros/jazzy/setup.bash
  source ~/mecanum_box_follower_ws/install/setup.bash
  ros2 launch mecanum_description real_robot.launch.py
  ```
* **Trên Raspberry Pi 5 (Terminal 2 — Stream RGB nén JPEG Gamma=155 + Depth 16-bit PNG):**
  ```bash
  export ROS_DOMAIN_ID=10
  source /opt/ros/jazzy/setup.bash
  source ~/mecanum_box_follower_ws/install/setup.bash
  ros2 launch mecanum_description pi5_astra_stream.launch.py
  ```
* **Trên Laptop (Cửa sổ HUD `START/STOP` + AI YOLO11n + Điều khiển 3-DOF DWB né vật cản):**
  ```bash
  export ROS_DOMAIN_ID=10
  source /opt/ros/jazzy/setup.bash
  source ~/mecanum_box_follower_ws/install/setup.bash
  ros2 launch mecanum_description custom_object_follower.launch.py \
    camera_mode:=remote_astra use_compressed:=true enable_follower:=true controller_mode:=dwb
  ```
  *(Có thể đổi `controller_mode:=nav2_dwb launch_nav2_dwb:=true` để chạy qua Nav2 C++ DWB Local Planner, hoặc thêm `require_start_button:=false auto_lock_box:=true` nếu muốn xe tự chạy không cần bấm nút `START`).*

### 🎮 Bảng Nút Bấm Trực Quan & Phím Tắt Trên Cửa Sổ HUD (`Option 2`)

| Thao tác trên HUD | Tác dụng điều khiển an toàn |
| :--- | :--- |
| **Click chuột trái vào hộp màu** | **Khóa mục tiêu (`LOCKED`)** (hiện 4 ngoặc góc trắng; **xe vẫn đứng im** chờ ấn `START`) |
| **Nút `[ START CHAY ]` / `[ STOP DUNG ]`** *(hoặc `Space` / `S`)* | **Cho phép xe bắt đầu bám** theo hộp đã khóa (`XE: CHAY`) / **Phanh dừng xe ngay lập tức** (`XE: DUNG`) |
| **Nút `[ BO KHOA [U] ]`** *(hoặc Chuột phải / phím `U`)* | Hủy khóa hộp hiện tại và phanh dừng xe ngay lập tức về `0 m/s` |
| **Nút `[ MAU: ... [F] ]`** *(hoặc phím `F`)* | Lọc màu hộp mục tiêu: `ANY` → `DO` → `VANG` → `XANH_LA` → `XANH_DUONG` → `TRANG` |
| **Phím `A` / Phím `M`** | Bật / Tắt chế độ tự chọn hộp gần nhất (`AutoBox`) / hộp đang di chuyển (`AutoMotion`) |
| **Phím `Q` hoặc `ESC`** | Hủy khóa an toàn và thoát giao diện HUD |

---

## 🧪 3. Chạy Bộ Kiểm Thử Tự Động (`38/38` Unit & ROS 2 Integration Tests + Flake8)
```bash
cd ~/mecanum_box_follower_ws
source /opt/ros/jazzy/setup.bash
source install/setup.bash
ament_flake8 src/mecanum_description/scripts src/mecanum_description/launch src/mecanum_description/test
ROS_DOMAIN_ID=94 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST pytest src/mecanum_description/test/ -v
```

---

## 📖 Tài liệu Chi tiết
* **[`BAO_CAO_QUY_TRINH_VA_THUAT_TOAN_MECANUM.txt`](./BAO_CAO_QUY_TRINH_VA_THUAT_TOAN_MECANUM.txt)** — Cơ sở toán học điều khiển Mecanum, PID Stribeck/Breakaway, EKF, ZUPT IMU, SLAM, Inflated A\* & 3-DOF DWB.
* **[`TAI_LIEU_HUAN_LUYEN_MO_HINH_AI_YOLO.md`](./TAI_LIEU_HUAN_LUYEN_MO_HINH_AI_YOLO.md)** — Quy trình thu thập dữ liệu, chia tập `70/15/15` chống rò rỉ, lọc 3D chống báo giả và triển khai `YOLO11n`.
