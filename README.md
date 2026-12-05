# 🤖 Mecanum Autonomous Mobile Robot & AI Colored-Box Follower — ROS 2 Jazzy

[![ROS 2 Distro](https://img.shields.io/badge/ROS_2-Jazzy_Jalisco-blue.svg)](https://docs.ros.org/en/jazzy/)
[![Simulator](https://img.shields.io/badge/Gazebo-Harmonic_(gz--sim8)-orange.svg)](https://gazebosim.org/)
[![Hardware](https://img.shields.io/badge/Hardware-Raspberry_Pi_5_%2B_ESP32_%2B_Astra_Pro-crimson.svg)](https://www.raspberrypi.com/)
[![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](https://opensource.org/licenses/Apache-2.0)

Dự án **Robot tự hành đa hướng 4 bánh Mecanum (2 tầng không tay máy) ứng dụng Thị giác AI (`YOLO11n`) nhận diện & bám theo khối hộp màu kết hợp tránh vật cản `Holonomic DWB / Nav2-DWB / Inflated A*`**, triển khai đồng bộ từ **Mô phỏng Gazebo Harmonic** đến **Phần cứng thực tế** (`Raspberry Pi 5` + `ESP32` + `4× BTS7960` + `LiDAR LDobot LD14` + `IMU MPU6050` + `Camera RGB-D Orbbec Astra Pro` đặt xuôi chiều, **phương song song mặt đất `0°`** trên cột sau `2×2×30 cm`).

---

## ✨ Tính năng nổi bật

* **Mô hình 3D URDF 2 Tầng Không Tay Máy Chuẩn Số Đo Thực Tế (`robot_core.xacro`):**
  * **Tầng 1:** `30 × 24 × 2 cm` (`z: 8.0 → 10.0 cm`) · **4 trụ chống:** cao `8.0 cm` · **Tầng 2:** `20 × 24 × 3.0 cm` (`z: 18.0 → 21.0 cm`, lùi sát đuôi xe `x: -15.0 → +5.0 cm`, đặt LiDAR `LD14` tại `x = -1.0 cm`).
  * **Cụm Camera cột sau:** Cột vuông `2.0 × 2.0 × 30.0 cm` ốp sát mặt sau Tầng 2 (`x: -17.0 → -15.0 cm`, `z: 18.0 → 48.0 cm`), đế chữ nhật `6.0 × 5.5 × 1.4 cm` (`z: 48.0 → 49.4 cm`) và thân **Orbbec Astra Pro (`16.5 × 4.0 × 3.0 cm`)** đặt ngửa xuôi chiều **song song mặt đất (`pitch = 0.0°`)** với tâm quang học RGB tại `(x = -0.113 m, y = +0.0125 m, z = 0.511 m)` trong `base_link`; đi kèm bộ lọc che phản xạ cột sau (`±12°`, `r < 0.24 m`) trong `lidar_scan_filter.py`.
* **Nhận diện & Bám theo Khối Hộp Màu bằng AI (`custom_object_follower.launch.py`):**
  * Kèm sẵn mô hình tự huấn luyện **`custom_objects.onnx` (`YOLO11n`, `mAP@0.5 = 99.29%`)** kết hợp bộ lọc **độ chênh trội kênh màu RGB + HSV chống ngược sáng** nhận diện nhạy cả 4 loại hộp màu (`hop_do`, `hop_vang`, `hop_xanh_la`, `hop_xanh_bien`) ngay cả trong ánh sáng phòng học dịu hoặc nền tường trắng ngược sáng; tự động giới hạn vùng bắt mục tiêu gần (`0.18 m – 1.60 m`, `target_dist = 0.55 m` ~ cách đầu xe `28 cm`).
  * Tương tác trực tiếp trên cửa sổ HUD: **Click chuột khóa mục tiêu (`Click-Lock`)**, **tự bắt hộp gần nhất (`A`)**, **tự động bắt hộp chuyển động (`M`)**, lọc theo màu (`F`), mở khóa (`U`), thoát (`Q`/`ESC`).
  * **3 chế độ điều khiển bám mục tiêu đa hướng 3 bậc tự do `(vx, vy, wz)`** (kẹp trần vận tốc từng bánh `<= 0.24 m/s` chống trượt con lăn Mecanum 45°):
    * `controller_mode:=dwb` *(mặc định)*: Bộ điều khiển **3-DOF Holonomic Dynamic Window (`HolonomicDWBController`)** kết hợp dẫn đường **Rolling-Grid Inflated A\***, **Gaze-Lock**, **Bộ nhớ Odometry 18s xuyên che khuất** và **Khiên an toàn LiDAR 360°**.
    * `controller_mode:=nav2_dwb`: Cầu nối Action `NavigateToPose` điều khiển trực tiếp qua Nav2 C++ `dwb_core::DWBLocalPlanner` (`config/nav2_params_dwb.yaml`).
    * `controller_mode:=astar_pid`: Bộ bám đường dẫn Inflated A\* + PID đa hướng nhẹ.
  * Tự động khám phá IP Raspberry Pi 5 & cấu hình **26-port Unicast FastDDS** xuyên Wi-Fi / Hotspot điện thoại (`_fastdds_unicast.py`) + stream **RGB JPEG + Depth 16-bit PNG không mất dữ liệu** (`pi5_astra_stream.launch.py`).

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
  python3-opencv python3-numpy python3-yaml python3-pytest python3-pip

pip3 install --user --break-system-packages onnxruntime

# 2. Clone kho mã nguồn & biên dịch gói chính mecanum_description
git clone https://github.com/htkt28/mecanum_sim_follow.git ~/mecanum_sim_follow
cd ~/mecanum_sim_follow
source /opt/ros/jazzy/setup.bash
rosdep install --from-paths src/mecanum_description --ignore-src -r -y
colcon build --packages-select mecanum_description
source install/setup.bash
```

*(Ghi chú: Trên Laptop nhận luồng ảnh từ xa qua Wi-Fi hoặc dùng Webcam/Gazebo chỉ cần biên dịch `--packages-select mecanum_description` như trên. Trên Raspberry Pi 5 cắm trực tiếp USB Astra Pro mới cần biên dịch thêm gói driver `src/ros2_astra_camera`.)*

---

## 💻 Lưu ý Quan trọng nếu chạy trên Máy ảo VirtualBox

Nếu máy bạn chạy Ubuntu 24.04 bên trong **Oracle VirtualBox** trên nền Windows, hãy thiết lập đúng 4 mục sau trước khi bật máy ảo (code dự án đã tích hợp sẵn bộ tự động chống sập đồ họa `QT_QPA_PLATFORM=xcb` + `LIBGL_ALWAYS_SOFTWARE=1` và tự lọc bỏ card NAT `10.0.2.x` khi phát hiện VirtualBox):

1. **Card mạng (`Settings -> Network -> Adapter 1`) — BẮT BUỘC khi nối với Raspberry Pi 5:**
   * Đổi `Attached to` từ `NAT` sang **`Bridged Adapter` (Card mạng Bắc cầu)**.
   * Mục `Name`: chọn đúng **Card Wi-Fi** của máy Windows đang bắt chung mạng Wi-Fi / Hotspot với Raspberry Pi 5.
   * Mở rộng `Advanced` -> đặt **`Promiscuous Mode: Allow All` (`Cho phép tất cả`)**.
   * *Kiểm tra trong Ubuntu:* gõ `hostname -I` phải thấy dải IP cùng lớp với Pi 5 (ví dụ `192.168.x.x`), không phải `10.0.2.15`. Nếu mạng Wi-Fi trên Windows chặn quét tự động, có thể truyền thẳng IP của Pi 5 vào lệnh launch: `pi_ip:=192.168.x.x` (đồng thời chuyển mạng Wi-Fi trên Windows sang **Private Network** để Windows Firewall không chặn gói UDP của ROS 2).
2. **CPU & RAM (`Settings -> System`):**
   * Cấp tối thiểu **`4 CPU`** (hoặc ít nhất `2–3 CPU`) và **`4 GB – 8 GB RAM`** (node AI YOLO đã tự động giới hạn số luồng ONNX theo số nhân máy ảo để không gây đơ giao diện).
3. **Đồ họa (`Settings -> Display`):**
   * Kéo `Video Memory` lên kịch trần **`128 MB`**, chọn `VMSVGA` và **BỎ TÍCH `Enable 3D Acceleration`** (trình điều khiển 3D ảo của VirtualBox rất dễ làm sập RViz2/Gazebo; phần mềm đã tự bật kết xuất `llvmpipe` an toàn khi chạy trong VirtualBox).
4. **Webcam / Cổng USB (`Devices -> Webcams`):**
   * Nếu muốn test bằng Webcam Laptop: cài **VirtualBox Extension Pack** trên Windows, bật máy ảo lên rồi nhìn thanh menu của cửa sổ VirtualBox chọn **`Devices -> Webcams -> tích vào Webcam của máy`**, sau đó chạy `camera_mode:=webcam`.
   * Với **Camera Orbbec Astra Pro**: **nên cắm trực tiếp vào cổng USB 3.0 của Raspberry Pi 5** rồi truyền nén qua Wi-Fi (`camera_mode:=remote_astra use_compressed:=true`), **không nên** passthrough USB Astra Pro xuyên qua VirtualBox vì bộ chia USB ảo dễ làm rớt băng thông ảnh Depth.

---

## 🚀 2. Hướng dẫn Khởi chạy các Chế độ

### A. Xem mô hình 3D URDF (2 tầng không tay máy + cột sau 30 cm + cam ngang 0°) trên RViz2
```bash
source /opt/ros/jazzy/setup.bash
source ~/mecanum_sim_follow/install/setup.bash
ros2 launch mecanum_description display.launch.py
```

### B. Chạy Mô phỏng Vật lý Gazebo Harmonic + SLAM / Nav2
* **Terminal 1 — Mở thế giới vật cản Gazebo Harmonic + EKF + Mecanum Controller:**
  ```bash
  source /opt/ros/jazzy/setup.bash
  source ~/mecanum_sim_follow/install/setup.bash
  ros2 launch mecanum_description gazebo.launch.py
  ```
* **Terminal 2 — Chạy SLAM + Tự hành đa hướng Nav2 DWB Omni (mặc định `nav2_params_dwb.yaml`) trên RViz2:**
  ```bash
  source /opt/ros/jazzy/setup.bash
  source ~/mecanum_sim_follow/install/setup.bash
  ros2 launch mecanum_description navigation.launch.py use_sim_time:=true slam:=true
  ```

### C. Chạy AI Nhận diện & Bám 4 Hộp Màu ngay trong Mô phỏng Gazebo Harmonic (Không cần phần cứng)
* **Terminal 1 — Mở Gazebo Harmonic (4 khối hộp màu đặt sẵn trước mũi xe + RGB-D + LiDAR + EKF):**
  ```bash
  source /opt/ros/jazzy/setup.bash
  source ~/mecanum_sim_follow/install/setup.bash
  ros2 launch mecanum_description gazebo.launch.py
  # (Mẹo trên máy ảo VirtualBox: thêm headless:=true để tắt cửa sổ 3D Gazebo giúp tăng gấp đôi FPS!)
  ```
* **Terminal 2 — Chạy AI YOLO11n + 3-DOF Holonomic DWB bám hộp màu trực tiếp trên Gazebo:**
  ```bash
  source /opt/ros/jazzy/setup.bash
  source ~/mecanum_sim_follow/install/setup.bash
  ros2 launch mecanum_description custom_object_follower.launch.py \
    camera_mode:=gazebo use_sim_time:=true enable_follower:=true controller_mode:=dwb
  ```

### D. Test nhanh AI Nhận diện Hộp Màu bằng Webcam Laptop (không cần phần cứng Robot)
```bash
source /opt/ros/jazzy/setup.bash
source ~/mecanum_sim_follow/install/setup.bash
ros2 launch mecanum_description custom_object_follower.launch.py \
  camera_mode:=webcam enable_follower:=false
```

### E. Chạy Robot Thực Tế (`Raspberry Pi 5` + `Laptop` cùng mạng Wi-Fi / Hotspot)
Đặt chung `export ROS_DOMAIN_ID=10` trên cả Pi 5 và Laptop (hệ thống tự động dò IP và mở kênh Unicast FastDDS 26 cổng):

* **Trên Raspberry Pi 5 (Terminal 1 — Phần cứng ESP32 + EKF + LiDAR LD14):**
  ```bash
  export ROS_DOMAIN_ID=10
  source /opt/ros/jazzy/setup.bash
  source ~/mecanum_box_follower_ws/install/setup.bash
  ros2 launch mecanum_description real_robot.launch.py
  ```
* **Trên Raspberry Pi 5 (Terminal 2 — Stream RGB nén JPEG + Depth 16-bit PNG):**
  ```bash
  export ROS_DOMAIN_ID=10
  source /opt/ros/jazzy/setup.bash
  source ~/mecanum_box_follower_ws/install/setup.bash
  ros2 launch mecanum_description pi5_astra_stream.launch.py
  ```
* **Trên Laptop (Nhận diện AI YOLO11n + Điều khiển 3-DOF DWB bám hộp màu & né vật cản):**
  ```bash
  export ROS_DOMAIN_ID=10
  source /opt/ros/jazzy/setup.bash
  source ~/mecanum_sim_follow/install/setup.bash
  ros2 launch mecanum_description custom_object_follower.launch.py \
    camera_mode:=remote_astra use_compressed:=true enable_follower:=true controller_mode:=dwb
  ```
  *(Có thể đổi `controller_mode:=nav2_dwb launch_nav2_dwb:=true` để chạy qua Nav2 DWB Local Planner, hoặc `controller_mode:=astar_pid`.)*

---

## 🧪 3. Chạy Bộ Kiểm Thử Tự Động (`33/33` Unit & ROS 2 Integration Tests)
```bash
cd ~/mecanum_sim_follow
source /opt/ros/jazzy/setup.bash
source install/setup.bash
ROS_DOMAIN_ID=94 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST pytest src/mecanum_description/test/ -v
```

---

## 📖 Tài liệu Chi tiết
* **[`BAO_CAO_QUY_TRINH_VA_THUAT_TOAN_MECANUM.txt`](./BAO_CAO_QUY_TRINH_VA_THUAT_TOAN_MECANUM.txt)** — Cơ sở toán học điều khiển Mecanum, EKF, ZUPT IMU, SLAM & Nav2.
* **[`TAI_LIEU_HUAN_LUYEN_MO_HINH_AI_YOLO.md`](./TAI_LIEU_HUAN_LUYEN_MO_HINH_AI_YOLO.md)** — Quy trình thu thập dữ liệu, gán nhãn và huấn luyện mô hình `YOLO11n` nhận diện hộp màu.
