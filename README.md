# 🤖 Mecanum Autonomous Mobile Robot & AI Colored-Box Follower — ROS 2 Jazzy

[![ROS 2 Distro](https://img.shields.io/badge/ROS_2-Jazzy_Jalisco-blue.svg)](https://docs.ros.org/en/jazzy/)
[![Simulator](https://img.shields.io/badge/Gazebo-Harmonic_(gz--sim8)-orange.svg)](https://gazebosim.org/)
[![Hardware](https://img.shields.io/badge/Hardware-Raspberry_Pi_5_%2B_ESP32_%2B_Astra_Pro-crimson.svg)](https://www.raspberrypi.com/)
[![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](https://opensource.org/licenses/Apache-2.0)

Dự án **Robot tự hành đa hướng 4 bánh Mecanum ứng dụng Thị giác AI (`YOLO11n`) nhận diện & bám theo khối hộp màu kết hợp SLAM/Nav2**, triển khai đồng bộ từ **Mô phỏng Gazebo Harmonic** đến **Phần cứng thực tế** (`Raspberry Pi 5` + `ESP32` + `4× BTS7960` + `LiDAR LDobot LD14` + `IMU MPU6050` + `Camera RGB-D Orbbec Astra Pro` gá trên mép trước Tầng 2).

---

## ✨ Tính năng nổi bật

* **Mô hình 3D URDF 2 Tầng Chuẩn Thực Tế (`robot_core.xacro`):**
  * **Tầng 1:** `30 × 24 × 2 cm` · **Tầng 2:** `20 × 24 × 2 cm` đặt lùi sát đuôi xe.
  * **Camera RGB-D Orbbec Astra Pro (`17 × 3 × 4 cm`):** Gá chính giữa tâm mặt cạnh trước `2 × 24 cm` của Tầng 2 (mép trên chỉ nhô `+5 mm`, nằm thấp dưới mặt phẳng tia laser của **LiDAR LD14** `~2.5 cm`, bảo toàn **100% tầm quét 360°**).
* **Nhận diện & Bám theo Khối Hộp Màu bằng AI (`custom_object_follower.launch.py`):**
  * Mô hình tự huấn luyện **`custom_objects.onnx` (`YOLO11n`, `mAP@0.5 = 99.29%`)** nhận diện 4 loại hộp màu (`hop_do`, `hop_vang`, `hop_xanh_la`, `hop_xanh_bien`) kết hợp phân tích đặc trưng không gian HSV 64 chiều.
  * Hỗ trợ **Click chuột khóa mục tiêu (`Click-Lock`)**, **tự động bắt hộp chuyển động (`AutoMotion`)** và lọc theo màu sắc (`F`).
  * Điều khiển bám mục tiêu đa hướng 3 bậc tự do `(vx, vy, wz)` kèm **Khiên an toàn LiDAR 360°** chống va chạm.
* **Firmware ESP32 Thời gian thực (`40 Hz`) + Khử trôi IMU ZUPT + EKF + SLAM/Nav2 MPPI Omni.**

---

## 🚀 Hướng dẫn Khởi chạy Nhanh

### 1. Xem mô hình 3D URDF trên RViz2
```bash
cd ~/mecanum_box_follower_ws
colcon build --packages-select mecanum_description
source install/setup.bash
ros2 launch mecanum_description display.launch.py
```

### 2. Chạy Phần cứng thực & Bám Hộp Màu AI (`Pi 5` + `Laptop`)
* **Trên Raspberry Pi 5:**
  ```bash
  source ~/mecanum_box_follower_ws/install/setup.bash
  ros2 launch mecanum_description real_robot.launch.py
  ```
* **Trên Laptop (Nhận diện AI YOLO11n + Điều khiển bám hộp 3-DOF):**
  ```bash
  source ~/mecanum_box_follower_ws/install/setup.bash
  ros2 launch mecanum_description custom_object_follower.launch.py \
    camera_mode:=remote_astra use_compressed:=true enable_follower:=true
  ```

---

## 📖 Tài liệu Chi tiết
* **[`BAO_CAO_QUY_TRINH_VA_THUAT_TOAN_MECANUM.txt`](./BAO_CAO_QUY_TRINH_VA_THUAT_TOAN_MECANUM.txt)** — Cơ sở toán học điều khiển Mecanum, EKF, ZUPT IMU, SLAM & Nav2.
* **[`TAI_LIEU_HUAN_LUYEN_MO_HINH_AI_YOLO.md`](./TAI_LIEU_HUAN_LUYEN_MO_HINH_AI_YOLO.md)** — Quy trình thu thập dữ liệu, gán nhãn và huấn luyện mô hình `YOLO11n` nhận diện hộp màu.
