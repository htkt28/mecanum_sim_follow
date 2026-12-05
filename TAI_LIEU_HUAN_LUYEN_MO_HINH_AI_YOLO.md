# Tài Liệu Chi Tiết: Quy Trình Huấn Luyện & Triển Khai Mô Hình AI Thị Giác (`YOLO11n` + `RGB-D`) Trên Robot Đa Hướng Mecanum 2 Tầng

> [!IMPORTANT]
> Tài liệu này tổng hợp đầy đủ **cơ sở lý thuyết học sâu**, **cơ chế trích xuất đặc trưng `YOLO11n`**, **kết hợp kiểm chứng sắc độ `RGB/HSV` chống ngược sáng**, **chia tách dữ liệu theo khối thời gian chống rò rỉ (`Temporal-Block Split`)**, **phép chiếu 3D bù vùng mù Depth** và **điều khiển bám mục tiêu `Inflated A* + 3-DOF Holonomic DWB`** khớp 100% với mã nguồn trong workspace `~/mecanum_sim_follow`.

---

## 1. Tổng Quan Kiến Trúc Thị Giác AI & Bám Mục Tiêu Trên Hệ Thống Robot

Hệ thống kết hợp Camera chiều sâu **Orbbec Astra Pro RGB-D** (`640×480`, lắp ngửa xuôi chiều **song song mặt đất `0°`** trên cột sau `2×2×30 cm`) với điều khiển đa hướng 3 bậc tự do Mecanum nhằm giải quyết trọn vẹn bài toán **nhận diện, khóa mục tiêu và bám theo khối hộp 4 màu có tránh vật cản**:

| Thành phần | Thiết kế triển khai trong `~/mecanum_sim_follow` |
| :--- | :--- |
| **Đối tượng nhận diện** | 4 lớp khối hộp màu: `hop_do`, `hop_vang`, `hop_xanh_la`, `hop_xanh_bien` |
| **Mô hình suy luận chính** | **`YOLO11n` tự huấn luyện (`models/custom_objects.onnx`)** chạy Local 100% qua `ONNX Runtime` + bộ lọc bổ trợ **độ chênh trội kênh màu `RGB` & `HSV`** chống ngược sáng |
| **Đo lường không gian 3D** | Trung vị ROI kênh Depth `16-bit` từ Astra Pro kết hợp **tự hiệu chuẩn đường chéo Pinhole** bù vùng mù hồng ngoại gần (`< 0.60 m`) |
| **Cơ chế khóa mục tiêu** | Click chuột (`Click-Lock`), tự bắt hộp gần nhất (`Auto-Box`), tự bắt hộp di chuyển đã **bù chuyển động thân xe theo `Odom`** (`Motion-Lock`), tái nhận diện xuyên che khuất `25 s` |
| **Điều khiển bám & né cản** | Bộ nhớ mục tiêu `Odom 18 s` + **`Rolling-Grid Inflated A*`** + **`3-DOF Holonomic DWB` (`Box-SDF`)** / `Nav2-DWB` / `A*-PID` |
| **Các file thực thi chính** | `scripts/astra_yolo_object_tracker.py`, `scripts/astra_object_follower.py`, `launch/custom_object_follower.launch.py` |

```mermaid
flowchart LR
    subgraph TrainPhase["Giai doan 1: Huan luyen Offline Local (Chong Data Leakage)"]
        C1["Thu thap anh 640x480 (astra_dataset_collector.py)"] --> C2["Gan nhan va duyet khung (local_yolo_labeler.py)"]
        C2 --> C3["Chia khoi thoi gian + Transfer Learning YOLO11n (freeze=10)"]
        C3 --> C4["Xuat custom_objects.onnx (480x640)"]
    end

    subgraph RunPhase["Giai doan 2: Van hanh Thoi gian thuc tren Robot"]
        C4 --> R1["ONNX Runtime + Kiem chung mau RGB/HSV"]
        D1["Depth 16-bit PNG + Hieu chuan Pinhole"] --> R2["Toa do 3D (X, Y, Z) & Bu chuyen dong Odom"]
        R1 --> R2
        R2 --> R3["Khoa muc tieu (Click / AutoBox / Motion)"]
        R3 --> R4["Inflated A* + 3-DOF Holonomic DWB + Khien LiDAR 360"]
    end
```

---

## 2. Tiền Xử Lý Ảnh, Kiến Trúc `YOLO11n` & Hợp Nhất Sắc Độ `RGB/HSV`

### 2.1. Tiền xử lý ảnh đầu vào (`Image Preprocessing`)

1. **Giữ nguyên không gian 3 kênh màu `RGB` (không chuyển ảnh xám):**
   Phép chiếu sang ảnh đa cấp xám $I_{\text{gray}} = 0.299R + 0.587G + 0.114B$ làm suy biến hoàn toàn thông tin sắc độ (Hue) phân biệt giữa 4 khối hộp có cùng hình học lập phương (`hop_do`, `hop_vang`, `hop_xanh_la`, `hop_xanh_bien`). Do đó mạng bắt buộc nhận tensor 3 kênh `[1, 3, 480, 640]`.
2. **Co giãn đồng dạng (`Letterbox`) & Chuẩn hóa biên độ `[0, 1]`:**
   Ảnh thu thập từ Astra Pro và mô hình xuất `custom_objects.onnx` đều chuẩn hóa ở đúng độ phân giải gốc `640×480` (`[1, 3, 480, 640]`), khớp tỷ lệ `1:1` không tốn điểm ảnh đệm dư thừa, sau đó chuẩn hóa về số thực `float32`:
   $$\mathbf{X}_{\text{input}} = \frac{\mathbf{I}_{\text{RGB}}}{255.0} \in [0.0, 1.0]^{1 \times 3 \times 480 \times 640}$$

### 2.2. Giải phẫu 3 khối trích xuất đặc trưng bên trong `YOLO11n`

- **Khối 1 — `Backbone` (Tầng `0` – `10`):** Các nhân tích chập $3\times 3$, khối `C3k2`, `SPPF` và khối chú ý không gian **`C2PSA` (Spatial Attention)** chắt lọc từ biên cạnh, góc hộp, độ chênh kênh màu đến cấu trúc hình khối 3D của chiếc hộp, giúp triệt tiêu nhiễu nền (ổ cắm điện, mặt bàn, rèm cửa).
- **Khối 2 — `Neck` (Tầng `11` – `22`, `PAN-FPN`):** Trộn đặc trưng hai chiều tạo 3 bản đồ tỷ lệ `P3` (`60×80`), `P4` (`30×40`), `P5` (`15×20`).
- **Khối 3 — `Head` (Tầng `23`, `Anchor-Free Decoupled Head`):** Xuất tổng cộng $60\times80 + 30\times40 + 15\times20 = \mathbf{6.300}$ dự đoán gồm 4 tọa độ khung + 4 điểm tin cậy lớp màu (tensor `[1, 8, 6300]`), lọc qua **NMS**.

### 2.3. Kiểm chứng hai ngưỡng `YOLO11n` kết hợp Độ chênh trội kênh màu `RGB + HSV`

Trong thực tế phòng học thiếu sáng hoặc nền tường trắng ngược sáng, xác suất thô của mạng ONNX trên các khối hộp nhỏ ở xa hoặc sẫm màu (`hop_xanh_la`, `hop_xanh_bien`) có thể giảm xuống vùng `[0.18, 0.40)`. Node `astra_yolo_object_tracker.py` giải quyết bằng cơ chế hợp nhất 2 tầng:
1. **Kiểm chứng chéo vùng tin cậy thấp (`low_conf_thresh = 0.18` đến `conf_thresh = 0.40`):** Trích lõi `55%` bên trong khung bao để loại nền sàn, kiểm tra đồng thời dải `HSV` và **hiệu số chênh trội kênh màu `RGB`** (ví dụ xanh lá yêu cầu $G - \max(R, B) \ge 8$, xanh dương yêu cầu $B - R \ge 6$). Chỉ khi màu thực tế khớp với nhãn lớp dự đoán của YOLO thì khung mới được giữ lại.
2. **Nhánh bổ trợ `HSV + RGB Dominance Fallback`:** Bắt bổ sung các khối lập phương đặc chắc (`solidity >= 0.54`, tỷ lệ khung hợp lệ, loại bỏ vùng trần nhà `y < 130 px`) khi hộp bị ngược sáng gắt.

---

## 3. Lựa Chọn Siêu Tham Số & Chia Dữ Liệu Chống Rò Rỉ (`Anti-Data-Leakage`)

### 3.1. Siêu tham số huấn luyện khuyến nghị trên CPU/GPU Laptop
- **`Batch Size` (`--batch 8`):** Cân bằng tốt giữa độ ổn định của `BatchNorm` và dung lượng bộ nhớ đệm trên Laptop, cập nhật trọng số đều đặn mỗi vòng.
- **`Epochs` (`--epochs 50`) & Học chuyển giao (`--freeze 10`):** Đóng băng 10 tầng đầu của `Backbone` đã học trên MS COCO, chỉ tinh chỉnh `C2PSA + Neck + Head` với hàm mất mát tổ hợp $\mathcal{L}_{\text{total}} = 7.5\mathcal{L}_{\text{CIoU}} + 0.5\mathcal{L}_{\text{BCE}} + 1.5\mathcal{L}_{\text{DFL}}$, giúp hội tụ nhanh gấp ~`2.5 lần` trên CPU và chống học vẹt.

### 3.2. Chia tách Khối Thời Gian Phân Tầng (`stratified_temporal_split`)
Khi thu thập tự động mỗi `0.45 s`, hai khung hình kế tiếp nhau gần như trùng hệt nhau. Nếu trộn ngẫu nhiên từng ảnh đơn lẻ rồi chia `85% Train / 15% Val`, các cặp ảnh sát nhau sẽ lọt vào cả hai tập gây **rò rỉ dữ liệu theo thời gian (*Temporal Data Leakage*)** làm chỉ số `mAP` cao ảo.

Trong `scripts/train_custom_yolo.py`, hàm `stratified_temporal_split()` khắc phục triệt để bằng cách:
1. Gom nhóm ảnh theo từng lớp màu (`hop_do`, `hop_vang`, `hop_xanh_la`, `hop_xanh_bien`, `hon_hop`) theo đúng trình tự thời gian chụp.
2. Chia chuỗi ảnh thành **các khối thời gian liên tục (`block_size = 10` khung hình)** rồi mới phân bổ khối sang `Train`, `Val` và tùy chọn tập kiểm thử độc lập `Test` (`--test-ratio 0.10`), đảm bảo đủ mặt cả 4 màu ở mọi tập và hạn chế rò rỉ khung hình kề nhau.

---

## 4. Quy Trình Thực Hành Huấn Luyện Local 100%

### Bước 1: Thu thập bộ dữ liệu chuẩn (`70%` đơn vật thể – `20%` đa vật thể – `10%` nền âm chống nhiễu)
```bash
source ~/mecanum_sim_follow/install/setup.bash
ros2 launch mecanum_description collect_dataset.launch.py target_per_class:=200
```
*(Phím `1..4`: chọn 4 màu hộp; phím `5`: ảnh `hon_hop` / nền âm; phím `A`: bật chụp tự động; phím `Space`: chụp lẻ; phím `P`: bật/tắt gợi ý khung nháp `AutoLabel`.)*

### Bước 2: Duyệt & chỉnh sửa nhãn bằng công cụ Local (`local_yolo_labeler.py`)
```bash
source ~/mecanum_sim_follow/install/setup.bash
ros2 run mecanum_description local_yolo_labeler.py
```
- `1..4`: chọn nhãn cọ vẽ | **Kéo chuột trái**: vẽ khung | **Click chuột phải**: xóa khung.
- `X`: xóa sạch khung và lưu file `.txt` rỗng `0 byte` cho **ảnh nền âm (`Hard Negative`)** giúp giảm báo giả (`False Positives`).
- `U`: nhảy tới ảnh tiếp theo chưa có nhãn | `A / D`: lùi / tiến ảnh | `Q`: lưu và thoát.

### Bước 3: Huấn luyện & Xuất mô hình `custom_objects.onnx`
```bash
# Huấn luyện mới (kèm tách 10% tập Test độc lập để báo cáo chỉ số khách quan)
python3 ~/mecanum_sim_follow/src/mecanum_description/scripts/train_custom_yolo.py \
  --epochs 50 --batch 8 --test-ratio 0.10

# Hoặc huấn luyện bồi đắp khi chụp bổ sung ở phòng/ánh sáng mới (chống quên thảm khốc)
python3 ~/mecanum_sim_follow/src/mecanum_description/scripts/train_custom_yolo.py \
  --model ~/mecanum_sim_follow/custom_yolo_dataset/runs/mecanum_4colors/weights/best.pt \
  --epochs 30 --batch 8
```
Script tự động cập nhật `custom_objects.onnx` và `custom_classes.txt` vào cả `src/mecanum_description/models/` lẫn `install/`.

---

## 5. Phép Chiếu 3D Bù Vùng Mù Depth, Khóa Mục Tiêu Bù Odom & Điều Khiển 3-DOF DWB

1. **Phép chiếu Pinhole 3D & Bù vùng mù hồng ngoại (`estimate_object_depth_m`):**
   Từ tâm khung $(c_u, c_v)$ và chiều sâu trung vị $Z$ (hoặc chiều sâu nội suy Pinhole đã tự hiệu chuẩn đường chéo vật lý $Z_{\text{mono}} = D_{\text{cal}} f_x / d_{\text{px}}$ khi hộp vào sát `< 0.60 m`):
   $$X_{\text{opt}} = \frac{(c_u - c_x) Z}{f_x}, \quad Y_{\text{opt}} = \frac{(c_v - c_y) Z}{f_y}$$
2. **Bù chuyển động thân xe theo `Odom` cho `Auto-Motion Lock` (`ObjectTrack3D.update`):**
   Tọa độ hộp được ánh xạ từ camera cột sau `(-0.113 m, +0.0125 m, pitch = 0°)` sang hệ tọa độ thế giới `odom` trước khi tính đạo hàm vận tốc. Nhờ đó, khi robot đang di chuyển hoặc xoay đầu, các hộp đứng yên trên sàn có vận tốc thế giới $\approx 0\text{ m/s}$ và không bị khóa nhầm; chỉ hộp thực sự dịch chuyển ($|\mathbf{v}_{\text{world}}| \ge 0.065\text{ m/s}$) mới kích hoạt `MOTION-LOCK`.
3. **Quy hoạch `Rolling-Grid Inflated A*` + Điều khiển `3-DOF Holonomic DWB` (`astra_object_follower.py`):**
   - Lưu vết mục tiêu trong hệ `odom` tới `18 s` khi khuất sau chướng ngại vật, tự động chọn điểm dừng `standoff` (`target_dist = 0.55 m`, cách mũi xe ~`28 cm`) đảm bảo đường ngắm camera không bị che.
   - Lọc bỏ điểm phản xạ LiDAR của chính chiếc hộp mục tiêu (`r <= 0.19 m`), quy hoạch đường vòng qua vật cản bằng **Inflated A\*** và chấm điểm cửa sổ vận tốc 3 bậc tự do $(v_x, v_y, \omega_z)$ bằng **Exact Oriented Box-SDF DWB** kết hợp khóa hướng nhìn `Gaze-Lock` và khiên an toàn LiDAR 4 phía.

---

## 6. Sổ Tay Lệnh Khởi Chạy Nhanh

```bash
# 1. Test nhanh nhận diện AI bằng Webcam trên Laptop / Máy ảo
ros2 launch mecanum_description custom_object_follower.launch.py \
  camera_mode:=webcam enable_follower:=false

# 2. Chạy Robot Thực Tế (Raspberry Pi 5 + Laptop/Máy ảo chung mạng ROS_DOMAIN_ID=10)
#   - Trên Pi 5 (Terminal 1 - Phần cứng ESP32 + LiDAR LD14 + EKF):
export ROS_DOMAIN_ID=10
ros2 launch mecanum_description real_robot.launch.py
#   - Trên Pi 5 (Terminal 2 - Stream nén RGB JPEG + Depth 16-bit PNG):
export ROS_DOMAIN_ID=10
ros2 launch mecanum_description pi5_astra_stream.launch.py
#   - Trên Laptop / Máy ảo (AI YOLO11n + Điều khiển 3-DOF Holonomic DWB):
export ROS_DOMAIN_ID=10
ros2 launch mecanum_description custom_object_follower.launch.py \
  camera_mode:=remote_astra use_compressed:=true enable_follower:=true controller_mode:=dwb
```

---

## 7. Tài Liệu Tham Khảo Khoa Học & Kỹ Thuật (References)

1. Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016). *"You Only Look Once: Unified, Real-Time Object Detection."* IEEE CVPR, pp. 779–788.
2. Jocher, G., Qiu, J., & Chaurasia, A. (2024). *"Ultralytics YOLO11: Architecture, C3k2 & C2PSA Modules, and Edge Export."* Ultralytics Documentation — https://docs.ultralytics.com/models/yolo11/
3. Lin, T. Y., et al. (2017). *"Feature Pyramid Networks for Object Detection."* IEEE CVPR, pp. 2117–2125.
4. Liu, S., Qi, L., Qin, H., Shi, J., & Jia, J. (2018). *"Path Aggregation Network for Instance Segmentation (PANet)."* IEEE CVPR, pp. 8759–8768.
5. Zheng, Z., et al. (2020). *"Distance-IoU Loss: Faster and Better Learning for Bounding Box Regression."* AAAI, 34(07), pp. 12993–13000.
6. Li, X., et al. (2020). *"Generalized Focal Loss: Learning Qualified and Distributed Bounding Boxes for Dense Object Detection."* NeurIPS, 33, pp. 21002–21012.
7. Hart, P. E., Nilsson, N. J., & Raphael, B. (1968). *"A Formal Basis for the Heuristic Determination of Minimum Cost Paths."* IEEE Transactions on Systems Science and Cybernetics, 4(2), pp. 100–107.
8. Fox, D., Burgard, W., & Thrun, S. (1997). *"The Dynamic Window Approach to Collision Avoidance."* IEEE Robotics & Automation Magazine, 4(1), pp. 23–33.
9. French, R. M. (1999). *"Catastrophic Forgetting in Connectionist Networks."* Trends in Cognitive Sciences, 3(4), pp. 128–135.
10. Chaumette, F., & Hutchinson, S. (2006). *"Visual Servo Control, Part I: Basic Approaches."* IEEE Robotics & Automation Magazine, 13(4), pp. 82–90.
