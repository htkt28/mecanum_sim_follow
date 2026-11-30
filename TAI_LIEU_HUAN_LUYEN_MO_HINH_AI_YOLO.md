# Tài Liệu Chi Tiết: Quy Trình Huấn Luyện & Triển Khai Mô Hình AI Thị Giác (`YOLO11n` + `RGB-D`) Trên Robot Đa Hướng Mecanum

> [!IMPORTANT]
> Tài liệu này tổng hợp đầy đủ **cơ sở lý thuyết học sâu**, **giải phẫu cơ chế trích xuất đặc trưng**, **tiền xử lý ảnh & siêu tham số (`Batch Size`, `Epochs`)**, **quy trình thực hành Local 100% từ A đến Z**, **học bồi đắp đa không gian** và **danh mục tài liệu tham khảo chuẩn học thuật** phục vụ trực tiếp cho thực nghiệm và viết Báo cáo Đồ án / Luận văn.

---

## 1. Tổng Quan Kiến Trúc Thị Giác AI Trên Hệ Thống Robot

Trong không gian làm việc `mecanum_sim_ws`, hệ thống thị giác máy tính kết hợp Camera chiều sâu **Orbbec Astra Pro RGB-D** (`640×480`) và điều khiển đa hướng 3 bậc tự do Mecanum được thiết kế thành **2 phương án độc lập**:

| Tiêu chí | Phương án 1: Nhận diện & Bám Người (`Pretrained`) | Phương án 2: Nhận diện & Bám Vật Thể (`Custom-Trained`) |
| :--- | :--- | :--- |
| **Bài toán mục tiêu** | Phát hiện nhiều người, Click khóa 1 chủ nhân, chống nhầm khi 2 người mặc quần áo giống nhau | Nhận diện các khối vật thể 4 màu (`hop_do`, `hop_vang`, `hop_xanh_la`, `hop_xanh_bien`), khóa vật di chuyển hoặc Click chọn |
| **Mô hình AI sử dụng** | `YOLO11n-pose` (17 khớp xương) + `OSNet` (512-D Body Re-ID) + `SFace` (128-D Face Veto) | **`YOLO11n` tự huấn luyện (`custom_objects.onnx`)** trên bộ dữ liệu ảnh tự chụp từ Astra Pro |
| **Chế độ vận hành** | Suy luận **Local 100% (Offline)** qua `ONNX Runtime` | Huấn luyện **Local 100%** + Suy luận **Local 100% (Offline)** qua `ONNX Runtime` |
| **Node xử lý chính** | [astra_person_tracker.py](file:///home/huyqn/mecanum_sim_ws/src/mecanum_description/scripts/astra_person_tracker.py) | [astra_yolo_object_tracker.py](file:///home/huyqn/mecanum_sim_ws/src/mecanum_description/scripts/astra_yolo_object_tracker.py) |
| **File khởi chạy** | [person_follower.launch.py](file:///home/huyqn/mecanum_sim_ws/src/mecanum_description/launch/person_follower.launch.py) | [custom_object_follower.launch.py](file:///home/huyqn/mecanum_sim_ws/src/mecanum_description/launch/custom_object_follower.launch.py) |

```mermaid
flowchart LR
    subgraph TrainPhase["Giai doan 1: Huan luyen Offline Local (Lam 1 lan hoac boi dap)"]
        C1["Thu thap anh 640x480 (Astra Pro)"] --> C2["Gan nhan va duyet khung (YOLO .txt)"]
        C2 --> C3["Transfer Learning YOLO11n (freeze=10)"]
        C3 --> C4["Xuat bo nao custom_objects.onnx (10 MB)"]
    end

    subgraph RunPhase["Giai doan 2: Chay thuc te tren Robot (Thoi gian thuc 20-35 FPS)"]
        C4 --> R1["ONNX Runtime suy luan RGB"]
        D1["Kenh Depth 16-bit (Astra Pro)"] --> R2["Chieu Pinhole 3D (X, Y, Z)"]
        R1 --> R2
        R2 --> R3["Khoa muc tieu (Click hoac AutoMotion)"]
        R3 --> R4["Bo dieu khien Mecanum 3-DOF + Khien LiDAR 360"]
    end
```

---

## 2. Tiền Xử Lý Ảnh & Cơ Chế Trích Xuất Đặc Trưng Bên Trong `YOLO11n`

### 2.1. Tiền xử lý ảnh đầu vào (`Image Preprocessing`): Tại sao giữ nguyên `RGB` và dùng `Letterbox`?

#### A. Tại sao TUYỆT ĐỐI KHÔNG chuyển sang ảnh mức xám (`Grayscale`)?
Trong xử lý ảnh cổ điển (như nhận dạng ký tự biển số hoặc dò biên Canny/Sobel), ảnh màu thường được nén thành ảnh đa cấp xám 1 kênh theo công thức độ chói:

$$I_{\text{gray}}(u, v) = 0.299 R(u, v) + 0.587 G(u, v) + 0.114 B(u, v)$$

Tuy nhiên, trong bài toán phân loại **4 khối vật thể có cùng hình học lập phương/hộp chữ nhật nhưng khác màu sắc (`hop_do`, `hop_vang`, `hop_xanh_la`, `hop_xanh_bien`)**, phép chiếu sang 1 kênh vô hướng làm mất hoàn toàn thông tin sắc độ (Hue). Ví dụ: một hộp Đỏ sẫm $(R=180, G=30, B=30 \Rightarrow I_{\text{gray}} \approx 75)$ và một hộp Xanh biển sáng $(R=30, G=85, B=140 \Rightarrow I_{\text{gray}} \approx 75)$ sẽ suy biến thành **cùng một giá trị xám hệt nhau**. Do đó, dữ liệu đưa vào mạng bắt buộc phải giữ nguyên tensor màu **3 kênh không gian `RGB`** kích thước $[3 \times H \times W]$.

#### B. Chuẩn hóa kích thước tự động (`Letterbox Resize`) & Chuẩn hóa biên độ điểm ảnh
Người dùng **không cần tự resize ảnh thủ công bên ngoài** trước khi huấn luyện vì hệ thống đã chuẩn hóa tự động ở 2 cấp:
1. **Ở khâu thu thập ([astra_dataset_collector.py](file:///home/huyqn/mecanum_sim_ws/src/mecanum_description/scripts/astra_dataset_collector.py)):** Mọi khung hình từ cảm biến Orbbec Astra Pro đều xuất ở đúng độ phân giải gốc đồng nhất $W_0 \times H_0 = 640 \times 480$.
2. **Ở khâu nạp mạng (`DataLoader` khi huấn luyện & `_detect_yolo_objects` khi suy luận):**
   - **Co giãn đồng dạng (`Letterbox Resize`):** Khi đưa vào kích thước mạng mục tiêu $(W_{\text{net}}, H_{\text{net}})$, ảnh được nhân tỷ lệ đồng nhất $s = \min(W_{\text{net}}/W_0, H_{\text{net}}/H_0)$ và bù phần viền dư bằng giá trị trung tính `114` để **không làm biến dạng tỷ lệ dài/rộng của khối hộp**. Đặc biệt, khi xuất mô hình `ONNX` ở kích thước `[1, 3, 480, 640]`, tỷ lệ khớp khít `1:1` với ảnh `640×480` của Astra Pro nên không tốn bất kỳ điểm ảnh đệm dư thừa nào!
   - **Chuẩn hóa số thực (`Pixel Normalization`):** Chuyển đổi kiểu dữ liệu từ số nguyên `uint8` $[0, 255]$ sang số thực dấu phẩy động `float32` trong đoạn $[0.0, 1.0]$:
     $$\mathbf{X}_{\text{input}} = \frac{\mathbf{I}_{\text{RGB}}}{255.0} \in [0.0, 1.0]^{1 \times 3 \times 480 \times 640}$$
     Việc đưa đầu vào về đoạn $[0, 1]$ giúp gradient ổn định, tránh hiện tượng bão hòa hoặc bùng nổ đạo hàm ở các tầng tích chập đầu tiên.

---

### 2.2. Giải phẫu bước "Trích xuất đặc trưng (`Feature Extraction`)" nằm ở đâu trong `YOLO11n`?

Sự khác biệt nền tảng giữa **Thị giác máy tính truyền thống** và **Mạng Tích chập Học sâu (`End-to-End CNN`)** nằm ở vị trí của bộ trích xuất đặc trưng:
- **Phương pháp truyền thống:** Người lập trình phải tự thiết kế thủ công các thuật toán trích đặc trưng rời bên ngoài (lọc ngưỡng HSV, đạo hàm biên Sobel/Canny, biểu đồ hướngݶ `HOG`, góc `Harris/SIFT`), sau đó mới đưa vector đặc trưng vào bộ phân loại (`SVM`, `KNN`). Cách này rất dễ vỡ khi ánh sáng phòng thay đổi hoặc có vật thể cùng màu gây nhiễu (như ổ cắm điện màu cam hay tấm lót cắt màu xanh trên bàn).
- **Phương pháp Học sâu với `YOLO11n`:** Bước **Trích xuất đặc trưng nằm TỰ ĐỘNG NGAY BÊN TRONG mạng nơ-ron**, được tổ chức thành **3 khối kiến trúc nối tiếp (`Backbone` $\rightarrow$ `Neck` $\rightarrow$ `Head`)** qua tổng cộng `24` mô-đun (`101` lớp toán tử đã hợp nhất):

```mermaid
flowchart LR
    IN["Anh RGB [1, 3, 480, 640]"] --> B1["Backbone Tang 0-4: Dac trung cap thap (Canh, goc, mau RGB)"]
    B1 --> B2["Backbone Tang 5-10: Dac trung cap cao (Khoi hop 3D + Chu y C2PSA)"]
    B2 --> NK["Neck Tang 11-22 (PAN-FPN): Tron dac trung 3 ty le P3, P4, P5"]
    NK --> HD["Head Tang 23 (Decoupled): Xuat Tensor [1, 8, 6300] (Toa do + 4 lop)"]
```

#### Khối 1: `Backbone` (Xương sống mạng — Tầng `0` đến Tầng `10`) $\rightarrow$ BỘ TRÍCH XUẤT ĐẶC TRƯNG CHÍNH
Khi ảnh RGB đi qua các bộ lọc tích chập khả học (`Learnable Convolutional Kernels` kích thước $3 \times 3$), mạng tự động chắt lọc đặc trưng theo 3 cấp độ trừu tượng tăng dần:
1. **Tầng nông (`Layer 0 – 3`, độ phân giải cao `240×320` $\rightarrow$ `120×160`):** Các nhân tích chập học cách phát hiện **đặc trưng thị giác sơ cấp** gồm biên thẳng ngang/dọc/chéo, đỉnh góc vuông của hộp và độ chênh lệch sắc độ giữa 3 kênh Đỏ – Lục – Lam.
2. **Tầng trung gian (`Layer 4 – 6`, khối `C3k2`, kích thước `60×80`):** Kết hợp các cạnh rời rạc thành **đặc trưng hình thái cấp trung** như mặt phẳng tứ giác, sự chuyển tiếp sáng – tối giữa mặt trên và mặt bên của khối hộp.
3. **Tầng sâu (`Layer 7 – 10`, gồm `C3k2` + `SPPF` + `C2PSA`, kích thước `15×20`):**
   - Khối `SPPF` (Spatial Pyramid Pooling - Fast) gộp thông tin ở nhiều vùng lân cận.
   - Khối **`C2PSA` (Spatial Attention)** tính toán bản đồ trọng số chú ý không gian, giúp mạng **tập trung vào cấu trúc hình khối đặc trưng của chiếc hộp mục tiêu** và tự động triệt tiêu phản hồi trên các vật nhiễu nền dù có màu tương tự (như ổ điện, rèm cửa, mặt bàn).

#### Khối 2: `Neck` (Cổ mạng — Tầng `11` đến Tầng `22`, kiến trúc `PAN-FPN`) $\rightarrow$ TRỘN ĐẶC TRƯNG ĐA TỶ LỆ
Vì vật thể trước đầu robot lúc ở xa `2.5 m` chỉ rộng ~`25 pixel`, nhưng lúc lại gần `0.5 m` lại rộng tới ~`200 pixel`, khối `Neck` kết hợp hai chiều truyền tin:
- **Nhánh trên xuống (`Top-Down FPN`):** Truyền ngữ nghĩa nhận diện mạnh từ tầng sâu xuống tầng nông.
- **Nhánh dưới lên (`Bottom-Up PAN`):** Truyền độ chính xác tọa độ mép hộp sắc nét từ tầng nông lên tầng sâu.
Kết quả tạo ra 3 bản đồ đặc trưng đa tỷ lệ: **`P3` (`60×80` — bắt hộp nhỏ ở xa)**, **`P4` (`30×40` — bắt hộp cỡ vừa)** và **`P5` (`15×20` — bắt hộp lớn ở gần)**.

#### Khối 3: `Head` (Đầu dự đoán — Tầng `23`, `Anchor-Free Decoupled Head`) $\rightarrow$ ĐỊNH VỊ & PHÂN LOẠI
Từ tổng số $60\times80 + 30\times40 + 15\times20 = \mathbf{6.300}$ điểm lưới dự đoán trên ảnh `480×640`, hai nhánh tích chập tách rời tính toán song song:
- **Nhánh Định vị (`Box Branch — 4 giá trị`):** Xuất tọa độ $(c_x, c_y, w, h)$ của khung bao.
- **Nhánh Phân lớp (`Class Branch — 4 giá trị`):** Xuất điểm tin cậy của 4 nhãn `hop_do`, `hop_vang`, `hop_xanh_la`, `hop_xanh_bien`.
Ghép lại tạo thành đúng tensor đầu ra **`[1, 8, 6300]`** của file `custom_objects.onnx`, sau đó thuật toán lọc cực đại **NMS (Non-Maximum Suppression)** giữ lại duy nhất 1 khung chính xác nhất cho mỗi hộp.

---

## 3. Lý Thuyết Tối Ưu Hóa & Lựa Chọn Siêu Tham Số (`Batch Size`, `Epochs`, `Loss`)

### 3.1. Giải thích bản chất & Cách chọn `Batch Size` và `Epochs`
Giả sử tổng số ảnh đưa vào tập huấn luyện là $N_{\text{train}}$ (ví dụ với `1.000` ảnh tổng chia `85%` Train ta có $N_{\text{train}} = 850$ ảnh):

1. **`Batch Size` ($B$ — Kích thước lô mẫu học trong 1 bước):**
   - Là số lượng bức ảnh được nạp đồng thời qua mạng trong **1 bước lan truyền tiến & ngược (`1 Iteration`)** để tính trung bình đạo hàm cập nhật trọng số.
   - Số bước cập nhật trọng số trong 1 vòng học được tính bởi:
     $$N_{\text{iter}} = \left\lceil \frac{N_{\text{train}}}{B} \right\rceil$$
   - **Phân tích lựa chọn thực tế trên Laptop CPU `AMD Ryzen 5 5600H` (`16 GB RAM`):**
     - Nếu $B$ quá nhỏ ($B = 2$ hoặc $4$): Ước lượng trung bình và phương sai của lớp chuẩn hóa lô (`BatchNorm`) bị nhiễu mạnh, làm đường `loss` dao động răng cưa.
     - Nếu $B$ quá lớn ($B = 32$ hoặc $64$): Vượt quá dung lượng bộ nhớ đệm L3 Cache (`16 MB`) của CPU khiến băng thông RAM bị nghẽn, đồng thời số lần cập nhật mỗi vòng quá ít ($850 / 64 \approx 13$ lần) làm mạng hội tụ chậm trên tập dữ liệu vừa.
     - **Giá trị tối ưu khuyên dùng: `batch = 8` (hoặc `16`)** — với $B = 8$, mỗi vòng mạng cập nhật trọng số $\approx 106$ lần, dung lượng RAM tiêu thụ chỉ ~`2.5 GB`, giúp học sắc nét biên cạnh hộp và hội tụ êm.

2. **`Epochs` ($E$ — Số vòng huấn luyện toàn bộ tập dữ liệu):**
   - **`1 Epoch`** được hoàn thành khi mô hình đã duyệt qua **trọn vẹn tất cả $N_{\text{train}} = 850$ bức ảnh đúng 1 lượt**.
   - Với $E = 50$ và $B = 8$, tổng số bước tinh chỉnh trọng số trong toàn bộ quá trình học là $50 \times 106 = 5.300$ bước.
   - **Lý do chọn `epochs = 50`:**
     - Quá thấp ($E < 15$): Mô hình **Chưa khớp (`Underfitting`)**, khung bao còn lỏng và xác suất lớp thấp.
     - Vừa đủ ($E \in [40, 60]$): Kết hợp học chuyển giao, sai số hội tụ tiệm cận cực tiểu mà không tốn thời gian dư thừa.
     - Quá cao ($E > 150$): Dễ dẫn tới **Quá khớp (`Overfitting` — Học vẹt)** cả chi tiết nhiễu cố định của mặt bàn phòng thí nghiệm. Cơ chế đánh giá kiểm định sau mỗi Epoch của Ultralytics luôn tự động lưu bản có điểm `mAP` cao nhất vào `weights/best.pt`.

### 3.2. Hàm mất mát tổng hợp (Loss Function) & Học chuyển giao (`freeze=10`)
Trọng số mạng được tối ưu hóa bằng **AdamW** nhằm cực tiểu hóa hàm mất mát tổ hợp:

$$\mathcal{L}_{\text{total}} = \lambda_{\text{box}} \mathcal{L}_{\text{CIoU}} + \lambda_{\text{cls}} \mathcal{L}_{\text{BCE}} + \lambda_{\text{dfl}} \mathcal{L}_{\text{DFL}}$$

- **$\mathcal{L}_{\text{CIoU}}$ ($\lambda_{\text{box}} = 7.5$):** Tối ưu đồng thời diện tích giao thoa $\text{IoU}$, khoảng cách tâm $\rho^2(\mathbf{b}, \mathbf{b}^{gt})/c^2$ và tỷ lệ khung $v$.
- **$\mathcal{L}_{\text{BCE}}$ ($\lambda_{\text{cls}} = 0.5$):** Hàm Binary Cross-Entropy phân tách xác suất 4 lớp màu.
- **$\mathcal{L}_{\text{DFL}}$ ($\lambda_{\text{dfl}} = 1.5$):** Distribution Focal Loss giúp biên khung bám sát rìa vật thể.
- **Đóng băng 10 tầng đầu (`freeze=10`):** Giữ cố định bộ lọc trích xuất đặc trưng cơ sở của `Backbone` (`model.0` $\rightarrow$ `model.9`) đã học trên `118.000` ảnh MS COCO, chỉ huấn luyện tinh chỉnh tầng chú ý `C2PSA`, khối `Neck` và khối `Head`, giúp **tăng tốc huấn luyện trên CPU gấp ~2.5 lần** và chống học vẹt hiệu quả.

---

## 4. Quy Trình Thực Hành Chi Tiết Từng Bước (Local 100%)

### Bước 1: Thiết kế & Thu thập Bộ dữ liệu Chuẩn (`Data Acquisition`)

#### Tỷ lệ phân bổ bối cảnh chụp `70% – 20% – 10%`
- **70% Ảnh đơn từng màu đa góc nhìn:** Chụp từng hộp ở khoảng cách `0.5 m – 2.5 m`, góc thẳng, góc nghiêng `45°` thấy 3 mặt hộp, vùng đủ sáng và vùng bóng râm.
- **20% Ảnh đa vật thể đứng chung (`hon_hop` có hộp):** Đặt 2–4 hộp khác màu hoặc cùng màu đứng sát/che khuất một phần nhau để dạy mạng tách khung riêng rẽ.
- **10% Ảnh nền âm chống nhiễu (`Hard Negative / Background Samples`):** Chụp các đồ vật có màu gây nhiễu trong phòng (ổ cắm điện màu cam, chai lọ màu đỏ, pin, tấm lót cắt màu xanh lá, mặt bàn trống) mà **không có hộp mục tiêu**.

#### Lệnh chạy thu thập ảnh
```bash
source ~/mecanum_sim_ws/install/setup.bash
ros2 launch mecanum_description collect_dataset.launch.py target_per_class:=200
```
*(Đổi `target_per_class:=500` tùy số lượng mục tiêu mỗi đợt; dùng phím `1..4` cho 4 màu hộp, phím `5` cho ảnh `hon_hop`, phím `A` bật tự động chụp, phím `P` bật/tắt gợi ý khung nháp `AutoLabel`).*

---

### Bước 2: Quy chuẩn Lưu trữ File Nhãn `.txt` & Phần mềm Gán nhãn Local

Toàn bộ ảnh gốc lưu tại [raw/images](file:///home/huyqn/mecanum_sim_ws/custom_yolo_dataset/raw/images) và toàn bộ file nhãn lưu chung trong 1 thư mục duy nhất [raw/labels](file:///home/huyqn/mecanum_sim_ws/custom_yolo_dataset/raw/labels) (không chia thư mục con theo màu ở bước này). Mỗi dòng tuân theo công thức chuẩn hóa $[0, 1]$:

$$x_{\text{center}} = \frac{x_1 + x_2}{2W}, \quad y_{\text{center}} = \frac{y_1 + y_2}{2H}, \quad w = \frac{x_2 - x_1}{W}, \quad h = \frac{y_2 - y_1}{H}$$

#### Ba trường hợp nội dung file nhãn `.txt` cần nắm vững:
1. **Ảnh có 1 hộp đơn lẻ** (ví dụ `hop_do_0015.txt`): File chứa **1 dòng** ứng với mã lớp của hộp đó (`0=hop_do, 1=hop_vang, 2=hop_xanh_la, 3=hop_xanh_bien`):
   ```text
   0 0.535156 0.629167 0.229687 0.170833
   ```
2. **Ảnh hỗn hợp có nhiều hộp cùng xuất hiện** (ví dụ 4 hộp đủ 4 màu trên ảnh `hon_hop_0085.jpg`): Chương trình vẫn chỉ xuất **1 file duy nhất `hon_hop_0085.txt`**, bên trong chứa **4 dòng riêng biệt** (mỗi dòng là 1 khung bạn đã chọn phím màu `1..4` và khoanh):
   ```text
   0 0.245000 0.650000 0.140000 0.180000
   1 0.430000 0.660000 0.135000 0.175000
   2 0.620000 0.640000 0.142000 0.182000
   3 0.810000 0.655000 0.138000 0.178000
   ```
3. **Ảnh nền trống chống nhiễu không có hộp nào** (ví dụ `hon_hop_0002.jpg` chỉ có ổ điện cam và mặt bàn): Khi nhấn phím **`X`** trong phần mềm gán nhãn, máy tạo ra file `hon_hop_0002.txt` có dung lượng **`0 byte` (rỗng)**. Khi huấn luyện, YOLO đọc file rỗng này như một lời khẳng định chắc chắn *"trên ảnh này không có bất kỳ vật mục tiêu nào"*, giúp giảm mạnh tỷ lệ báo giả (`False Positives`). *(Ngược lại, bức ảnh nào chưa có file `.txt` sẽ được bộ chia dữ liệu bỏ qua không đưa vào tập train).*

#### Lệnh mở phần mềm gán nhãn & duyệt nhãn Local ([local_yolo_labeler.py](file:///home/huyqn/mecanum_sim_ws/src/mecanum_description/scripts/local_yolo_labeler.py))
```bash
source ~/mecanum_sim_ws/install/setup.bash
ros2 run mecanum_description local_yolo_labeler.py
```
- **Bảng phím tắt thao tác:**
  - `1`, `2`, `3`, `4`: Chọn nhãn cọ vẽ (`1: hop_do`, `2: hop_vang`, `3: hop_xanh_la`, `4: hop_xanh_bien`) **trước khi** kéo chuột vẽ khung.
  - **Kéo chuột trái:** Vẽ thêm khung mới | **Click chuột phải vào khung:** Xóa khung bị lệch/nhầm.
  - `X`: Xóa sạch khung và lưu file `.txt` rỗng `0 byte` (dùng cho ảnh nền trống chống nhiễu).
  - `D` hoặc `Space`: Lưu và sang ảnh kế tiếp | `A`: Lùi về ảnh trước.
  - `U`: Tua nhảy thẳng tới bức ảnh tiếp theo chưa có file `.txt`.
  - `Q` / `Esc`: Lưu và đóng cửa sổ.

---

### Bước 3: Huấn luyện Local, Mở Rộng Đa Không Gian & Đánh Giá Mô Hình

#### 3.1. Lệnh huấn luyện lần đầu tiên
```bash
python3 ~/mecanum_sim_ws/src/mecanum_description/scripts/train_custom_yolo.py --epochs 50 --batch 8
```
Script tự động tạo thư mục chia tách `custom_yolo_dataset/yolo_split/` (`85% Train / 15% Val`), huấn luyện và xuất thẳng bộ đôi `custom_objects.onnx` + `custom_classes.txt` vào `src/mecanum_description/models/` (đồng thời đồng bộ sang `install/`).

#### 3.2. Quy trình Chụp bổ sung & Huấn luyện bồi đắp ở các không gian mới (`Incremental Training`)
Khi mang robot sang phòng học, hành lang hoặc sân thi đấu mới có điều kiện ánh sáng/mặt sàn khác và muốn dạy bổ sung cho mô hình:
1. **Chụp nối tiếp ảnh mới (Không mất ảnh cũ):** Chạy lại `collect_dataset.launch.py` với `target_per_class` cộng thêm (ví dụ từ `200` nâng lên `350`). Công cụ tự đếm file cũ trong `raw/images/` và đánh số nối tiếp (`hop_do_0202_...jpg`).
2. **Gán nhãn chỉ riêng phần ảnh mới:** Mở `local_yolo_labeler.py` và bấm phím **`U`** để nhảy thẳng tới loạt ảnh mới vừa chụp mà không phải duyệt lại 1.000 ảnh cũ.
3. **Huấn luyện nâng cấp chống "Quên thảm khốc" (`Anti-Catastrophic Forgetting`):**
   - Trong học sâu, nếu xóa ảnh phòng cũ mà chỉ nạp ảnh phòng mới vào học tiếp, mạng sẽ quên đặc trưng phòng cũ. Nhờ kho `raw/` lưu **gộp chung cả ảnh phòng cũ lẫn phòng mới**, bạn chỉ cần truyền trọng số `best.pt` của lần trước vào cờ `--model` và chạy nhẹ **`25 – 30 epochs`**:
   ```bash
   python3 ~/mecanum_sim_ws/src/mecanum_description/scripts/train_custom_yolo.py \
     --model ~/mecanum_sim_ws/custom_yolo_dataset/runs/mecanum_4colors/weights/best.pt \
     --epochs 30 --batch 8
   ```
   Cách này giúp mô hình học thêm không gian mới **nhanh gấp đôi** đồng thời giữ vững độ chính xác ở mọi không gian cũ!

#### 3.3. Đọc hiểu các chỉ số kiểm định trong `custom_yolo_dataset/runs/mecanum_4colors/`
- **Precision ($P = \frac{TP}{TP + FP}$):** Độ chuẩn xác khi báo phát hiện hộp (càng sát `1.0` càng ít nhận nhầm đồ vật nền).
- **Recall ($R = \frac{TP}{TP + FN}$):** Tỷ lệ phát hiện không bỏ sót hộp.
- **$\text{mAP@0.5}$:** Độ chính xác trung bình tại ngưỡng chồng khít $\text{IoU} = 0.50$ (mục tiêu đạt **`95% – 99.5%`**).
- **$\text{mAP@0.5:0.95}$:** Độ chính xác khắt khe trên nhiều mức chồng khít từ $0.50 \rightarrow 0.95$, đánh giá độ sát mép khung bao (mục tiêu đạt **`75% – 90%`**).
- **Biểu đồ chèn báo cáo:** `results.png` (đường hội tụ Loss & mAP), `confusion_matrix_normalized.png` (ma trận nhầm lẫn giữa 4 màu và Background), `val_batch0_pred.jpg` (ảnh kiểm thử thực tế).

---

## 5. Phép Chiếu Không Gian 3D RGB-D & Điều Khiển Bám Mục Tiêu Đa Hướng

1. **Phép chiếu ngược Pinhole Camera sang tọa độ thực 3D $(X, Y, Z)$:**
   Từ tâm khung $(c_u, c_v)$ của `custom_objects.onnx` và trung vị độ sâu $Z$ (mét) trên kênh `/camera/depth/image_raw` cùng thông số nội tại $(f_x, f_y, c_x, c_y)$:
   $$X = \frac{(c_u - c_x) \cdot Z}{f_x}, \quad Y = \frac{(c_v - c_y) \cdot Z}{f_y}, \quad W_{\text{thật}} = \frac{(x_2 - x_1) \cdot Z}{f_x}, \quad H_{\text{thật}} = \frac{(y_2 - y_1) \cdot Z}{f_y}$$
2. **Khóa mục tiêu chống nhầm giữa nhiều hộp cùng màu ([astra_yolo_object_tracker.py](file:///home/huyqn/mecanum_sim_ws/src/mecanum_description/scripts/astra_yolo_object_tracker.py)):**
   - **Click-to-Lock (Chuột trái):** Khóa chặt quyền sở hữu quỹ đạo 3D (`Strict Track Ownership`) của chiếc hộp được chọn.
   - **Auto Motion-Lock (Phím `M`, lọc màu phím `F`):** Tự động bỏ qua các hộp tĩnh và khóa vào chiếc hộp bắt đầu di chuyển ($|\mathbf{v}_{3D}| \ge 0.065\text{ m/s}$).
3. **Điều khiển Visual Servoing 3-DOF + Khiên an toàn LiDAR 360° ([astra_object_follower.py](file:///home/huyqn/mecanum_sim_ws/src/mecanum_description/scripts/astra_object_follower.py)):**
   $$v_x = K_{p,x} (Z - d_{\text{des}}), \quad v_y = -K_{p,y} X, \quad \omega_z = -K_{p,\omega} \arctan2(X, Z)$$
   kết hợp kiểm tra chướng ngại vật 4 phía từ `/scan` của LiDAR LD14 (`< 0.32 m`) để tự động cắt thành phần vận tốc hướng về phía vật cản.

---

## 6. Sổ Tay Lệnh Chạy Nhanh (Command Cheat-Sheet)

```bash
# 1. Thu thập ảnh huấn luyện từ Camera Orbbec Astra Pro
source ~/mecanum_sim_ws/install/setup.bash
ros2 launch mecanum_description collect_dataset.launch.py target_per_class:=200

# 2. Duyệt, chỉnh sửa khung & đánh dấu ảnh nền âm (phím X) trên máy Local
ros2 run mecanum_description local_yolo_labeler.py

# 3A. Huấn luyện Local lần đầu (tự chia 85% Train / 15% Val & xuất custom_objects.onnx)
python3 ~/mecanum_sim_ws/src/mecanum_description/scripts/train_custom_yolo.py --epochs 50 --batch 8

# 3B. Huấn luyện bồi đắp nhanh khi chụp thêm ảnh ở không gian mới
python3 ~/mecanum_sim_ws/src/mecanum_description/scripts/train_custom_yolo.py \
  --model ~/mecanum_sim_ws/custom_yolo_dataset/runs/mecanum_4colors/weights/best.pt \
  --epochs 30 --batch 8

# 4A. Kiểm tra nhận diện & khóa vật 3D trên Laptop (chưa xuất lệnh chạy bánh xe)
ros2 launch mecanum_description custom_object_follower.launch.py camera_mode:=astra

# 4B. Chạy bám vật thể 3D thực tế trên Xe Mecanum (kết nối tự động qua sshpi / rospi)
#   - Trên Pi 5 (từ Laptop gõ: sshpi):
ros2 launch mecanum_description real_robot.launch.py
#   - Trên Laptop:
rospi
ros2 launch mecanum_description custom_object_follower.launch.py camera_mode:=astra enable_follower:=true target_dist:=0.80
```

---

## 7. Tài Liệu Tham Khảo Khoa Học & Kỹ Thuật (References)

1. Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016). *"You Only Look Once: Unified, Real-Time Object Detection."* IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pp. 779–788.
2. Jocher, G., Qiu, J., & Chaurasia, A. (2024). *"Ultralytics YOLO11: Architecture, C3k2 & C2PSA Modules, and Edge Export."* Ultralytics Documentation — https://docs.ultralytics.com/models/yolo11/
3. Lin, T. Y., Dollár, P., Girshick, R., He, K., Hariharan, B., & Belongie, S. (2017). *"Feature Pyramid Networks for Object Detection."* IEEE CVPR, pp. 2117–2125.
4. Liu, S., Qi, L., Qin, H., Shi, J., & Jia, J. (2018). *"Path Aggregation Network for Instance Segmentation (PANet)."* IEEE CVPR, pp. 8759–8768.
5. Zheng, Z., Wang, P., Liu, W., Li, J., Ye, R., & Ren, D. (2020). *"Distance-IoU Loss: Faster and Better Learning for Bounding Box Regression."* AAAI Conference on Artificial Intelligence, 34(07), pp. 12993–13000.
6. Li, X., Wang, W., Wu, L., Chen, S., Hu, X., Li, J., Tang, J., & Yang, J. (2020). *"Generalized Focal Loss: Learning Qualified and Distributed Bounding Boxes for Dense Object Detection."* Advances in Neural Information Processing Systems (NeurIPS), 33, pp. 21002–21012.
7. Zhou, K., Yang, Y., Cavallaro, A., & Xiang, T. (2019). *"Omni-Scale Feature Learning for Person Re-Identification (OSNet)."* IEEE/CVF International Conference on Computer Vision (ICCV), pp. 3702–3712.
8. Zhong, Y., Deng, W., Hu, J., Zhao, D., Li, X., & Wen, D. (2021). *"SFace: Sigmoid-Constrained Hypersphere Loss for Robust Face Recognition."* IEEE Transactions on Image Processing, 30, pp. 2587–2598.
9. French, R. M. (1999). *"Catastrophic Forgetting in Connectionist Networks."* Trends in Cognitive Sciences, 3(4), pp. 128–135.
10. Chaumette, F., & Hutchinson, S. (2006). *"Visual Servo Control, Part I: Basic Approaches."* IEEE Robotics & Automation Magazine, 13(4), pp. 82–90.
