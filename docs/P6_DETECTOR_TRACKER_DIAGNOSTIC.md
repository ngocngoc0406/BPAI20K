# SafeDrive V4: P6, khoảng hở track đến từ detector hay từ ByteTrack? (chẩn đoán)

| | |
|---|---|
| Ngày | 2026-12-02 |
| Nhánh | `v4-ai-core` (sau `26af5a4`); **chưa commit** |
| Phép đo | `python -m safedrive_v4.evaluation.p6_detector_tracker_diag --tag p6_detector_tracker_diag` → `experiments/v4/ai_core_benchmark/p6_detector_tracker_diag.json` (12.7 phút, GPU RTX 3050 Laptop) |
| Dữ liệu thô | `data/processed/v4_diag_p6/p6_detector_tracker_diag/<video>.npz`: detection thô ở conf 0.10, track A (conf ≥ 0.25) và track B (conf ≥ 0.10), lưu riêng từng loại. 72 tệp, 6.8 MB, nằm ngoài git |
| Phạm vi | **Chỉ chẩn đoán**, trên 72 video dev phân tầng. Detector và tracker mặc định, cache và đặc trưng v3 **không đổi, không bị ghi đè**. Không huấn luyện, không tinh chỉnh. **0 tệp held-out được mở** |
| Mục tiêu | Phân biệt nguyên nhân của khoảng hở. **Không** tìm cấu hình detector mới để triển khai |
| Giới hạn chính | **Không có ground truth** cho box hay danh tính. Nguồn gốc khoảng hở được phân loại so với một box tham chiếu nội suy, không phải so với sự thật. Các liên kết điểm thấp "kéo dài sau khi A kết thúc" và "không có track A tương ứng" là **chưa xác minh**, không phải lỗi đã chứng minh |
| Quyết định sau duyệt | Detection conf thấp **không** đưa vào pipeline mặc định. Chỉ được giữ làm bằng chứng phụ phía V4, sau khi đã đánh giá sai liên kết, sai ID và tác động lên quan hệ scene graph. Đầu vào V3 không đổi |

## 1. Thiết kế
- **Cách chạy.** Mỗi video được chạy lại đúng như bộ trích xuất của v3:
  - cùng bộ giải mã, cùng lưới 10 Hz, resize về 640, cùng lớp đối tượng, IoU 0.5;
  - YOLOv8n chạy **một lần ở conf 0.10**;
  - hai bản ByteTrack độc lập (`bytetrack.yaml`, `frame_rate 30`, đúng như `model.track` tạo ra) nhận detection trên hai bản sao:
    - **A:** detection có conf ≥ 0.25, tức pipeline hiện tại;
    - **B:** mọi detection có conf ≥ 0.10. Bước liên kết thứ hai của ByteTrack bắt đầu có hiệu lực.
- **Kiểm tra tính hợp lệ:**
  - Lọc conf 0.10 xuống 0.25 cho đúng tập box của lượt chạy conf 0.25 trên **27.209/27.209 khung** (NMS tham lam theo điểm).
  - **A tái lập cache v3:** 97.2 % số dòng của cache (CI 96.7–97.8; 66.878/68.800) khớp với IoU ≥ 0.9 và id nhất quán. Số dòng
    bằng nhau hoàn toàn (68.800). Phần lệch nhỏ còn lại khả dĩ do tính toán GPU không tất định.
- **Mẫu phân tầng** (rng 7, các tầng không trùng nhau):

  | Tầng | Số video |
  |---|---|
  | Tối | 12 |
  | Chạng vạng | 12 |
  | Mưa | 12 |
  | Ánh sáng thường, phân mảnh cao (tertile trên của chỉ số khoảng hở/track + tỉ lệ track < 1 s từ cache) | 18 |
  | Ánh sáng thường, phân mảnh thấp | 18 |
  | **Tổng** | **72 video, 45.3 phút** |

- **Phân loại mỗi bước thiếu của một track A** (cùng định nghĩa khoảng hở như M3). Box tham chiếu là nội suy tuyến tính của track A
  quanh khoảng hở (chỉ để chẩn đoán, có dùng tương lai). Mỗi bước thiếu thuộc đúng một loại:
  - **Liên kết thất bại:** có detection conf ≥ 0.25 với IoU ≥ 0.5 so với box tham chiếu, nhưng không được nối vào track.
    - "Gán cho track khác": detection đó xuất hiện dưới một id khác.
    - "Không được gán": detection đó không thuộc track nào.
  - **Detection điểm thấp:** chỉ có detection 0.10–0.25 với IoU ≥ 0.5. Detection này bị lọc trước khi vào tracker.
  - **Định vị kém:** detection tốt nhất có IoU trong khoảng 0.3–0.5.
  - **Detector bỏ sót:** không có detection nào (conf ≥ 0.10) với IoU ≥ 0.3.

## 2. Kết quả: nguồn gốc khoảng hở
Mẫu số: 3.914 khoảng hở, gồm 16.710 bước thiếu. CI là bootstrap theo cụm video.

| Nguồn | Tất cả | Tối | Chạng vạng | Mưa | Thường, phân mảnh cao | Thường, phân mảnh thấp |
|---|---|---|---|---|---|---|
| **Detector bỏ sót** (không có gì ≥ 0.10) | **37.6 %** (33.1–42.1) | 42.5 % | 42.3 % | 31.6 % | 33.4 % | 40.3 % |
| **Detection điểm thấp** (0.10–0.25, bị lọc) | **31.0 %** (26.8–35.6) | 33.6 % | 21.8 % | **41.5 %** | 38.1 % | 22.4 % |
| Định vị kém (IoU 0.3–0.5) | 16.2 % (14.1–18.2) | 14.1 % | 20.7 % | 11.8 % | 12.9 % | 20.2 % |
| **Liên kết thất bại** (có detection ≥ 0.25) | **15.2 %** (13.4–17.0) | 9.8 % | 15.2 % | 15.0 % | 15.7 % | 17.1 % |
| … gán cho track khác | 2.7 % | 1.1 % | 2.4 % | 3.9 % | 3.3 % | 1.8 % |
| … không được gán | 12.5 % | 8.7 % | 12.7 % | 11.1 % | 12.4 % | 15.3 % |
| Khoảng hở có ≥ 1 bước "điểm thấp" | 59.4 % (55.1–63.8) | 74.0 % | 48.3 % | 63.8 % | 66.1 % | 52.5 % |

**Trả lời câu hỏi của P6.** Khoảng hở chủ yếu đến từ **detector**:
- bỏ sót, điểm thấp và định vị kém cộng lại là 84.8 %;
- ByteTrack không liên kết được một detection đã có thì chiếm 15.2 %;
- khoảng một phần ba số bước thiếu có detection thật nhưng **bị ngưỡng 0.25 lọc mất**. Phần này cao nhất ở trời mưa (42 %) và ở
  các video phân mảnh cao (38 %).

## 3. Khi bật bước liên kết thứ hai (B so với A, cùng video)
| Chỉ số | A (0.25) | B (0.10) | Ghi chú |
|---|---|---|---|
| Khoảng hở trong track, mỗi track | 1.17 (1.05–1.30) | **0.68** (0.61–0.77) | giảm 42 % |
| Khoảng hở trong track, mỗi phút | 86.3 | 50.3 | |
| Track < 1 s | 55.6 % | 51.2 % | |
| Track mỗi phút | 73.8 | 73.8 | B không làm tăng số track: track mới vẫn cần ≥ 0.25 |
| Bước thiếu của A được B lấp với cùng danh tính | — | **22.5 %** (19.0–26.3) | cao nhất khi mưa (30.5 %) và phân mảnh cao (28.7 %) |

**Liên kết điểm thấp trong B** (box có điểm < 0.25 được nối vào track): 140.7 lần/phút (113–169). Phân loại:
- 53.9 % lấp một khoảng hở của A;
- 37.7 % **kéo dài track sau khi A đã kết thúc**;
- 7.0 % không có track A tương ứng;
- 0.8 % trùng với lúc A vẫn có đối tượng.

**Phát hiện sai.** Không có ground truth nên **không xác minh được** hai loại "kéo dài sau khi A kết thúc" và "không có track A
tương ứng". Chúng có thể là đối tượng thật mà A bỏ lỡ, hoặc là liên kết sai. Vì vậy chúng được báo cáo là **chưa xác minh**,
không phải lỗi đã chứng minh.

Các con số liên quan:
- Có thêm 3.41 detection điểm thấp mỗi khung, xấp xỉ số detection ≥ 0.25 (3.43).
- Chỉ 2.1 % trong số đó chồng lên một track A cùng bước (không phải box trùng).
- B có 8.0 track/phút không khớp với track A nào.

## 4. Chi phí tính toán
Đo trong cùng tiến trình, trên cùng GPU. Mỗi khung chạy cả hai lượt YOLO, thứ tự đảo xen kẽ, không tính 5 khung khởi động.

| | ms / khung |
|---|---|
| YOLOv8n conf 0.25 | 9.64 |
| YOLOv8n conf 0.10 | 9.74 (+1 %) |
| ByteTrack A / B (CPU) | 0.76 / 0.72 |

Chi phí tăng không đáng kể. Rủi ro chính của conf 0.10 là **chất lượng**: các liên kết chưa xác minh ở §3. Chi phí không phải vấn
đề.

## 5. Kết luận và giới hạn
- **Kết luận chẩn đoán:**
  - Nguyên nhân lớn nhất của khoảng hở là detector không cho box (37.6 %) hoặc cho box điểm thấp bị lọc (31.0 %).
  - ByteTrack liên kết thất bại khi detection đã có chiếm khoảng 15 %.
  - Bật bước liên kết thứ hai giảm 42 % số khoảng hở trong track, nhưng chỉ lấp được 22.5 % số bước thiếu với cùng danh tính, và
    sinh ra khoảng 63 liên kết điểm thấp mỗi phút chưa xác minh được (140.7 × (37.7 % + 7.0 %)).
- **Hệ quả cho P1** (bắc cầu khoảng hở phía V4):
  - Khoảng 38 % bước thiếu không có detection nào. Muốn lấp những bước này phải **dự đoán**, không thể chỉ liên kết lại.
  - Detection điểm thấp là một nguồn bằng chứng phụ có thể dùng **ở phía V4**. Nhưng điều đó cần một cách đánh giá có xét đến liên
    kết sai, và **không đổi đầu vào của V3**.
- **Giới hạn:**
  - Box tham chiếu là nội suy tuyến tính, và ngưỡng IoU 0.5 / 0.3 là quy ước. "Định vị kém" một phần có thể là do chuyển động phi
    tuyến.
  - Mẫu 72 video được phân tầng, không đại diện cho tỉ lệ thật của tập dev. Mỗi tầng có 12–18 video nên CI rộng.
  - Detector chạy lại trên GPU khớp cache 97.2 %, không phải 100 %.
  - Chỉ đo ByteTrack với cấu hình hiện tại. Không thử tracker hay tham số khác (ngoài phạm vi).
