# N3-07A-AI — Protocol gán nhãn chỉ bằng máy (v1, khai báo trước khi chạy, 2026-12-10)

Protocol MỚI, tách riêng. **Không thay thế** protocol N3-07A đã khóa: K3 (2 người gán nhãn độc lập) và ảnh đêm vòng 2
(≥ 3 người) giữ nguyên trạng thái `BLOCKED_BY_HUMAN_LABELS`. Không có nhãn nào ở đây là nhãn người; không nhãn nào được
gắn `HUMAN_VERIFIED`. Kết quả cũ (`data/auto_annotation/`, commit 0fdb1cf) giữ nguyên.

## Khác biệt so với protocol cũ

| | N3-07A (cũ, khóa) | N3-07A-AI (mới) |
|---|---|---|
| Người gán nhãn | 2 người (K3), ≥ 3 người (đêm) | không có |
| Trạng thái | nhãn người | `ACCEPT` / `UNCERTAIN` / `UNKNOWN` (máy) |
| Câu hỏi trả lời được | người cảm nhận độ khó thế nào; detector khớp người đến đâu | các nguồn máy độc lập có nhất quán không; nhãn máy khớp nhãn người (ở nơi CÓ nhãn người) đến đâu |
| Không trả lời được | — | mức đồng thuận người; độ chính xác thật trên dữ liệu chưa có nhãn người |

## Nguồn độc lập

- Thống kê điểm ảnh (quan sát được): độ sáng (luma, HSV), vùng bão hòa, độ nét Laplacian và Tenengrad tương đối.
- SigLIP2 base (ảnh–văn bản, zero-shot): ánh sáng, nhoè, độ phức tạp cảnh. Đây là họ mô hình khác hẳn YOLO.
- Ba họ detector COCO: YOLO11m (Ultralytics, CNN 1 giai đoạn), RT-DETR-L (transformer), Faster R-CNN R50-FPN v2 (2 giai đoạn).
  YOLOv8n chỉ là đối tượng được đánh giá.
- Depth Anything V2 Small (độ sâu tương đối), ByteTrack, optical flow DIS, track trong cache V3 (10 Hz).

## Luật (cố định trước khi xem kết quả)

**K3 (200 clip).** Mỗi trường được đánh giá ở khung viền đỏ và ±0,2 s (3 thời điểm).

- Trường quan sát được:
  - ánh sáng: 3 phiếu (luma, HSV, SigLIP);
  - nhoè: 3 phiếu (Laplacian, Tenengrad tương đối, SigLIP);
  - vật nhỏ, che khuất: 3 phiếu, mỗi họ detector một phiếu; che khuất được xếp thứ tự theo độ sâu.
- Một trường là `ACCEPT` khi ≥ 2/3 phiếu đồng ý ở khung đích **và** đa số giữ nguyên ở cả 3 thời điểm.
  Nếu không thì `UNCERTAIN`. Không đọc được khung thì `UNKNOWN`.
- **Độ khó** (ước lượng chủ quan, làm lại do kappa cũ chỉ 0,10). Hai chỉ số được xây độc lập:
  - O (điều kiện quan sát được): tổng mức bất lợi của ánh sáng, nhoè, vật nhỏ và che khuất;
  - M (hành vi mô hình): mức bất đồng giữa 3 detector, 1 − độ tin cậy trung bình, độ đứt track, xác suất "cảnh phức tạp" của SigLIP.
  - Mỗi chỉ số được chia thành 5 bậc theo ngũ phân vị trên 200 clip, nên **độ khó là tương đối trong tập K3**.
  - `ACCEPT` khi |O − M| ≤ 1 và clip không ngoài phân phối (OOD); nếu không thì `UNCERTAIN`.
  - Độ hội tụ của O và M (kappa có trọng số, Spearman) được báo cáo như một phép kiểm tra tính hợp lệ, **không phải** độ chính xác.
- Chỉ báo rủi ro (từ mô hình): dùng lại TTC thô từ hai tracker ở lần chạy v1. `ACCEPT` nếu hai tracker đồng ý.

**Ảnh đêm (50 ảnh vòng 2, cộng 50 ảnh vòng 1 để kiểm chứng).**

- Nhãn giả = đồng thuận của **RT-DETR-L và Faster R-CNN** (ngưỡng tin cậy 0,5, IoU ≥ 0,5). Cả hai YOLO bị loại khỏi nhãn giả
  vì chúng là đối tượng được so sánh.
- `ACCEPT`: hai detector đồng ý và diện tích ≥ 1.000 px². `UNCERTAIN`: chỉ một detector thấy, lệch lớp, hoặc hộp nhỏ.
- Mỗi hộp có thêm: tầm nhìn (bị che theo độ sâu, bị cắt ở mép ảnh, tương phản thấp).
- Kiểm chứng: so nhãn giả với đồng thuận ≥ 3 người của vòng 1 (precision/recall thật). Kiểm tra thêm xem nhãn giả có
  tái tạo được thứ hạng yolov8n ↔ yolo11m mà người đã xác định ở vòng 1 không.
- Mọi kết quả trên vòng 2 đều được ghi là "so với nhãn giả", không phải chỉ số ground truth.
- Không bao giờ nạp sẵn nhãn giả cho người gán vòng 2.

**Dự báo va chạm (1.276 video dev; held-out không được nạp).**

- Thời điểm sự kiện và thời điểm cảnh báo sớm nhất là **nhãn người của Nexar**, chỉ mang sang, không tạo lại.
- AI chỉ tạo các trường sau:
  - quỹ đạo, chuyển động tương đối, TTC thô (từ độ giãn kích thước hộp);
  - "tín hiệu nguy hiểm quan sát được đầu tiên": làn xe (bottom-centre x ∈ [0,30; 0,70], y > 0,45) và
    TTC < 1,5 s (hoặc cắt làn và TTC < 3 s) duy trì ≥ 0,3 s, chỉ xét trước thời điểm sự kiện;
  - mức rủi ro (chỉ dựa trên TTC);
  - dự đoán V3 (OOF: mô hình không được huấn luyện trên chính video đó).
- Không có bằng chứng thì tín hiệu đầu tiên là `UNKNOWN`. Không tự sinh thời điểm.
- Kiểm chứng tín hiệu đầu tiên so với `time_of_alert` của người: độ phủ, sai lệch thời gian, và tỉ lệ báo động thô trên video âm.

**QC tự động.** Gồm:
- mức đồng ý giữa các nguồn; ổn định theo thời gian;
- tính hợp lý vật lý: nhảy tâm hộp > 0,25 khung/bước, tỉ lệ kích thước/bước ngoài [0,6; 1,6];
- trùng lặp (aHash); nhất quán track (ID trùng, đổi nhóm lớp); phân tích bỏ sót (2 họ thấy, họ thứ 3 không);
- OOD (kNN trên embedding SigLIP so với 400 khung dev, ngưỡng là phân vị 95 % của chính tập tham chiếu).

**Downstream (một giả thuyết, khai báo trước).**

- H-DS: cửa sổ dương được huấn luyện mà video **chưa có** tín hiệu nguy hiểm AI nào tính đến lúc cửa sổ kết thúc thì nhận
  trọng số 0,5. Các cửa sổ khác giữ trọng số 1.
- So sánh: V3 bag (5 seed) với V3 có trọng số (5 seed), cùng fold và cùng mẫu, OOF trên dev, bootstrap theo cặp.
- Đạt nếu khoảng tin cậy của ΔS loại trừ 0.
- EXT-CONFIRM đã dùng, nên kết quả dương cũng chỉ ở mức "dev". V3 trong sản phẩm không thay đổi.

## Kết luận KHÔNG được rút ra

- Mức đồng thuận giữa các mô hình không phải mức đồng thuận giữa người.
- Chỉ số đo so với nhãn giả không phải chỉ số ground truth.
- Không dùng nhãn do một mô hình tạo để chứng minh chính mô hình đó đúng.
- Độ khó do máy ước lượng không phải độ khó người cảm nhận. Câu hỏi đó cần K3 có người thật.

## Kết quả lần chạy 1 (2026-12-10) — `data/auto_annotation_v2/`

**Điểm lệch so với khai báo (ghi nhận, không giấu)**
- Che khuất chỉ đo ở khung đích, vì độ sâu chỉ tính ở khung đó, nên không có kiểm tra ổn định theo thời gian.
- Thêm một cổng QC sau khi thấy kết quả kiểm chứng: trường máy nào không phân biệt được video dương với video âm theo nhãn
  người (chênh lệch tỉ lệ ≤ 0,20) thì không được `ACCEPT`. Cổng này hạ các trường "tín hiệu đầu tiên", "mức rủi ro" (dev)
  và chỉ báo rủi ro K3, vì cùng phương pháp TTC thô.

**Số liệu**
- 4.001 nhãn máy: 853 `ACCEPT`, 3.148 `UNCERTAIN`/`UNKNOWN`; 828 mục có bất đồng giữa các mô hình.
- K3: 66,7 % `ACCEPT`.
  - Kappa giữa các phiếu: ánh sáng 0,28–0,42; nhoè ≈ 0 với SigLIP; vật nhỏ 0,08–0,50; che khuất 0,44–0,78.
  - Độ khó: kappa có trọng số giữa O và M là 0,31 (v1: 0,10), Spearman 0,30 (p < 0,001); 14 clip OOD.
- Ảnh đêm, đo so với **nhãn người vòng 1**:
  - nhãn giả `ACCEPT`: precision 0,93, recall 0,62;
  - nhãn giả tái tạo đúng thứ hạng yolo11m > yolov8n: chênh F1 0,176, so với 0,245 theo nhãn người.
  - Vòng 2 (chỉ so với nhãn giả): chênh 0,157.
- Va chạm (dev), đo so với **nhãn người Nexar**:
  - tín hiệu AI đầu tiên phủ 50 % video dương nhưng cũng bật ở 54 % video âm, và sớm hơn mốc cảnh báo của người 8,7 s
    (trung vị) → **không đạt**;
  - V3 OOF: phủ 40 %, sai lệch trung vị −0,4 s.
- Downstream H-DS: ΔS = −0,0005, CI [−0,030; +0,020] → **không đạt**. V3 giữ nguyên.
