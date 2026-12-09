# Giai đoạn tăng hiệu suất cảnh báo (khai báo trước khi chạy, 09/12/2026)

Mục tiêu (dev, OOF, đúng định nghĩa V3): S ≥ 0,200 (hướng tới 0,250); recall @10 FA/h ≥ 0,25; EDR@2 s @10 FA/h ≥ 0,10; FA/h không tăng (so ở cùng ngân sách 5/10/20 FA/h); chạy realtime.

Giao thức cố định:
- 1.276 video dev, 5 fold video của nghiên cứu V3; held-out không được nạp. Metric không đổi (`src/evaluation/early_warning.alarm_onsets`, k = 3, cửa sổ hợp lệ 5 s, ngưỡng thấp nhất có FA/h ≤ ngân sách).
- Mọi siêu tham số, trọng số ensemble, tập đặc trưng đều chọn **lồng chéo**: chỉ dùng video của fold ngoài khác (hoặc fold trong của tập huấn luyện), rồi đánh giá trên fold ngoài. Con số báo cáo chính là con số lồng chéo.
- So sánh với V3 bằng bootstrap ghép cặp theo video (2.000 lần).

Ngân sách: Optuna 25 lần thử × 3 fold trong × 5 fold ngoài; CatBoost/XGBoost mỗi loại 1 cấu hình mặc định + 1 cấu hình đã chỉnh; ensemble/stacking chỉ trên chuỗi OOF đã có; chọn đặc trưng theo nhóm (≤ 12 tổ hợp). Tổng thời gian máy ≤ khoảng 8 giờ.

Tiêu chí tích hợp: hiệu S lồng chéo so với V3 có 95 % CI loại trừ 0 **và** recall @10 không giảm **và** EDR@2 s không giảm. Nếu không đạt sau toàn bộ ngân sách: dừng thử mô hình, báo cáo nguyên nhân và dữ liệu cần bổ sung.

## Mục 7 — Phân tích lỗi của V3 (dev OOF, ngưỡng tại 10 FA/h = 0,709; `experiments/v4/v3_error_analysis.json`)

| Nhóm (638 video dương) | Số video | Tỉ lệ |
|---|---|---|
| Cảnh báo sớm ≥ 2 s | 23 | 3,6 % |
| Cảnh báo < 2 s trước va chạm | 83 | 13,0 % |
| Gần đạt: điểm vượt ngưỡng nhưng chưa đủ k = 3 bước liên tiếp | 79 | 12,4 % |
| Muộn: chỉ vượt ngưỡng sau thời điểm va chạm | 86 | 13,5 % |
| Bỏ sót: điểm thấp suốt 5 s trước va chạm | 367 | 57,5 % |

- Nhóm bỏ sót chiếm đa số ở mọi bối cảnh (Urban, Highway, Sub-urban; Normal, Dark, Twilight). Đỉnh điểm số trước va chạm của nhóm này chỉ ngang trung vị đỉnh điểm của video âm (hạng 0,45), tức mô hình không phân biệt được chúng với lái xe bình thường; đây không phải chuyện chỉnh ngưỡng hay k.
- Bộ phát hiện không phải nguyên nhân chính: chỉ 5 % video dương không có xe nào được phát hiện trong 2 s cuối. Video bỏ sót vẫn có trung bình 2,35 xe nhưng tín hiệu "phình to" (looming) yếu (0,62 so với 0,98 ở nhóm muộn).
- Thời điểm tín hiệu rất sát va chạm: 42 % đỉnh điểm nằm trong 0,5 s cuối. Mốc "thời điểm có thể cảnh báo" do người gán nhãn đánh dấu chỉ sớm hơn va chạm 1,42 s (trung vị); chỉ 27 % sự kiện có mốc này ≥ 2 s. Vì vậy mục tiêu EDR@2 s 10–15 % gần chạm mức trần mà chính nhãn cho phép.
- Gợi ý: phần lớn sự kiện (cắt ngang, phanh gấp phía trước) chỉ lộ rõ trong khoảng 1 s cuối với đặc trưng hình học hiện có. Muốn tăng nhiều cần thông tin mới (ngữ cảnh hình ảnh, quỹ đạo dài hơn, tốc độ xe chủ) hoặc thêm dữ liệu, không chỉ đổi mô hình.

## Giai đoạn 2 — Thông tin đầu vào mới (khai báo trước khi đánh giá trên toàn bộ dev)

Kết quả pilot (400 video dev, V3 học trên cùng tập; S rất nhiễu vì chỉ có khoảng 1,4 giờ video âm, nên dựa chủ yếu vào window mAP):
- Late fusion phải so với nhánh đối chứng "V3 + V3 khác seed" (Δ mAP +0,012), không so với V3 trần.
- Optical flow bù chuyển động camera: early fusion −0,012, late fusion +0,014 (≈ đối chứng) → **loại**.
- MobileNetV3: early −0,011, late +0,030 → chỉ giữ trong tổ hợp late fusion.
- Độ sâu (+0,017 / +0,019), DINOv2 (0,000 / +0,030, S early 0,120 so với 0,068), rel2 (+0,006 / +0,024) → giữ.

Đánh giá trên toàn bộ dev (1.276 video, ensemble 5 seed cho mọi nhánh, gồm cả V3 và nhánh đối chứng), với các nguồn rel2, depth, dino, mb, kết hợp early và late. **Hai ứng viên chính được khai báo trước:** `all:late` và `all:early`. Các nhánh đơn nguồn chỉ dùng để mô tả. Tiêu chí tích hợp vẫn như cũ (CI của ΔS so với V3 loại trừ 0, Recall@10 và EDR@2 s không giảm). Với late fusion còn yêu cầu thêm ΔS so với nhánh đối chứng phải > 0.
