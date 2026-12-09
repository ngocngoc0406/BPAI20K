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

## Giai đoạn 3 — Dữ liệu công khai bổ sung (khai báo trước khi tải, 09/12/2026)

Nguồn: hai tập test của chính bộ Nexar (`nexar-ai/nexar_collision_prediction`), cùng giấy phép Nexar Open Data License mà dự án đã chấp nhận, cùng camera và domain. test-public có 667 clip (334 dương / 333 âm), test-private có 679 clip. Mỗi clip dài khoảng 10 s, clip dương kết thúc trước sự kiện 0,5 / 1,0 / 1,5 s (`time_to_accident`). Nhãn lấy từ `solution.csv` và `metadata.csv` của Nexar (do con người gán, không phải nhãn AI). Tên file không trùng với tập train; trùng nội dung sẽ được kiểm tra bằng hash ảnh trước khi dùng.

Phân vai (cố định trước khi xem bất kỳ kết quả nào trên các tập này):
- **EXT-DEV = test-public:** được dùng để phát triển (thêm dữ liệu huấn luyện, đánh giá phụ).
- **EXT-CONFIRM = test-private:** khoá. Chỉ dùng **một lần** để đánh giá xác nhận các ứng viên đã khoá (V3 so với ứng viên), với cùng metric (S trên các clip, k = 3, cửa sổ hợp lệ 5 s, thời điểm sự kiện = cuối clip + time_to_accident).
- Held-out 224 video của dự án vẫn **không được mở**.

Lưu ý về metric trên clip 10 s: clip dương chỉ chứa phần trước sự kiện, nên recall trên clip đo khả năng cảnh báo trước khi clip kết thúc. Lead time tối đa vì vậy bị giới hạn bởi độ dài clip, và EDR được tính từ thời điểm sự kiện suy ra. Giờ âm của EXT-CONFIRM chỉ khoảng 0,9 giờ, nên S trên tập này rất nhiễu. Chỉ số chính cho xác nhận là **AUC/AP theo clip** (điểm lớn nhất trong 2 s cuối của clip), kèm Recall ở ngưỡng FA/h đã chọn trên dev.

### Giai đoạn 3 — Quy tắc chấm trên tập ngoài (khai báo trước, trước khi tải xong dữ liệu)

- **Đường cơ sở:** mô hình sản phẩm V3 đóng băng (`models/safedrive_v3`, LightGBM × 5) dùng nguyên trạng.
- **Ứng viên:** tối đa 2, được khoá (cấu hình, seed, trọng số, hash) **trước** khi chạy trên EXT-CONFIRM. Ứng viên được huấn luyện trên toàn bộ dev
  bằng đúng công thức đã đánh giá OOF.
- **Điểm theo clip:** giá trị lớn nhất của chuỗi điểm trong 1,0 s cuối clip (nhân quả, chỉ dùng dữ liệu tới cuối clip).
- **Chỉ số chính:**
  - AP và AUC theo clip trên toàn bộ clip;
  - mAP chính thức của thử thách Nexar (AP theo từng nhóm time_to_accident 0,5 / 1,0 / 1,5 s rồi lấy trung bình; cách xử lý clip âm theo
    `evaluate_submission.py` của Nexar).
- **Chỉ số phụ:** recall theo clip ở ngưỡng tương ứng 10 FA/h **lấy từ OOF dev** (cố định, không chọn lại trên tập ngoài).
- **So sánh:** bootstrap ghép cặp theo clip, 2.000 lần. Ứng viên được coi là "xác nhận" nếu 95 % CI của ΔAP **và** ΔAUC đều loại trừ 0 trên EXT-CONFIRM.
- **So sánh với nghiên cứu khác:** BADAS (arXiv 2510.14876) báo AP / AUC trên n = 1.344 clip test Nexar (BADAS-Open 0,86 / 0,88; FCW ADAS
  0,58 / 0,64; DSTA 0,53 / 0,54). Chỉ so trực tiếp với số AP / AUC trên **cả 1.344 clip**. Cách tính của họ có thể khác chi tiết (bài báo không
  nói rõ), nên đây là so sánh tham khảo.

## Kết quả Giai đoạn 3 (dữ liệu ngoài Nexar test) — 2026-12-10

- Trùng lặp: 261/1.344 clip trùng nguồn với video train (aHash, kiểm chứng tương quan khung 0,59–0,89 so với đối chứng ≤0,57) → loại khỏi huấn luyện và xác nhận. Việc băm khung có đọc cả video held-out, chỉ để dò trùng (không dùng nhãn/chỉ số).
- Thêm 559 clip EXT-DEV vào huấn luyện (OOF dev, 5 seed): ÂM. V3 0,147→0,130; rel2 early 0,179→0,170; rdd late 0,192→0,177; rdd early 0,188→0,178. Không dùng.
- Ứng viên khóa (chỉ dev): C1 v3_rel2_early, C2 v3_rdd_late (experiments/v4/lock/).
- EXT-DEV (559 clip): V3 AP 0,761/AUC 0,785; C1 0,769/0,790; C2 0,763/0,796 — CI chứa 0.
- EXT-CONFIRM (chạy MỘT lần, 524 clip): V3 AP 0,812/AUC 0,818/mAP 0,561; C1 0,814/0,810/0,559 (ΔAP +0,002 [−0,021; 0,027], ΔAUC −0,008); C2 0,832/0,835/0,563 (ΔAP +0,019 [−0,020; 0,061], ΔAUC +0,017 [−0,012; 0,049]). Không ứng viên nào đạt tiêu chí xác nhận → V3 giữ nguyên trong sản phẩm.
- Ngưỡng dev 10 FA/h không chuyển được sang Nexar (recall clip 1–4 %) do lệch miền (clip ~10 s, kết thúc trước va chạm).
