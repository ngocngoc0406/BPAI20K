# Detector đêm: trạng thái đo bằng nhãn thật (06/12/2026)

## Bước 1 — Chờ dữ liệu người
Đối chiếu key của gói hiện hữu bằng heldout_ids(): 50 ảnh thuộc 30 video dev, giao held-out bằng 0. Pool gốc có 2.815 khung từ 41 video đêm. Bốn gói đầu ra là cùng một bộ ảnh, không phải 200 quan sát. Thời điểm kiểm tra không có bốn bản trả COCO và danh sách ảnh mỗi người đã xem hết trong gói. Bộ K3 khác và box dự đoán không phải GT của bộ này.

Runner: từ gốc repo chạy `python -m scripts.night_detector_qc --returns data/n3_night/returns/index.json`. Index là mảng bốn object, ví dụ một phần tử: `{"id":"A","coco":"A.json","reviewed":"A-reviewed.txt"}`. Mỗi TXT một tên ảnh như N001.jpg mỗi dòng, do người gán xác nhận. Chỉ tính trên giao danh sách từng cặp. Dùng ghép một-một IoU ≥0,5; mẫu số tỉ lệ sai loại là số cặp box khớp, IoU lấy trung bình theo box. Không có cặp khớp thì hai chỉ số không xác định. Số box chỉ có bên trái/phải không phải FN/FP cho đến khi reviewer phân xử. Chưa tạo GT đồng thuận hoặc xác nhận schema trên CVAT thật.

## Bước 2–4 — Không có số trước/sau
| Đo trên dev | Baseline | Sau thay đổi | CI |
|---|---|---|---|
| Precision/recall detector đêm | Chưa có GT | Chưa chạy | Không tính được |
| Recall theo lớp/kích thước | Chưa có GT | Chưa chạy | Không tính được |
| Chỉ số va chạm OOF | Chưa chạy trong nhiệm vụ này | Không có detector mới | Không tính được |

Không có bằng chứng để hạ ngưỡng, đổi NMS hay fine-tune. Không vẽ đường PR giả. Khi có GT: bootstrap theo video, dùng so sánh ghép cặp; ghi riêng phần khôi phục được khi hạ ngưỡng và phần vẫn không khớp ở ngưỡng thấp nhất đã thử (không gọi là bỏ sót tuyệt đối). Bộ chỉ gồm ảnh đêm; muốn phân tầng theo che khuất và mức sáng cần reviewer bổ sung thuộc tính, không dùng uncertain thay cho occlusion. Không dùng kết quả held-out cũ làm baseline dev.

## Quyết định
- Chờ bốn COCO độc lập + danh sách đã xem; reviewer xác nhận tập cuối.
- Gói hiện tại phủ 30/41 video đêm. Nếu mở rộng, ưu tiên các video chưa góp ảnh trước khi tăng số khung/video; giữ tầng lấy ngẫu nhiên riêng với tầng bất đồng cao. Chưa tạo gói mới, chưa có CI về lợi ích mở rộng. Con số khoảng 12 ảnh bất đồng cao là mô tả do chủ dự án cung cấp, không phải số lỗi GT.
- Chưa xin mở held-out; chưa có ứng viên qua kiểm tra dev. Với 112 ca nguy hiểm, chênh dưới 2–3 điểm phần trăm recall chỉ khoảng 2–3 ca, không đủ để diễn giải chắc chắn nếu thiếu CI ghép cặp.
- Thu ≥10 giờ lái thật là quyết định đánh giá ngoài mẫu riêng, không thay cho gán box đêm.

## Kiểm thử
Hai test fixture QC đã đạt. Chúng không đóng góp nhãn hoặc số đo nghiên cứu. Không sửa lõi V3, N3-07A hay protocol cũ.
Bộ pytest đầy đủ: **699 passed, 3 warnings**, 1.991,12 giây (33 phút 11 giây). Không có test thất bại.

## Cập nhật 08/12/2026: kết quả sơ bộ từ 4 người gán nhãn

Cả 4 bản nhãn (Người gán 1, Người gán 2, Người gán 3, Người gán 4) đã về. Đồng thuận giữa người: F1 0,48–0,83 với mọi hộp, 0,79–0,90 nếu chỉ tính hộp từ 2500 px² trở lên. Nguyên nhân lệch chính là vật nhỏ: Người gán 3 vẽ 310 hộp (43 % dưới 1000 px²), người khác 110–159. Quy tắc CVAT mục 3 đã thêm ngưỡng 1000 px². Công cụ: `scripts/night_pairwise_report.py`.

Nhãn chuẩn **sơ bộ, chưa phân xử bằng người** (`scripts/night_detector_eval.py`): hộp có ≥ 3/4 người cùng vẽ (IoU ≥ 0,5) và diện tích ≥ 1000 px² -> 109 hộp (101 Car, 6 Truck, 2 Pedestrian); 248 nhóm có 1–2 người ủng hộ bị bỏ qua (detection trùng chúng không tính đúng/sai). Chỉ có 2 người đi bộ nên số liệu về người đi bộ không có ý nghĩa thống kê.

YOLOv8n sản phẩm (imgsz 640), IoU ≥ 0,5:

| Ngưỡng điểm | Recall | Precision | Đúng lớp trong số khớp |
|---|---|---|---|
| 0,25 (hiện dùng) | 0,49 | 0,71 | 0,94 |
| 0,15 | 0,62 | 0,57 | 0,96 |
| 0,05 | 0,79 | 0,30 | 0,94 |

Recall ở ngưỡng 0,25 theo kích thước: 1000–2500 px² 0,33; 2500–10000 px² 0,47; ≥ 10000 px² 0,56. Vật lớn cũng bị sót nhiều: nhiều xe lớn vẫn được phát hiện đúng (IoU 0,8–0,95) nhưng với điểm chỉ 0,05–0,11, nên bị ngưỡng 0,25 loại. Detector thiếu tự tin ban đêm. Chưa có CI (chỉ 50 ảnh, 30 video); đây là số mô tả, chưa kết luận.

### Quét cấu hình detector (`scripts/night_detector_sweep.py`, chỉ dev, 50 ảnh / 30 video)

Chọn ngưỡng điểm bằng leave-one-video-out, so với baseline (yolov8n, 640, ngưỡng 0,25, F1 0,576) bằng bootstrap theo video.

| Cấu hình | F1 (CV) | Hiệu so với baseline [95 % CI] |
|---|---|---|
| yolov8n 640, ngưỡng ~0,18–0,23 | 0,588 | +0,012 [−0,036; +0,058] |
| yolov8n 960 | 0,587 | +0,011 [−0,096; +0,138] |
| yolov8n 1280 | 0,477 | −0,099 [−0,212; +0,011] |
| yolo11n 640 | 0,632 | +0,056 [−0,020; +0,129] |
| yolo11n 960 | 0,599 | +0,023 [−0,100; +0,150] |
| yolo11n 1280 | 0,523 | −0,053 [−0,155; +0,047] |

Kết luận: **không cấu hình nào có bằng chứng tốt hơn baseline** (mọi CI chứa 0). Chỉ hạ ngưỡng thì recall tăng nhưng số dương tính giả tăng theo, F1 gần như không đổi. Tăng cỡ ảnh vào 1280 có xu hướng làm kém đi. yolo11n 640 là ứng viên duy nhất đáng thử lại trên bộ nhãn lớn hơn. Đổi detector hoặc ngưỡng làm đổi đặc trưng V3 nhìn thấy, nên cần đánh giá lại toàn bộ trên dev trước khi dùng; chưa làm.

### Kiểm tra gợi ý tự động (08/12/2026)

Hộp trùng khít detector (IoU ≥ 0,9 với một hộp của YOLO): Người gán 1 14 %, Người gán 2 25 %, Người gán 3 5 %, Người gán 4 17–19 %. Không ai có dấu hiệu bám theo detector; Người gán 4 nằm trong khoảng của những người còn lại. Toạ độ số nguyên: Người gán 3 97 %, Người gán 2 49 %, Người gán 4 45 %, Người gán 1 4 %, tức là do cách vẽ/mức phóng to của từng người, không phải dấu hiệu gợi ý tự động. Phần ghi chú giống văn mẫu trong phiếu độ khó của Người gán 4 là chuyện khác và không ảnh hưởng nhãn hộp.

### Nhãn chuẩn sơ bộ (`scripts/night_consensus_export.py`)

Xuất `data/n3_night/dong_thuan/instances_consensus.json` (COCO 1.0): 109 hộp (102 Car, 5 Truck, 2 Pedestrian) trên 50 ảnh, 15 ảnh không có hộp. Quy tắc: ≥ 3/4 người cùng vẽ, diện tích ≥ 1000 px², lớp theo đa số. Một hộp hoà phiếu (N049, Truck 2 / Car 2) được phân xử Car vì là xe bán tải (quy tắc mục 2). 248 nhóm chỉ 1–2 người vẽ hoặc dưới 1000 px² được liệt kê trong `uncertain.csv`, không đưa vào. Bốn file gốc của người gán không bị sửa.

### Thử fine-tune nhẹ (`scripts/night_detector_finetune_cv.py`, 5-fold theo video, yolo11n, đóng băng 10 lớp, 40 epoch, lr 0,0005)

| Ngưỡng điểm | Gốc: recall / precision / F1 | Sau fine-tune: recall / precision / F1 | Hiệu F1 [95 % CI] |
|---|---|---|---|
| 0,25 | 0,53 / 0,74 / 0,62 | 0,30 / 0,81 / 0,44 | **−0,18** [−0,27; −0,09] |
| 0,15 | 0,68 / 0,57 / 0,62 | 0,41 / 0,59 / 0,49 | **−0,13** [−0,22; −0,04] |

Fine-tune trên ~40 ảnh làm detector **kém đi rõ rệt** (CI loại trừ 0): recall giảm gần một nửa. Nguyên nhân có thể gồm quá ít dữ liệu, các vật 1–2 người vẽ hoặc dưới 1000 px² bị huấn luyện như nền, và 102/109 hộp là Car. Không dùng hướng này ở quy mô hiện tại. Chỉ nên thử lại khi có nhiều nhãn hơn (vòng 2 và các vòng sau), kèm xử lý vùng "không chắc" thành vùng bỏ qua thay vì nền.

### Thử detector lớn hơn, lật ảnh, ghép detector (`scripts/night_detector_ideas.py`, 08/12/2026)

Cùng giao thức (ngưỡng chọn bằng leave-one-video-out, bootstrap theo video, baseline yolov8n/640/0,25 có F1 0,576; 50 ảnh đêm, 30 video dev, nhãn chuẩn sơ bộ). So sánh ~20 biến thể nên khoảng tin cậy riêng lẻ chỉ là bằng chứng yếu.

| Biến thể | Recall | Precision | F1 (CV) | Hơn baseline [95 % CI] |
|---|---|---|---|---|
| yolo11m + lật ảnh | 0,78 | 0,87 | **0,82** | +0,245 [0,18; 0,31] |
| ghép yolo11s + yolo11m, lật ảnh | 0,72 | 0,90 | 0,80 | +0,22 [0,12; 0,32] |
| ghép yolo11s + yolo11m | 0,78 | 0,75 | 0,77 | +0,19 [0,12; 0,27] |
| yolo11m | 0,75 | 0,75 | 0,75 | +0,18 [0,10; 0,25] |
| yolo11s | 0,65 | 0,68 | 0,67 | +0,09 [0,01; 0,17] |
| yolo11n | 0,56 | 0,73 | 0,63 | +0,06 [−0,02; 0,13] |
| ngưỡng theo độ sáng (11m) | 0,76 | 0,78 | 0,77 | +0,19 (không hơn ngưỡng chung) |

Detector càng lớn càng tốt; ngưỡng theo độ sáng và ghép bản nhỏ không giúp thêm. Tốc độ GPU RTX 3050 ở 640: yolov8n 8,9 ms, yolo11n 10,7 ms, yolo11m 17,2 ms mỗi khung (lật ảnh nhân đôi). Đây là kết quả mô tả trên dev nhỏ, **chưa dùng được cho sản phẩm**: V3 được huấn luyện trên đặc trưng của yolov8n, nên đổi detector đòi hỏi trích lại đặc trưng toàn bộ dev, huấn luyện/đánh giá lại và xin phép đổi lõi đóng băng. Trọng số mới (yolo11s, yolo11m) nằm trong `models/`, chưa commit.

## Hệ thống chung: V3 trên đặc trưng yolo11m (`scripts/compare_y11m_v3.py`, 09/12/2026)

Trích lại đặc trưng cho 1.276 video dev bằng yolo11m (`data/processed/features_y11m`, 0 lỗi), huấn luyện lại đúng công thức V3 (motion + diff + rel_none, W = 1 s, L7, k = 3), 5-fold OOF với cùng fold và cùng cửa sổ cho hai bên. Không nạp held-out; không sửa `src/`.

| Chỉ số (OOF dev) | V3 yolov8n | V3 yolo11m | Hiệu (yolo11m − yolov8n) |
|---|---|---|---|
| mAP cửa sổ | 0,617 | 0,643 | **+0,026**, 95 % CI [+0,001; +0,050] |
| ROC AUC | 0,823 | 0,838 | |
| Recall @ 5 / 10 / 20 FA/h | 0,099 / 0,166 / 0,234 | 0,118 / 0,118 / 0,212 | |
| Điểm cảnh báo S (bootstrap ghép cặp) | | | +0,004, 90 % CI [−0,023; +0,029] |
| EDR @ 1 / 2 / 3 s (10 FA/h) | 0,06 / 0,04 / 0,02 | 0,03 / 0,02 / 0,01 | |
| mAP cửa sổ, video đêm + chạng vạng (339 cửa sổ, mô tả) | 0,538 | 0,591 | |

Kết luận: detector lớn hơn làm **xếp hạng rủi ro tốt hơn có ý nghĩa** (mAP +0,026, CI loại trừ 0; đêm tăng nhiều hơn), nhưng **không cải thiện cảnh báo**: điểm S gần như không đổi, recall @ 10 FA/h điểm ước lượng còn thấp hơn và cảnh báo sớm (EDR) kém hơn. Chưa đủ để đổi sản phẩm; nếu muốn dùng cần chỉnh lại ngưỡng/logic cảnh báo cho đặc trưng mới và đánh giá lại, rồi mới cân nhắc chấm held-out một lần.

### Chỉnh lại logic cảnh báo cho yolo11m (`scripts/tune_alert_y11m.py`, chỉ dev)

Lưới: k (số bước liên tiếp) 1–6 × làm mượt EMA α ∈ {1; 0,7; 0,5; 0,35; 0,2}; ngưỡng lấy theo ngân sách FA/h như giao thức cũ. (k, α) chọn **lồng chéo** theo 5 fold video; V3 yolov8n được chỉnh y hệt.

| | S (TB recall @5/10/20 FA/h) | Recall @5 / 10 / 20 | EDR @1 / 2 / 3 s (10 FA/h) |
|---|---|---|---|
| V3 yolov8n, k = 3, α = 1 (sản phẩm) | 0,160 | 0,100 / 0,166 / 0,215 | 0,060 / 0,036 / 0,022 |
| V3 yolov8n, chỉnh lồng chéo | 0,160 (cả 5 fold chọn lại k = 3, α = 1) | như trên | như trên |
| V3 yolo11m, k = 3, α = 1 | 0,166 | 0,121 / 0,163 / 0,213 | 0,041 / 0,022 / 0,009 |
| V3 yolo11m, chỉnh lồng chéo (k = 2 hoặc 3, α = 1) | 0,157 | 0,094 / 0,149 / 0,227 | — |
| V3 yolo11m, tốt nhất trên toàn dev (lạc quan, k = 2, α = 0,7) | 0,169 | | 0,036 / 0,017 / 0,008 |

Hiệu S ghép cặp: yolo11m đã chỉnh − sản phẩm = −0,004 [−0,057; +0,028]; yolo11m k = 3 − sản phẩm = +0,005 [−0,033; +0,037].

Kết luận: **chỉnh logic cảnh báo không giúp**. Recall ở cùng mức cảnh báo sai không khác V3 hiện tại, và cảnh báo sớm (EDR, thời gian báo trước trung vị 0,5 s so với 0,8 s) còn kém hơn. Điều kiện "cảnh báo trên dev cải thiện rõ ràng" **không đạt**, nên không chấm held-out và không đổi sản phẩm. Phần mAP tăng (+0,026) là xếp hạng cửa sổ tốt hơn nhưng không chuyển thành cảnh báo tốt hơn.
