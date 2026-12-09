# SafeDrive V4: mô hình rủi ro theo thời gian thế hệ mới (báo cáo nghiên cứu, chỉ dev)

Ngày 09/12/2026. Toàn bộ thí nghiệm chỉ dùng 1.276 video dev (638 có sự kiện, 638 lái bình thường, 6,52 giờ lái bình thường). Không nạp held-out (file chia bị vá để `test`/`test_ext` rỗng, có assert). Lõi V3 (`src/`) không bị sửa; N3-07A, E9–E11 và các protocol đã khóa không bị đụng tới.

## 1. Câu hỏi và kết luận

**Câu hỏi:** đặc trưng thời gian dài hơn, mô hình chuỗi, dự đoán đa mốc, loss anticipation, khai thác mẫu khó và chọn mẫu theo N3-07A có cải thiện **cảnh báo sớm** so với V3 đóng băng không?

**Kết luận: không.** Không mô hình mới nào vượt V3 có ý nghĩa ở cùng mức cảnh báo sai. Khi chọn mô hình trung thực (lồng chéo trên 38 ứng viên), điểm cảnh báo còn thấp hơn V3: S = 0,138 so với 0,160, hiệu −0,022 [95 % CI −0,042; +0,017]. **V3 vẫn là lõi sản phẩm.** Không đề xuất mở held-out.

## 2. Thiết kế

- **Đơn vị chia:** video; dùng đúng 5 fold của nghiên cứu V3 (`run_ew_study.Study`, seed 13, phân tầng theo nhãn). Mọi nhánh sinh chuỗi điểm OOF trên cùng lưới thời gian (bước 2 = 0,2 s).
- **Chấm điểm:** đúng định nghĩa V3 (`src/evaluation/early_warning.alarm_onsets`, cảnh báo hợp lệ trong 5 s trước sự kiện, k = 3 bước liên tiếp, ngưỡng thấp nhất có FA/h ≤ ngân sách). Chỉ số chính đã khai báo trước: S = trung bình recall ở 5/10/20 FA/h. Kèm EDR@1/2/3 s, thời gian báo trước trung vị, mAP cửa sổ trên đúng các cửa sổ đánh giá OOF của V3, ECE sau Platt cross-fit, bootstrap ghép cặp 2.000 lần theo video.
- **Chọn mô hình:** lồng chéo, với mỗi fold ngoài, chọn ứng viên có S tốt nhất trên 4 fold còn lại rồi áp lên fold đó. Bảng mô tả bên dưới (từng nhánh trên toàn dev) **lạc quan**; con số trung thực là dòng "chọn lồng chéo".
- **Kiểm tra nhãn thời gian** (`safedrive_v4/temporal/labels.audit`): 0 sự kiện ngoài clip, 0 cảnh báo sau sự kiện, 0 sự kiện trước 2 s, 0 video dương thiếu thời điểm, 0 video âm có thời điểm.
- **Nhãn:** nhãn của bộ dữ liệu Nexar (nhãn video và thời điểm sự kiện). Không dùng nhãn mô phỏng (Oracle của N3-07A) hay nhãn người của bộ ảnh đêm.

## 3. Các nhánh

| Nhánh | Mô tả |
|---|---|
| `v3` | Công thức V3: LightGBM, motion + diff + rel_none, cửa sổ 1 s, L7 dense negatives |
| `lgbm_ms` | LightGBM, cửa sổ 1 s + 3 s, thêm quan hệ đã bù chuyển động camera (rel_h) và ego-motion; 1.440 đặc trưng |
| `lgbm_ms_mine_unce` / `_rand` | + 4.000 mẫu âm thêm, chọn theo (xác suất + độ lệch của 3 mô hình) với giới hạn 8 mẫu/video, cách nhau ≥ 1 s (ý tưởng N3-07A), so với chọn ngẫu nhiên cùng ngân sách và cùng giới hạn |
| `gru`, `tcn`, `tcn_gru` | Mô hình chuỗi nhân quả (test: đầu ra tại t không phụ thuộc bước sau t), 96 kênh/bước, 4 đầu ra 1/2/3/5 s, BCE có pos_weight; TCN 56 nghìn tham số |
| `tcn_early` | Loss thưởng dự đoán sớm (trọng số dương 1 + lead/h) |
| `tcn_ohem` | Khai thác mẫu âm khó trực tuyến (nhân 3 trọng số top 10 % mẫu âm từ epoch 4) |
| `tcn_long` | 40 epoch, gấp đôi số đoạn cắt |
| `tcn_nogap` / `tcn_nocomp` | Ablation: bỏ 6 kênh xử lý mất phát hiện / bỏ quan hệ đã bù camera và ego-motion |
| `fuse_v3_*` | Trung bình CDF điểm (trên điểm âm OOF gộp) của V3 và một nhánh mới, không có trọng số học |
| `*_y11m` | Như trên nhưng trên đặc trưng trích bằng yolo11m |

Lưu ý: lượt đầu của loss anticipation (`tcn_eal`, trọng số exp(−max(0, lead − h))) là **vô hiệu do lỗi thiết kế**, vì nhãn dương của đầu h đã có lead ≤ h nên trọng số luôn bằng 1. Kết quả của nó trùng `tcn` và bị loại khỏi phân tích; `tcn_early` là bản sửa.

## 4. Kết quả (OOF dev; với mô hình chuỗi chỉ ghi đầu ra có S cao nhất)

| Nhánh (đầu ra) | S | Recall @5 / 10 / 20 FA/h | EDR@2 s (10 FA/h) | Lead trung vị (s) | mAP cửa sổ | ECE | Hiệu S so với V3 [95 % CI] |
|---|---|---|---|---|---|---|---|
| v3 (2 s) | **0,160** | 0,100 / 0,166 / 0,215 | 0,036 | 0,78 | 0,607 | 0,020 | — |
| v3_y11m (2 s) | 0,166 | 0,121 / 0,163 / 0,215 | 0,022 | 0,52 | 0,631 | 0,017 | +0,006 [−0,031; +0,039] |
| lgbm_ms (2 s) | 0,143 | 0,067 / 0,133 / 0,227 | 0,038 | 0,80 | 0,614 | 0,021 | −0,018 [−0,043; +0,022] |
| lgbm_ms_mine_unce (2 s) | 0,141 | 0,067 / 0,133 / 0,221 | 0,042 | 0,93 | 0,626 | 0,019 | −0,020 [−0,035; +0,029] |
| lgbm_ms_mine_rand (2 s) | 0,144 | 0,061 / 0,136 / 0,235 | 0,036 | 0,83 | 0,619 | 0,017 | −0,016 [−0,045; +0,025] |
| lgbm_ms_mine_rand_y11m (2 s) | 0,159 | 0,080 / 0,141 / 0,255 | 0,033 | 0,73 | 0,651 | 0,020 | −0,002 [−0,032; +0,042] |
| tcn (2 s) | 0,144 | 0,069 / 0,139 / 0,223 | 0,020 | 0,60 | 0,530 | 0,013 | −0,017 [−0,048; +0,038] |
| gru (1 s) | 0,117 | 0,056 / 0,110 / 0,185 | 0,017 | 0,62 | 0,526 | 0,024 | −0,043 [−0,083; +0,001] |
| tcn_gru (2 s) | 0,112 | 0,060 / 0,099 / 0,179 | 0,011 | 0,67 | 0,544 | 0,028 | −0,048 [−0,086; +0,000] |
| tcn_early (2 s) | 0,130 | 0,061 / 0,132 / 0,197 | 0,020 | 0,67 | 0,528 | 0,023 | −0,030 [−0,066; +0,017] |
| tcn_ohem (1 s) | 0,139 | 0,072 / 0,135 / 0,208 | 0,013 | 0,51 | 0,537 | 0,022 | −0,022 [−0,052; +0,029] |
| tcn_long (3 s) | 0,084 | 0,042 / 0,086 / 0,122 | 0,025 | 0,83 | 0,415 | 0,012 | **−0,077 [−0,115; −0,036]** |
| tcn_nogap (2 s) | 0,134 | 0,063 / 0,130 / 0,208 | 0,020 | 0,63 | 0,549 | 0,026 | −0,027 [−0,066; +0,018] |
| tcn_nocomp (3 s) | 0,112 | 0,039 / 0,125 / 0,171 | 0,022 | 0,68 | 0,509 | 0,021 | **−0,049 [−0,084; −0,004]** |
| fuse_v3_tcn (2 s) | 0,160 | 0,089 / 0,154 / 0,238 | 0,014 | 0,65 | 0,593 | 0,034 | +0,000 [−0,027; +0,038] |
| fuse_v3_lgbmunc (2 s) | 0,163 | 0,074 / 0,169 / 0,246 | 0,038 | 0,78 | 0,635 | 0,023 | +0,003 [−0,019; +0,032] |
| **Chọn lồng chéo (38 ứng viên)** | **0,138** | | | | | | **−0,022 [−0,042; +0,017]** |

Fold ngoài chọn: v3, fuse_v3_tcn, fuse_v3_tcn, fuse_v3_lgbmunc, v3. Không có ứng viên nào được chọn ổn định.

## 5. Ablation và nhận xét

1. **Mô hình chuỗi kém LightGBM.** TCN tốt nhất (S 0,144); GRU và TCN+GRU kém hơn rõ. Huấn luyện lâu hơn làm kém đi có ý nghĩa (−0,077), là dấu hiệu quá khớp: dữ liệu (638 video sự kiện) quá ít cho mô hình học biểu diễn.
2. **Đầu ra đa mốc:** các đầu 3 s và 5 s cho thời gian báo trước dài hơn (tới 2 s trung vị ở TCN+GRU 5 s) nhưng recall thấp hơn nhiều; không có đầu nào cải thiện EDR@2 s ở cùng FA/h.
3. **Loss sớm, OHEM:** không giúp (−0,030, −0,022).
4. **Bù chuyển động camera quan trọng:** bỏ rel_h + ego làm TCN kém đi có ý nghĩa (−0,049). Kênh mất phát hiện giúp nhẹ (bỏ đi: −0,010 so với TCN, không có ý nghĩa).
5. **Chọn mẫu âm theo N3-07A không hơn ngẫu nhiên** ở cùng ngân sách (S 0,141 so với 0,144; mAP 0,626 so với 0,619).
6. **mAP tăng nhưng cảnh báo không tăng.** Nhiều nhánh LightGBM mới có mAP cửa sổ cao hơn V3 (tới 0,651 với yolo11m) mà S không tăng. mAP đo xếp hạng ở vài mốc gần sự kiện; cảnh báo phụ thuộc vào việc điểm của video sự kiện vượt **các đỉnh cao nhất** của video bình thường trong 6,52 giờ (ở 10 FA/h chỉ cho phép khoảng 65 lần báo sai). Cải thiện trung bình không đổi được phần đuôi này.
7. **Hiệu chỉnh xác suất:** mọi nhánh đều có ECE thấp (0,012–0,036) sau Platt cross-fit, nên hiệu chỉnh không phải điểm nghẽn.

## 6. Giới hạn của dữ liệu hiện tại

- 638 video sự kiện: khoảng tin cậy của hiệu S rộng khoảng ±0,03–0,04, nên cải thiện dưới khoảng 0,03 không phân biệt được.
- Video bình thường là các clip ngắn đã chọn (6,52 giờ), nên ngưỡng ở 5–10 FA/h bị quyết định bởi vài chục đỉnh điểm.
- Tín hiệu trước sự kiện trong camera hành trình rất yếu ở 2–3 s (EDR@2 s ≤ 0,04 với mọi mô hình), phù hợp với kiểm toán cũ (AUC trước sự kiện 0,63).
- Chưa có dữ liệu lái thật của chính camera này (0 giờ).

## 7. Tốc độ

TCN: 56 nghìn tham số, khoảng 0,005 ms/bước khi chạy cả video trên GPU RTX 3050; với chế độ trực tiếp, mỗi bước là một lần chạy tích chập trên 31 bước gần nhất, không đáng kể so với detector (yolov8n 9 ms, yolo11m 17 ms/khung). LightGBM nhiều tầng tốn gấp khoảng 2,7 lần số đặc trưng của V3 (1.440 so với 528).

## 8. Phương án tích hợp vào SafeDrive V4

- **Giữ nguyên V3 làm lõi sản phẩm.** Không ứng viên nào đạt điều kiện "cải thiện rõ ràng trên dev", nên không khóa ứng viên và không mở held-out.
- Ứng viên gần nhất là `fuse_v3_lgbmunc` (S +0,003, CI chứa 0, mAP 0,635). Nếu muốn, có thể chạy ở **chế độ bóng** (shadow): tính song song, ghi log, không hiển thị cảnh báo, để thu bằng chứng trên dữ liệu lái thật.
- Gói `safedrive_v4/temporal/` để lại làm khung nghiên cứu tái lập được cho khi có thêm dữ liệu.
- Hướng có khả năng tạo khác biệt: thêm video sự kiện và giờ lái bình thường (đặc biệt từ chính camera này), nhãn thời điểm cảnh báo do người xác nhận, rồi chạy lại cùng khung này.

## 9. Tái lập

```
python -m pytest -q tests/test_v4_temporal.py          # tính nhân quả, nhãn đa mốc, quy tắc ngân sách, chọn lồng chéo
python -m scripts.run_temporal_study                   # V3, LightGBM, GRU/TCN/TCN+GRU, ablation, khai thác mẫu, yolo11m
python -m scripts.run_temporal_extra                   # loss sớm đã sửa, TCN dài, ghép V3, chọn lồng chéo trên mọi nhánh
```

Kết quả: `experiments/v4/temporal/results.json`, `results_extra.json`; chuỗi điểm OOF trong `experiments/v4/temporal/streams/`. Cần `data/processed/features` (yolov8n) và, cho các nhánh `_y11m`, `data/processed/features_y11m` (trích bằng `scripts/run_extract_y11m.py`).
