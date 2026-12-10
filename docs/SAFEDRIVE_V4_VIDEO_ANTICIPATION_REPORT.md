# SafeDrive V4 — Temporal video learning & early collision anticipation (dev only)

Phạm vi: chỉ 1.276 video dev (638 dương), chia theo video, 5 fold `st.fold`, nested; không chạm held-out, không dùng EXT-CONFIRM lần hai, không dùng nhãn TTC giả làm ground truth. V3 frozen giữ nguyên trong sản phẩm.

## 1. Kết luận ngắn

- **Không mô hình video nào vượt V3 một cách đáng tin cậy.** VideoMAE (nguồn chuyển động học sâu thật sự mới) cho ΔS âm ở cả 3 kiểu fusion trên pilot; không mở rộng sang toàn bộ dev.
- Mô hình tốt nhất trên dev vẫn là **V3 + rel2 + depth + DINOv2 (late fusion), S = 0,192** (V3 bag5: 0,147) — nhánh rel2/depth/DINOv2 ở ea75a5f và PERF_REPORT §3.3, chưa nhánh nào có CI loại trừ 0, chưa đạt tiêu chí tích hợp; **V3 tiếp tục là mô hình sản phẩm**.
- Không đạt mục tiêu nào: S ≥ 0,200 (tốt nhất 0,192), R10 ≥ 25 %, EDR@2s ≥ 10 % (V3: 17/638 = 2,7 %).
- Nguyên nhân chính không nằm ở kiến trúc mô hình mà ở **tín hiệu và nhãn**: xem §3.

## 2. Thí nghiệm đã chạy (rẻ → đắt)

| Họ phương pháp | Nơi chạy | Kết quả so với V3 |
|---|---|---|
| Tổng hợp thời gian (đa thang W, thống kê trượt) | c141c2a, full dev | không vượt V3 |
| GRU / TCN nhẹ trên chuỗi đặc trưng | c141c2a, full dev | không vượt V3 |
| Khai thác âm khó | c141c2a | không vượt V3 |
| Optical flow (đặc trưng flow) | ea75a5f, pilot | không cải thiện |
| rel2 (quan hệ đối tượng), depth, DINOv2 | ea75a5f, full dev, bag5 | rel2 early +0,031 [−0,003; +0,062]; all late +0,033 [−0,006; +0,069]; rdd late S 0,192 — CI chưa loại trừ 0 |
| **VideoMAE-small (Kinetics), mới** | pilot 400 video, bag5 | **âm** (bảng dưới) |
| Temporal attention / TCN trên chuỗi VideoMAE | không chạy | bỏ qua có chủ đích: embedding tuyến tính đã âm, chuỗi học sâu trên cùng tín hiệu đã âm ở c141c2a |
| Dự đoán quỹ đạo / TTC | N3-07A-AI | TTC kích hoạt ở 50 % dương và 54 % âm → không phân biệt, bị cổng QC hạ cấp |

### VideoMAE pilot (400 video, 5 seed bag, paired bootstrap 1000)

| Arm | S | R@10 | EDR@2s@10 | win mAP | ΔS vs V3 [CI95] | P(tốt hơn) |
|---|---|---|---|---|---|---|
| V3 | 0,100 | 0,090 | 0,025 | 0,546 | — | — |
| ctrl: V3 + V3 seed khác (late) | 0,090 | 0,080 | 0,020 | 0,546 | −0,010 [−0,024; 0,015] | 0,37 |
| +vmae early | 0,078 | 0,055 | 0,015 | 0,502 | −0,022 [−0,059; 0,027] | 0,20 |
| +vmae late | 0,067 | 0,055 | 0,015 | 0,551 | −0,033 [−0,071; 0,028] | 0,16 |
| +vmae residual | 0,003 | 0,000 | 0,000 | 0,420 | −0,097 [−0,144; −0,036] | 0,00 |
| +rel2 early | 0,092 | 0,100 | 0,015 | 0,548 | −0,008 [−0,038; 0,039] | 0,45 |
| +rel2 late | 0,100 | 0,105 | 0,025 | 0,564 | 0,000 [−0,035; 0,055] | 0,67 |
| +rel2 residual | 0,060 | 0,055 | 0,020 | 0,527 | −0,040 [−0,077; 0,010] | 0,08 |
| +rel2+vmae early | 0,073 | 0,050 | 0,010 | 0,510 | −0,027 [−0,066; 0,020] | 0,14 |
| +rel2+vmae late | 0,068 | 0,040 | 0,015 | 0,563 | −0,032 [−0,069; 0,015] | 0,09 |
| +rel2+vmae residual | 0,027 | 0,010 | 0,005 | 0,461 | −0,073 [−0,124; −0,014] | 0,00 |

Đọc: mọi arm có VideoMAE đều kém hơn cả nhánh đối chứng (chỉ thêm seed V3). Thêm VideoMAE vào rel2 làm rel2 xấu đi. Residual luôn tệ nhất (học phần dư của V3 chỉ khuếch đại nhiễu). Pilot nhỏ (CI rộng ±0,05) nên không loại trừ hiệu ứng dương nhỏ, nhưng không có lý do để trả 1.276 × 3,7 s GPU cho full dev. Kết quả: `experiments/v4/newinfo/result_pilot_vmae_bag5.json`.

## 3. Phân tích lỗi và tính khả thi cảnh báo sớm 2 s

Nguồn: `scripts/temporal_info_analysis.py` → `experiments/v4/video/analysis.json` (OOF, full dev).

- **Nhãn giới hạn EDR**: thời điểm cảnh báo do người gán đứng trước va chạm trung vị **1,42 s** (P25 0,98; P75 2,10). Chỉ **27 %** video dương có cảnh báo người ≥ 2 s. EDR@2s vì vậy bị chặn trên khoảng 27 % ngay cả với mô hình hoàn hảo theo nhãn.
- **Tín hiệu suy giảm nhanh khi lùi thời gian**: AUC điểm V3 tại (sự kiện − τ) so với video âm: 0,879 (0 s) → 0,821 (1 s) → **0,736 (2 s)** → 0,635 (5 s). Mô hình rdd cao hơn đều ~0,03 ở mọi τ — tức nguồn mới chỉ dịch cả đường cong lên, không kéo dài tầm nhìn.
- **Ở 10 FA/h**, V3: 542 bỏ sót, 79 cảnh báo muộn (<2 s), 17 sớm (≥2 s); lead trung vị khi trúng 0,73 s. 6 % video âm có ít nhất một báo động. Ngưỡng 10 FA/h buộc ngưỡng rất cao → phần lớn dương bị bỏ sót, không phải bị báo muộn.
- **Theo điều kiện**: bỏ sót tập trung ở Normal/Urban/Clear (vì đó là phần lớn dữ liệu); tỷ lệ trúng ở Dark/Bright gần 0, nhưng n nhỏ. Video có cảnh báo người ≥ 2 s không dễ hơn (140/172 bỏ sót).

Vì sao VideoMAE không giúp: embedding Kinetics mean-pool mã hoá *loại hành động* trong toàn khung, không mã hoá hình học tương đối ego–đối tượng (khoảng cách, tốc độ tiếp cận) — thứ duy nhất có giá trị dự báo ở đây; sau PCA 16 chiều trên ~600 dương/fold, phần thông tin hữu ích nhỏ hơn phương sai thêm vào.

## 4. Chi phí tính toán (RTX 3050 Laptop)

| Thành phần | Chi phí |
|---|---|
| V3 (motion+diff, LightGBM) | CPU, ≪ thời gian thực |
| VideoMAE-small, 16 khung @10 fps, mỗi 0,5 s | 53 clip/s GPU, 0,26 GB VRAM; 3,7 s/video gồm giải mã (~10× thời gian thực) |
| depth+DINOv2+MobileNet (+giải mã) | ~36 ms/khung fp16 → ~18 % GPU ở 5 Hz; rel2 ~9 ms/khung CPU (PERF_REPORT) |

Realtime không phải điểm nghẽn; độ chính xác mới là điểm nghẽn.

## 5. Tái lập

```
python -m scripts.temporal_info_analysis
python -m scripts.extract_videomae --ids pilot          # -> data/processed/features_vmae/*.npz (không commit)
python -m scripts.run_newinfo_study --ids pilot --sources vmae,rel2 --fusion early,late,residual --seeds 42,43,44,45,46 --tag pilot_vmae_bag5
```
Pilot ids: `data/processed/features_vis/pilot_ids.json`. PCA fit chỉ trên khung train của từng fold. Model: `MCG-NJU/videomae-small-finetuned-kinetics`.

## 6. Bước tiếp theo đề xuất

1. **Nhãn trước sự kiện tốt hơn** là đòn bẩy lớn nhất cho EDR@2s: gán bởi người "thời điểm nguy hiểm có thể nhận biết sớm nhất" (khác thời điểm cảnh báo hiện tại). Cần người gán — không dùng nhãn TTC máy.
2. Đặc trưng hình học có giám sát (bbox track + depth → khoảng cách/tốc độ tiếp cận cho đối tượng phía trước) thay vì embedding toàn cục.
3. Báo cáo thêm điểm vận hành 20 FA/h cho kịch bản cảnh báo sớm, vì 10 FA/h chặn recall.
4. Chỉ cân nhắc tích hợp rdd sau khi xác nhận trên tập độc lập mới (EXT-CONFIRM đã dùng).
