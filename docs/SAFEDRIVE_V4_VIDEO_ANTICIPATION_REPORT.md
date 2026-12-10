# SafeDrive V4 — Temporal video learning & early collision anticipation — báo cáo cuối (dev)

**Phạm vi:** mọi số liệu là **đánh giá nội bộ OOF trên 1.276 video dev** (638 dương), chia theo video, 5 fold `st.fold`, mẫu huấn luyện V3, ensemble 5 seed, bootstrap ghép cặp theo video (1000 lần, seed 0). Không mở held-out, không chạy lại EXT-CONFIRM, không dùng nhãn TTC giả, không sửa protocol cũ; V3 frozen. Khai báo trước: [SAFEDRIVE_V4_FINAL_DEV_VALIDATION_PREREG.md](SAFEDRIVE_V4_FINAL_DEV_VALIDATION_PREREG.md).

## 1. Kết luận

**Không có mô hình mới nào đủ điều kiện thay V3.** Tiêu chí khai báo trước (CI95 ΔS so với V3 loại trừ 0, Recall@10 và EDR@2s@10 không giảm, late fusion phải hơn nhánh đối chứng) không được nhánh nào đạt.

- **VideoMAE trên toàn bộ dev: âm**, khớp với pilot. Ứng viên khai báo trước `vmae:late` ΔS −0,015 [−0,063; +0,014]; `rel2+vmae late` +0,008 [−0,027; +0,049], thấp hơn cả nhánh đối chứng (+0,010). So với nhánh rel2+depth+DINOv2 late, `vmae:late` kém rõ: ΔS −0,060 [−0,095; −0,010].
- Nhánh mạnh nhất vẫn là rel2 + depth + DINOv2 (S 0,181 khai báo trước / 0,192 hậu kiểm, xem §3). CI của ΔS chạm 0 và EDR@2s@10 giảm nhẹ → không đạt.
- Mục tiêu brief không đạt: S ≥ 0,200 (tốt nhất 0,192), R@10 ≥ 25 % (tốt nhất 17,7 %), EDR@2s ≥ 10 % (tốt nhất 3,8 % ở 10 FA/h; 8,2 % ở 20 FA/h).
- Theo yêu cầu, không mở rộng thêm thí nghiệm.

## 2. VideoMAE

### 2.1 Trích xuất và kiểm tra

| Mục | Giá trị |
|---|---|
| Checkpoint | `MCG-NJU/videomae-small-finetuned-kinetics`, revision `1bf2b82c809609f5df1ea7648aee577e2e486b63`, `pytorch_model.bin` sha256 `d69585904fec…bcfc` |
| Tiền xử lý | 16 khung @10 Hz nhân quả (đệm bằng khung đầu), mỗi 0,5 s, 224×224 toàn khung INTER_AREA, chuẩn hoá ImageNet, fp16, mean-pool last_hidden_state → 384-d |
| Schema | `data/processed/features_vmae/<id>.npz` {steps int32 = 0, 5, 10…; emb float16 (N, 384)} |
| Pilot (400) | 400/400 file, 0 lỗi, 3/3 video tính lại trùng từng bit |
| Toàn bộ dev | 1.276/1.276 file, 0 lỗi schema/độ phủ/NaN, 3/3 video tính lại trùng từng bit |
| Hash | sha256 từng file, trọng số, config, script: `experiments/v4/video/vmae_manifest_{pilot,all}.json` |
| Kiểm tra cặp | luồng V3 của lần chạy VideoMAE trùng hoàn toàn luồng V3 của `all_rdd_bag5` và `all_full_bag5` |

### 2.2 Kết quả — pilot 400 video (đã báo trước) và toàn bộ dev

| Arm | S pilot | ΔS pilot [CI95] | S dev | ΔS dev [CI95] | R@10 dev | EDR@2s@10 dev |
|---|---|---|---|---|---|---|
| V3 (5 seed) | 0,100 | — | 0,147 | — | 0,150 | 0,027 |
| Đối chứng V3 + V3 seed khác | 0,090 | −0,010 [−0,024; 0,015] | 0,157 | +0,010 [−0,014; 0,027] | 0,176 | 0,030 |
| vmae early | 0,078 | −0,022 [−0,059; 0,027] | 0,134 | −0,014 [−0,059; 0,018] | 0,119 | 0,017 |
| **vmae late** *(khai báo trước)* | 0,067 | −0,033 [−0,071; 0,028] | 0,132 | −0,015 [−0,063; 0,014] | 0,111 | 0,033 |
| vmae residual | 0,003 | −0,097 [−0,144; −0,036] | 0,131 | −0,016 [−0,054; 0,013] | 0,125 | 0,030 |
| rel2 early | 0,092 | −0,008 [−0,038; 0,039] | 0,179 | +0,031 [−0,003; 0,062] | 0,177 | 0,038 |
| rel2 late | 0,100 | 0,000 [−0,035; 0,055] | 0,176 | +0,029 [−0,016; 0,050] | 0,168 | 0,027 |
| rel2 residual | 0,060 | −0,040 [−0,077; 0,010] | 0,175 | +0,028 [−0,015; 0,054] | 0,171 | 0,033 |
| rel2+vmae early | 0,073 | −0,027 [−0,066; 0,020] | 0,176 | +0,028 [−0,016; 0,069] | 0,163 | 0,033 |
| **rel2+vmae late** *(khai báo trước)* | 0,068 | −0,032 [−0,069; 0,015] | 0,156 | +0,008 [−0,027; 0,049] | 0,157 | 0,036 |
| rel2+vmae residual | 0,027 | −0,073 [−0,124; −0,014] | 0,173 | +0,026 [−0,023; 0,052] | 0,138 | 0,019 |

Đọc: thêm VideoMAE không giúp V3 và kéo rel2 xuống (rel2 early 0,179 → rel2+vmae early 0,176; rel2 late 0,176 → rel2+vmae late 0,156). Kết quả: `experiments/v4/newinfo/result_all_vmae_bag5.json`, `result_pilot_vmae_bag5.json`.

## 3. Hai con số S = 0,181 và S = 0,192

| S | Nhánh | Lần chạy | Trạng thái |
|---|---|---|---|
| 0,181 | late fusion V3 + (rel2 + depth + DINOv2 + MobileNet) | `all_full_bag5` | **ứng viên khai báo trước** (PERF_PLAN giai đoạn 2) |
| 0,192 | late fusion V3 + (rel2 + depth + DINOv2) | `all_rdd_bag5` | **hậu kiểm**: MobileNet bị bỏ *sau khi* thấy nhánh mb âm; không được dùng làm bằng chứng xác nhận |

Cả hai dùng cùng luồng V3 (đã kiểm tra trùng từng giá trị). ΔS so với V3: +0,033 [−0,006; +0,069] và +0,044 [−0,005; +0,070].

## 4. Đánh giá tại 20 FA/h (cùng video, cùng quy tắc V3: k = 3, warm-up 1 s, ngưỡng thấp nhất có FA/h ≤ 20, lead tối đa 5 s)

| Arm | FA/h thực | Recall@20 | EDR@1s | EDR@2s | EDR@3s | Lead trung vị / trung bình khi trúng (s) |
|---|---|---|---|---|---|---|
| V3 | 18,6 | 0,240 | — | 0,055 | — | 0,83 / 1,30 |
| Đối chứng | 19,2 | 0,241 | 0,107 | 0,055 | 0,033 | 0,85 / 1,31 |
| rel2 early | 18,0 | 0,270 | 0,116 | 0,063 | 0,036 | 0,81 / 1,32 |
| all late 0,181 (khai báo trước) | 19,1 | 0,301 | 0,121 | 0,074 | 0,042 | 0,81 / 1,35 |
| rdd late 0,192 (hậu kiểm) | 18,9 | 0,304 | 0,116 | 0,071 | 0,039 | 0,75 / 1,27 |
| vmae late | 19,1 | 0,204 | — | 0,069 | — | 1,24 / 1,67 |
| rel2+vmae early | 19,2 | 0,276 | — | 0,082 | — | 0,92 / 1,47 |
| rel2+vmae late | 18,6 | 0,249 | — | 0,067 | — | 0,93 / 1,47 |

Bootstrap ghép cặp so với V3 tại 20 FA/h:

| Arm | ΔRecall@20 [CI95] | ΔEDR@2s@20 [CI95] |
|---|---|---|
| Đối chứng | +0,002 [−0,021; 0,016] | 0,000 [−0,009; 0,012] |
| rel2 early | +0,030 [−0,002; 0,071] | +0,008 [−0,006; 0,032] |
| all late 0,181 (khai báo trước) | **+0,061 [+0,013; +0,101]** | +0,019 [−0,009; 0,043] |
| rdd late 0,192 (hậu kiểm) | +0,064 [−0,002; 0,109] | +0,016 [−0,016; 0,045] |
| vmae late | −0,036 [−0,073; 0,014] | +0,014 [−0,011; 0,041] |
| rel2+vmae early | +0,036 [−0,015; 0,087] | **+0,027 [+0,003; +0,056]** |
| rel2+vmae late | +0,009 [−0,027; 0,068] | +0,013 [−0,008; 0,047] |

Cách đọc đúng: hai ô in đậm có CI loại trừ 0, nhưng (i) Recall@20 và EDR@2s@20 **không phải** chỉ số của tiêu chí khai báo trước; (ii) có khoảng 13 nhánh × 5 chỉ số được so, nên vài CI loại trừ 0 là điều có thể xảy ra do ngẫu nhiên; (iii) rel2+vmae early không phải ứng viên khai báo trước và S của nó không hơn V3 có ý nghĩa. **Không tuyên bố cải thiện.** Điểm đáng ghi nhận là nhánh "all late" khai báo trước có tín hiệu nhất quán ở 20 FA/h — một giả thuyết để kiểm định trên dữ liệu mới, không phải kết luận.

VideoMAE late đẩy lead trung vị lên 1,24 s nhưng vì nó bắt được ít sự kiện hơn (Recall@20 0,204 so với 0,240); EDR@2s không tăng có ý nghĩa.

## 5. Phân tích dữ liệu

Nguồn: `experiments/v4/video/final_dev_validation.json` (mục `label_ceiling`, `analysis`), định nghĩa trong file khai báo trước.

**Trần nhãn.** Mốc cảnh báo do người gán đứng trước va chạm: P10 0,68 s, P25 0,98 s, trung vị 1,42 s, P75 2,10 s, P90 2,86 s. Chỉ **27,0 %** video dương có mốc ≥ 2 s (74,6 % ≥ 1 s). Vì nhãn huấn luyện bám theo mốc này, EDR@2s bị chặn trên khoảng 27 % kể cả với mô hình hoàn hảo theo nhãn.

**AUC theo thời gian trước va chạm** (điểm tại sự kiện − τ so với mọi điểm của video âm):

| τ (s) | 0 | 0,5 | 1 | 1,5 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|---|---|
| V3 | 0,878 | 0,858 | 0,820 | 0,775 | **0,733** | 0,685 | 0,655 | 0,632 |
| rdd late | 0,903 | 0,884 | 0,846 | 0,802 | **0,764** | 0,718 | 0,688 | 0,667 |

Mô hình tốt nhất chỉ dịch cả đường cong lên khoảng 0,03; tốc độ suy giảm theo τ không đổi.

**Kết cục ở 10 và 20 FA/h** (638 video dương):

| Mô hình | Mức | Bỏ sót | Muộn (< 2 s) | Sớm (≥ 2 s) |
|---|---|---|---|---|
| V3 | 10 FA/h (7,4 thực) | 542 | 79 | 17 |
| V3 | 20 FA/h (18,6 thực) | 485 | 118 | 35 |
| rdd late | 10 FA/h (9,1 thực) | 526 | 96 | 16 |
| rdd late | 20 FA/h (18,9 thực) | 444 | 149 | 45 |

**Nhóm bỏ sót và nhóm muộn:**
- Phần lớn dương là **bỏ sót**, không phải muộn: ngưỡng FA/h thấp buộc ngưỡng điểm cao.
- Theo nhóm lead người (V3, 20 FA/h): lead người ≥ 2 s → 122 bỏ sót / 45 muộn / 5 sớm. Ngay cả khi người thấy nguy hiểm sớm, mô hình phần lớn vẫn bỏ sót hoặc báo muộn.
- Theo điều kiện: tỷ lệ trúng gần 0 ở Dark (17/18 bỏ sót) và Bright (7/7), nhưng n nhỏ. Highway kém hơn Urban (V3 20 FA/h: Highway 118/139 bỏ sót, không có cảnh báo sớm; Urban 297/409).
- **Có track ở giữa khung hình trong 2 s cuối:** 606/638 video dương. Chỉ 32 video bỏ sót không có track trung tâm → lỗi chủ yếu không do bộ phát hiện bỏ sót vật thể.

**Thiếu tín hiệu quan sát được** (điểm cao nhất trong 5 s trước va chạm ≤ trung vị điểm cao nhất của video âm):
- V3: **209/638 (32,8 %)** video dương — toàn bộ 209 đều bị bỏ sót ở 10 và 20 FA/h.
- rdd late: 156/638 (24,5 %) — cũng toàn bộ bị bỏ sót.
- Tức khoảng một phần tư đến một phần ba sự kiện không để lại dấu vết nào mà các đặc trưng hiện có phân biệt được với lái xe bình thường; với nhóm này không cách kết hợp mô hình nào giúp được.

## 6. Tổng hợp các họ phương pháp

| Họ phương pháp | Nguồn kết quả | Kết quả so với V3 |
|---|---|---|
| Tổng hợp thời gian (đa thang W) | **kế thừa**, commit c141c2a | không vượt V3 |
| GRU / TCN nhẹ trên chuỗi đặc trưng cũ | **kế thừa**, commit c141c2a | không vượt V3 |
| Optical flow (đặc trưng flow) | **kế thừa**, commit ea75a5f (pilot) | không cải thiện, bị loại |
| rel2, depth, DINOv2 (early/late/residual) | ea75a5f + chạy lại đánh giá 20 FA/h đợt này | dương nhưng CI chạm 0 |
| VideoMAE-small (early/late/residual, ± rel2) | **đợt này**, pilot + toàn bộ dev | âm |
| Temporal attention | **chưa thử** | — |
| TCN trên chuỗi VideoMAE | **chưa thử** | — |
| Dự đoán quỹ đạo học được (learned trajectory prediction) | **chưa thử** (chỉ có TTC hình học trong N3-07A-AI, không phân biệt được dương/âm, không dùng làm nhãn) | — |

Ba hướng chưa thử được bỏ theo chỉ đạo "không mở rộng nếu không có tín hiệu cải thiện"; lý do kỹ thuật (embedding VideoMAE tuyến tính đã âm, mô hình chuỗi trên đặc trưng cũ đã âm) là lập luận, không phải số đo.

## 7. Chi phí tính toán (RTX 3050 Laptop)

| Thành phần | Chi phí |
|---|---|
| V3 (motion + diff, LightGBM) | CPU, ≪ thời gian thực |
| VideoMAE-small | 53 clip/s, 0,26 GB VRAM; trích toàn bộ dev 3.456 s cho 876 video mới (≈ 3,9 s/video gồm giải mã, ≈ 10× nhanh hơn thời gian thực) |
| depth + DINOv2 + MobileNet (+ giải mã) | ~36 ms/khung fp16, ~18 % GPU ở 5 Hz; rel2 ~9 ms/khung CPU (PERF_REPORT) |
| Ablation VideoMAE toàn dev, 5 seed | ~25 phút CPU |

## 8. Tái lập

```
python -m scripts.extract_videomae --ids all
python -m scripts.vmae_verify --ids all --recompute 3
python -m scripts.run_newinfo_study --ids all --sources vmae,rel2 --fusion early,late,residual --seeds 42,43,44,45,46 --tag all_vmae_bag5
python -m scripts.eval_budget20 --vmae
python -m scripts.temporal_info_analysis
```
Log: `experiments/v4/log_vmae.txt`, `log_vmae_all.txt`, `log_vmae_study.txt`, `log_final.txt`, `log_eval20.txt`. Kết quả: `experiments/v4/newinfo/result_{pilot,all}_vmae_bag5.json`, `experiments/v4/video/{final_dev_validation,final_dev_validation_pre_vmae,analysis,vmae_manifest_pilot,vmae_manifest_all}.json`. Đặc trưng và luồng điểm (`data/`, `streams_*.pkl`) không commit.

## 9. Bước tiếp theo

1. **Nhãn "thời điểm sớm nhất có thể nhận ra nguy hiểm"** do 2 người gán độc lập (~300 video dương): đòn bẩy duy nhất nâng trần EDR@2s. Không dùng nhãn máy.
2. **Thêm giờ lái xe bình thường** (~25 giờ video âm) để thu hẹp CI của S; hiện ngưỡng 10 FA/h chỉ dựa trên khoảng 65 cảnh báo sai.
3. Khi có dữ liệu độc lập mới: khoá trước **một** ứng viên (all late khai báo trước, hoặc rel2 early) và kiểm định cả S lẫn Recall@20 — tín hiệu ở 20 FA/h trong §4 là giả thuyết cần xác nhận.
4. V3 tiếp tục là mô hình sản phẩm.
