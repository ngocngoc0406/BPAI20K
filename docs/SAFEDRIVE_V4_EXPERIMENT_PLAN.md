# SafeDrive AI V4: Kế hoạch thí nghiệm và kết quả

Mọi thí nghiệm dùng nguyên giao thức v3. Các giả thuyết và quy tắc nghiệm thu được công bố **trước** khi chạy. Mọi kết quả đều
được báo cáo, kể cả kết quả không cải thiện.

## Kết luận
| Giả thuyết | Kiểm định | Kết luận |
|---|---|---|
| **H1** Tri thức giao thông + scene graph động cải thiện biểu diễn tương tác và dự đoán rủi ro | Ablation kết hợp đặc trưng SG / KG, mô hình chỉ dùng đồ thị, và GNN theo thời gian, so với v3 (§3, §4) | **Không được ủng hộ.** Không cấu hình nào hơn v3. Mô hình chỉ dùng đồ thị và GNN kém hơn rõ rệt |
| **H2** Suy luận đồ thị có xét bất định hạn chế ảnh hưởng của lỗi nhận thức | Huấn luyện trên dữ liệu sạch; đánh giá OOF trên track sạch và track có lỗi nhận thức; bootstrap ghép cặp của chênh lệch mức suy giảm giữa A3 và A2 (§5) | **Không được ủng hộ.** ΔS CI 90 % [−0.035, 0.004]; ΔmAP ≈ 0 |
| **H3** XAI dựa trên bằng chứng trung thực / kiểm chứng được hơn so với chỉ dùng độ quan trọng đặc trưng | Các chỉ số trung thực, ổn định, hợp lệ, toàn vẹn và đầy đủ trên 145 cảnh báo held-out (§6) | **Được ủng hộ một phần.** Xem §6 |
| **H4** Cảnh báo thích ứng giảm báo động giả mà vẫn giữ khả năng phát hiện | So sánh các chính sách ở cùng ngân sách báo động giả; tham số chọn trên dev, held-out đánh giá một lần (§7) | **Không được ủng hộ.** Cổng bằng chứng làm giảm recall; cổng độ tin cậy chọn trên dev không thay đổi gì trên held-out |

**Quyết định.** Bộ dự đoán của sản phẩm vẫn là mô hình v3 đóng băng.
- **V4 bổ sung vào sản phẩm:**
  - lớp giải thích và bằng chứng;
  - các trạng thái bất định (INSUFFICIENT_EVIDENCE, HIGH thận trọng, DEGRADED_INPUT);
  - Near-Miss Intelligence;
  - app duy nhất.
- **Những phần này không cải thiện khả năng phát hiện.** Giá trị của chúng là minh bạch, trung thực về bất định và có thể xem
  xét lại. Giá trị đó được đo ở §6, nó không phải là cải thiện phát hiện.

## 1. Giao thức
- **Dữ liệu.** Nexar dashcam collision prediction (Moura và cộng sự 2025).
  - Dev: 1.276 video, chia 5 fold theo video (seed 13).
  - Held-out: 224 video (test 60 + test_ext 164). Mỗi cấu hình được báo cáo chỉ đánh giá trên held-out một lần, và held-out
    không bao giờ được dùng để lựa chọn.
- **Mức chia.** Theo video, không bao giờ theo khung hình.
- **Nhãn L7.** Mẫu dương kết thúc 0.3–2.0 s trước sự kiện; mỗi video bình thường có 40 mẫu âm dày đặc. W = 1 s, k = 3, không
  dùng EMA.
- **Không dùng thông tin tương lai.** Đặc trưng tại t chỉ dùng các bước ≤ t (đã kiểm thử).
- **Chỉ số.**
  - Theo cửa sổ: Nexar mAP (AP ở 0.5 / 1.0 / 1.5 s), ROC-AUC, PR-AUC, precision / recall / F1, Brier, ECE.
  - Theo luồng:
    - recall ở 5 / 10 / 20 FA/h, với ngưỡng lấy từ luồng OOF dev;
    - EDR@1/2/3 s (recall cảnh báo sớm);
    - thời gian báo trước trung vị;
    - tỉ lệ bỏ sót sự kiện = 1 − recall.
- **Điểm chính.** S = trung bình recall@{5, 10, 20} FA/h trên luồng OOF dev.
- **Quy tắc nghiệm thu ("tốt hơn A0").** Đạt một trong hai:
  - CI 90 % bootstrap ghép cặp theo video của ΔS > 0; hoặc
  - S không kém hơn (cận dưới CI > −0.02) **và** CI 95 % của ΔmAP ghép cặp > 0.
- **Chốt kiểm tra tái lập.** A0 phải tái lập chính xác v3, và đã tái lập:
  - OOF mAP 0.6170491; recall@5/10/20 là 0.0987 / 0.1661 / 0.2335;
  - held-out mAP 0.6198, ROC-AUC 0.816, ECE 0.028, recall@10 0.116 ở 8.70 FA/h.

  Script H2 / H4 dừng nếu A0 không tái lập được. Nó đã bắt được một lỗi: dùng một bộ sinh số ngẫu nhiên mới cho mỗi lần rút thay
  vì dùng chung. Lần chạy sai đã bị loại và chạy lại.

## 2. Cấu hình (đánh số theo đặc tả sản phẩm V4)
| ID | Đầu vào dự đoán | Mô hình |
|---|---|---|
| A0 | Đặc trưng v3 (chuyển động + hiệu khung hình + tín hiệu tương tác, 528) | LightGBM (công thức v3) |
| A1 | A0 + scene graph động (SG, 288) | LightGBM |
| A2 | A0 + suy luận knowledge graph (KG, độ tin cậy thường, 120) | LightGBM |
| A3 | A0 + suy luận KG có xét bất định (KGU, subjective logic, 136) | LightGBM |
| A4 | A0 + SG + KG (936) | LightGBM |
| A5 | A0 + SG + KGU (dự đoán có KG dẫn hướng, 952) | LightGBM |
| A6 | Sản phẩm: bộ dự đoán v3 + bằng chứng KGU + trạng thái bất định + XAI + cảnh báo thích ứng | v3 đóng băng + các lớp V4 |
| B-* | Baseline trên đặc trưng v3: hồi quy logistic, random forest, XGBoost, chỉ chuyển động; R-GCN theo thời gian + GRU (hướng B) | — |
| W0.5 / W2.0 | A4 với cửa sổ đồ thị 0.5 / 2.0 s | LightGBM |

Có ba hướng:
- **Hướng A** (kết hợp đặc trưng): A1–A5.
- **Hướng B:** GNN.
- **Hướng C** (lai: đồ thị + suy luận KG + bộ dự đoán theo thời gian + bất định): A5 / A6.

## 3. Kết quả OOF trên dev (1.276 video)
Các lần chạy:
- `experiments/v4/ablation_20261123_182909/` (vòng 1)
- `experiments/v4/hypotheses_20261123_195013/` (vòng 2: A3, A5, H2, H4)
- `experiments/v4/gnn_oof.json`

| Cấu hình | mAP | ROC-AUC | S | R@5 | R@10 | R@20 | EDR@2s (10 FA/h) | ΔS CI 90 % | ΔmAP CI 95 % | Kết luận |
|---|---|---|---|---|---|---|---|---|---|---|
| **A0 v3** | 0.617 | 0.823 | **0.166** | 0.099 | 0.166 | 0.234 | 0.036 | — | — | Tham chiếu |
| A1 +SG | 0.622 | 0.825 | 0.112 | 0.000 | 0.100 | 0.237 | 0.013 | [−0.035, 0.006] | [−0.009, 0.018] | Không cải thiện |
| A2 +KG | 0.624 | 0.822 | 0.119 | 0.083 | 0.083 | 0.191 | 0.011 | [−0.029, 0.004] | [−0.003, 0.017] | Không cải thiện |
| A3 +KGU | 0.614 | 0.825 | 0.105 | 0.000 | 0.097 | 0.218 | 0.014 | [−0.016, 0.018] | [−0.016, 0.009] | Không cải thiện |
| A4 +SG+KG | 0.621 | 0.824 | 0.099 | 0.000 | 0.089 | 0.207 | 0.013 | [−0.036, 0.001] | [−0.011, 0.017] | Không cải thiện |
| A5 +SG+KGU | 0.613 | 0.823 | 0.136 | 0.099 | 0.099 | 0.210 | 0.014 | [−0.024, 0.017] | [−0.017, 0.009] | Không cải thiện |
| Chỉ SG + KG | 0.510 | 0.741 | 0.084 | 0.041 | 0.085 | 0.127 | 0.020 | [−0.105, −0.041] | [−0.145, −0.066] | Kém hơn |
| Chỉ KG | 0.422 | 0.677 | 0.052 | 0.011 | 0.039 | 0.107 | 0.014 | [−0.141, −0.071] | [−0.235, −0.153] | Kém hơn |
| B-logreg | 0.544 | 0.763 | 0.119 | 0.069 | 0.124 | 0.165 | 0.025 | [−0.068, −0.005] | [−0.107, −0.039] | Kém hơn |
| B-rf | 0.620 | 0.821 | 0.113 | 0.000 | 0.114 | 0.224 | 0.014 | [−0.026, 0.025] | [−0.017, 0.025] | Không cải thiện |
| B-xgb | 0.616 | 0.822 | 0.107 | 0.002 | 0.097 | 0.223 | 0.014 | [−0.019, 0.017] | [−0.012, 0.009] | Không cải thiện |
| B-chỉ chuyển động | 0.617 | 0.822 | 0.086 | 0.002 | 0.072 | 0.185 | 0.016 | [−0.060, −0.010] | [−0.020, 0.021] | Kém hơn (S) |
| B-GNN (R-GCN + GRU) | 0.478 | 0.671 | 0.043 | 0.000 | 0.038 | 0.092 | — | [−0.152, −0.083] | [−0.177, −0.096] | Kém hơn |
| W0.5 | 0.612 | 0.820 | 0.111 | 0.000 | 0.091 | 0.243 | 0.013 | [−0.023, 0.015] | [−0.017, 0.006] | Không cải thiện |
| W2.0 | 0.611 | 0.818 | 0.086 | 0.000 | 0.078 | 0.179 | 0.013 | [−0.046, −0.007] | [−0.019, 0.008] | Kém hơn (S) |

Brier và ECE OOF sau hiệu chỉnh là 0.171–0.175 và 0.012–0.024 cho mọi cấu hình LightGBM, nên hiệu chỉnh không phải yếu tố phân
biệt. Bảng của vòng 1 còn có PR-AUC, precision, recall và F1 (`ablation_oof.json`).

## 4. Kết quả held-out (224 video, đánh giá một lần)
| Cấu hình | mAP | ROC-AUC | ECE | R@5 (FA/h) | R@10 (FA/h) | R@20 (FA/h) | ΔmAP ghép cặp so với A0 (CI 95 %) |
|---|---|---|---|---|---|---|---|
| **A0 = v3 = bộ dự đoán A6** | **0.620** | 0.816 | 0.028 | 0.089 (2.6) | 0.116 (8.7) | 0.179 (16.5) | — |
| A1 | 0.606 | 0.818 | 0.050 | 0.000 (0.0) | 0.071 (3.5) | 0.170 (11.3) | −0.014 [−0.037, 0.007] |
| A2 | 0.611 | 0.814 | 0.038 | 0.063 (2.6) | 0.063 (2.6) | 0.143 (11.3) | −0.009 [−0.029, 0.007] |
| A3 | 0.613 | 0.817 | 0.030 | 0.000 (0.0) | 0.062 (1.7) | 0.188 (10.4) | −0.007 [−0.025, 0.011] |
| A4 | 0.597 | 0.813 | 0.055 | 0.000 (0.0) | 0.080 (4.4) | 0.152 (13.9) | −0.023 [−0.050, 0.003] |
| A5 | 0.599 | 0.813 | 0.036 | 0.062 (4.4) | 0.062 (4.4) | 0.152 (13.1) | −0.020 [−0.050, 0.004] |
| Chỉ SG + KG | 0.436 | 0.701 | 0.036 | 0.018 (0.0) | 0.018 (4.4) | 0.045 (7.8) | −0.183 [−0.264, −0.098] |

**Cảnh báo sớm vẫn dưới 5 %** ở mốc 2 s với mọi cấu hình. Với v3, khoảng 88 % sự kiện bị bỏ sót ở khoảng 9 FA/h.

## 5. H2: lỗi nhận thức (OOF dev, mô hình huấn luyện trên fold sạch)
**Mô hình lỗi** (mức track):
- mất phát hiện 15 %;
- rung khung bao 3 % kích thước khung;
- đổi id 2 % mỗi bước;
- phát hiện ma 5 % mỗi bước.

Đặc trưng chuyển động v3 được tính lại từ track nhiễu; các kênh điểm ảnh giữ nguyên.

| Cấu hình | S sạch → nhiễu | ΔS | mAP sạch → nhiễu | ΔmAP |
|---|---|---|---|---|
| A0 v3 | 0.166 → 0.106 | −0.060 | 0.617 → 0.588 | −0.029 |
| A2 KG (thường) | 0.119 → 0.117 | −0.003 | 0.624 → 0.590 | −0.034 |
| A3 KG (có xét bất định) | 0.105 → 0.115 | +0.010 | 0.614 → 0.581 | −0.033 |

**Bootstrap ghép cặp của D(A3) − D(A2):**
- S: trung bình −0.015, CI 90 % [−0.035, 0.004];
- mAP: trung bình 0.000, CI 90 % [−0.009, 0.010].

**H2: không được ủng hộ.** Suy luận có xét bất định không làm bộ dự đoán bền hơn một cách đo được so với đặc trưng KG thường.

Các mô hình có đặc trưng KG mất ít S hơn A0 khi có nhiễu (A0 − A2: CI [−0.029, 0.007]). Chênh lệch này cũng **không có ý nghĩa
thống kê**, và các mô hình đó xuất phát từ S sạch thấp hơn.

## 6. H3: giải thích dựa trên bằng chứng (held-out, 145 cảnh báo của bộ dự đoán v3)
| Chỉ số | Độ quan trọng đặc trưng (SHAP) | Bằng chứng đồ thị / KG |
|---|---|---|
| Chính xác / hợp lệ | Sai số độ chính xác cục bộ 1.2e-14 | 100 % trong 112 bước của chuỗi tham chiếu đúng nút, cạnh và dấu thời gian có thật |
| Trung thực với mô hình | Bài kiểm tra xoá: 10 đặc trưng cao nhất làm logit giảm 1.32, so với 0.01 khi ngẫu nhiên (100 % cảnh báo) | **Chưa chứng minh được.** Bộ dự đoán v3 không dùng đặc trưng KG, nên chuỗi là bằng chứng quan sát được nhất quán với cảnh báo, không phải cách mô hình tính |
| Ổn định | Đặc trưng đơn lẻ: Spearman 0.06 (không ổn định); nhóm: 0.90 | Tất định khi biết track (cùng đầu vào cho cùng chuỗi) |
| Con người kiểm chứng được | Giá trị đặc trưng khó đối chiếu với video | Mỗi bước trỏ tới một track, một thời điểm khung hình và một giá trị đo được; hash và tham chiếu của vết kiểm tra đạt 100 % |
| Đầy đủ | 100 % cảnh báo có SHAP | **47 %** cảnh báo có chuỗi KG |
| Tính hợp lệ của counterfactual | — | 100 % trong 60 (tái lập đồng nhất chính xác); giảm một nửa tốc độ tiến lại làm rủi ro giảm ở 95 % |

**H3: được ủng hộ một phần.**
- **Được ủng hộ:**
  - bằng chứng đồ thị **dễ kiểm chứng hơn** độ quan trọng đặc trưng, vì mọi khẳng định đều đối chiếu được với khung hình và track;
  - SHAP là trung thực.
- **Không được ủng hộ:** giải thích đồ thị **trung thực** hơn với mô hình.
  - Chúng không mô tả mô hình v3.
  - Chúng chỉ phủ một nửa số cảnh báo.
  - Chưa thể đánh giá bởi con người (chưa có người gán nhãn được đào tạo).

## 7. H4: cảnh báo thích ứng (bộ dự đoán v3; các chính sách ở cùng ngân sách báo động giả)
| Chính sách (tham số chọn trên dev) | S dev | S held-out | R@5 (FA/h) | R@10 (FA/h) | R@20 (FA/h) | EDR@2s @10 | Độ phủ |
|---|---|---|---|---|---|---|---|
| P0 quy tắc v3 | 0.166 | 0.128 | 0.089 (2.6) | 0.116 (8.7) | 0.179 (16.5) | 0.027 | 100 % |
| P1 cổng bằng chứng KG (E ≥ 0.20) | 0.158 | 0.116 | 0.080 (3.5) | 0.107 (11.3) | 0.161 (15.7) | 0.018 | 100 % |
| P2 cổng độ tin cậy (≥ 0.40) | 0.164 | 0.128 | giống hệt P0 | giống hệt | giống hệt | 0.027 | 90.5 % |

**H4: không được ủng hộ.**
- Đòi hỏi bằng chứng KG loại bỏ cả cảnh báo đúng lẫn cảnh báo sai, nên làm giảm recall ở cùng mức báo động giả.
- Cổng độ tin cậy chọn trên dev phủ 90.5 % số bước và không thay đổi cảnh báo nào trên held-out.
- **Thiết lập sản phẩm.** Các cổng vẫn **tắt**. INSUFFICIENT_EVIDENCE và cờ HIGH thận trọng chỉ là trạng thái hiển thị, không thay
  đổi hành vi recall / báo động giả của v3.
- **Rủi ro chọn lọc** ở độ phủ 90.5 % bằng rủi ro khi phủ toàn bộ.

## 8. Hệ thống (CPU i5-11400H, RTX 3050 4 GB)
- **Phân tích một clip Nexar gốc dài 40 s, đầu-cuối:** 46 s (YOLO + ByteTrack + flow + các lớp V4; lần đầu gồm cả nạp mô hình),
  tức 0.87× thời gian thực.
- **Các lớp V4:** trung bình 8.9 ms mỗi bước (p95 16.6 ms). Đồ thị 0.6–1 ms, suy luận 0.03–0.9 ms, SHAP 6–9 ms mỗi cảnh báo.
- **Demo trực tiếp (nhịp 10 Hz):** 374 bước cho 40 s video. Cảnh báo trực tiếp có thể khác phân tích offline vì khung hình được
  lấy mẫu theo đồng hồ thực.

Chi tiết: [SAFEDRIVE_V4_TEST_REPORT.md](SAFEDRIVE_V4_TEST_REPORT.md).

## 9. Tái lập
```
python -m safedrive_v4.evaluation.precompute --workers 4         # kênh SG / KG
python -m safedrive_v4.evaluation.precompute_u --workers 4       # kênh KGU + phiên bản có lỗi nhận thức (H2)
python -m safedrive_v4.prediction.graph_tensors                 # tensor GNN (đã xoá khi dọn dự án; chạy lệnh này để tạo lại)
python -m safedrive_v4.evaluation.ablation                      # vòng 1 (A0, A1, A2, A4, baseline, cửa sổ)
python -m safedrive_v4.evaluation.hypotheses                    # vòng 2 (A3, A5, H2, H4); dừng nếu A0 không tái lập v3
python -m safedrive_v4.prediction.gnn --epochs 6
python -m safedrive_v4.evaluation.rule_stats; python -m safedrive_v4.evaluation.shap_global
python -m safedrive_v4.evaluation.xai_eval --model a3 --max-videos 224
python -m safedrive_v4.evaluation.annotation_e5 --seeds 5       # E5 gán nhãn chủ động (chỉ dev)
```
**Seed:**
- fold 13; huấn luyện 600+k, 900 và 300; GNN 42+k;
- nhiễu nhận thức: `crc32(video_id) + 20261123`.

## 10. Còn chờ
- Dữ liệu lái xe thực tế (0.0 h).
- Đánh giá giải thích bởi con người.
- So sánh trên Nexar với các mô hình dự báo đã công bố (UString, DSTA, Graph(Graph), SG2VEC).
- Luật có tần suất kích hoạt thấp hơn (luật hiện tại kích hoạt 5–19 lần mỗi phút khi lái xe bình thường), thiết kế trên dev và
  kiểm thử một lần trên held-out.
- E5 đủ 5 seed (`SAFEDRIVE_V4_ANNOTATION_EXPERIMENTS.md`).
