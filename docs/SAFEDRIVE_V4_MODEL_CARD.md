# SafeDrive AI v4: Model Card

## Cấu hình khuyến nghị: A3 = bộ dự đoán v3 đóng băng + lớp giải thích v4
| | |
|---|---|
| Bộ dự đoán | v3 LightGBM ×5 với hiệu chỉnh Platt (`models/safedrive_v3`, **chỉ đọc**). Đầu ra của v4 giống hệt `TabularPredictor` của v3: chênh lệch tối đa < 1e-9 (test `test_a3_v3_readonly_predictions_equal_v3_and_files_untouched`) |
| Lớp giải thích (v4) | Dynamic Traffic Scene Graph (sg-1.0); KG giao thông + 10 luật (kg-1.0); Tree SHAP chính xác (mức nhóm trước); counterfactual quỹ đạo; vết bằng chứng; độ tin cậy nhận thức / OOD / trạng thái thiếu bằng chứng |
| Mục đích sử dụng | Nguyên mẫu nghiên cứu: giải thích và kiểm tra ước lượng nguy cơ va chạm sớm trên video dashcam đã ghi; hỗ trợ gán nhãn và phân tích. **Không phải** thiết bị an toàn, **không thể ngăn tai nạn**, không được chứng nhận, và không bao giờ được dựa vào khi đang lái xe |
| Đầu vào | Video dashcam một camera, xử lý bằng nhận thức v3 (YOLO cho người tham gia giao thông + ByteTrack + chuyển động ego bằng homography) |
| Đầu ra | Xác suất rủi ro (đã hiệu chỉnh), bất định mô hình (mutual information), độ tin cậy nhận thức, mức cảnh báo (LOW / MODERATE / HIGH / INSUFFICIENT_EVIDENCE), giải thích và vết bằng chứng |

## Mô hình nghiên cứu: A6 (giữ để so sánh, không khuyến nghị)
`models/safedrive_v4_research/`: LightGBM ×5 trên đặc trưng v3 + scene graph + KG (936 đặc trưng), huấn luyện trên 1.276 video
dev.
- Held-out: mAP 0.597 so với 0.620 của v3; ΔmAP ghép cặp −0.023, CI 95 % [−0.050, 0.003].
- Recall@10 FA/h: 0.080 ở 4.4 FA/h, so với 0.116 ở 8.7 FA/h của v3.

**Không tốt hơn v3.**

## Hiệu năng (held-out Nexar, 224 video; bảng đầy đủ trong kế hoạch thí nghiệm)
| | A3 (= v3) |
|---|---|
| mAP (AP ở 0.5 / 1.0 / 1.5 s) | 0.620 |
| ROC-AUC / PR-AUC | 0.816 / 0.813 |
| Brier / ECE | 0.176 / 0.028 |
| Recall @5 / 10 / 20 FA/h | 0.089 / 0.116 / 0.179 |
| Cảnh báo sớm ≥ 2 s (10 FA/h) | 2.7 % |

**Cảnh báo sớm vẫn yếu:** ở khoảng 9 báo động giả mỗi giờ chỉ bắt được khoảng 1/9 sự kiện, và dưới 3 % được bắt trước 2 s.

## Chất lượng giải thích (held-out, 145 sự kiện cảnh báo; `experiments/v4/xai_eval_a3.json`)
| Kiểm tra | Kết quả |
|---|---|
| Độ chính xác cục bộ của SHAP | Sai số tối đa 1.2e-14 (chính xác) |
| Độ trung thực khi xoá | Bỏ 10 đặc trưng SHAP cao nhất làm logit giảm 1.32, so với 0.01 khi bỏ 10 đặc trưng ngẫu nhiên. Nhóm cao nhất thắng ngẫu nhiên ở 100 % sự kiện |
| Độ ổn định của phân bổ | Đặc trưng đơn lẻ: Spearman 0.06 (không ổn định, chỉ để tham khảo). Nhóm đặc trưng: 0.90 (ổn định, hiển thị trước) |
| Tính hợp lệ của bằng chứng đồ thị | 100 % trong 112 bước của chuỗi tham chiếu đúng nút / cạnh có thật tại thời điểm nêu |
| Toàn vẹn của vết | 100 % vết niêm phong kiểm tra đạt |
| Tính hợp lệ của counterfactual | 100 % trong 60 (tái lập đồng nhất chính xác, khung bao hợp lệ, bước hợp lý) |
| Chiều của counterfactual | Giảm một nửa tốc độ tiến lại làm rủi ro giảm ở 95 % trường hợp (Δp trung bình −0.026). Bỏ chuyển động ngang làm rủi ro giảm ở 80 % (Δp trung bình −0.003) |
| Độ đầy đủ của giải thích | **47 %** cảnh báo có chuỗi suy luận KG. Ở các cảnh báo còn lại, không luật nào kích hoạt tại bước đó; khi đó chỉ có SHAP và mô tả độ tin cậy giải thích cảnh báo, và giao diện nói rõ điều này |
| Đánh giá bởi con người | **Đang chờ** (chưa có người gán nhãn được đào tạo) |

## Giới hạn và rủi ro
- **Chỉ trên mặt phẳng ảnh.** TTC từ ảnh không phải TTC vật lý. Không có làn đường, không có đèn giao thông. Hành lang phía
  trước là một vùng ảnh cố định.
- **Không có dữ liệu lái xe thực tế** (0.0 h). Nexar là video dashcam ở Mỹ, nên giao thông Việt Nam (nhiều xe máy) nằm ngoài
  phân phối.
- **Counterfactual giữ nguyên các kênh điểm ảnh** (optical flow, hiệu khung hình) như đã quan sát.
- **Trạng thái thiếu bằng chứng không phân biệt được.** Nó xuất hiện ở khoảng 16 % số bước trước sự kiện và khoảng 18 % khi
  lái xe bình thường. Nó mô tả chất lượng đầu vào, không phải rủi ro.
- **Bộ luật.** Các luật rủi ro kích hoạt 5–19 lần mỗi phút khi lái xe bình thường. Chúng là bằng chứng, không phải báo động.

## Nguồn gốc
- Các trường trong gói mô hình:
  - `feature_schema` (v4feat-1.0);
  - lược đồ scene graph sg-1.0, lược đồ KG kg-1.0;
  - `v4_config_hash`;
  - dấu thời gian huấn luyện và thư mục thí nghiệm.
- Các tệp của v3 và `configs/frozen_v3_hashes.json` giữ nguyên (đã kiểm chứng bằng hash).

## Cập nhật vòng sản phẩm (2026-11-23)
**Đánh số.** Đặc tả sản phẩm đánh số lại các cấu hình:
- Gói nghiên cứu `models/safedrive_v4_research/` (đặc trưng v3 + SG + KG) là **A4** theo cách đánh số mới. Ở vòng 1 nó được gọi
  là A6.
- **A6** giờ là cấu hình sản phẩm, gồm:
  - bộ dự đoán v3 đóng băng;
  - bằng chứng KG có xét bất định (subjective logic);
  - 5 trạng thái cảnh báo (LOW / MODERATE / HIGH có cờ thận trọng / INSUFFICIENT_EVIDENCE / DEGRADED_INPUT);
  - XAI dựa trên bằng chứng;
  - Near-Miss Intelligence.

**Hiệu năng phát hiện của A6** bằng v3, vì các cổng chính sách đã được thử (H4) và đang tắt.

**Giả thuyết:**
- H1 (đồ thị và KG cải thiện dự đoán): không được ủng hộ.
- H2 (suy luận có xét bất định giúp chống chịu lỗi nhận thức): không được ủng hộ.
- H3 (giải thích dựa trên bằng chứng): được ủng hộ một phần. Giải thích kiểm chứng được, nhưng chưa chứng minh được là trung thực
  với mô hình, và chỉ có ở 47 % cảnh báo.
- H4 (cảnh báo thích ứng): không được ủng hộ.

**Các trường hợp lỗi cần biết:**
- Cảnh báo muộn hoặc bị bỏ sót: 88 % sự kiện bị bỏ sót ở khoảng 9 FA/h. Ví dụ: clip 00063 cảnh báo **sau** sự kiện đã gán nhãn
  0.45 s.
- Luật kích hoạt trong giao thông bình thường (5–19 lần mỗi phút).
- Cảnh báo trực tiếp khác với phân tích offline, vì khung hình được lấy mẫu theo đồng hồ thực.
- Không có clip khi ổ mã hoá chưa được mount.
- Đầu vào không được hỗ trợ (OOD): ban đêm không đèn, mưa lớn, gắn camera bất thường.
