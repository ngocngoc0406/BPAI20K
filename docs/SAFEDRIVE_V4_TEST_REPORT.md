# SafeDrive AI V4: Báo cáo kiểm thử (2026-11-23, vòng sản phẩm)

## 1. Bộ kiểm thử
| Bộ | Số lượng | Kết quả |
|---|---|---|
| Kiểm thử hiện có (v1–v3.4.4), không đổi | 164 | **164 đạt** |
| Kiểm thử V4 | 40 | **40 đạt** |
| **Tổng** (`python -m pytest -q`) | **204** | **204 đạt**, 0 lỗi |

| File kiểm thử V4 | Số lượng |
|---|---|
| `test_v4_graph_reasoning.py` | 13 |
| `test_v4_xai_uncertainty.py` | 7 |
| `test_v4_pipeline.py` | 4 |
| `test_v4_uncertainty_events.py` | 7 |
| `test_v4_app.py` | 9 (8 trang + báo cáo / clip) |

File `test_v4_dashboard.py` trước đây đã được gỡ cùng với dashboard nghiên cứu; app duy nhất thay thế nó.

| Trường hợp bắt buộc | Kiểm thử |
|---|---|
| Phát hiện / theo vết (v3, tái sử dụng) | Bộ test v3 `test_live.py`, `test_pipeline*.py` (không đổi, đạt) |
| Nhất quán đồ thị, cập nhật theo thời gian, che khuất, thiếu bằng chứng, xung đột luật | `test_v4_graph_reasoning.py` |
| Lan truyền bất định | `test_subjective_logic_operators_are_consistent`, `test_edges_and_nodes_carry_opinions_and_low_confidence_raises_uncertainty`, `test_temporal_risk_opinion_accumulates_and_ages` |
| SHAP, tính hợp lệ của counterfactual, toàn vẹn của vết, rò rỉ dữ liệu | `test_v4_xai_uncertainty.py` |
| Cảnh báo thích ứng (5 trạng thái, HIGH thận trọng, đầu vào suy giảm, cổng bằng chứng) | `test_warning_policy_five_states`, `test_warning_policy_separates_uncertainty_from_risk` |
| Chất lượng đầu vào | `test_input_quality_monitor_detects_degraded_input` |
| Suy luận trực tiếp, bộ nhớ | `test_streaming_pipeline_matches_offline_features_latency_and_traces`, `test_a3_v3_readonly_predictions_equal_v3_and_files_untouched` |
| Ghi sự kiện, quy tắc xem xét, yêu cầu mã hoá | `test_event_store_categories_review_rules_and_export`, `test_clips_are_never_written_outside_the_encrypted_store`, `test_trip_report_exports_and_event_clip` |
| Xuất PDF / JSON | `test_trip_report_exports_and_event_clip`, các test trang |
| App duy nhất | `test_page_renders[*]` (cả 8 trang, kho tạm) |
| Cách ly v3 | `test_v4_does_not_touch_v3_artefacts` |

## 2. Hồi quy (v3 không đổi)
- **A0 tái lập v3** ở cả hai vòng thí nghiệm:
  - OOF mAP 0.6170491; recall@5/10/20 là 0.0987 / 0.1661 / 0.2335;
  - held-out mAP 0.6198, ROC-AUC 0.816, ECE 0.028, recall@10 0.116 ở 8.70 FA/h.
- **Hash không đổi:**
  - hash mô hình, đặc trưng và ngưỡng của v3, cả hai đều hợp lệ;
  - `configs/frozen_v3_hashes.json` 1d15d1cc… (mtime 2026-11-21);
  - hash phần mềm 2032bf7b….
- **Đường A3.** Dự đoán v3 qua pipeline V4 giống hệt (< 1e-9), và các file v3 giống từng byte trước và sau.
- **Hồi quy đồ thị.** Sau khi thêm opinion, các kênh SG / KG giống hệt lần tính trước ở vòng 1 (đã kiểm tra 8 video).

## 3. Kiểm tra đầu-cuối thủ công (đã thực hiện)
| Kiểm tra | Kết quả |
|---|---|
| Phân tích video một clip Nexar đã cache (00063) | 1 potential near-miss tại 20.0 s, trong khi sự kiện được gán nhãn ở 19.55 s, tức cảnh báo **muộn**. Đã lưu clip (5 s trước, 5 s sau) và báo cáo PDF / JSON |
| Phân tích video **gốc** của cùng clip (nhận thức v3 đầy đủ) | 46 s cho 40 s video; cùng sự kiện tại 20.0 s |
| Chế độ trực tiếp trên video demo (nhịp 10 Hz, luồng capture v3) | 374 bước. Trạng thái: LOW 363, INSUFFICIENT 6, MODERATE 4, DEGRADED 1. 2 sự kiện rủi ro có lưu clip; dừng sạch. Lần đầu bị lỗi (nguồn lặp vòng, xử lý nhanh hơn 10 Hz, 552 bước) và đã được sửa |
| App trên localhost:8502 | HTTP 200; cả 8 trang hiển thị được (AppTest) |
| Camera | **Không mở** trong bất kỳ kiểm thử nào (cần người dùng bấm Start) |

## 4. Số đo hệ thống
| Mục | Giá trị |
|---|---|
| Các lớp V4 mỗi bước (phát lại) | Trung bình 8.9 ms, p95 16.6 ms |
| Các lớp V4 mỗi bước (phân tích video gốc) | Trung bình 24 ms, gồm cả đặc trưng cửa sổ v3 |
| Đồ thị / suy luận | 0.6–2.7 ms / 0.03–0.9 ms |
| SHAP mỗi cảnh báo | 6–9 ms |
| Phân tích video gốc, đầu-cuối | 0.87× thời gian thực (YOLO trên GPU; lần đầu gồm cả thời gian nạp mô hình) |
| Bộ nhớ | Trạng thái đồ thị có giới hạn; RSS tiến trình ≈ 0.5 GB; đỉnh Python 49 MB mỗi clip |
| Kích thước mô hình | v3 3.8 MB (đóng băng); A4 nghiên cứu 3.9 MB; GNN 75k tham số |

**Chưa đo:** vận hành trực tiếp liên tục với camera trên xe, và tốc độ nhận thức chỉ-CPU trong app V4.

## 5. Bổ sung: vòng gán nhãn (2026-11-27)
| File kiểm thử | Số lượng | Nội dung |
|---|---|---|
| `test_v4_annotation_store.py` | 6 | Kiểm tra hợp lệ, sửa bằng chứng bị phát hiện, lịch sử / khôi phục / phát hiện sửa chuỗi hash, gán nhãn mù / nộp / phân xử, quyền xem gốc, từ chối khi không mã hoá |
| `test_v4_annotation_agreement.py` | 4 | Đồng thuận hoàn hảo khi giống nhau; các loại bất đồng; κ có trọng số; NOT EVALUATED khi chưa đủ hai người nộp |
| `test_v4_annotation_kg.py` | 4 | Bộ ba có bằng chứng / nguồn gốc, tra cứu bằng chứng và phát hiện ảnh bị sửa, kiểm chứng scene graph, ba loại giải thích riêng |
| `test_v4_annotation_active_export.py` | 6 | Chọn chủ động cùng ngân sách, độ hiếm, hàng đợi, quy tắc counterfactual, cổng xuất và loại counterfactual, tập chia held-out |
| `test_v4_annotation_page.py` | 4 | Trang 8 với vai trò người gán nhãn (không thấy đầu ra mô hình hay tab điều phối) và điều phối viên; từ chối vai trò sai; từ chối khi chưa mount ổ mã hoá |

Ngày 2026-11-27, 24 test gán nhãn và `test_v4_app.py` đều đạt khi chạy riêng. Toàn bộ bộ test sau vòng gán nhãn **chưa được chạy
lại**.
