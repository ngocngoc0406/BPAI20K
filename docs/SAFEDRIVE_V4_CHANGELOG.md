# SafeDrive AI v4.0-final: Nhật ký thay đổi (2026-12-02)

**Hoàn tất lõi AI** (chi tiết: `docs/SAFEDRIVE_V4_AI_CORE_FINAL.md`).
- **Không đổi:** V3 đóng băng (dự đoán, cảnh báo, ngưỡng), builder mặc định, khoá E10 v7 (READY_TO_RUN, chưa chạy).
- **Sửa:** C1, bỏ cổng độ tin cậy SL khỏi chính sách cảnh báo (`warning/policy.py`).
- **Mới:** `scene_graph/approaching_stabilizer.py`. Cạnh APPROACHING được ổn định: g thô, trung vị 5 bước. Phương án đạt mọi tiêu chí ở
  vòng 2 đăng ký trước, trên hộp khoá 256 video.
  - Bật trong `V4Pipeline` khi dùng model v3 đóng băng; tắt được bằng `stabilize_approaching=False`; bị từ chối với ResearchModel.
  - Trang xem lại scene graph dùng cùng bộ ổn định.
- **Mới:** chốt chặn trong `V4Pipeline`: ResearchModel bị từ chối khi cấu hình v4 khác với cấu hình nó được huấn luyện.
- **Tuỳ chọn thử nghiệm:** `scene_graph.kinematics = "causal_lsq"` (C2, kết quả âm tính; không dùng).
- **Đánh giá:** các script `evaluation/` cho M3, P6, P2, vòng 2, cùng benchmark hồi quy. Kết quả trong `experiments/v4/ai_core_benchmark/`.
- **Đã xoá:** các script thí nghiệm âm tính đã xong (P1, P2b, P2c, P3); kết quả và báo cáo của chúng vẫn giữ.
- **Test:** toàn bộ suite đạt (xem commit chốt).

---

# SafeDrive AI v4.0.0-research: Nhật ký thay đổi (2026-11-23)

**Hệ thống v3 giữ nguyên:**
- không file nào trong `src/`, `pages/`, `ui/`, `models/safedrive_v3*` hay `configs/` bị sửa;
- hash phần mềm v3 vẫn là 2032bf7b…;
- các hash đóng băng và kết quả benchmark v3 được tái lập chính xác (báo cáo kiểm thử §2).

## Mới: `safedrive_v4/` (gói độc lập)
| Đường dẫn | Nội dung |
|---|---|
| `configs/v4_default.json`, `config.py` | Cấu hình có phiên bản (`config_version`, hash được ghi vào kết quả) |
| `scene_graph/` | Lược đồ sg-1.0, bộ dựng tăng dần (12 quan hệ có bằng chứng và hiệu lực theo thời gian) |
| `knowledge_graph/ontology.py` | Ontology và bộ ba miền (giả thuyết), đồ thị thuộc tính networkx, xuất bộ ba / node-link |
| `reasoning/` | 10 luật (id, điều kiện kích hoạt, đầu vào, quan hệ KG, độ tin cậy, giải thích, ngoại lệ), bộ máy suy luận có xử lý xung đột |
| `features/graph_features.py` | 36 kênh scene graph + 15 kênh KG theo từng bước; thống kê cửa sổ giống hệt v3 |
| `prediction/` | Tensor đồ thị và R-GCN theo thời gian + GRU (hướng B) |
| `explainability/` | Tree SHAP chính xác (+ mức nhóm, độ ổn định, độ trung thực), chuỗi suy luận đồ thị, counterfactual quỹ đạo |
| `uncertainty/`, `warning/` | Độ tin cậy nhận thức, OOD, chính sách cảnh báo có INSUFFICIENT_EVIDENCE |
| `event_memory/trace.py` | Vết bằng chứng được niêm phong |
| `pipeline.py` | Pipeline luồng; `V3ReadOnlyModel` (A3) và `ResearchModel` (A6) |
| `dashboard/app_v4.py` | App Streamlit độc lập (cổng 8502) |
| `evaluation/` | Tính trước, ablation (giao thức v3), thống kê luật, SHAP toàn cục, đánh giá XAI |

## Kết quả mới
| Đường dẫn | Nội dung |
|---|---|
| `data/processed/v4_graph/sg-1.0_8f82a62f/` | Kênh SG / KG theo video và tensor GNN (≈ 60 MB). Tensor GNN đã bị xoá khi dọn dự án ngày 2026-11-27 theo yêu cầu; có thể tạo lại |
| `models/safedrive_v4_research/` | Mô hình nghiên cứu A6 (sản phẩm không dùng) |
| `experiments/v4/` | Các lần chạy ablation, `gnn_oof.json`, `rule_stats_dev.json`, `shap_global.json`, `xai_eval_a3.json`, log, vết |

## Kiểm thử và tài liệu
- **Kiểm thử:** `tests/test_v4_*.py`, 25 test. Toàn bộ bộ test: 189 đạt.
- **Tài liệu:** `docs/SAFEDRIVE_V4_{ARCHITECTURE, SCENE_GRAPH, KNOWLEDGE_GRAPH, XAI_DESIGN, EXPERIMENT_PLAN, RELATED_WORK,
  MODEL_CARD, TEST_REPORT, CHANGELOG}.md`.

## Phát hiện ghi nhận ở phiên bản này
- Không bộ đặc trưng v4, mô hình thay thế hay GNN nào tốt hơn v3. Biến thể held-out tốt nhất (A2) có ΔmAP −0.009, CI 95 %
  [−0.029, 0.007].
- **v4 được tích hợp như một lớp giải thích bên trên bộ dự đoán v3 giữ nguyên (A3).**
- Thứ hạng SHAP theo từng đặc trưng không ổn định giữa các thành viên ensemble, nên giải thích được hiển thị ở mức nhóm trước.

# SafeDrive AI V4: vòng sản phẩm (2026-11-23)
## Mới
| Đường dẫn | Nội dung |
|---|---|
| `uncertainty/subjective_logic.py`, `reasoning/uncertain_engine.py` | KG có xét bất định (subjective logic) |
| `uncertainty/input_quality.py` | DEGRADED_INPUT |
| `warning/policy.py` | 5 trạng thái, HIGH thận trọng, cổng bằng chứng tuỳ chọn (đang tắt) |
| `event_memory/store.py` | Near-Miss Intelligence |
| `app/` (`Home.py` + 7 trang, `core.py`, `live.py`, `ui.py`) | App sản phẩm duy nhất |
| `evaluation/precompute_u.py` | Kênh KGU và mô hình lỗi nhận thức |
| `evaluation/hypotheses.py` | A3 / A5, H2, H4, có chốt kiểm tra tái lập v3 |

## Thay đổi
| Đường dẫn | Thay đổi |
|---|---|
| `scene_graph/builder.py` | Cạnh mang một opinion subjective logic và `uncertainty`; nút mang opinion về độ tin cậy. Các cạnh được sinh ra **không đổi**: kênh SG / KG giống hệt trên 8 video đã kiểm tra, nên kết quả vòng 1 vẫn hợp lệ |
| `pipeline.py` | Hàm `step()` theo từng bước, dùng chung cho phát lại, phân tích video và trực tiếp; bộ máy có xét bất định; chất lượng đầu vào; bộ đệm kgu |

## Đã gỡ
- `safedrive_v4/dashboard/` và test của nó: được thay bằng app duy nhất.

## Tài liệu
- Mới: `SAFEDRIVE_V4_PRODUCT_SPEC.md`, `SAFEDRIVE_V4_UNCERTAINTY.md`.
- Đổi tên `XAI_DESIGN` thành `SAFEDRIVE_V4_XAI.md`.
- Cập nhật: kế hoạch thí nghiệm (kết luận H1–H4), nghiên cứu liên quan, KG, kiến trúc, model card, báo cáo kiểm thử.

## Lỗi phát hiện và đã sửa (không ảnh hưởng kết quả)
- Ban đầu, `hypotheses.run2` tạo bộ sinh số ngẫu nhiên mới cho mỗi lần huấn luyện, nên A0 không tái lập được v3. Chốt kiểm
  tra tái lập giờ dừng lần chạy trong trường hợp đó; lần chạy sai đã bị loại bỏ.

## v3
- Giữ nguyên: hash phần mềm 2032bf7b…, các hash đóng băng, số liệu held-out được tái lập.

# SafeDrive AI V4: AI core audit và gán nhãn thông minh (2026-11-24 → 2026-11-29)
## AI core audit (Phase A)
- `docs/SAFEDRIVE_V4_AI_CORE_AUDIT.md`. Hai lỗi nghiêm trọng:
  - **C1:** độ tin cậy subjective logic không mang thông tin (AUROC 0.52);
  - **C2:** quan hệ scene graph không ổn định (thời gian tồn tại trung vị 0.2 s).
- Phase B1 (sửa scene graph) **chưa áp dụng**.

## Gán nhãn thông minh dựa trên bằng chứng (Phase A–G)
| Đường dẫn | Nội dung |
|---|---|
| `annotation/schema.py` | Lược đồ ann-v4.0: sự kiện theo thời gian, tương tác, đối tượng, bất định, bằng chứng, counterfactual nghiên cứu |
| `annotation/store.py` | Kho chỉ-ghi-thêm có chuỗi hash, khôi phục, khoá khi nộp, gán nhãn mù, phân xử; counterfactual phải dựa trên bản ghi có bằng chứng của chính người đó |
| `annotation/agreement.py` | Đồng thuận theo loại nhãn (κ, tIoU/F1, độ lệch ranh giới, F1 đối tượng / quan hệ, κ có trọng số), danh sách bất đồng |
| `annotation/kg_link.py` | Bộ ba KG có bằng chứng / nguồn gốc, tra cứu bằng chứng, kiểm chứng scene graph (E6) |
| `annotation/active.py` | Hàng đợi chủ động không dùng nhãn (uncertainty / disagreement / rarity / hybrid); lý do chỉ điều phối viên xem được |
| `annotation/export.py` | Xuất có kiểm soát quyền riêng tư; không bao giờ gồm counterfactual; ảnh không bị sao chép |
| `explainability/views.py` | Ba loại giải thích riêng biệt (mô hình / bằng chứng / luật) trong trang 4 |
| `evaluation/annotation_e5.py` | Mô phỏng E5 (chỉ dev, nhãn Nexar có sẵn làm oracle). Lần chạy 5 seed chưa xong |
| `app/pages/8_Annotation_Intelligence.py` | Trang gán nhãn với 10 chức năng |
| `tests/test_v4_annotation_*.py` | 24 test (kho, đồng thuận, KG, chủ động/xuất, trang 8) |

- Tài liệu: `SAFEDRIVE_V4_ANNOTATION_{DESIGN, DATA_SCHEMA, EXPERIMENTS, USER_GUIDE}.md`.
- Tài liệu V4 và README được dịch sang tiếng Việt (2026-11-29).
- v3 vẫn giữ nguyên.

## E5 hoàn tất (2026-11-29)
- `evaluation/annotation_e5.py`:
  - sửa `np.trapz` → `np.trapezoid` (numpy 2.5);
  - lưu kết quả riêng từng seed (đường học, id video được chọn mỗi vòng, thời gian), dự đoán ở ngân sách cuối và cấu hình;
  - assert chống rò rỉ dữ liệu;
  - tuỳ chọn `--sampler v3` cho lần chạy độ nhạy.
  Giao thức đã công bố (`--sampler declared`) giữ nguyên và tái lập 25/25.
- Mới: `evaluation/annotation_e5_analyze.py` (thống kê ghép cặp theo seed, t-CI, kiểm định hoán vị dấu, bootstrap theo video).
- **Kết quả:** uncertainty sampling không tốt hơn random. Δ AUC-mAP −0.031 [−0.043, −0.019], 0/5 seed; Δ mAP cuối −0.028, không
  có ý nghĩa. Xem `SAFEDRIVE_V4_E5_REPORT.md`.
- Tài liệu mới: `SAFEDRIVE_V4_E5_REPORT.md`, `SAFEDRIVE_V4_ANNOTATION_REPORT.md`, `SAFEDRIVE_V4_ANNOTATION_TEST_REPORT.md`.
- Bộ test: 228/228 đạt. Hash v3 không đổi.
