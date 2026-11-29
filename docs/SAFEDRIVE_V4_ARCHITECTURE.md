# SafeDrive AI v4: Kiến trúc

## 1. Đánh giá repo: hệ thống v3 (giữ nguyên, đã đóng băng)
```
video dashcam ─► src/detection (YOLO, chỉ các lớp người tham gia giao thông) ─► src/tracking (ByteTrack + ClassStabilizer v3.4.2)
       │                                                                  │
       ├─► src/features/optical_flow, frame_diff (điểm ảnh) ──┐            ▼
       ├─► src/features/ego_motion (homography, flow-affine) ┼─► src/features/motion_features (chuyển động đối tượng, 28 kênh)
       │                                                     └─► src/features/relational (tín hiệu tương tác, 18 kênh)
       ▼
src/preprocessing/feature_cache (.npz theo video: tracks, motion, diff, ego)
       ▼
src/features/window_features (W = 1 s, 8 thống kê mỗi kênh → 528 đặc trưng)
       ▼
src/prediction (LightGBM ×5, Platt) ─► src/risk/risk_engine (ngưỡng ở 5/10/20 FA/h) ─► src/live (Trợ lý lái xe trực tiếp),
src/safety/near_miss (Near-Miss Memory), src/reporting (PDF/JSON), pages/ (Streamlit), src/realworld (công cụ chiến dịch)
```
**Đóng băng:**
- `configs/frozen_v3_hashes.json` chứa hash của mô hình, đặc trưng và ngưỡng.
- Hash phần mềm bao phủ `src/`, `pages/` và `ui/`.

**v4 tái sử dụng ở chế độ chỉ đọc:**

| Module | Dùng cho |
|---|---|
| Cache đặc trưng | Tracks, biến đổi ego, các kênh điểm ảnh |
| `window_indices` và `_aggregate` | Dựng cửa sổ giống hệt v3 |
| `derive_relational` và `MotionFeatureComputer` | Tính lại cho counterfactual |
| `scripts/run_ew_study.Study` | Fold, mẫu, luồng OOF, bootstrap ghép cặp |
| `streaming.operating_points` / `evaluate_at` | Recall theo ngân sách FA/h |
| `BaggedEnsemble`, `Calibrator` | Ensemble và hiệu chỉnh |

## 2. Cách ly v4
- **Vị trí.** Toàn bộ mã v4 nằm trong `safedrive_v4/`, ngoài `src/`, `pages/` và `ui/`. Vì vậy hash phần mềm v3 và nguồn gốc
  chiến dịch không đổi; đã kiểm chứng: các mục hash trong bài kiểm tra sẵn sàng vẫn PASS.
- **v4 chỉ ghi vào:** `data/processed/v4_graph/`, `models/safedrive_v4_research/` và `experiments/v4/`. Nó không bao giờ ghi
  vào `models/safedrive_v3*` hay `configs/`.
- **App.** App sản phẩm V4 duy nhất (`safedrive_v4/app/`, cổng 8502) thay cho dashboard nghiên cứu trước đó. App v3 đóng băng
  trên cổng 8501 giữ nguyên để phục vụ chiến dịch; nó không phải là sản phẩm V4 thứ hai.

## 3. Pipeline v4
```
phát hiện đã theo vết + biến đổi camera (nhận thức v3, theo từng bước)
  ▼ scene_graph/builder.py        Dynamic Traffic Scene Graph tăng dần (nút, 12 loại quan hệ, bằng chứng, hiệu lực thời gian)
  ▼ reasoning/engine.py + rules   10 luật trên đồ thị + KG (ontology.py) → phát hiện, xung đột, bằng chứng rủi ro, độ tin cậy
  ▼ features/graph_features.py    36 kênh SG + 15 kênh KG theo bước → thống kê cửa sổ (8 thống kê như v3)
  ▼ prediction (gói nghiên cứu)   LightGBM ×5 trên đặc trưng v3 ⊕ SG ⊕ KG, Platt   |   GNN (hướng B), thử nghiệm
  ▼ uncertainty/reliability.py    xác suất rủi ro · bất định mô hình (MI) · độ tin cậy nhận thức · bách phân vị OOD
  ▼ warning/policy.py             LOW / MODERATE / HIGH / INSUFFICIENT_EVIDENCE (ngưỡng từ OOF dev ở 20 / 10 FA/h)
  ▼ explainability/               Tree SHAP (mỗi cảnh báo) · chuỗi đồ thị · counterfactual (khi được yêu cầu)
  ▼ event_memory/trace.py         vết bằng chứng niêm phong cho mỗi cảnh báo (near-miss memory)
  ▼ dashboard/app_v4.py           giao diện phát lại
```

| Thư mục | Nội dung |
|---|---|
| `safedrive_v4/configs` | Cấu hình JSON có phiên bản (`config_version`; SHA-256 được ghi vào mọi kết quả) |
| `scene_graph/` | Lược đồ và bộ dựng |
| `knowledge_graph/` | Ontology, xuất luật |
| `reasoning/` | Luật và bộ máy suy luận |
| `features/` | Kênh đồ thị, KG và cửa sổ |
| `prediction/` | GNN, tensor đồ thị |
| `explainability/` | SHAP, chuỗi đồ thị, counterfactual |
| `uncertainty/` | Độ tin cậy, OOD |
| `warning/` | Chính sách cảnh báo |
| `event_memory/` | Vết bằng chứng |
| `annotation/` | Gán nhãn dựa trên bằng chứng (lược đồ, kho, đồng thuận, KG, chủ động, xuất) |
| `dashboard/` | App Streamlit |
| `evaluation/` | Tính trước, ablation, đánh giá XAI |
| `pipeline.py` | Điều phối luồng và đo độ trễ |

Kiểm thử nằm ở `tests/test_v4_*.py`.

## 4. Thuộc tính kỹ thuật
- **Đồ thị tăng dần.**
  - Mỗi bước chỉ xử lý các track của bước đó.
  - Lịch sử mỗi track bị giới hạn ở 20 bước; hàng đợi duy trì bị giới hạn ở 3.
  - Track bị mất sẽ bị quên.
- **Giải thích bất đồng bộ.**
  - Quyết định cảnh báo không chờ phần giải thích.
  - SHAP chỉ chạy khi có cảnh báo mới bắt đầu (vài ms).
  - Counterfactual chỉ chạy khi được yêu cầu (nút trên giao diện hoặc `xai_eval`).
  - Vẽ đồ thị chỉ làm ở giao diện.
- **Nguồn gốc.**
  - Gói mô hình ghi lại: `feature_schema` (`v4feat-1.0`), lược đồ scene graph (`sg-1.0`), lược đồ KG (`kg-1.0`), hash cấu hình
    và dấu thời gian huấn luyện.
  - Nạp gói có lược đồ đặc trưng khác sẽ báo lỗi (đã kiểm thử).
- **Log, kiểu và lỗi.**
  - Mã có chú thích kiểu.
  - Thí nghiệm ghi log vào `experiments/v4/*.log`.
  - Thiếu mô hình thì giao diện báo rõ ràng.
- **Tài nguyên.** Số đo nằm trong [SAFEDRIVE_V4_TEST_REPORT.md](SAFEDRIVE_V4_TEST_REPORT.md) §4.

## 5. Vòng sản phẩm: app duy nhất, chế độ trực tiếp, near-miss intelligence
```
camera / video demo ─► src/live CaptureThread (v3, khung mới nhất) ─► lưới 10 Hz ─► V4LiveEngine (= LiveEngine v3 + chuyển động ego)
     │                                                                              │ dòng, biến đổi camera, xác suất v3
     └► InputQualityMonitor ─────────────────────────────────────────────────────┐ ▼
                                  V4Pipeline.step: scene graph ─► suy luận có xét bất định ─► chính sách 5 trạng thái ─► vết
                                                                                   ▼
                          EventRecorder v3 (5 s trước / 5 s sau) ─► EventStore (trong ổ mã hoá V:)
file video ─► FeatureExtractor v3 (YOLO, ByteTrack, flow, hiệu khung hình, ego) ─► V4Pipeline.process_video ─► TripStore
```

| Module | Vai trò |
|---|---|
| `uncertainty/subjective_logic.py` | Opinion, phép hội, hợp nhất, chiết khấu |
| `reasoning/uncertain_engine.py` | Phát hiện dựa trên opinion, rủi ro theo bước / theo thời gian, độ tin cậy quan sát |
| `uncertainty/input_quality.py` | DEGRADED_INPUT |
| `warning/policy.py` | LOW / MODERATE / HIGH (+ thận trọng) / INSUFFICIENT_EVIDENCE / DEGRADED_INPUT |
| `event_memory/store.py` | Loại sự kiện tự động (không bao giờ là collision); xem xét (xác nhận / bác bỏ / đổi nhãn; collision cần bằng chứng); clip chỉ nằm trong kho mã hoá; xuất |
| `app/core.py` | Chuyến đi, phân tích video / clip, clip có chú thích đọc lại từ nguồn, báo cáo chuyến đi và PDF |
| `app/live.py` | Bộ điều khiển trực tiếp chạy trên luồng riêng, nhịp 10 Hz |
| `app/Home.py` + `pages/1–8` | Các màn hình sản phẩm (trang 8: Annotation Intelligence) |

**Tái sử dụng từ v3 ở chế độ chỉ đọc:**
- `LiveEngine` (kế thừa, chỉ thêm `needs_ego`);
- `CaptureThread`, `CameraSource` / `VideoFileSource`;
- `EventRecorder`, `FeatureExtractor`;
- `draw_frame` / `write_video`, `TabularPredictor`;
- kiểu báo cáo fpdf.

**Suy giảm có kiểm soát:**
- camera lỗi: DEGRADED_INPUT và vòng lặp dừng;
- luồng bị gián đoạn > 1 s: đặt lại bộ máy và đồ thị;
- thiếu kho mã hoá: không lưu clip, không nhận tải lên;
- thiếu dữ liệu phát lại: hiện thông báo thay vì đồ thị;
- lỗi trong luồng trực tiếp: trạng thái "error", kèm traceback trên giao diện.
