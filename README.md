# 🛡️ SafeDrive AI

**Hệ thống AI dự đoán sớm nguy cơ va chạm giao thông, có khả năng giải thích và định lượng độ tin cậy**
*(Explainable and Uncertainty-Aware Early Traffic Collision Prediction System)*

SafeDrive AI phân tích video camera hành trình (dashcam) và ước lượng nguy cơ va chạm hoặc suýt va chạm (near-miss) **trước khi
nó xảy ra**.

> **Người mới?** Đọc [docs/HUONG_DAN_TIEP_NHAN_DU_AN.md](docs/HUONG_DAN_TIEP_NHAN_DU_AN.md) trước: tóm tắt, luồng dữ liệu, bản đồ
> thư mục, cách chạy và lộ trình đọc. Sơ đồ các luồng: [docs/THIET_KE_LUONG.md](docs/THIET_KE_LUONG.md).

Quy trình:
1. Phát hiện đối tượng bằng YOLOv8.
2. Theo vết bằng ByteTrack.
3. Đặc trưng chuyển động trên mặt phẳng ảnh và đặc trưng ngoại hình ResNet-18.
4. Ensemble sâu theo thời gian (MC-Dropout, hiệu chỉnh nhiệt độ).
5. Bộ máy đánh giá rủi ro, cho ra một trong các mức NORMAL / CAUTION / WARNING / HIGH RISK / **UNCERTAIN**.
6. Giải thích bằng Grad-CAM / Integrated-Gradients.

Hệ thống chạy được trên laptop có GPU 4 GB hoặc chỉ CPU.

> Đây là nguyên mẫu nghiên cứu cho chương trình AI ứng dụng của Vingroup. Không phải hệ thống an toàn đã được chứng nhận.

## Bản cuối: `v4.0-final` (2026-12-02)
- **Dự đoán và cảnh báo:** v3 đóng băng (không đổi).
- **Giải thích:** scene graph và knowledge graph v4. Cạnh APPROACHING đã được ổn định theo phương án đạt mọi tiêu chí ở vòng 2 đăng
  ký trước (hộp khoá 256 video).
- **Tổng kết lõi AI:** [docs/SAFEDRIVE_V4_AI_CORE_FINAL.md](docs/SAFEDRIVE_V4_AI_CORE_FINAL.md).
- **Bài báo:** [docs/manuscript/SafeDrive_AI_manuscript.md](docs/manuscript/SafeDrive_AI_manuscript.md), mục XI.
- **N3-07A / E10** (thí nghiệm xác nhận chọn khung để gán nhãn, mô phỏng trên dev, đã đăng ký trước) **đã chạy xong**.
  - U-H và Top-p̄ đều tốt hơn Random (AUC-mAP +0.055).
  - Không có bằng chứng U-H tốt hơn Top-p̄.
  - Chi tiết: [docs/SAFEDRIVE_V4_E10_RESULTS.md](docs/SAFEDRIVE_V4_E10_RESULTS.md).

## SafeDrive AI V4: trợ lý an toàn lái xe
- **App:** một app duy nhất `safedrive_v4/app` gồm trang Home và 8 trang:
  1. Trợ lý lái xe trực tiếp
  2. Phân tích video
  3. Đồ thị cảnh giao thông
  4. Giải thích rủi ro
  5. Bộ nhớ near-miss
  6. Báo cáo chuyến đi
  7. Chẩn đoán
  8. **Annotation Intelligence** (gán nhãn có bằng chứng, nhiều người gán nhãn)
- **Mô hình v3 giữ nguyên, không huấn luyện lại.** V4 bổ sung các phần sau:
  - đồ thị cảnh (scene graph) và knowledge graph với các luật R01–R10;
  - suy luận bất định bằng subjective logic;
  - TreeSHAP;
  - chính sách cảnh báo 5 trạng thái;
  - kho sự kiện được mã hoá;
  - hệ thống gán nhãn có kiểm soát chất lượng.
- **Kết quả nghiên cứu V4:** kết hợp đặc trưng đồ thị **không** cho kết quả tốt hơn v3. Hai vấn đề cốt lõi còn mở:
  - độ tin cậy subjective logic gần như không mang thông tin (AUROC 0.52);
  - quan hệ trong đồ thị cảnh chưa ổn định (thời gian tồn tại trung vị 0.2 s).
- **Tài liệu:**
  - [docs/SAFEDRIVE_V4_ARCHITECTURE.md](docs/SAFEDRIVE_V4_ARCHITECTURE.md)
  - [docs/SAFEDRIVE_V4_AI_CORE_AUDIT.md](docs/SAFEDRIVE_V4_AI_CORE_AUDIT.md)
  - [docs/SAFEDRIVE_V4_ANNOTATION_DESIGN.md](docs/SAFEDRIVE_V4_ANNOTATION_DESIGN.md)
  - [docs/SAFEDRIVE_V4_ANNOTATION_USER_GUIDE.md](docs/SAFEDRIVE_V4_ANNOTATION_USER_GUIDE.md)
- **Chạy app:** `.venv\Scripts\streamlit run safedrive_v4/app/Home.py --server.port 8502 --server.address localhost`

## Mô hình hiện tại: v3 (mặc định), xem [docs/EARLY_WARNING_V3.md](docs/EARLY_WARNING_V3.md)
**Đầu vào:** YOLOv8n + ByteTrack, cho ra ba nhóm tín hiệu (không dùng CNN):
- 28 tín hiệu chuyển động trên mặt phẳng ảnh;
- bộ mô tả hiệu ảnh khung hình 20 chiều;
- 18 tín hiệu tương tác giữa các xe (cắt làn, khoảng cách / tốc độ tiến lại xe phía trước, thời gian gặp nhau theo cặp, …).

**Mô hình:**
- Mỗi tín hiệu được tổng hợp thành 8 giá trị theo thời gian (cửa sổ 1 s).
- LightGBM ×5 huấn luyện với mẫu âm dày đặc trên 1.276 video dev.
- Hiệu chỉnh Platt.

**Mức cảnh báo:** đặt theo ngân sách báo động giả đo trên luồng dev: CAUTION 20 / WARNING 10 / HIGH 5 lần báo động giả mỗi giờ.

**v3-stabilized** có thêm bù chuyển động của camera; nên dùng khi camera rung.

| Held-out (224 video Nexar không bao giờ dùng để lựa chọn) | v3 | v2-light (mặc định trước đây) |
|---|---|---|
| mAP / ROC-AUC / ECE | 0.620 / 0.816 / 0.028 | 0.607 / 0.809 / 0.055 (cấu hình v2 huấn luyện lại trên cùng dữ liệu) |
| Recall tại 5 / 10 / 20 báo động giả mỗi giờ (cùng mức báo động giả) | 0.107 / 0.116 / 0.241 | 0.036 / 0.116 / 0.179 (khác biệt không có ý nghĩa thống kê) |
| Camera rung, mAP trên clip kiểm thử | 0.42–0.49 (v3-stabilized **0.60–0.64**) | 0.42–0.50 |
| Tốc độ đầu-cuối | 42 fps GPU · 19 fps chỉ CPU | 43 fps GPU · 19 fps chỉ CPU |

## Các phiên bản trước
**v3.1** (tính năng sản phẩm, không đổi mô hình):
- Chọn độ nhạy cảnh báo: Thận trọng / Cân bằng / Nhạy = 5 / 10 / 20 báo động giả mỗi giờ trên dev. Đo trên held-out được
  2.5 / 8.5 / 16.1 lần/giờ.
- Trang **Near-Miss Memory**: các sự kiện kèm clip, tín hiệu đo được và lời giải thích.
- Báo cáo an toàn theo chuyến đi (PDF / JSON).

Xem [docs/SAFEDRIVE_NEXT_VERSION.md](docs/SAFEDRIVE_NEXT_VERSION.md) và bản đánh giá
[docs/SAFEDRIVE_V3_AUDIT.md](docs/SAFEDRIVE_V3_AUDIT.md).

**v3.2 Trợ lý lái xe trực tiếp:**
- **Chức năng:**
  - nguồn vào là webcam hoặc video demo; hiển thị trực tiếp khung, ID và mức rủi ro;
  - cảnh báo bằng âm thanh có thời gian chờ;
  - clip sự kiện gồm 5 s trước (bộ đệm vòng) và 5 s sau;
  - báo cáo phiên lái xe.
- **Đo trên laptop thử nghiệm:**
  - 9.95 bước/s ở tốc độ mô hình 10 Hz;
  - độ trễ đầu-cuối 18.5 / 22.8 ms (p50 / p95, GPU) và 56 / 62 ms (chỉ CPU);
  - RAM không tăng sau 15 phút.

Xem [docs/SAFEDRIVE_V32_USER_GUIDE.md](docs/SAFEDRIVE_V32_USER_GUIDE.md) và
[docs/SAFEDRIVE_V32_TEST_REPORT.md](docs/SAFEDRIVE_V32_TEST_REPORT.md).

**v3.3 Kiểm chứng thực tế:**
- Siêu dữ liệu phiên và kiểm soát đồng thuận.
- Ghi dòng thời gian và toàn bộ phiên.
- Trang gán nhãn ground truth có người gán nhãn thứ hai.
- Chỉ số thực tế và bảng điều khiển *Real-world Evaluation*.

Số giờ lái xe thực tế đã ghi: **0 h**. Xem
[docs/SAFEDRIVE_V33_REAL_WORLD_VALIDATION.md](docs/SAFEDRIVE_V33_REAL_WORLD_VALIDATION.md).

**v3.4 Chiến dịch thu thập dữ liệu:**
- Nguồn gốc mô hình đóng băng được ghi cho từng phiên.
- Hai người gán nhãn độc lập (blind).
- Chia dữ liệu theo nhóm, có kiểm tra rò rỉ.
- Bản sao đã làm mờ và qua kiểm duyệt quyền riêng tư.

Đã thu thập: **0 h**. Xem [docs/SAFEDRIVE_V34_DATA_COLLECTION_PLAN.md](docs/SAFEDRIVE_V34_DATA_COLLECTION_PLAN.md).

**v3.4.3 / v3.4.4 Sẵn sàng trước chiến dịch:**
- 15 tiêu chí kiểm tra dựa trên bằng chứng, kết luận GO / NO-GO.
- Sao lưu ngoài có kiểm tra khôi phục.
- Quy trình kiểm duyệt quyền riêng tư.
- Danh sách kiểm tra cho người vận hành.

Quyết định hiện tại: **NO-GO**, đạt 11/15 tiêu chí; 4 tiêu chí còn lại cần con người thực hiện. Xem
[docs/SAFEDRIVE_V344_NO_GO_CLOSURE_REPORT.md](docs/SAFEDRIVE_V344_NO_GO_CLOSURE_REPORT.md).

Cảnh báo sớm vẫn là bài toán còn mở: ở khoảng 10 báo động giả mỗi giờ, chỉ khoảng 1/8 vụ va chạm nhận được cảnh báo hợp lệ.
Các phiên bản cũ hơn được mô tả trong [docs/LIGHTWEIGHT_OPTIMIZATION.md](docs/LIGHTWEIGHT_OPTIMIZATION.md) (v2) và
[docs/RESULTS_AND_DISCUSSION.md](docs/RESULTS_AND_DISCUSSION.md) (v1).

## Bắt đầu nhanh (Windows, PowerShell)
```powershell
cd D:\SanphambpAI
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu118   # hoặc /whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest -q          # bộ kiểm thử
.venv\Scripts\streamlit run app.py         # http://localhost:8501 (chỉ localhost)
```

## Dữ liệu (Nexar Dashcam Collision Prediction, cần xin quyền, giấy phép Nexar Open Data License)
1. Chấp nhận điều khoản tại https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction.
2. Sao chép `.env.example` thành `.env` và điền `HF_TOKEN=...`, hoặc chạy `.venv\Scripts\huggingface-cli login`.
3. Chạy quy trình:
```powershell
.venv\Scripts\python scripts\download_nexar.py        # tập con cân bằng 200 + 200 (~8 GB) -> data\raw\nexar
.venv\Scripts\python scripts\prepare_dataset.py       # nhãn, kiểm tra, chia theo video, thống kê
.venv\Scripts\python scripts\extract_features.py      # phát hiện + theo vết + optical flow + CNN, có cache (chạy tiếp được)
.venv\Scripts\python scripts\run_experiments.py       # baseline, ablation, ensemble, bộ máy rủi ro, cảnh báo sớm
.venv\Scripts\python scripts\run_robustness.py        # độ bền v1 trước nhiễu (chạy lại toàn bộ quy trình)
# --- v2: tối ưu nhẹ ---
.venv\Scripts\python scripts\add_framediff.py         # thêm đặc trưng hiệu khung hình vào cache (chỉ giải mã)
.venv\Scripts\python scripts\profile_perception.py    # đo chi phí detector / CNN / flow
.venv\Scripts\python scripts\run_light_cv_select.py   # v2.1: chọn bằng CV trên train+val, đánh giá test một lần
.venv\Scripts\python scripts\recalibrate_caution.py   # hiệu chỉnh mức CAUTION cho sản phẩm (chỉ dữ liệu dev)
.venv\Scripts\python scripts\run_robustness.py --model-dir models/safedrive_v2_light --out robustness_light.json
.venv\Scripts\python scripts\run_cv_study.py          # kiểm chứng chéo trên 400 video
.venv\Scripts\python scripts\benchmark_pipeline.py    # FPS / VRAM đầu-cuối, mọi mô hình
# --- v3: tối ưu cảnh báo sớm (toàn bộ dữ liệu) ---
.venv\Scripts\python scripts\download_nexar.py --per-class 750
.venv\Scripts\python scripts\prepare_full_split.py    # chia trước 1.100 video mới (dev_new / test_ext)
.venv\Scripts\python scripts\extract_features.py --splits data/processed/all_ids.json --no-cnn
.venv\Scripts\python scripts\add_ego_features.py      # bổ sung chuyển động camera vào cache cũ
.venv\Scripts\python scripts\run_ew_study.py --dev full   # giai đoạn A/B/C + đánh giá held-out
.venv\Scripts\python scripts\deploy_v3.py && .venv\Scripts\python scripts\ew_heldout_compare.py
.venv\Scripts\python scripts\train_v3_variant.py --groups motion,diff,ego_h,rel_h --labels "L7 dense negatives (40/video)" --out models/safedrive_v3_stabilized
.venv\Scripts\python scripts\shake_dev_probe.py
.venv\Scripts\python scripts\run_robustness.py --model-dir models/safedrive_v3 --out robustness_v3.json
.venv\Scripts\python scripts\make_reports.py          # hình, tài liệu kết quả, báo cáo PDF, slide
```
Video không được phân phối kèm repo này; xem giấy phép của bộ dữ liệu. Thư mục `data/`, `models/` và `.env` không có trên GitHub.

## Cấu trúc
```
app.py, pages/, ui/        bảng điều khiển Streamlit v3 (8 trang)
safedrive_v4/              V4: scene graph, KG, suy luận bất định, XAI, chính sách cảnh báo, kho sự kiện, annotation, app V4
configs/default.yaml       toàn bộ cấu hình
src/                       data · preprocessing · detection · tracking · features · prediction · uncertainty
                           explainability · risk · evaluation · visualization · reporting · pipeline.py
scripts/                   các bước quy trình tái lập được
tests/                     kiểm thử đơn vị, tích hợp và giao diện
experiments/               các lần chạy theo thời gian; experiments/latest = mới nhất
docs/                      đánh giá, báo cáo dữ liệu, tổng quan tài liệu, phương pháp, kết quả, bản thảo bài báo …
reports/                   hình, báo cáo PDF, slide
```

## Docker (CPU)
```powershell
docker build -t safedrive-ai .
docker run -p 127.0.0.1:8501:8501 -v ${PWD}/models:/app/models -v ${PWD}/experiments:/app/experiments safedrive-ai
```

## Giấy phép
- Mã nguồn: dùng cho nghiên cứu.
- YOLOv8 (Ultralytics): AGPL-3.0.
- Trọng số ResNet-18: torchvision (BSD).
- Dữ liệu: Nexar Open Data License, yêu cầu ghi nguồn và cấm bán lại hoặc tái định danh.
