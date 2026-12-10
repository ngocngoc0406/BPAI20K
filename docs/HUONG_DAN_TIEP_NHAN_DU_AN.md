# Hướng dẫn tiếp nhận dự án SafeDrive AI

Tài liệu này dành cho người mới tham gia dự án, cần hiểu toàn bộ hệ thống mà không phải đọc hết khoảng 90 tài liệu trong
`docs/`. Phiên bản được mô tả là bản chốt **v4.0-final**. Bản này thêm bộ dựng video demo, phần hiển thị Live mượt hơn và tài
liệu này, nhưng không đổi phân tích hay kết quả.

---

## 1. Tóm tắt trong một phút

**SafeDrive AI** nhận video từ camera hành trình (dashcam) và cảnh báo sớm nguy cơ va chạm. Mỗi cảnh báo đi kèm lý do và mức độ
chắc chắn.

Hệ thống có hai lớp:
- **Lớp V3 (đóng băng):** phát hiện và bám vết vật thể (YOLOv8n + ByteTrack), tính tín hiệu chuyển động, rồi dự đoán xác suất va
  chạm (LightGBM ×5, hiệu chỉnh Platt). Đây là phần **dự đoán chính**. Lớp này không được sửa hay huấn luyện lại; mọi thay đổi
  đều bị kiểm tra bằng hash.
- **Lớp V4 (bổ sung):**
  - dựng **scene graph** (đồ thị cảnh: ai đang làm gì với ai theo thời gian);
  - suy luận trên đồ thị tri thức với độ bất định (subjective logic);
  - cảnh báo 5 trạng thái;
  - giải thích bằng chứng;
  - lưu sự kiện;
  - công cụ gán nhãn.

**Kết quả quan trọng:**

| Nội dung | Kết quả |
|---|---|
| Mô hình v3 trên 224 video held-out | mAP 0.620, ROC-AUC 0.816, ECE 0.028 |
| Đặc trưng đồ thị V4 có làm dự đoán tốt hơn v3 không | **Không** (kết quả âm tính, đã ghi nhận) |
| Bộ ổn định quan hệ APPROACHING (vòng 2, hộp khoá 256 video) | **Đạt mọi tiêu chí**: nhấp nháy −7.45 điểm %, recall +3.37 điểm %, đổi trạng thái ngược −51 % |
| E10, chọn khung để gán nhãn (N3-07A) | Chọn có định hướng tốt hơn ngẫu nhiên (+0.055 AUC-mAP, p < 0.001); U-H không hơn Top-p̄ |
| Kiểm thử | 683 test đều đạt |

---

## 2. Thuật ngữ cần biết trước

| Thuật ngữ | Nghĩa trong dự án |
|---|---|
| **Nexar** | Bộ dữ liệu video dashcam công khai có nhãn va chạm hoặc suýt va chạm và thời điểm sự kiện |
| **dev** | 1.276 video dùng để phát triển: train 280 + val 60 + dev_new 936 |
| **held-out** | 224 video (test 60 + test_ext 164) **chỉ dùng để đánh giá cuối**. Không được đọc khi phát triển; code có `HeldOutGuard` chặn |
| **Bước (step)** | Hệ thống xử lý 10 lần mỗi giây, mỗi bước 0.1 s |
| **Scene graph** | Đồ thị mỗi bước. Nút là ego (xe mình), xe, người. Cạnh là quan hệ: APPROACHING, CUTTING_IN, CROSSING_PATH, FOLLOWING, … |
| **g, τ (tau)** | g: tốc độ phóng to của khung bao (vật lớn dần tức là đang tiến lại). τ: ước lượng thời gian tới va chạm trên ảnh |
| **Nhấp nháy (flicker)** | Quan hệ bật/tắt liên tục giữa các bước, làm giải thích kém tin cậy |
| **Subjective logic (SL)** | Biểu diễn niềm tin dạng (belief, disbelief, uncertainty) cho mỗi quan hệ hoặc luật |
| **FA/h** | Số báo động giả mỗi giờ lái bình thường. Ngưỡng cảnh báo được đặt theo ngân sách FA/h |
| **Đăng ký trước (preregistration)** | Viết và **khoá** (bằng SHA-256) giả thuyết, tiêu chí và cách phân tích **trước** khi chạy thí nghiệm, để không "chọn kết quả đẹp" |
| **Hộp khoá (lockbox)** | Tập video dev giữ riêng, chỉ chấm **một lần** sau khi đã chọn xong cấu hình |
| **Khoá mã (code lock)** | Ghi hash toàn bộ code và cấu hình của một thí nghiệm. Ví dụ E10 dùng khoá v7 |

---

## 3. Luồng dữ liệu (đọc từ trên xuống)

```
Video dashcam (30 fps)
  │
  ▼  [V3, src/]  mỗi 0.1 s
  ├─ src/detection/detector.py        YOLOv8n: phát hiện xe, người, ...
  ├─ src/tracking/tracker.py          ByteTrack: gán ID theo thời gian
  ├─ src/features/*                   optical flow, ego motion, 28 tín hiệu chuyển động, 18 tín hiệu tương tác
  └─ src/prediction/*                 cửa sổ 1 s → 528 đặc trưng → LightGBM ×5 → xác suất rủi ro p
  │
  ▼  [V4, safedrive_v4/]  cùng bước 0.1 s, điều phối bởi safedrive_v4/pipeline.py (V4Pipeline.step)
  ├─ scene_graph/builder.py           dựng scene graph tăng dần (nút, 12 loại quan hệ, bằng chứng)
  ├─ scene_graph/approaching_stabilizer.py   thay cạnh APPROACHING bằng bản đã ổn định (g thô + trung vị 5 bước)
  ├─ reasoning/ + knowledge_graph/    10 luật R01–R10 trên đồ thị → phát hiện rủi ro, bằng chứng
  ├─ uncertainty/                     subjective logic, độ tin cậy nhận thức, chất lượng đầu vào
  ├─ warning/policy.py                LOW / MODERATE / HIGH / INSUFFICIENT_EVIDENCE / DEGRADED_INPUT
  ├─ explainability/                  TreeSHAP, chuỗi đồ thị → lý do cảnh báo
  └─ event_memory/                    vết bằng chứng niêm phong cho mỗi cảnh báo, kho sự kiện mã hoá
  │
  ▼  safedrive_v4/app/                giao diện Streamlit (localhost:8502)
```

**Quy tắc cảnh báo** (`warning/policy.py`):
- **MODERATE:** p vượt ngưỡng ứng với 20 FA/h trong 3 bước liên tiếp.
- **HIGH:** p vượt ngưỡng ứng với 10 FA/h trong 3 bước liên tiếp.
- **INSUFFICIENT_EVIDENCE:** khi mô hình quá bất định. Trạng thái này có trong code nhưng **đang tắt** trong sản phẩm, vì
  chưa có tín hiệu bất định nào được kiểm chứng (xem `docs/THIET_KE_LUONG.md` §3).
- **DEGRADED_INPUT:** khi video xấu (tối, đứng hình, …).

---

## 4. Bản đồ thư mục: file nào làm gì

### Thư mục gốc
| Đường dẫn | Vai trò |
|---|---|
| `safedrive_v4/` | **Code V4**, phần chính của bản chốt |
| `src/` | Code V3 (đóng băng, V4 dùng lại ở chế độ chỉ đọc) |
| `tests/` | 683 test (`test_v4_*`, `test_frame_al_*`, ...) |
| `scripts/` | Script chạy thí nghiệm, báo cáo, dựng demo (`render_v4_demo.py`) |
| `docs/` | Tài liệu; bài báo ở `docs/manuscript/` |
| `experiments/` | Kết quả thí nghiệm (JSON có hash và provenance) |
| `configs/` | Cấu hình V3 và `frozen_v3_hashes.json` (hash đóng băng) |
| `data/`, `models/` | Dữ liệu (khoảng 25 GB) và mô hình. **Chỉ có trên máy, không có trong git** |
| `app.py`, `pages/`, `ui/` | App cũ của V3 (cổng 8501). Không phải sản phẩm V4 |

### Bên trong `safedrive_v4/`
| Thư mục / file | Vai trò | Nên đọc trước |
|---|---|---|
| `pipeline.py` | **Xương sống**: `V4Pipeline.step` nối mọi khối trong một bước | `step`, `process_video` |
| `scene_graph/` | `schema.py` (Node, Edge, Snapshot), `builder.py` (dựng đồ thị), `approaching_stabilizer.py` | `schema.py`, rồi `builder.py` |
| `knowledge_graph/ontology.py` | Ontology: loại nút, quan hệ, luật | |
| `reasoning/` | `rules.py` (R01–R10), `engine.py`, `uncertain_engine.py` (bản có subjective logic) | `rules.py` |
| `uncertainty/` | `subjective_logic.py`, `reliability.py`, `input_quality.py` | |
| `warning/policy.py` | Chính sách cảnh báo 5 trạng thái | cả file (ngắn) |
| `explainability/` | `shap_tree.py`, `graph_explain.py`, `counterfactual.py`, `views.py` | |
| `event_memory/` | `trace.py` (vết bằng chứng), `store.py` (kho sự kiện) | |
| `app/` | `Home.py` (điều hướng), `overview.py` và `views/` (live, analysis, events, n3, labeling, settings), `live.py`, `core.py`, `ui.py` | `views/analysis.py` |
| `annotation/` | Hệ thống gán nhãn có bằng chứng, nhiều người gán, đồng thuận | |
| `frame_al/`, `n3_07a/` | Thí nghiệm active learning N3-07A (E9, E10) | chỉ khi cần |
| `evaluation/` | Code các vòng kiểm toán và thí nghiệm lõi AI | chỉ khi cần |
| `prediction/` | GNN (hướng thử nghiệm, không dùng trong sản phẩm) | không cần |
| `configs/v4_default.json` | Cấu hình V4 (hash của nó được ghi vào mọi kết quả) | |

---

## 5. Chạy thử

Mở terminal tại thư mục dự án và chạy các lệnh sau.

```powershell
# Ứng dụng V4 (chỉ localhost)
.venv\Scripts\streamlit run safedrive_v4/app/Home.py --server.port 8502 --server.address localhost
# → mở http://localhost:8502

# Toàn bộ test (khoảng 30 phút)
.venv\Scripts\python -m pytest -q

# Dựng lại video demo vào reports/
.venv\Scripts\python scripts/render_v4_demo.py
```

**Các trang của app (giao diện tiếng Việt), theo thứ tự nên xem:**

| Trang | Chức năng |
|---|---|
| Trợ lý lái xe trực tiếp | Chạy video demo như đang lái thật. Khung hình phát qua luồng MJPEG chỉ trên 127.0.0.1:8503 |
| Phân tích video | Phân tích cả video, ra dòng thời gian mức rủi ro và danh sách sự kiện |
| Đồ thị cảnh giao thông | Xem đồ thị cảnh tại từng thời điểm |
| Giải thích rủi ro | Vì sao cảnh báo: luật nào, quan hệ nào, SHAP |
| Bộ nhớ suýt va chạm | Sự kiện đã lưu |
| Báo cáo chuyến đi | Báo cáo chuyến đi |
| Chẩn đoán mô hình & hệ thống | Nguồn gốc mô hình, độ trễ, tài nguyên |
| Gán nhãn thông minh | Gán nhãn có bằng chứng |

**Video demo có sẵn:** `reports/demo_v4_tong_hop.mp4`. Video phát chậm 0.5x và chỉ dùng video dev, nên chỉ để minh hoạ, không
phải để đánh giá.

---

## 6. Cách dự án làm nghiên cứu

Phần này là chỗ dự án khác các project thông thường, và cũng là chỗ hay bị hỏi khi bảo vệ.

1. **Tách dev và held-out tuyệt đối.** Mọi phát triển, chọn tham số và thí nghiệm lõi AI chỉ dùng dev. Held-out chỉ dùng cho
   đánh giá cuối của v3.
2. **Đăng ký trước, rồi mới chạy.**
   - Giả thuyết, tiêu chí đạt và cách phân tích được viết ra rồi khoá bằng SHA-256.
   - Sai lệch so với bản đăng ký được ghi vào mục "sai lệch". Bản đã khoá không bao giờ sửa.
3. **Hộp khoá:** cấu hình được chọn trên DEV80, rồi chấm **một lần duy nhất** trên hộp khoá (script từ chối chấm lần hai).
4. **Kết quả âm tính được giữ như kết quả.** Ví dụ: đặc trưng đồ thị không cải thiện dự đoán; P1, P2c, P3 vòng 1 đều âm tính.
5. **Tái lập:** mỗi kết quả có JSON kèm hash code, hash cấu hình và provenance; chạy lại phải ra trùng khớp.

**Các mốc nghiên cứu chính** (chi tiết ở `docs/SAFEDRIVE_V4_AI_CORE_FINAL.md`):

| Mốc | Nội dung | Kết luận |
|---|---|---|
| C1 | Cổng độ tin cậy SL chặn cảnh báo | Lỗi logic (AUROC 0.52). Đã bỏ, SL chỉ để hiển thị |
| H1 | Phát hiện ngoài phân phối (OOD) | Không phân biệt được lỗi mô hình. Không dùng |
| M3, P6 | Kiểm toán tracker và detector | Nhấp nháy chủ yếu do detector bỏ sót, track bị hở |
| Vòng 1 (P1, P2c, P3) | Ba cách sửa nhấp nháy | Cả ba âm tính |
| Vòng 2 | Ổn định từng quan hệ | APPROACHING đạt và đã đưa vào sản phẩm. Các quan hệ khác bị bác hoặc chưa kết luận |
| E9, E10 (N3-07A) | Chọn khung nào để gán nhãn | Có định hướng tốt hơn ngẫu nhiên. Phương pháp bất định U-H không hơn Top-p̄ |

---

## 7. Giới hạn cần nói rõ khi trình bày

- **Nguyên mẫu nghiên cứu:** không điều khiển xe, chưa thử trên xe thật. Mới đánh giá trên dữ liệu Nexar.
- **Không có nhãn thật** cho khung bao, danh tính hay quan hệ. Kết luận về scene graph dựa trên tham chiếu, tiêm lỗi hoặc dữ liệu
  tổng hợp.
- **Chuyển động đo trên mặt phẳng ảnh**, chưa có độ sâu.
- **CUTTING_IN và POTENTIAL_CONFLICT** chưa được cải thiện hay kiểm chứng.
- **Track v3 hay bị hở** (khoảng 98 lần mỗi phút), chủ yếu do detector bỏ sót.
- Thêm chi tiết: `docs/LIMITATIONS.md`, `docs/FUTURE_WORK.md`.

---

## 8. Lộ trình đọc đề xuất (khoảng 1–2 tuần)

| Bước | Đọc hoặc làm | Thời gian |
|---|---|---|
| 1. Tổng quan | Tài liệu này; `README.md`; `docs/PROBLEM_STATEMENT.md`; xem `reports/demo_v4_tong_hop.mp4` | 1 ngày |
| 2. Bài báo | `docs/manuscript/SafeDrive_AI_manuscript.md` (mục XI là V4) | 1 ngày |
| 3. Kiến trúc V4 | `docs/SAFEDRIVE_V4_ARCHITECTURE.md`, `SAFEDRIVE_V4_SCENE_GRAPH.md`, `SAFEDRIVE_V4_UNCERTAINTY.md`, `SAFEDRIVE_V4_XAI.md` | 2 ngày |
| 4. Chạy thử | Mở app, đi qua 8 trang, đối chiếu với mục 3 và 4 ở trên | 1 ngày |
| 5. Đọc code | `pipeline.py` (`step`), rồi `scene_graph/`, `reasoning/rules.py`, `warning/policy.py`; đọc test tương ứng trong `tests/` | 3–4 ngày |
| 6. Nghiên cứu | `docs/SAFEDRIVE_V4_AI_CORE_FINAL.md`, `docs/AI_CORE_ROUND2_RESULTS.md`, `docs/SAFEDRIVE_V4_E10_RESULTS.md` | 2 ngày |

---

## 9. Tự kiểm tra: đã hiểu dự án chưa?

Trả lời được các câu sau mà không cần mở tài liệu là đã nắm dự án:

1. Từ một khung hình đến một cảnh báo HIGH, dữ liệu đi qua những khối nào?
2. Vì sao V3 bị đóng băng, và V4 thêm gì nếu không cải thiện được dự đoán?
3. APPROACHING là gì, vì sao nó nhấp nháy, và bộ ổn định sửa thế nào?
4. Dev, held-out, DEV80 và hộp khoá khác nhau ra sao? Vì sao không được đọc held-out?
5. Đăng ký trước là gì? Vì sao kết quả âm tính vẫn được commit?
6. E10 hỏi gì, và kết luận gì cho quy trình gán nhãn?
7. Ba giới hạn lớn nhất của hệ thống là gì?
