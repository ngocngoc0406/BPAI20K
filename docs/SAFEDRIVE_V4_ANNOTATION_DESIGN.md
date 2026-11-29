# SafeDrive V4: Gán nhãn thông minh dựa trên bằng chứng: Thiết kế (Phase A)

**Mục đích.** Tạo ground truth do con người gán cho bài toán **dự báo rủi ro khi lái xe**. Ground truth gồm:
- khoảng thời gian có rủi ro;
- các đối tượng liên quan và tương tác giữa chúng;
- độ bất định của người gán nhãn;
- bằng chứng hình ảnh.

Nhãn do **hai người gán nhãn độc lập** tạo ra, việc phân xử được tách riêng. Hệ thống được tích hợp thành trang
**8 · Annotation Intelligence** của app SafeDrive V4.

**Hệ thống không bao giờ:** dùng đầu ra của mô hình làm ground truth, hoặc tự động gán nhãn.

## 1. Đánh giá hiện trạng: cái đã có và cái được tái sử dụng
| Đã có (v3.4, `src/realworld/`) | Trạng thái | Tái sử dụng trong V4 |
|---|---|---|
| `annotation.py`: lược đồ sự kiện (bắt đầu, thời điểm sự kiện, kết thúc, 5 loại, độ tin cậy, mô tả bằng chứng + thời điểm khung hình) | hoạt động; đã kiểm thử | Giữ khái niệm và các loại. Nhập `cohen_kappa` và thuật toán **ghép** tIoU ở chế độ chỉ đọc. `delete()` ghi đè file nên mất lịch sử, vì vậy V4 dùng kho chỉ-ghi-thêm riêng |
| `annotation.agreement` / `consensus` / `Disagreement` | hoạt động | V4 mở rộng phần đồng thuận cho ranh giới, đối tượng, quan hệ và thuộc tính thứ bậc. Bản ghi bất đồng giữ cùng ý tưởng: không ép đồng thuận |
| `training.py`: khoá khi nộp (nhãn được hash khi nộp; đáp án ẩn cho đến khi mọi người đã nộp) | hoạt động | Cùng cơ chế khoá quyết định khi nào người gán nhãn kia hoặc người phân xử được xem kết quả |
| `privacy.py`: danh sách quyền xem video gốc, điều phối viên, chính sách chia sẻ | hoạt động | Video gốc chỉ dành cho người có quyền xem gốc. Điều phối viên thực hiện phân xử và xuất dữ liệu. Việc xuất bị kiểm soát bởi chính sách chia sẻ |
| `pages/11_Ground_Truth_Annotation.py` (app v3) | hoạt động cho phiên chiến dịch | **Không sửa** (thuộc app v3 đã đóng băng). Trang V4 là trang mới |
| V4 `event_memory`, `app/core.TripStore`, kho mã hoá (`default_root`) | hoạt động | Kho annotation nằm cạnh chúng, trong ổ VeraCrypt |
| Scene graph / KG của V4 | hoạt động (còn vấn đề quan hệ không ổn định C2) | Ánh xạ annotation → bộ ba KG và kiểm chứng scene graph (E6) |

Không sửa: `src/`, `pages/`, `ui/`, mô hình v3, ngưỡng, hiệu chỉnh và `configs/frozen_v3_hashes.json`.

## 2. Mô hình dữ liệu (lược đồ `ann-v4.0`, có phiên bản)
**Bản ghi.** Mỗi bản ghi có:
- `schema`, `record_id`, `video_id`, `annotator` (bí danh), `version`, `created`;
- `provenance`: phiên bản công cụ, SHA-256 của video, tốc độ khung hình.

| Bản ghi | Trường |
|---|---|
| **Actor** (đối tượng) | `label` (A, B, …); `cls` (car / truck / bus / motorcycle / bicycle / pedestrian / other / ego); `track_id` (id của bộ theo vết v3, nếu thấy); `ref_frame_t`; `box` (vẽ tay, chuẩn hoá) |
| **TemporalEvent** (A) | `category` ∈ {normal, risk_event, near_miss, collision, uncertain}. `t_start`, `t_peak`, `t_end`: đỉnh bắt buộc với risk_event / near_miss / collision; bắt đầu = lúc rủi ro bắt đầu thấy được, **không phải** lúc va chạm. `duration` (suy ra). `actors` [nhãn đối tượng]. `evidence` [≥ 1 EvidenceRef với loại sự kiện]. `rationale` (bắt buộc). `observation` ∈ {observed, inferred_from_sequence, insufficient_evidence}. `uncertainty` (C) |
| **Interaction** (B) | `subject` (đối tượng); `object` (đối tượng hoặc ego); `relation` ∈ {APPROACHING, MOVING_AWAY, CUTTING_IN, FOLLOWING, CROSSING, BRAKING, YIELDING, BLOCKING, COLLISION_INTERACTION}; `t_start`, `t_end`; `evidence` (≥ 2 khung hình: không bao giờ khẳng định quan hệ từ một khung); `annotator_confidence` (low / medium / high); `observation` (như trên); `event_id` (liên kết tuỳ chọn) |
| **Uncertainty** (C, nằm trong sự kiện) | `visibility_level` ∈ {clear, partial, poor, not_visible}; `occlusion_level` ∈ {none, partial, heavy}; `motion_blur` ∈ {none, mild, severe}; `lighting_quality` ∈ {good, low, very_low, glare}; `annotation_confidence` ∈ {low, medium, high}; `uncertainty_reason` (bắt buộc khi loại là uncertain, độ tin cậy thấp hoặc tầm nhìn poor / not_visible) |
| **Bất định / không nhìn thấy / không có sự kiện** | `category = normal` nghĩa là "đã xem, không có sự kiện". `uncertain` + `uncertainty_reason` nghĩa là "không xác định được". `visibility_level = not_visible` nghĩa là "không nhìn thấy". Bất đồng giữa hai người là trạng thái **được tính toán**, không phải một nhãn. **uncertain không bao giờ bị đổi thành normal**; khi xuất và khi tính chỉ số đều giữ riêng |
| **EvidenceRef** (D) | `video_id`, `t`, `frame_index`, `track_id` / `box` (tuỳ chọn), `image` (JPEG của khung hình, lưu trong kho mã hoá), `image_sha256`, `note` |
| **Counterfactual** (E, chỉ nghiên cứu) | `event_id`; `observed_facts` (tham chiếu tới bằng chứng và tương tác); `interpretation` (cách người gán nhãn hiểu); `hypothetical` (giả định "nếu …"); `answerable` ∈ {yes, partly, not_answerable_from_video}; `research_only = true`. **Không bao giờ xuất như ground truth, không bao giờ dùng để huấn luyện** |
| **Submission** (lần nộp) | Người gán nhãn, video, thời điểm, SHA-256 các bản ghi hiện tại. Video đã nộp bị khoá với người đó; sửa sau này được ghi thành bản sửa mới kèm lý do |
| **Adjudication** (phân xử) | Do điều phối viên thực hiện, chỉ sau khi cả hai đã nộp. Tham chiếu id bản ghi của hai người, quyết định (accept_A / accept_B / merged / unresolved) và bản ghi sau phân xử. Bản gốc không bao giờ bị sửa |

## 3. Lưu trữ và vết kiểm toán
- **Nhật ký thao tác chỉ-ghi-thêm.** Mỗi video và mỗi người gán nhãn có một nhật ký: `ops/<video>/<annotator>.jsonl`.
  - Mỗi mục là `{op: create | update | retract, record, at, annotator, reason, prev_hash, hash}`.
  - **Chuỗi hash** giúp phát hiện mọi chỉnh sửa hoặc xoá.
  - Trạng thái hiện tại được tính bằng cách duyệt lần lượt nhật ký.
  - Mọi phiên bản cũ đều **khôi phục** được bằng cách ghi thêm một thao tác mới. Không có gì bị xoá.
- **Ảnh bằng chứng** được lưu tại `evidence/<video>/<sha256>.jpg` và được tham chiếu bằng hash.
- **Vị trí.** Kho nằm trong ổ phiên mã hoá (`default_root()` cạnh `data/sessions`, tức là trên V:). Nếu ổ chưa được mount,
  trang từ chối ghi.

## 4. Gán nhãn mù và vai trò
| Vai trò | Được xem | Không được xem |
|---|---|---|
| Người gán nhãn (với video chiến dịch: bí danh trong danh sách quyền xem gốc; với Nexar dev: bí danh bất kỳ) | Video, bản ghi của chính mình | Dự đoán của mô hình, cảnh báo, SHAP, scene graph, đầu ra KG; **bản ghi của người khác**, cho đến khi cả hai đã nộp |
| Điều phối viên (người phân xử) | Sau khi nộp: bản ghi của cả hai người, độ đồng thuận, bất đồng; sau đó là so sánh với mô hình / đồ thị (E6) | — |
| Xuất dữ liệu | Chỉ điều phối viên; mọi nội dung ảnh hoặc video phải qua kiểm soát quyền riêng tư (chính sách chia sẻ) | — |

**Hàng đợi gán nhãn chủ động** có thể dùng đầu ra của mô hình để **sắp thứ tự** video. Nó không bao giờ hiển thị đầu ra đó
trong màn hình gán nhãn và không bao giờ ghi nhãn.

## 5. Đồng thuận (D): chọn chỉ số theo từng loại nhãn
| Loại nhãn | Chỉ số | Lý do |
|---|---|---|
| Loại sự kiện (sự kiện đã ghép) | Cohen's κ, tính khi có và không có sự kiện không ghép được (coi là "không có"); κ có / không có sự kiện | Dữ liệu định danh |
| Sự tồn tại / phạm vi sự kiện | IoU theo thời gian của sự kiện đã ghép; F1 phát hiện sự kiện giữa hai người | Dữ liệu khoảng: κ không có ý nghĩa |
| Ranh giới | Độ lệch tuyệt đối trung bình / trung vị của bắt đầu, đỉnh, kết thúc (s) | Liên tục |
| Đối tượng | Ghép theo id theo vết hoặc IoU khung bao ≥ 0.3 tại khung tham chiếu; F1 tập đối tượng theo sự kiện đã ghép | Dữ liệu tập hợp |
| Quan hệ | Bộ (chủ thể, đối tượng, quan hệ) ghép theo đối tượng và tIoU ≥ 0.3; F1 quan hệ; κ chỉ cho loại quan hệ trên cặp đối tượng đã ghép | Dữ liệu có cấu trúc |
| Thuộc tính bất định thứ bậc | κ có trọng số bậc hai | Thứ bậc |
| Tỉ lệ bất định | Tỉ lệ sự kiện uncertain và nhãn có độ tin cậy thấp theo từng người | Mô tả |

## 6. Tích hợp knowledge graph và XAI (E)
- **Bộ ba.** Bản ghi đã phân xử, hoặc bản ghi theo từng người (có đánh dấu), được chuyển thành bộ ba. Mỗi bộ ba có:
  - `source`, `target`, `relation`
  - `valid_from`, `valid_to`
  - `evidence_ref` (hash ảnh + thời điểm)
  - `provenance` (id bản ghi, phiên bản, người gán nhãn, lần phân xử)
  - `confidence`

  Ví dụ:
  - `Actor A —APPROACHING→ Actor B`
  - `Actor B —BRAKING→ EvidenceFrame@12.0 s`
  - `RiskEvent —SUPPORTED_BY→ EvidenceFrame`
  - `RiskEvent —INVOLVES→ Actor A`
- **Tra cứu bằng chứng.** `evidence_for(triple)` trả về các khung hình đã lưu.
- **Kiểm chứng scene graph (E6).** Quan hệ tự động của scene graph được so với tương tác của người trên cùng id theo vết. Kết
  quả là precision / recall theo quan hệ và độ lệch ranh giới. Chỉ chạy trên dữ liệu người đã phân xử.
- **Ba loại giải thích, hiển thị riêng, không bao giờ gộp:**
  1. **giải thích mô hình:** TreeSHAP của mô hình v3;
  2. **giải thích bằng chứng:** điều đã quan sát (khung hình bằng chứng của người; giá trị track đo được);
  3. **diễn giải theo luật:** các luật KG.

## 7. Gán nhãn chủ động (F)
**Điểm ưu tiên cho mỗi video dev** (không dùng nhãn) kết hợp:
- độ bất định của ensemble v3 (entropy, mutual information) và bất đồng giữa các thành viên;
- độ hiếm của điều kiện (ánh sáng, thời tiết, bối cảnh) và của mẫu luật (R01 / R04 / R05);
- bất đồng giữa người gán nhãn, khi đã có.

**Đánh giá so với chọn ngẫu nhiên cùng ngân sách:**
- **Dữ liệu.** Mô phỏng trên tập **dev**, oracle duy nhất là nhãn clip Nexar có sẵn. Đây là nhãn người đã gán từ trước;
  không tạo nhãn mới.
- **Chỉ số:**
  - số sự kiện tìm được theo ngân sách;
  - độ phủ điều kiện hiếm;
  - đường học của một LightGBM nghiên cứu, huấn luyện trên các video dev được chọn và đánh giá trên fold dev để riêng.
- **Không ảnh hưởng:** v3 giữ nguyên.

## 8. Thí nghiệm (E1–E6)
Chi tiết trong `SAFEDRIVE_V4_ANNOTATION_EXPERIMENTS.md`.
- Mọi thứ cần người gán nhãn thật là **NOT EVALUATED** cho đến khi hai người đã qua đào tạo làm việc. Không mô phỏng số liệu.
- Hiện chỉ E5 đánh giá được, và chỉ dưới dạng mô phỏng với nhãn có sẵn.

## 9. Kế hoạch triển khai
| Phase | Nội dung | Commit |
|---|---|---|
| B | Lược đồ; kho (nhật ký chỉ-ghi-thêm, chuỗi hash, khôi phục); sự kiện theo thời gian và tương tác; chụp bằng chứng | ✓ |
| C | Thuộc tính bất định, ảnh bằng chứng có hash, quy tắc kiểm tra hợp lệ | ✓ |
| D | Khoá khi nộp, gán nhãn mù, đồng thuận, bất đồng, phân xử | ✓ |
| E | Bộ ba KG có tra cứu bằng chứng; tách ba loại giải thích trong trang Giải thích rủi ro | ✓ |
| F | Bản ghi counterfactual nghiên cứu, hàng đợi chủ động, mô phỏng E5 | ✓ (E5 chưa chạy xong đủ 5 seed) |
| G | Trang 8, kiểm thử, tài liệu thí nghiệm, lược đồ, hướng dẫn sử dụng | ✓ (báo cáo kiểm thử annotation còn chờ) |
