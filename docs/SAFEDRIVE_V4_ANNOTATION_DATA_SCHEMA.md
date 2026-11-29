# SafeDrive V4 Annotation: Lược đồ dữ liệu `ann-v4.0`

Mã nguồn liên quan:
- `safedrive_v4/annotation/schema.py`: kiểm tra hợp lệ
- `store.py`: lưu trữ
- `export.py`: xuất dữ liệu

Mỗi bản ghi đều có:
- `schema = "ann-v4.0"`
- `record_id`
- `video_id`
- `annotator`: bí danh, không bao giờ là tên thật

Khi lược đồ thay đổi sẽ có chuỗi phiên bản mới. Bản ghi cũ giữ nguyên phiên bản lúc được ghi.

## 1. Các loại bản ghi

### TemporalEvent (`event`): sự kiện theo thời gian
| Trường | Kiểu | Quy tắc |
|---|---|---|
| `category` | `normal` · `risk_event` · `near_miss` · `collision` · `uncertain` | Không có gì tự động bị đổi thành `normal` |
| `t_start`, `t_end` | giây | `0 ≤ t_start ≤ t_end` |
| `t_peak` | giây hoặc null | Bắt buộc với risk_event / near_miss / collision; phải nằm trong `[t_start, t_end]` |
| `actors` | danh sách nhãn đối tượng | |
| `evidence` | danh sách EvidenceRef | Bắt buộc với các loại sự kiện. Mỗi khung hình nằm trong ±5 s quanh sự kiện và có hash ảnh đã lưu |
| `rationale` | văn bản | Bắt buộc trừ khi là `normal`. Ghi điều **nhìn thấy**, không ghi điều mô hình nói |
| `observation` | `observed` · `inferred_from_sequence` · `insufficient_evidence` | Không được dùng `insufficient_evidence` với loại sự kiện; khi đó dùng `uncertain` |
| `uncertainty` | Uncertainty | Xem bên dưới |

### Interaction (`interaction`): tương tác
| Trường | Quy tắc |
|---|---|
| `subject`, `object` | Nhãn đối tượng. `object` là `ego`, một đối tượng khác, hoặc null (chỉ với quan hệ một ngôi `BRAKING`). `subject` ≠ `object` |
| `relation` | APPROACHING, MOVING_AWAY, CUTTING_IN, FOLLOWING, CROSSING, BRAKING, YIELDING, BLOCKING, COLLISION_INTERACTION |
| `t_start`, `t_end` | Thời lượng ≥ 0.2 s, trừ khi quan sát là `insufficient_evidence` |
| `evidence` | Khung hình ở **≥ 2 thời điểm khác nhau**. Không bao giờ suy ra quan hệ từ một khung hình duy nhất |
| `annotator_confidence` | low · medium · high |
| `observation`, `event_id`, `rationale` | Liên kết tuỳ chọn tới sự kiện |

### Actor (`actor`): đối tượng
- `label`: nhãn, ví dụ A.
- `cls`: một trong ego, car, truck, bus, motorcycle, bicycle, pedestrian, other.
- Mọi đối tượng trừ ego cần có **một trong hai**:
  - `track_id` của bộ theo vết; hoặc
  - `box` [x1, y1, x2, y2] (chuẩn hoá) kèm `ref_frame_t`.

  Như vậy đối tượng luôn tìm lại được.

### Uncertainty (nằm trong sự kiện): độ bất định
Các thang thứ bậc:
- `visibility_level`: clear < partial < poor < not_visible
- `occlusion_level`: none < partial < heavy
- `motion_blur`: none < mild < severe
- `lighting_quality`: good, low, very_low, glare
- `annotation_confidence`: low < medium < high

`uncertainty_reason` **bắt buộc** khi có một trong các điều kiện:
- loại là `uncertain`;
- độ tin cậy thấp;
- tầm nhìn poor / not_visible.

### EvidenceRef: tham chiếu bằng chứng
- Trường bắt buộc: `video_id`, `t`, `frame_index`, `image_sha256`.
- Trường tuỳ chọn: `track_id`, `box`, `note`.
- Ảnh JPEG được lưu theo nội dung tại `evidence/<video>/<sha256>.jpg`, trong kho mã hoá.
- `verify_evidence` tính lại hash để kiểm tra.

### Counterfactual (`counterfactual`): giả định phản thực, chỉ dùng cho nghiên cứu
Các trường:
- `event_id`
- `observed_facts`: id các bản ghi
- `interpretation`: diễn giải
- `hypothetical`: giả định "nếu …"
- `answerable` ∈ yes · partly · not_answerable_from_video
- `research_only = true` (cố định)

Quy tắc:
- `event_id` và mọi sự kiện quan sát phải là sự kiện / tương tác **của chính người gán nhãn đó** và có bằng chứng.
- Diễn giải và giả định nằm ở hai trường riêng.
- Counterfactual **không bao giờ** được xuất, coi là ground truth hay dùng để huấn luyện.

## 2. Lưu trữ (trong ổ mã hoá V:, cạnh kho sự kiện)
```
safedrive_v4_annotation/
  ops/<video>/<annotator>.jsonl     thao tác create | update | retract | restore; seq, prev_hash, hash (chuỗi SHA-256)
  evidence/<video>/<sha256>.jpg     khung hình bằng chứng
  submissions.jsonl                 lần nộp (người gán nhãn, video, hash các bản ghi đã nộp)
  adjudication/<video>.jsonl        quyết định của điều phối viên: accept_A | accept_B | merged | unresolved; bản gốc không đổi
  exports.jsonl                     nhật ký xuất dữ liệu
```
Không có gì bị xoá hoặc ghi đè:
- *retract* đánh dấu bản ghi là không còn hiệu lực;
- *restore* ghi thêm lại một phiên bản cũ;
- sau khi video đã được nộp, mọi thay đổi đều cần lý do và lý do được lưu trong lịch sử.

Kho từ chối mở nếu ổ mã hoá chưa được mount.

## 3. Xuất dữ liệu (`export.export`, chỉ điều phối viên)
**Điều kiện.** Phải thoả tất cả:
- người xuất là điều phối viên;
- chính sách chia sẻ đã ghi đang bật;
- mọi video đều công khai (Nexar) hoặc đã được duyệt quyền riêng tư.

Nếu không, toàn bộ lần xuất bị từ chối và không ghi gì.

**Ground truth.**
- Dùng bản ghi đã phân xử.
- Nếu chưa có, dùng bản ghi đã nộp, đánh dấu `single annotator (not adjudicated)`.
- Không bao giờ gồm bản nháp, đầu ra mô hình hay counterfactual.

| File | Nội dung |
|---|---|
| `annotations.json` | Lược đồ, id lần xuất; với mỗi video: trạng thái (`adjudicated` / `submitted_only`) và các bản ghi kèm nguồn gốc |
| `summary.csv` | Mỗi video một dòng: số sự kiện theo loại, số tương tác, số người đã nộp, trạng thái, tập chia |
| `evidence_manifest.json` | Tham chiếu bằng chứng (hash, thời điểm, khung, track) và kết quả kiểm tra toàn vẹn. **Không sao chép ảnh** |
| `provenance.json` | Điều phối viên, thời gian, hash đầu và kết quả kiểm tra chuỗi của mọi nhật ký, hash các lần nộp, "counterfactuals: excluded" |
| `split_manifest.json` | video → `dev` / `held_out` / `unassigned`, lấy từ file chia đã đóng băng. Không xuất id fold vì fold được chia theo nhãn |

## 4. Dạng knowledge graph (`kg_link.triples`)
Mỗi bộ ba gồm:
- `source`, `relation`, `target`
- `valid_from`, `valid_to`
- `evidence`
- `provenance`: người gán nhãn hoặc lần phân xử, số thứ tự thao tác
- `confidence`: low 0.33, medium 0.66, high 1.0

Các dạng bộ ba được tạo:
- `event:<id> INVOLVES actor:<A>`
- `event:<id> SUPPORTED_BY evidence:<sha12>@t`
- `actor:<A> <RELATION> ego | actor:<B>`
- `actor:<A> BRAKING evidence:<sha12>@t` (quan hệ một ngôi)

Chỉ bản ghi của con người mới trở thành bộ ba.
