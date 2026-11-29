# SafeDrive V4: N3-07A: Thiết kế tích hợp Active Learning mức khung (Phase 3A–3C)

**Ngày:** 2026-11-30.
**Nhánh:** `v4-ai-core`, HEAD 3fa7147.
**Trạng thái:** **ĐÃ DUYỆT (2026-11-30)**, gồm thiết kế Phase 3A–3C và các quyết định Q1–Q5:
- **Q1:** khởi động ấm bằng nhãn Nexar dev mặc định TẮT. Nếu muốn nghiên cứu khởi động ấm thì dùng cấu hình thí nghiệm riêng.
- **Q2:** dùng định nghĩa nhãn `frame-anticipation-v1`, không trộn với nhãn Nexar khi đánh giá.
- **Q3:** được đọc raw bytes của video held-out để tính SHA-256, chỉ để chặn video trùng. Không đọc nhãn, không giải mã, không trích
  khung hay đặc trưng.
- **Q4:** làm R-S (E10) trước R-H. E10 có protocol và seed mới, đăng ký riêng.
- **Q5:** test tương thích E9 được tính lại trong thư mục tạm, chỉ so id khung, không ghi artifact E9.

Mã được triển khai theo từng milestone (§10).

**Quyết định đã duyệt (2026-11-30):**
1. `FrameEnsemble` 5 thành viên, cấu hình như E9, huấn luyện lại sau mỗi lô nhãn được xác nhận.
2. U-H là mặc định, Random là đối chứng, không dùng I6 làm mặc định.
3. Phân biệt rõ giai đoạn cold-start (xác suất nguy hiểm) với giai đoạn U-H (độ bất định).
4. Thêm nhánh Top-p̄ vào hướng R. Đây là nghiên cứu mới, không đụng tới E9.

> **Bất biến của thiết kế:**
> - V3 (mô hình, ngưỡng, trích đặc trưng, lược đồ nhãn) chỉ được **gọi ở chế độ đọc**.
> - Mã `safedrive_v4/n3_07a/` (đã khoá hash trong manifest E9) chỉ được **import**, **không sửa**.
> - Không truy cập held-out để chọn, tinh chỉnh hay huấn luyện.
> - Unknown **không bao giờ** thành negative.

---

## 1. Kiến trúc và luồng dữ liệu

```
                         ┌──────────────────────── SafeDrive V4 (một ứng dụng) ────────────────────────┐
 Video người dùng ──►    │  [1] candidates.py          [2] scoring.py              [3] selection.py     │
 (hoặc video dev Nexar   │  • kiểm tra held-out        • FrameEnsemble (n3_07a)    • FrameSampler       │
  cho hướng R)           │  • FeatureExtractor (V3,    • uncertainty.metrics       │  (n3_07a, I1/I2) │
                         │    chỉ đọc) hoặc cache        (n3_07a, 6 chỉ số)        • stage.py           │
                         │  • lưới 2 Hz, t ≥ 1 s       • Embedding (n3_07a)          (cold-start/U-H)   │
                         │  • frame_matrix (n3_07a,    • model_version (hash)      • explain.py         │
                         │    cửa sổ 1 s, V3 chỉ đọc)                                                   │
                         │            │                        ▲                          │             │
                         │            ▼                        │ huấn luyện lại           ▼             │
                         │   CandidateTable (không nhãn)       │ (nhãn ĐÃ XÁC NHẬN)  SelectionBatch     │
                         │                                     │                     + Explanation      │
                         │  [6] export ◄── [5] review ◄── [4] frame_store.py (ann-v4.1) ◄──┘           │
                         │  frame_export.py  coordinator      FrameLabel + AnnotationSession            │
                         │  (cổng quyền riêng tư,             append-only, hash chain,                  │
                         │   provenance, split)                ổ mã hoá, gán nhãn mù                    │
                         └─────────────────────────────────────────────────────────────────────────────┘
   Campaign log (campaign.py): mỗi vòng ghi model_version, stage, chiến lược, id khung, điểm, hash; chỉ ghi thêm.
```

**Luồng một vòng:**
1. Mô hình hiện tại chấm toàn bộ ứng viên còn khả thi.
2. `stage` quyết định nguồn điểm.
3. Sampler chọn theo ràng buộc đã khoá; explanation được ghi kèm.
4. Khung vào hàng đợi `pending`.
5. Người gán nhãn (mù), sau đó review hoặc phân xử.
6. Khi lô **đã được xác nhận** đủ, huấn luyện lại thành `model_version` mới, rồi sang vòng sau.

Lớp AI core (1–3, 4 và 6 phía dữ liệu) được làm và test trước. Giao diện (trang 8, tab mới) làm sau và chỉ gọi API của lõi.

## 2. Module

### 2.1 Module mới (độc lập, có test, có log để audit)
| Module | Vai trò | Phụ thuộc |
|---|---|---|
| `safedrive_v4/frame_al/candidates.py` | Video → bảng khung ứng viên **không nhãn**: lưới 2 Hz (mỗi 5 bước cache 10 Hz), loại t < 1.0 s, `frame_id`, `t`, `frame_index` | V3 `FeatureExtractor` hoặc cache (chỉ đọc); `n3_07a.data.source_frame_index`, `frame_id`, `CANDIDATE_STRIDE` |
| `safedrive_v4/frame_al/features_adapter.py` | Đối tượng "giống study" có `feats(video)` cho video người dùng, để dùng lại `n3_07a.features.frame_matrix` mà không sửa nó | `src.preprocessing.feature_cache` |
| `safedrive_v4/frame_al/scoring.py` | Huấn luyện `FrameEnsemble` trên nhãn đã xác nhận; chấm p̄, 6 chỉ số; `model_version` = hash (cấu hình + id/nhãn tập huấn luyện + seed + phiên bản mã) | `n3_07a.model`, `n3_07a.uncertainty`, `n3_07a.loop.MODEL_CONFIG` |
| `safedrive_v4/frame_al/stage.py` | Quy tắc seed → cold-start → U-H (§4) | — |
| `safedrive_v4/frame_al/selection.py` | Bọc `FrameSampler` (I1 / I2; I3–I6 vẫn gọi được nhưng không làm mặc định) và nhánh Top-p̄ cho hướng R (truyền q vào vị trí U của I2, §6.2) | `n3_07a.sampler` (không sửa) |
| `safedrive_v4/frame_al/explain.py` | Explanation theo khung, chỉ từ giá trị **đã tính** (§3) | — |
| `safedrive_v4/frame_al/campaign.py` | Điều phối vòng; campaign log chỉ ghi thêm; khoá cấu hình campaign (hash) | các module trên, `frame_store` |
| `safedrive_v4/annotation/frame_store.py` | ann-v4.1: `FrameLabel`, `AnnotationSession`, máy trạng thái, thời gian active | Hạ tầng `AnnotationStore` (append-only, hash chain, mã hoá, vai trò, `save_evidence`) |
| `safedrive_v4/annotation/frame_agreement.py` | κ nhãn, κ có trọng số cho độ khó, hàng đợi phân xử | `annotation.agreement.weighted_kappa` |
| `safedrive_v4/annotation/frame_export.py` | Xuất mức khung có provenance và split (§5) | Cổng quyền của `annotation.export`, `nexar_split_of` |
| (sau) `safedrive_v4/app/pages/8_...` tab "Frame AL" | Giao diện, chỉ gọi API lõi | — |

### 2.2 Module được tái sử dụng (chỉ đọc / chỉ import)
| Module | Dùng gì | Ràng buộc |
|---|---|---|
| `src/features/extractor.FeatureExtractor` (V3) | Trích `VideoFeatures` cho video mới, cấu hình V3, `use_cnn=False` vì nhóm motion / diff / rel_none không cần CNN | Không sửa. Ghi `feature_config_sha256` (theo `provenance.compute`) và **từ chối** nếu khác hash đóng băng |
| `src/features/window_features.video_window_matrix`, `src/prediction/windows.window_indices`, `src/prediction/light_models.make_model` | Thông qua `n3_07a.features.frame_matrix` và `FrameEnsemble` | Chỉ đọc |
| `src/preprocessing/frame_extractor.frame_at` | Lấy ảnh khung tại `frame_index` (bằng chứng, xuất) | Chỉ đọc |
| `src/realworld/provenance`, `privacy` | Hash V3, danh sách vai trò | Chỉ đọc |
| `safedrive_v4/n3_07a/*` | `uncertainty`, `sampler`, `model`, `features.frame_matrix` / `Embedding`, `data.source_frame_index`, `labels` (ngữ nghĩa) | **Không sửa** (hash bị khoá trong manifest E9) |
| `safedrive_v4/annotation/store.py`, `agreement.py`, `export.py` | Hạ tầng lưu, đồng thuận, cổng xuất | Mở rộng bằng module mới; ann-v4.0 giữ nguyên |

### 2.3 Frame scoring (A)
**Huấn luyện:**
- `FrameEnsemble(5, seed)`: tham số LightGBM của V3, bootstrap theo video, rút lại khi thiếu lớp (≤ 50 lần).
- Huấn luyện **chỉ** trên nhãn có trạng thái `accepted` (§4.3), map sang 1 / 0. `uncertain` và `not_assessable` bị loại khỏi tập
  huấn luyện, không bao giờ thành 0.

**Inference:**
1. `P = predict_samples(X)` cho ra ma trận (5, N).
2. `uncertainty.metrics(P, tau, p_prev, has_prev)` cho cả 6 chỉ số và `p_mean`.
3. `p_prev` là p̄ của khung 2 Hz liền trước cùng video (U-TV), y như `loop.prepare` / `run_unit`.
4. τ = `operational_tau` trên p̄ của các khung âm **đã xác nhận**.

Chỉ U-H và p̄ dùng để chọn. Năm chỉ số còn lại được lưu để audit, không dùng để chọn.

**`model_version`:** sha256 của:
- `MODEL_CONFIG`;
- danh sách (frame_id, nhãn) đã sắp xếp của tập huấn luyện;
- seed;
- hash mã `n3_07a/model.py` và `uncertainty.py`;
- `feature_config_sha256`.

Mỗi điểm và mỗi lựa chọn đều mang `model_version`.

**Không lưu trọng số** (huấn luyện lại tất định từ tập nhãn và seed). Tuỳ chọn cache trọng số kèm hash để tăng tốc.

**Độ lệch miền.** Mô hình học trên nhãn của chính campaign. Nếu bật khởi động ấm bằng nhãn dev Nexar (§4.4), video người dùng có thể
khác phân phối, và điều này phải hiển thị.

### 2.4 Candidate generation (B)
**Đầu vào:**
- (i) video người dùng: tệp → `FeatureExtractor.extract`;
- (ii) video dev Nexar (hướng R): cache có sẵn qua `FrameStudy.feats`, có chặn held-out.

**Quy tắc:**
- `step ∈ {0, 5, 10, …}`, giữ khi `times[step] ≥ 1.0 − 1e-6`.
- `frame_index = source_frame_index(step, source_fps, 10, start_s)`.
- Cửa sổ 1 s kết thúc tại khung do `frame_matrix` tính. Hàm này đã assert cửa sổ kết thúc đúng bước.
- Không có cột nhãn, vì `FrameSampler` từ chối `FORBIDDEN_COLUMNS`.

**Giới hạn:** khoảng cách ≥ 1 s, ≤ 4 khung / video / lô, ≤ 8 khung / video tích luỹ, áp đúng như E9 qua `FrameSampler` (không cài
đặt lại).

**Chặn held-out:**
- (a) `video_id` (tên tệp) thuộc danh sách held-out trong `splits_full.json` thì từ chối;
- (b) `sha256` tệp video thuộc **sổ hash held-out** thì từ chối.

Cần quyết định: xem §9, câu hỏi Q3.

## 3. Selection explanation (C)
Mỗi khung được chọn có một `SelectionExplanation`. **Chỉ chứa giá trị đã được tính**; trường nào không có thì để `null` cùng lý
do, không suy diễn.

| Trường | Nguồn | Ghi chú |
|---|---|---|
| `campaign_id`, `round`, `strategy` (`random` / `uh` / `top_p`), `stage` (`seed` / `cold_start` / `uh` / `random_fallback`) | campaign, `stage.py` | |
| `video_id`, `t`, `step`, `frame_index`, `source_fps`, `grid` = "2 Hz / W = 1 s" | candidates | |
| `p_mean` | scoring | null ở stage `seed` (chưa có mô hình) |
| `u_h`, cùng `u_mi`, `u_sd`, `u_mg`, `u_mgop`, `u_tv` (chỉ để tham khảo) | scoring | null ở stage `seed` |
| `member_probs` (5 giá trị) | scoring | Cho thấy bất đồng giữa các thành viên |
| `priority_key` | `uh` → u_h; `cold_start` / `top_p` → p_mean; `random` → khoá blake2b | Đúng thứ tự sampler dùng |
| `rank_at_round_start`, `n_feasible_at_round_start` | Tính lại cùng khoá sắp xếp và tiebreak của sampler, trên tập khả thi đầu vòng | Có test: thứ tự tính lại = thứ tự chọn thật (I1 / I2 tất định) |
| `blocked_neighbours` | Số ứng viên cùng video bị khoá do khoảng cách / giới hạn sau khi chọn khung này | Tính bằng `feasible` trước / sau |
| `reason_text` | Mẫu cố định theo stage | Ví dụ "Giai đoạn U-H: độ bất định U-H = 0.97 (hạng 3/31.204)"; "Khởi đầu lạnh (< 10 nhãn nguy hiểm đã xác nhận): ưu tiên xác suất nguy hiểm p̄ = 0.41"; "Ngẫu nhiên (đối chứng)" |
| `model_version`, `campaign_config_sha256` | | |

**Gán nhãn mù.** Người gán nhãn **không** thấy explanation hay điểm, đúng nguyên tắc của trang 8. Chỉ điều phối viên thấy.

## 4. Quy tắc giai đoạn: seed → cold-start → U-H (cũng là deliverable 5)

### 4.1 Định nghĩa
| Stage | Điều kiện (xét **trước mỗi vòng**, trên tập huấn luyện của `model_version` hiện tại) | Điểm dùng để chọn |
|---|---|---|
| `seed` | Chưa có mô hình (vòng đầu) | Random có ràng buộc (seed set, như E9: 100 khung) |
| `random_fallback` | Có nhãn nhưng mô hình suy biến (tập huấn luyện chỉ có một lớp) | Random. Ghi rõ là không có điểm mô hình |
| `cold_start` | Mô hình không suy biến **và** n_pos < 10 | q = p̄ (xác suất nguy hiểm), đúng `COLD_START_MIN_POSITIVES = 10` của E9 |
| `uh` | Mô hình không suy biến **và** n_pos ≥ 10 | U-H |

### 4.2 Cách đếm (không giả định có đủ nhãn)
- **n_pos:** số khung có `final_label = risk` và trạng thái `accepted` **nằm trong tập huấn luyện của `model_version` đang dùng**.
- Nhãn đang `pending`, `in_progress`, `completed` chưa review, `rejected`, `uncertain`, `not_assessable` **không được đếm**.
- Mô hình phải được huấn luyện **sau** lô xác nhận mới nhất. Nếu có nhãn mới được chấp nhận mà chưa huấn luyện lại, campaign **không
  cho chọn vòng tiếp**. Vì vậy stage và mô hình luôn nhất quán.
- Stage có thể **lùi lại**: ví dụ một nhãn risk bị reject làm n_pos < 10 thì quay về cold-start.
- Mỗi lần đổi stage được ghi log (lý do, các con số).

### 4.3 "Đã xác nhận"
- Chế độ một người gán nhãn: `completed`, sau đó điều phối viên chuyển thành `reviewed(accepted)`.
- Chế độ hai người (hướng R): hai nhãn `completed`. Nếu đồng ý thì `accepted`; nếu khác thì vào hàng phân xử, và chỉ được
  `accepted` sau khi phân xử.

### 4.4 Khởi động ấm (tuỳ chọn, mặc định TẮT)
- Thêm nhãn hướng S của dev Nexar (không gồm held-out) vào tập huấn luyện.
- Nhãn này được đếm vào n_pos với `label_source = nexar_dev`, và được hiển thị rõ.
- Mặc định **tắt** để campaign tương đương E9 (seed ngẫu nhiên → cold-start → U-H).
- Cần quyết định: §9, câu hỏi Q1.

## 5. Lược đồ dữ liệu ann-v4.1 (D) (cũng là deliverable 4)

### 5.1 `FrameLabel` (một bản ghi cho mỗi người gán nhãn × khung; append-only, có hash chain)
| Trường | Kiểu | Ghi chú |
|---|---|---|
| `schema` | "ann-v4.1-frame" | |
| `label_id`, `campaign_id`, `frame_id`, `video_id`, `t`, `step`, `frame_index` | str / số | `frame_id = video@step` như E9 |
| `annotator` | bí danh | `check_annotator`: không tên thật |
| `status` | `pending` → `in_progress` → `completed` → `reviewed` / `rejected` | §5.3 |
| `label` | `risk` / `normal` / `uncertain` / `not_assessable` / null | Hai giá trị cuối **không bao giờ** thành 0 |
| `label_definition` | "frame-anticipation-v1" | "Tại thời điểm t, với bối cảnh `context_s` giây trước đó, hệ thống có nên cảnh báo nguy cơ va chạm / suýt va chạm không?" Gần với ngữ nghĩa interval_positive của Nexar, nhưng **không** đồng nhất (§9, câu hỏi Q2) |
| `context_s` | số | Mặc định 3 s trước khung. Người gán nhãn **không** thấy phần sau t, vì đây là ngữ nghĩa dự báo |
| `difficulty` | {lighting, weather_visibility, motion_blur, occlusion, small_objects, density, interaction_complexity} → thang thứ bậc + `overall` (1–5) | Do người đánh giá |
| `rationale`, `evidence` (EvidenceRef có sha256 ảnh), `observation` | | Như ann-v4.0 |
| `started_at`, `completed_at` | ISO | |
| `active_seconds` | số | Tổng các khoảng có tương tác. Khoảng nghỉ > 60 s không có sự kiện thì không tính; tab bị ẩn thì không tính |
| `wall_seconds` | số | completed − started (tham khảo) |
| `n_edits` | int | Số lần đổi `label` hoặc `difficulty` trước khi nộp và sau khi bị reject |
| `review` | {reviewer, decision: accepted / rejected, reason, at} | |
| `final_label` | Sau review hoặc phân xử | Chỉ `accepted` mới vào huấn luyện |
| `blind` | true | Người gán nhãn không thấy điểm, chiến lược hay stage |
| `prev_hash`, `hash` | | Hash chain |

### 5.2 `AnnotationSession`
- Trường: `session_id`, `campaign_id`, `annotator`, `started_at`, `ended_at`, `frames_opened`, `frames_completed`, `active_seconds`,
  `idle_excluded_seconds`, `client` (phiên bản UI), `events` (open / focus / blur / label_change / submit, có timestamp; không chứa
  nội dung khác).
- Dùng để kiểm tra lại `active_seconds` của từng `FrameLabel`.

### 5.3 Máy trạng thái
```
pending ──open──► in_progress ──submit──► completed ──review: accept──► reviewed(accepted) ──► được dùng để huấn luyện
   ▲                   │  (lưu nháp,           │
   │                   │   đếm thời gian)       └─review: reject (lý do)──► rejected(needs_correction) ──reopen──► in_progress
   └──── release (hết hạn khoá / người gán nhãn trả lại) ◄──┘
```
- Chuyển trạng thái không hợp lệ thì báo lỗi.
- Mọi chuyển trạng thái là một operation trong log hash chain.
- Không xoá bản ghi nào. Chỉnh sửa là phiên bản mới.
- Chế độ hai người dùng hàng phân xử của `AnnotationStore` (adjudication); bản gốc không bị đổi.

### 5.4 Lưu trữ và quyền
- Trong ổ mã hoá như ann-v4.0 (`require_encrypted`). Ảnh khung lưu qua `save_evidence` (đặt tên theo hash nội dung).
- Video người dùng (dữ liệu thô) chỉ dành cho người có quyền `raw_access`.

## 6. Data export (E)
**Định dạng:** `frames.jsonl` (một dòng mỗi khung đã `accepted`, kèm tuỳ chọn tất cả trạng thái), `images/<sha256>.jpg` (hoặc chỉ
đường dẫn tham chiếu khi chính sách riêng tư không cho xuất ảnh), và `manifest.json`.

| Trường | |
|---|---|
| `frame_id`, `video_id`, `t`, `frame_index`, `image_sha256` / `image_path` | |
| `final_label`, `per_annotator_labels`, `agreement` (đồng ý / phân xử), `review_status` | unknown và not_assessable được giữ nguyên (null kèm lý do), không thành 0 |
| `label_definition`, `label_source` (`human_frame` / `nexar_dev`) | |
| `model_version`, `strategy`, `stage`, `round`, `p_mean`, `u_h` (+ 5 chỉ số tham khảo) | Lấy từ explanation **tại lúc chọn** |
| `annotation_active_seconds`, `wall_seconds`, `n_edits`, `difficulty` | |
| `split` | Video dev Nexar: `nexar_fold_k`. Video người dùng: `user`. Held-out: **không bao giờ có mặt** (export từ chối) |
| `provenance` | `campaign_config_sha256`, `feature_config_sha256`, hash V3 (để chứng minh V3 không đổi), mã nguồn (git HEAD), `exported_by` (điều phối viên), thời điểm |

Xuất đi qua cổng quyền hiện có: chỉ điều phối viên, kiểm tra quyền riêng tư. `manifest.json` chứa sha256 của mọi tệp.

## 7. Hướng R (Phase 3B), thí nghiệm mới, **tách khỏi E9** (cũng là deliverable 7)

### 7.1 Câu hỏi
U-H có tốt hơn Top-p̄ (chọn khung có xác suất nguy hiểm cao nhất) không, và cả hai có tốt hơn Random không? Xét theo:
- chất lượng mô hình;
- chi phí gán nhãn thật;
- độ khó;
- chất lượng nhãn.

### 7.2 Ba nhánh và điều kiện công bằng
| Nhánh | Định nghĩa | Cài đặt |
|---|---|---|
| Random | I1 | `FrameSampler.select("I1_random")` |
| Top-p̄ | Sắp giảm theo p̄ ở **mọi** vòng | `select("I2_uncertainty", scores={"U": p_mean, "q": p_mean})`, không sửa sampler |
| U-H | I2 như E9 (cold-start dùng q khi n_pos < 10) | `select("I2_uncertainty", scores={"U": U-H, "q": p_mean})` |

- Cùng tập ứng viên, cùng seed set (100 khung ngẫu nhiên, chung cho ba nhánh), cùng ngân sách, cùng ràng buộc, cùng mô hình và
  seed mô hình.
- **Lưu ý về thiết kế:** khi n_pos < 10, U-H và Top-p̄ **giống hệt nhau** (cả hai dùng p̄). Chúng chỉ khác nhau ở các ứng viên có
  p̄ > 0.5.
- **Kiểm tra thao tác (manipulation check):** ghi tỉ lệ trùng giữa lựa chọn của U-H và Top-p̄ ở mỗi vòng, và tỉ lệ ứng viên có
  p̄ > 0.5.
  - Nếu trùng gần 100 %, hai nhánh không phân biệt được, và báo cáo phải nói như vậy.

### 7.3 Hai thành phần (đề xuất; cần duyệt §9, câu hỏi Q4)
**R-S: mô phỏng, nhãn Nexar, không cần người.** Một thí nghiệm **mới, đăng ký trước, tên riêng (E10)**.
- Hướng S, fold 1–4, 10 seed, ngân sách 100 → 3.200, 3 nhánh.
- Khoá seed **mới**, khác E9 (ví dụ 21000 + 100k + s).
- Rẻ (khoảng 2 h CPU) và đủ lực thống kê cho câu hỏi chất lượng mô hình giữa U-H và Top-p̄.
- Báo cáo riêng, **không gộp** với E9.

**R-H: có người, dữ liệu dev Nexar hướng R.**
- Mọi khung đủ điều kiện, **kể cả unknown**. Khung unknown chỉ có nhãn khi người gán.
- Trả lời các câu hỏi về thời gian, độ khó, đồng thuận, và (mô tả) chất lượng mô hình.

### 7.4 Thiết kế R-H
**Tập ứng viên:** video dev của các fold 2, 3, 4 (fold 1 là fold đánh giá). Video đánh giá rời tập ứng viên; held-out không được
nạp.

**Vòng (chạy song song theo từng bước):**
1. Mỗi nhánh chọn lô của mình.
2. Lấy **hợp** các khung; mỗi khung chỉ gán nhãn **một lần** cho mỗi người. Thứ tự hiển thị được trộn ngẫu nhiên giữa các nhánh, và
   **mù nhánh**.
3. Mỗi nhánh nhận nhãn đã xác nhận của các khung **nó đã chọn**.
4. Huấn luyện lại, sang vòng sau.

**Người gán nhãn và đồng thuận:**
- Hai người gán nhãn độc lập, mù.
- Phân xử do điều phối viên.
- Đồng thuận: κ Cohen cho `label`; κ có trọng số cho độ khó.
- Tỉ lệ phân xử theo nhánh.

**Quy mô:**
- **Pilot:** 1 seed, ngân sách 100 → 200 → 400. Tối đa 100 + 3 × 300 = 1.000 khung duy nhất (ít hơn nhờ trùng lặp), khoảng 3–5 h
  mỗi người ở 10–20 s / khung (giả định, sẽ đo lại).
- Pilot dùng để đo thời gian thật, tỉ lệ trùng lặp, κ, và tính cỡ mẫu.
- **Chính:** quyết định sau pilot, bằng phân tích lực thống kê. Dự kiến 3 seed, tới 800 khung.

**Đo lường:**

| Đại lượng | Định nghĩa |
|---|---|
| AUC-mAP, mAP cuối | Như E9: AUC hình thang theo log₂ ngân sách; mAP trên các cửa sổ đánh giá V3 của fold 1 (nhãn Nexar). Đánh giá theo cả nhãn người cho các khung đánh giá được gán nhãn kép (tuỳ chọn) |
| Số video bao phủ | Số video khác nhau trong tập đã chọn |
| Số khung nguy hiểm | Theo `final_label` của người; cùng tỉ lệ unknown được người gán thành risk |
| Thời gian gán nhãn | `active_seconds` theo khung. Trung vị và trung bình theo nhánh. Khung được nhiều nhánh chọn được tính cho mỗi nhánh |
| Độ khó | `difficulty.overall` và các thang con; tương quan với U-H và p̄ |
| Chất lượng nhãn | κ giữa hai người; tỉ lệ phân xử; với khung có trạng thái Nexar đã biết thì đo mức đồng ý của người với Nexar (chỉ mô tả, nhãn Nexar không phải chân lý tuyệt đối) |

**Thống kê R-H:**
- Bootstrap theo video, phân tầng theo người gán nhãn.
- So sánh chính trong R-H là thời gian trên mỗi khung, giữa U-H và Random, và giữa U-H và Top-p̄.
- Chất lượng mô hình ở R-H chỉ báo cáo mô tả, vì chỉ có vài seed nên lực thống kê thấp. Kết luận về chất lượng lấy từ R-S.
- **Không tuyên bố giảm chi phí** khi chưa có kết quả R-H đã đăng ký và đạt tiêu chí.
- **Không gộp** R với E9.

**Đăng ký trước:** tạo file khoá riêng `experiments/v4/n3_07a_r_protocol_lock.json`, có hash, trước mọi lần chạy R-S hoặc R-H.

## 8. Kế hoạch kiểm thử và tiêu chí nghiệm thu (cũng là deliverable 6)
| Nhóm | Test | Tiêu chí đạt |
|---|---|---|
| Candidates | Lưới 2 Hz, t ≥ 1 s, `frame_index` khớp `sample_on_grid`; cửa sổ kết thúc đúng bước; không cột nhãn | Khớp từng phần tử trên video dev mẫu so với `FrameStudy.frames` + lọc t ≥ 1 s |
| Khớp đặc trưng | Video dev: trích lại qua `FeatureExtractor` rồi so `frame_matrix` với cache | `feature_config_sha256` = hash đóng băng; sai số trong ngưỡng đã ghi (trích lại có thể không giống từng bit với cache, nên ngưỡng sẽ đo và chốt ở bước triển khai) |
| Held-out | Video held-out (theo id hoặc theo hash) bị từ chối ở `candidates`, `frame_store` và `export` | Báo lỗi, không ghi gì |
| Scoring | Cùng tập nhãn và seed cho cùng p̄ và U-H (tất định); `model_version` đổi khi tập nhãn đổi; 6 chỉ số bằng hàm `n3_07a` | Giống hệt |
| Tương đương E9 | Chạy campaign mô phỏng (oracle Nexar) trên một đơn vị E9 (fold 1, seed 0, I1 và I2, tới 400) | Id khung được chọn **giống hệt** `unit_k1_s0.json` ở mọi vòng. Đây là bằng chứng chỉ tái sử dụng, không cài đặt lại. Test này **tính lại một phần** của một đơn vị E9 (khoảng 3 phút), chỉ để so sánh. Nó **không** ghi gì vào `experiments/v4/e9_main` và không tạo kết quả nghiên cứu. Cần duyệt: §9, câu hỏi Q5 |
| Stage | Bảng chuyển trạng thái: seed / fallback / cold / uh; lùi lại khi reject; chưa huấn luyện lại thì không cho chọn; nhãn chưa xác nhận không được đếm | Đúng bảng §4 |
| Explanation | Thứ hạng tính lại = thứ tự chọn thật (I1, I2, Top-p̄); trường null đúng ở stage seed; mẫu câu khớp stage | 100 % |
| Top-p̄ | Khi n_pos < 10, giống U-H; khi ≥ 10, khác ở các khung có p̄ > 0.5; sampler không bị sửa (hash `n3_07a` = manifest) | Đạt |
| FrameLabel | Máy trạng thái (chuyển không hợp lệ thì lỗi); unknown không thành 0; `active_seconds` loại khoảng nghỉ; `n_edits`; hash chain; mù | Đạt |
| Export | Thiếu quyền thì từ chối; provenance đủ trường; split đúng; không có held-out; sha manifest | Đạt |
| Hồi quy | Toàn bộ bộ test cũ (269 + mới) đạt; hash V3 eligible; `git diff` `src/ pages/ ui/ configs/ models/` = 0; hash `n3_07a` = manifest E9 | Đạt |

**Nghiệm thu lõi (trước giao diện):**
- Mọi test trên đạt.
- Test tương đương E9 đạt.
- Một campaign thử đầu-cuối (nhãn giả do script, đánh dấu SYNTHETIC) chạy hết seed → cold-start → U-H, xuất được bộ dữ liệu có
  provenance.
- Không có số liệu hiệu quả nào được báo cáo từ nhãn giả.

## 9. Rủi ro, xung đột và câu hỏi cần duyệt
| # | Vấn đề | Đề xuất |
|---|---|---|
| Q1 | **Khởi động ấm** bằng nhãn dev Nexar: giúp video người dùng ra khỏi cold-start nhanh, nhưng trộn ngữ nghĩa nhãn và lệch miền | Mặc định **tắt**. Bật được, có `label_source` riêng |
| Q2 | **Ngữ nghĩa nhãn người ≠ nhãn Nexar.** Nexar interval_positive dựa vào thời điểm alert / event mà người chú thích biết sau sự kiện. Người gán nhãn khung chỉ thấy bối cảnh trước t | Định nghĩa "frame-anticipation-v1" (§5.1). Ghi `label_definition` và `label_source`. Không trộn hai nguồn khi đánh giá nếu chưa đo mức đồng ý |
| Q3 | **Held-out có thể lọt vào qua video người dùng tải lên** (cùng clip Nexar, đổi tên tệp) | Chặn theo id **và** theo sổ hash nội dung held-out. Lập sổ hash cần đọc **byte** tệp held-out (chỉ để băm, không đọc nhãn, không giải mã, không trích đặc trưng). Cần bạn duyệt vì liên quan tới "truy cập held-out" |
| Q4 | **R-S (E10) có cần không?** R-H có ít seed nên lực thống kê thấp cho chất lượng mô hình | Đề xuất làm R-S trước (đăng ký riêng, seed mới, chỉ mô phỏng), sau đó R-H |
| Q5 | Test tương đương E9 phải tính lại một phần của một đơn vị E9 (fold 1, seed 0, I1 / I2, tới 400 khung) để so id khung với artifact. Việc này có thể bị coi là "chạy lại E9" | Đề xuất cho phép, vì đây là test chỉ đọc: chạy trong thư mục tạm, chỉ so id, không ghi artifact. Nếu không duyệt thì thay bằng test tương đương trên dữ liệu tổng hợp (yếu hơn) |
| R1 | Trích lại đặc trưng có thể **không giống từng bit** với cache dev (khác phiên bản thư viện / GPU) | Đo ở bước triển khai. Mô hình campaign huấn luyện trên chính đặc trưng trích ra, nên không phụ thuộc cache |
| R2 | Đánh giá R trên fold 1 dùng lại dữ liệu đánh giá của E9 | Không phải tinh chỉnh. Ghi rõ trong bản khoá R. Kết quả không gộp |
| R3 | Chi phí người của R-H lớn | Pilot trước, quyết định cỡ mẫu sau |

**Không phát hiện xung đột kiến trúc chặn việc triển khai.**
- Mọi tái sử dụng `n3_07a` đều qua import và đối tượng bọc (adapter), không cần sửa mã đã khoá.
- Ba điểm có nguy cơ leakage hoặc ngữ nghĩa (Q2, Q3, R2) được nêu ở trên để duyệt.

## 10. Thứ tự triển khai đề xuất (sau khi duyệt)
1. `candidates` + `features_adapter` + test, gồm khớp đặc trưng và chặn held-out.
2. `scoring` + `stage` + `selection` + `explain` + test tương đương E9.
3. `frame_store` (ann-v4.1) + `frame_agreement` + test.
4. `campaign` + `frame_export` + campaign thử SYNTHETIC đầu-cuối.
5. Bản khoá R (R-S, rồi R-H pilot): duyệt, sau đó mới chạy.
6. Giao diện: tab "Frame AL" trên trang 8.

Mỗi bước: báo cáo tệp thay đổi, test, hash, commit local khi được phép.
