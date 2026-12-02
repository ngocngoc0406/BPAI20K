# SafeDrive V4: N3-07A (E9): Khoá protocol

**Ngày khoá:** 2026-11-29.
**Nhánh:** `v4-ai-core`.
**Bản máy đọc được:** `experiments/v4/n3_07a_protocol_lock.json` (có hash của mã).

**Thay thế các điểm tương ứng** trong `SAFEDRIVE_V4_N3_07A_IMAGE_SELECTION_DESIGN.md` và
`SAFEDRIVE_V4_IMAGE_LEVEL_EXPERIMENT_PROTOCOL.md`. Khi khác nhau, **tài liệu này có hiệu lực**. Các thay đổi so với thiết kế ở
§9.

V3 không đổi: trọng số, đặc trưng, ngưỡng, nhãn và `frozen_v3_hashes.json`. Held-out không bao giờ được đọc.

## 1. Nhãn của khung = nhãn của cửa sổ 1 s kết thúc tại khung
**Cửa sổ.**
- Cửa sổ của V3: 10 bước của lưới 10 Hz, kết thúc ở bước cuối cùng có thời gian ≤ t (`window_indices`).
- Khung tại bước s có t = s / 10, nên cửa sổ là các bước s−9 … s.
- Pipeline kiểm tra rằng điểm cuối cửa sổ rơi đúng vào bước của khung (assert).

**Quy tắc** (`safedrive_v4/n3_07a/labels.py`). Chỉ phụ thuộc vào **thời điểm kết thúc t**, khoảng đóng, dung sai 1e-6 s:

| Trạng thái | Điều kiện | Nhãn huấn luyện | Nguồn |
|---|---|---|---|
| `ineligible_no_window` | t < 1.0 s (V3 sẽ đệm bằng khung đầu; E9 loại) | không có | — |
| `interval_positive` | Clip có sự kiện và time_of_alert ≤ t ≤ time_of_event | 1 | Khoảng thời gian do người gán nhãn Nexar xác định. Đây là **nhãn ở mức khung có được từ một khoảng** |
| `clip_weak_negative` | Clip bình thường | 0 | **Nhãn yếu suy từ clip.** Chưa ai xem riêng từng khung |
| `unknown_pre_alert` | Clip có sự kiện và t < time_of_alert | **không có** (không bao giờ thành 0) | — |
| `unknown_post_event` | Clip có sự kiện và t > time_of_event | **không có** | — |
| `unknown_no_interval` | Clip có sự kiện nhưng thiếu mốc thời gian (dev: 0 clip) | **không có** | — |

- **Giao một phần.**
  - Cửa sổ **kết thúc** trong [alert, event] là dương, kể cả khi nó bắt đầu trước alert.
  - Cửa sổ bắt đầu trong khoảng đó nhưng kết thúc sau event là `unknown_post_event`.
  - Lý do: ngữ nghĩa dự báo ("tại thời điểm t có nên cảnh báo không"), giống cách V3 gán nhãn cửa sổ đánh giá theo thời điểm kết thúc.
- **Hai loại nhãn được tách bạch.**
  - `interval_positive` có được từ một khoảng thời gian do người xác định.
  - `clip_weak_negative` là nhãn yếu. Báo cáo kết quả phải ghi rõ rằng mẫu âm là nhãn yếu ở cấp clip.
- **Tập đánh giá giữ nguyên giao thức V3** (`oof_ev[k]`, seed 5000 + k): mẫu dương ở 0.5 / 1.0 / 1.5 s trước sự kiện, mẫu âm từ clip
  bình thường.
  - **Lưu ý:** khoảng alert → event có trung vị 1.42 s, nên một số mẫu dương ở 1.5 s nằm **trước** alert, tức thuộc trạng thái
    "unknown" theo quy tắc huấn luyện.
  - Giữ nguyên để so sánh được với V3 / E5 / E7. Báo cáo kết quả theo từng mốc (0.5 / 1.0 / 1.5 s).
- **Ánh xạ khung.** `frame_index = ceil((s/10 − 1e-6) · source_fps)`. Đây đúng là quy tắc của `sample_on_grid` khi trích xuất (đã
  kiểm thử). Thiết kế trước ghi `round(t · fps)`, là **sai**; tài liệu này sửa lại.

## 2. Giới hạn lấy mẫu
| Quy tắc | Giá trị | Áp dụng |
|---|---|---|
| Lưới ứng viên | Mỗi 5 bước (2 Hz), t ≥ 1.0 s | Mọi chiến lược |
| Khoảng cách tối thiểu cùng video | ≥ 1.0 s, so với **mọi** khung đã gán nhãn (kể cả tập khởi đầu và các lô trước) và các khung trong lô | Mọi chiến lược và tập khởi đầu |
| Giới hạn mỗi video mỗi lô | ≤ 4 | Mọi chiến lược |
| **Giới hạn tích luỹ mỗi video** | **≤ 8** trên toàn bộ lần chạy | Mọi chiến lược |
| Giới hạn tổng | Chỉ có ngân sách (không giới hạn số video) | — |

- **Theo dõi.**
  - `State.times[video]` lưu mọi thời điểm đã chọn.
  - `audit()` kiểm tra lại khoảng cách, giới hạn tích luỹ và trùng lặp.
  - `max_per_video_in_batch` được ghi cho mỗi lô.
- **Lý do chọn 8.**
  - 1.020 video × 8 = 8.160 ≥ 3.200 (ngân sách lớn nhất), nên không gây cạn ứng viên.
  - Nó giới hạn sự lặp lại trong một video.
  - Chọn trước, không tinh chỉnh.
- **Cạn ứng viên.**
  - Khi không còn ứng viên hợp lệ, lô dừng sớm và được ghi `exhausted`.
  - Nếu **bất kỳ** chiến lược nào bị cạn ở một mốc ngân sách trong một đơn vị (fold, seed), mốc đó và các mốc sau bị loại **với mọi
    chiến lược** của đơn vị đó, và được báo cáo.
  - Nếu hơn 10 % đơn vị bị ảnh hưởng, đó là sai lệch protocol phải báo cáo.

## 3. Thông tin được phép dùng khi chọn
- Bộ chọn mẫu **chỉ** nhận bảng ứng viên không có nhãn (`frame_id`, `video_id`, `step`, `t`, `frame_index`) và các mảng điểm theo
  từng khung. Bảng có cột nhãn hoặc trạng thái sẽ bị từ chối (`FORBIDDEN_COLUMNS`).
- **Class-balanced (I4)** dùng **xu hướng dự đoán** q = p̄ của mô hình hiện tại: tầng trên = q ≥ bách phân vị 90 của các ứng viên
  khả thi, mỗi tầng lấy ½ lô. Không đọc nhãn của ứng viên.
- **Oracle** giữ nhãn của tập ứng viên. Nó chỉ trả nhãn qua `reveal()` **sau khi** lô đã được chọn; mọi lần tiết lộ đều được ghi
  log; tiết lộ hai lần hoặc tiết lộ ngoài tập ứng viên là lỗi.
- **Mô phỏng và học chủ động thật dùng cùng một giao diện Oracle.**
  - Mô phỏng (hướng S): oracle là nhãn Nexar.
  - Học chủ động thật (hướng R): oracle là người gán nhãn qua FrameLabel, chưa cài đặt.
  - Khung unknown không bao giờ thành mẫu âm. Ở hướng R, chúng vẫn tốn ngân sách nhưng không thành mẫu huấn luyện cho đến khi
    có nhãn người.
- **Quy tắc khởi đầu lạnh** dùng số khung dương **đã tiết lộ** (< 10), tức chỉ dùng nhãn của tập đã gán nhãn.

## 4. Sáu chỉ số bất định (`safedrive_v4/n3_07a/uncertainty.py`)
P là ma trận (M = 5 thành viên × N khung), p̄ là trung bình theo thành viên, H(p) = −p ln p − (1−p) ln(1−p), với p được kẹp trong
[1e-6, 1−1e-6]. Mọi chỉ số có hướng "lớn hơn = bất định hơn" và được chuẩn hoá về [0, 1]:

| Mã | Công thức |
|---|---|
| U-H | H(p̄) / ln 2 |
| U-MI | max(H(p̄) − mean_m H(p_m), 0) / ln 2 |
| U-SD | 2 · std_m(p_m) (độ lệch chuẩn tổng thể) |
| U-MG | 1 − \|2p̄ − 1\| |
| U-MGop | 1 − \|p̄ − τ\| / max(τ, 1 − τ), kẹp trong [0, 1]; τ = bách phân vị 99 của p̄ trên các khung âm **đã tiết lộ**; τ = 0.5 khi có < 50 khung âm đã tiết lộ |
| U-TV | \|p̄(t) − p̄(t − 0.5 s)\| (khung 2 Hz trước đó cùng video, chấm điểm bằng cùng mô hình); = 0 khi t − 0.5 s < 1.0 s |

**Tương quan và trùng lặp:**
- U-H và U-MG cùng là hàm đơn điệu chặt của \|p̄ − 0.5\|, nên cho **thứ hạng giống hệt** (đã kiểm thử).
- U-MGop = U-MG khi τ = 0.5.
- U-MI và U-SD cùng đo bất đồng giữa các thành viên, nên được dự kiến tương quan mạnh.
- U-TV là chỉ số duy nhất dùng thông tin theo thời gian.

**Chuẩn hoá khi kết hợp.**
- rk(x) = (hạng trung bình − 1) / (n − 1), tính trên các ứng viên **khả thi tại thời điểm chọn**.
- D (khoảng cách k-center tới tập đã gán nhãn ∪ lô) được cập nhật sau mỗi lần chọn.

**Phá hoà.** Sắp theo điểm giảm dần, rồi theo khoá ổn định blake2b(seed, vòng, frame_id) ∈ [0, 1), khoá này không phụ thuộc thứ tự
dòng (đã kiểm thử). Chiến lược random dùng chính khoá này làm thứ tự ưu tiên.

## 5. Giai đoạn 0: chọn chỉ số bất định chính (chỉ fold 0)
- **Chỉ dùng fold 0.** Fold 1–4 **không** được dùng ở giai đoạn 0, kể cả để huấn luyện.
- **Chia đôi.** Video fold 0 được chia thành hai nửa A / B, phân tầng theo nhãn clip, seed 10001.
- **Đánh giá chéo:**
  - huấn luyện mô hình (5 thành viên) trên 1.600 khung hướng S của A, lấy ngẫu nhiên theo các quy tắc ở §2 (seed 10002);
  - chấm điểm **mọi** khung hướng S của B;
  - làm ngược lại;
  - gộp kết quả.
- **Hai định nghĩa lỗi:**
  - e₀.₅ = 1[(p̄ ≥ 0.5) ≠ y];
  - e_τ = 1[(p̄ ≥ τ) ≠ y], với τ = bách phân vị 99 trên các khung âm của nửa huấn luyện.
- **Chỉ số:**
  - AUROC (Mann–Whitney, hạng trung bình khi hoà) của mỗi U so với e₀.₅ và với e_τ;
  - AUPRC (average precision) chỉ để báo cáo;
  - CI bootstrap theo video, 2.000 lần.
- **Quy tắc quyết định:**
  - điểm = trung bình (AUROC theo e₀.₅, AUROC theo e_τ);
  - U có điểm cao nhất được chọn;
  - mọi U có điểm cách điểm cao nhất < 0.01 được coi là hoà, và khi đó chọn theo thứ tự đơn giản: U-H, U-SD, U-MI, U-MG, U-MGop, U-TV.
- **Thiên lệch cơ học.** e₀.₅ có liên hệ cơ học với U-H / U-MG, còn e_τ với U-MGop. Dùng trung bình của hai định nghĩa để cân bằng.
  Thiên lệch này được báo cáo cùng kết quả.
- **Ghi quyết định.** Quyết định được ghi vào JSON khoá **trước khi** chạy giai đoạn chính.
- **Fold 0 không bao giờ có mặt trong kết quả đánh giá E9.** Khung fold 0 vẫn được phép nằm trong tập ứng viên của các fold đánh
  giá 1–4.

## 6. Thống kê
- **Đơn vị ghép cặp:** (fold đánh giá k ∈ {1, 2, 3, 4}, seed s ∈ 0..9). Trong cùng đơn vị, mọi chiến lược dùng chung tập ứng viên,
  tập khởi đầu, các mốc ngân sách, seed mô hình và cửa sổ đánh giá.
- **Phụ thuộc.**
  - Các seed trong cùng fold dùng chung tập ứng viên và tập đánh giá, nên tương quan với nhau.
  - Các fold có tập ứng viên chồng lấp: mỗi video thuộc 3 trong 4 tập ứng viên, nên các fold **không độc lập**.
- **Đại lượng ước lượng:** Δ = trung bình theo 4 fold của (trung bình theo seed của hiệu ghép cặp), có điều kiện trên bộ dữ liệu.
- **CI chính: bootstrap hai tầng phân tầng theo fold, 2.000 lần.** Trong mỗi fold, lấy mẫu lại seed và lấy mẫu lại **video đánh giá**
  (cùng một mẫu lại cho mọi chiến lược), tính lại mAP và AUC-mAP, rồi lấy trung bình theo fold. Kết quả là CI phân vị 95 %.
- **Giá trị p.** p = min(1, 2 · min(P*(Δ ≤ 0), P*(Δ ≥ 0))). Hiệu chỉnh **Holm** trên {Q1, Q2} ở α = 0.05. Holm riêng cho nhóm
  thăm dò (Q3, Q4, ablation).
- **Phụ:**
  - bootstrap chỉ theo seed (10.000 lần);
  - Wilcoxon dấu hạng trên 40 cặp (lưu ý: các cặp không độc lập).
- **Báo cáo theo từng fold:** trung bình ± SD, Δ và CI bootstrap trong fold cho mỗi fold. Không gộp mà bỏ kết quả theo fold.
- **Báo cáo theo từng mốc** 0.5 / 1.0 / 1.5 s.
- **Tiêu chí quyết định:** giữ nguyên như giao thức (Q1, Q2, không kém hơn ở mAP cuối với biên −0.010; "có hại" khi cận trên < 0).

## 7. Các điểm cố định khác
| Mục | Giá trị |
|---|---|
| Hướng chính | S (tập ứng viên giới hạn: `interval_positive` ∪ `clip_weak_negative`); rò rỉ cấu trúc đã công bố |
| Tập khởi đầu / ngân sách | 100 / 100, 200, 400, 800, 1.600, 3.200 |
| Mô hình | `FrameEnsemble`: 5 thành viên LightGBM `make_model("lgbm")` (tham số V3), bootstrap theo video; bootstrap thiếu lớp được rút lại tất định (≤ 50 lần); tập đã gán nhãn chỉ có một lớp → mô hình suy biến (dự đoán tỉ lệ), được ghi lại |
| Seed | Tập khởi đầu 11000 + 100k + s; chọn 12000 + 100k + s; mô hình 13000 + s |
| Embedding z_f | 528 đặc trưng, chuẩn hoá z và PCA 32 chiều (random_state 0), fit **chỉ** trên ứng viên của tập ứng viên |
| R | ½ · rk(độ hiếm tổ hợp điều kiện **của clip**) + ½ · trung bình rk của các đại lượng ở **mức khung**: −độ sáng (kênh cache), số track, −diện tích khung bao nhỏ nhất, −phương sai Laplacian (giải mã). Siêu dữ liệu clip được ghi rõ là cấp clip |
| Trọng số | I5: ⅔ U + ⅓ D. I6: ½ U + ¼ D + ¼ R. Không tinh chỉnh |
| Khởi đầu lạnh | I2 / I5 / I6 dùng q thay cho U khi có < 10 khung dương đã tiết lộ |

## 8. Cổng READY TO RUN
Xem `SAFEDRIVE_V4_N3_07A_FRAME_SAMPLER_REPORT.md` §6.

## 9. Thay đổi so với thiết kế trước (không dựa trên kết quả nào; chưa có kết quả E9)
| Mục | Trước | Khoá |
|---|---|---|
| Ánh xạ khung | round(t · fps) | ceil((t − 1e-6) · fps), theo đúng mã trích xuất |
| Giới hạn tích luỹ mỗi video | Không định nghĩa | 8 |
| Giai đoạn 0 | Huấn luyện trên fold 1–4, chấm fold 0 | **Chỉ fold 0**, chia đôi đánh giá chéo. Yêu cầu: không dùng fold 1–4 để chọn chỉ số |
| Định nghĩa lỗi | \|y − p̄\| > 0.5 | Hai định nghĩa (e₀.₅, e_τ), quyết định theo trung bình AUROC; AUPRC báo cáo |
| τ của U-MGop | Ngưỡng 10 FA/h | Bách phân vị 99 trên khung âm đã tiết lộ (không cần luồng video) |
| CI | Bootstrap seed trong fold | Bootstrap hai tầng (seed + video đánh giá) trong fold, cộng báo cáo theo từng fold |
| Mô hình | BaggedEnsemble của V3 | FrameEnsemble (cùng tham số; xử lý bootstrap thiếu lớp); V3 không bị sửa |
