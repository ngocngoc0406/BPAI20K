# SafeDrive V4: E10: Báo cáo triển khai sửa đổi 1 (G1 / G2)

**Ngày:** 2026-11-30.
**Nhánh:** `v4-ai-core`. **Chưa commit, chưa push.**

> **Cập nhật sau sửa đổi 2 (2026-11-30):** đã thêm ngưỡng tối thiểu số đơn vị hợp lệ (8 / fold, 32 / 40), xem `SAFEDRIVE_V4_E10_AMENDMENT_2.md` (khoá v3) và `SAFEDRIVE_V4_E10_AMENDMENT_2_REPORT.md`. Code lock nay là **khoá v4**.

**Trạng thái:**
- **E10 CHƯA CHẠY và vẫn bị chặn.**
- `experiments/v4/e10_main/` không tồn tại.
- Chưa có code lock (khoá v3).
- Không có khoá `READY_TO_RUN` nào.

Văn bản sửa đổi (được khoá v2 tham chiếu bằng sha): `docs/SAFEDRIVE_V4_E10_AMENDMENT_1.md`.

## 1. Chuỗi khoá
| Khoá | Tệp | Trạng thái | Tham chiếu |
|---|---|---|---|
| v1 | `e10_protocol_lock.json`, `protocol.json`, `seed_manifest.json`, `provenance.json`, `SAFEDRIVE_V4_E10_PREREGISTRATION.md` | `FROZEN_PENDING_APPROVAL`; **giữ nguyên** (sha của 5 tệp được kiểm tra trước và sau khi sửa đổi) | — |
| v2 | `e10_protocol_lock_v2.json` (lock_sha256 75bccad1…), `protocol_v2.json`, `provenance_v2.json` | `FROZEN_AMENDED_PENDING_CODE_LOCK` | sha khoá v1, sha tệp khoá v1, sha protocol v1, sha seed manifest (không đổi), sha tài liệu đăng ký v1, sha tài liệu sửa đổi |
| v3 (code lock) | `e10_protocol_lock_v3.json` | **Chưa tạo** | Sẽ tham chiếu v2. Chỉ được `READY_TO_RUN` khi mọi kiểm tra đạt và không còn điểm protocol nào mở |

Code lock trước đây được gọi là "v2" (trong báo cáo triển khai). Từ sửa đổi này, code lock là **v3**, còn v2 là protocol đã sửa đổi.

**Bảo vệ chạy chính thức (`r_runner` OFFICIAL)** yêu cầu đủ bốn điều kiện:
- khoá v3 tồn tại;
- **toàn bộ chuỗi** v3 → v2 → v1 không bị sửa (mỗi mắt xích kiểm tra sha tệp và lock_sha256);
- trạng thái `READY_TO_RUN`;
- code lock khớp mã hiện tại.

Hiện tại: v3 không tồn tại nên chạy chính thức bị từ chối; v2 một mình cũng bị từ chối ("FROZEN_AMENDED_PENDING_CODE_LOCK").

## 2. G1: Quy tắc NA đã cài đặt (`e10_analysis.py`)
- **`Run.classify_na()`.** Một đơn vị là `NA_COMMON_SEED` khi đồng thời:
  - mọi nhánh đều NA ở ngân sách seed;
  - lý do là mô hình suy biến;
  - `train_positives = 0` ở ngân sách seed với mọi nhánh;
  - mẫu NA (tập ngân sách bị NA) giống hệt nhau giữa ba nhánh.

  Mọi NA khác → `E10ProtocolGap`, phân tích dừng.
- **Loại đồng bộ.** `Run(units, budgets, excluded)`: đơn vị NA bị loại khỏi `all_values`, bootstrap (lấy lại seed chỉ trong các seed
  hợp lệ của fold) và mọi cặp so sánh, **cho cả ba nhánh cùng lúc**. Seed key không bao giờ bị đổi.
- **Fold không còn đơn vị hợp lệ** → `E10ProtocolGap`. Không đăng ký ngưỡng tối thiểu nào.
- **Thống kê phụ vẫn xác định được, giữ mọi đơn vị và ghi mẫu số:**
  - độ trùng: 40 đơn vị;
  - số khung nguy hiểm, độ bao phủ video, giá trị theo ngân sách: có trường `n` và `n_units_at_budget`;
  - AUC-AP theo mốc: `{"mean", "n"}`.
- **Báo cáo:** `units_registered`, `units_valid`, `units_na_common_seed`, `na_common_seed` (đơn vị, fold, seed, status, lý do, các
  ngân sách bị NA), `valid_units_per_fold`, `denominators`.

## 3. G2: Artifact dự đoán đã cài đặt
- `r_runner.write_unit` ghi `r_unit_k{k}_s{s}_preds.npz` cùng sha256 vào JSON. Hàm **từ chối ghi đè** tệp JSON hoặc npz đã có.
- `load_run` kiểm tra sha256, kiểm tra tập khoá **đúng bằng** `{y, g, video} ∪ {"<nhánh>|<ngân sách>"}`, và kiểm tra độ dài mảng.
- Không thay đổi chỉ số hay estimand.

## 4. Test
| Nhóm | Test | Kết quả |
|---|---|---|
| G1: 40/40 hợp lệ | `test_g1_all_units_valid` (bộ giả lập 12 đơn vị: hợp lệ = đã đăng ký, NA = 0) | Đạt |
| G1: một đơn vị NA chung | `test_g1_one_common_seed_na_unit_is_excluded_synchronously`: hợp lệ 11 / 12; danh sách và lý do NA đúng; mỗi cặp so sánh có `n_units` = 11; độ trùng giữ 12; mẫu số mô tả 11 (mAP), 12 (khung nguy hiểm) | Đạt |
| G1: bootstrap trên đơn vị hợp lệ, không thay seed | `test_g1_bootstrap_uses_only_valid_units_and_never_replaces_seeds`: ước lượng và CI **giống hệt** một lần chạy mà seed đó vốn không tồn tại; seed key không đổi | Đạt |
| G1: nhiều đơn vị NA | `test_g1_several_common_na_units` (3 đơn vị, NA ở 10 và 20) | Đạt |
| G1: NA chỉ ở một nhánh | `test_g1_na_in_one_arm_only_is_a_protocol_error` | Lỗi protocol (đạt) |
| G1: NA không đồng nhất | `test_g1_non_identical_na_across_arms_is_a_protocol_error` | Lỗi protocol (đạt) |
| G1: NA không bắt đầu ở seed / lý do khác | `test_g1_na_not_starting_at_the_seed_budget_or_other_reason_is_an_error` | Lỗi protocol (đạt) |
| G1: fold không còn đơn vị hợp lệ | `test_g1_a_fold_without_valid_units_stops_the_analysis` | Dừng (đạt) |
| G2: khoá dự đoán | `test_g2_prediction_keys_must_match_arm_and_budget` | Từ chối (đạt) |
| G2: không ghi đè | `test_no_leakage...` → `write_unit` lần hai báo `FileExistsError` | Đạt |
| Chuỗi khoá | `test_amendment_lock_v2_verifies_references_v1_and_is_not_ready` (ngoài G1 / G2 thì protocol v2 giống hệt v1); `test_official_e10_run_is_refused_at_every_lock_level`; `test_code_lock_is_never_ready_with_an_open_gap_or_failed_check`; `test_code_lock_requires_the_amended_protocol`; `test_ready_lock_chain_and_detection_of_any_later_change`; `test_modifying_v1_or_v2_invalidates_the_chain` (2 trường hợp); `test_preflight_only_checks_and_reports_not_ready` | Đạt |

**Kết quả chạy:**
- `test_frame_al_e10_analysis.py`: 22 test.
- `test_frame_al_e10_prereg.py`: 14 test.
- Toàn bộ bộ test: 385 / 385 đạt.

## 5. Hash mới
| Thành phần | sha256 (16 ký tự đầu) |
|---|---|
| Khoá v2 (lock_sha256) / tệp khoá v2 | 75bccad1704094bc / b48fa0c99498ff81 |
| `protocol_v2.json` (protocol_sha256 trong khoá: a349f2ae4bb0d3d5) / `provenance_v2.json` | 5be92063257475f9 / 3f4d4c67120e27d7 |
| `SAFEDRIVE_V4_E10_AMENDMENT_1.md` | 0e19718d7f153b8f |
| `e10_analysis.py` / `e10_prereg.py` / `r_runner.py` | 9f8fbb4fd9403bd7 / 829610a431991469 / 647c09df3ecd0b8c |
| Khoá v1 (không đổi) | lock_sha256 41c96f8b0bcf0c35; tệp ebbdd8786ab440e1 |

## 6. Preflight, hồi quy và bảo toàn
**Preflight** (`python -m safedrive_v4.frame_al.e10_prereg --preflight`):
- v1 OK, v2 OK, v3 vắng mặt;
- không còn điểm protocol nào mở;
- `ready_to_run = false`, lý do chặn duy nhất: "no code lock (v3)";
- `e10_main` vắng mặt; E9 không đổi so với git; `summary.json` của PRE-E10 tạo lại giống từng byte.

**Hồi quy toàn bộ:** **385 / 385 đạt** (14 phút 44 giây).

**Bảo toàn:**
- hash 15 tệp `n3_07a` khớp manifest E9; V3 eligible; thư mục V3 không đổi;
- không truy cập held-out.

## 7. Vấn đề cần lưu ý (không tự quyết)
- **Không có ngưỡng tối thiểu số đơn vị hợp lệ.** Mã chỉ dừng khi một fold mất **toàn bộ** đơn vị. Nếu nhiều đơn vị NA (ví dụ 10 /
  40), phân tích vẫn chạy với ít đơn vị hơn, nên lực thống kê giảm. Có cần ngưỡng tối thiểu không là câu hỏi riêng, chờ phê duyệt.
- **Ước lượng thô:** với tỉ lệ dương khoảng 4 %, kỳ vọng khoảng 0,7 đơn vị NA trên 40.
