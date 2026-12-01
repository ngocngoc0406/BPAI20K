# SafeDrive V4: E10: Báo cáo triển khai sửa đổi 2 (ngưỡng tối thiểu số đơn vị hợp lệ)

**Ngày:** 2026-11-30.
**Nhánh:** `v4-ai-core`. **Chưa commit, chưa push.**

**Trạng thái:**
- **E10 CHƯA CHẠY và vẫn bị chặn.**
- `experiments/v4/e10_main/` không tồn tại.
- Chưa có code lock (khoá **v4**). Không có khoá `READY_TO_RUN` nào.

> **Cập nhật sau hardening (2026-11-30):** khoá v4 đã được tạo, xem `SAFEDRIVE_V4_E10_CODE_LOCK_V4.md`. Các trạng thái bên dưới là tại thời điểm sửa đổi 2. E10 vẫn chưa chạy.

Văn bản sửa đổi (được khoá v3 tham chiếu bằng sha): `docs/SAFEDRIVE_V4_E10_AMENDMENT_2.md`.

## 1. Chuỗi khoá
| Khoá | Nội dung | Trạng thái | Tham chiếu |
|---|---|---|---|
| v1 | Protocol gốc | `FROZEN_PENDING_APPROVAL` (không đổi) | — |
| v2 | Sửa đổi 1 (G1 / G2) | `FROZEN_AMENDED_PENDING_CODE_LOCK` (không đổi) | v1 |
| **v3** | **Sửa đổi 2 (ngưỡng 8 / fold, 32 tổng)**: `e10_protocol_lock_v3.json` (lock_sha256 86110840…), `protocol_v3.json`, `provenance_v3.json` | `FROZEN_AMENDED_PENDING_CODE_LOCK` | sha khoá và tệp khoá v2, sha protocol v2; trường `chain` ghi sha khoá và protocol của v1 / v2; sha tài liệu sửa đổi 2 |
| v4 (code lock) | — | **Chưa tạo** | Sẽ tham chiếu v3 |

- 9 tệp của v1 / v2 (7 tệp JSON và 2 tài liệu) có sha **giống hệt** trước và sau khi tạo khoá v3.
- Ngoài phần ngưỡng, protocol v3 giống hệt v2; có test kiểm tra điều này.
- `r_runner` OFFICIAL nay đọc khoá v4 và kiểm tra toàn bộ chuỗi v4 → v3 → v2 → v1.

## 2. Triển khai (`e10_analysis.py`)
- **Hằng số và hàm kiểm tra:** `MIN_VALID_PER_FOLD = 8`, `MIN_VALID_TOTAL = 32`. Hàm `check_min_valid(valid_per_fold,
  registered_per_fold)` yêu cầu **cả hai** điều kiện; có test kiểm tra hằng số trong mã bằng giá trị đã đăng ký trong khoá v3.
- **Thứ tự trong `analyse`:**
  1. Phân loại NA (G1).
  2. Đếm số đơn vị hợp lệ theo fold và tổng.
  3. **Kiểm tra ngưỡng.**
  4. Chỉ khi đạt mới chạy độ trùng, bootstrap, Holm và quyết định.
- **Không đạt** → `E10InsufficientValidUnits` (mã `INSUFFICIENT_VALID_UNITS`). `.report` gồm:
  - kết quả kiểm tra: số hợp lệ theo fold, tổng, các fold không đạt cùng số hợp lệ / NA;
  - danh sách NA;
  - độ trùng (40 đơn vị);
  - thống kê mô tả có mẫu số;
  - ghi chú "không phải bằng chứng"; không có mục `primary` / `secondary`.

  `write_insufficient_report` ghi `analysis_insufficient_valid_units.json`, và từ chối ghi vào các thư mục được bảo vệ.
- Kiểm tra cũ "fold không còn đơn vị hợp lệ" trong `Run` vẫn giữ, làm lớp bảo vệ dự phòng.
- **Không:** thay seed, thêm đơn vị, chạy lại fold, loại thêm ngoài G1, đổi estimand.

## 3. Test
| Yêu cầu | Test (`tests/test_frame_al_e10_analysis.py`) | Kết quả |
|---|---|---|
| Bảng quy tắc | `test_min_valid_rule_table`: (10,10,10,10) đạt; (8,8,8,8) = 32 đạt; (8,8,8,7) = 31 không đạt; (7,9,8,8) = 32 nhưng một fold 7 không đạt; (8,10,10,10) đạt; (10,10,10,2) không đạt | Đạt |
| 40 / 40 đạt | `test_min_valid_passes_with_the_registered_thresholds[{}]` (bộ giả lập 40 đơn vị, ngưỡng mặc định) | Đạt |
| 32 / 40, mỗi fold 8: đạt | `...[{1:2,2:2,3:2,4:2}]` | Đạt |
| Một fold 8, còn lại 10: đạt | `...[{2:2}]` (38 / 40) | Đạt |
| 31 / 40: không đạt | `test_insufficient_valid_units_stops_before_bootstrap[31]`: fold 4 có 7 hợp lệ / 3 NA | Dừng (đạt) |
| Tổng 32 nhưng một fold 7: không đạt | `...[32]`: fold 1 có 7 hợp lệ / 3 NA | Dừng (đạt) |
| Không chạy bootstrap khi không đạt | Hai test trên thay `Run.bootstrap` bằng một hàm báo lỗi nếu bị gọi; hàm này không bị gọi | Đạt |
| Không thay seed, không loại thêm | Seed manifest giữ nguyên; danh sách NA đúng bằng các đơn vị NA đã tạo | Đạt |
| Báo cáo mô tả và mẫu số | `.report`: mẫu số mAP = số hợp lệ; độ trùng 40; ghi được tệp | Đạt |
| Chuỗi khoá | `test_amendment_2_lock_v3_min_valid_rule_chain_and_not_ready`; `test_official_e10_run_is_refused_at_every_lock_level` (v2, v3 một mình đều không chạy được); `test_code_lock_requires_the_amended_protocols` (thiếu v2 hoặc v3); `test_modifying_any_earlier_lock_invalidates_the_chain` (v1 / v2 / v3); `test_ready_lock_chain_and_detection_of_any_later_change` (trên bản sao tạm) | Đạt |

**Kết quả chạy:**
- `test_frame_al_e10_analysis.py`: **33 test** (gồm 11 test mới cho ngưỡng). Các test G1 dùng bộ giả lập nhỏ, 3 seed mỗi fold, nên
  truyền ngưỡng nhỏ `{1, 1}` một cách tường minh. Quy tắc 8 / 32 đã đăng ký được test trên bộ 40 đơn vị.
- `test_frame_al_e10_prereg.py`: **17 test**.
- Toàn bộ bộ test: **399 / 399 đạt** (§5).

## 4. Hash
| Thành phần | sha256 (16 ký tự đầu) |
|---|---|
| Khoá v3 (lock_sha256) / tệp khoá v3 | 861108408c3bf94b / b998ade96ac29b1d |
| `protocol_v3.json` (protocol_sha256 trong khoá: 0571f622e15f8313) / `provenance_v3.json` | 360dd67cce4174b3 / 67a45c0a89607cac |
| `SAFEDRIVE_V4_E10_AMENDMENT_2.md` | 7161677cb5d4243b |
| `e10_analysis.py` / `e10_prereg.py` / `r_runner.py` | aa6532e4d1b37eb6 / df2b9c6a36ae29c5 / 4ff9f0ded8f6fd39 |
| Khoá v1 / v2 (không đổi) | 41c96f8b0bcf0c35 / 75bccad1704094bc |

## 5. Preflight, hồi quy và bảo toàn
**Preflight** (`--preflight`):
- v1, v2, v3 đều OK; v4 vắng mặt;
- không còn điểm protocol nào mở;
- `ready_to_run = false`, lý do chặn duy nhất: "no code lock (v4)";
- `e10_main` vắng mặt; E9 không đổi so với git; `summary.json` của PRE-E10 tạo lại giống từng byte.

**Hồi quy toàn bộ:** **399 / 399 đạt** (16 phút 24 giây, 3 cảnh báo).

**Bảo toàn:**
- `n3_07a` khớp manifest E9; V3 eligible; thư mục V3 không đổi;
- không truy cập held-out.
