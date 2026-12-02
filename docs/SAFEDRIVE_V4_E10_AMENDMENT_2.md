# SafeDrive V4: E10: Sửa đổi protocol số 2 (ngưỡng tối thiểu số đơn vị hợp lệ)

**Ngày phê duyệt:** 2026-11-30, do chủ dự án duyệt, **trước** mọi lần chạy E10. E10 **chưa chạy**.

**Chuỗi tham chiếu (không tệp cũ nào bị sửa):**
- Khoá v1 `e10_protocol_lock.json` và tài liệu đăng ký gốc.
- Khoá v2 `e10_protocol_lock_v2.json`, tức sửa đổi 1 (G1 / G2), với tài liệu `SAFEDRIVE_V4_E10_AMENDMENT_1.md`.
- **Khoá v3 `e10_protocol_lock_v3.json`**, tức sửa đổi này, kèm `protocol_v3.json` và `provenance_v3.json`. Khoá v3 tham chiếu sha của
  khoá v2 và tệp khoá v2, sha protocol v2, ghi lại sha khoá và protocol của v1 / v2 trong trường `chain`, và sha của tài liệu này.
- Trạng thái khoá v3: **`FROZEN_AMENDED_PENDING_CODE_LOCK`**, **không** phải READY_TO_RUN.
- Code lock từ nay là **khoá v4** (chưa tạo).

## Quy tắc
Sau bước phân loại NA của G1 (sửa đổi 1), và **trước** mọi bootstrap hay kiểm định giả thuyết, phân tích kiểm tra **đồng thời** hai
điều kiện:
1. **Mỗi fold** có ít nhất **8 / 10** đơn vị hợp lệ (không phải `NA_COMMON_SEED`).
2. **Tổng cộng** có ít nhất **32 / 40** đơn vị hợp lệ.

**Nếu không đạt một trong hai điều kiện:**
- phân tích **dừng** với mã **`INSUFFICIENT_VALID_UNITS`**;
- báo rõ các fold không đạt, số đơn vị hợp lệ và số NA của từng fold, và danh sách NA;
- **vẫn lưu** báo cáo mô tả (độ trùng, thống kê theo ngân sách), ghi rõ mẫu số;
- **không** chạy bootstrap và **không** kiểm định giả thuyết.

**Không bao giờ:**
- thay seed hoặc rút seed mới;
- bổ sung đơn vị;
- chạy lại fold;
- loại thêm đơn vị ngoài quy tắc G1;
- thay đổi estimand.

**`INSUFFICIENT_VALID_UNITS` không phải bằng chứng** ủng hộ hay bác bỏ giả thuyết nào.

## Không thay đổi
Mọi phần khác của protocol v2 giữ nguyên:
- nhánh, đơn vị, seed manifest, ngân sách;
- chỉ số, họ so sánh, bootstrap, Holm;
- quy tắc độ trùng, G1, G2, dữ liệu.
