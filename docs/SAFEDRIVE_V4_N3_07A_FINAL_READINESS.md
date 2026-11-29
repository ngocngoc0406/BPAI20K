# SafeDrive V4: N3-07A (E9): Đánh giá sẵn sàng cuối cùng

**Ngày:** 2026-11-29.
**Nhánh:** `v4-ai-core` (commit cục bộ, chưa push).
**Trạng thái: NOT READY TO RUN.** Còn một blocker: sửa đổi A1 cần phê duyệt, sau đó chạy giai đoạn 0.

## 1. Cổng READY TO RUN
| # | Điều kiện | Trạng thái | Bằng chứng |
|---|---|---|---|
| 1 | B1–B4 hoàn chỉnh | ✔ | `stage0.py`, `evaluation.py` + `loop.run_unit(evaluate=True)`, `runner.py`, `analysis.py`, `manifest.py` |
| 2 | Test đạt | ✔ **269 / 269** (228 trước đó + 28 E9 trước đó + 13 B1–B4) | `SAFEDRIVE_V4_N3_07A_TEST_REPORT.md` §5 |
| 3 | Chỉ số được chọn đúng quy tắc đã đăng ký | ✘ **Chưa chạy giai đoạn 0.** Quy tắc đã cài đặt và kiểm thử, nhưng giai đoạn 0 bị chặn bởi sửa đổi A1 | `SAFEDRIVE_V4_N3_07A_STAGE0_REPORT.md` §2 |
| 4 | Đánh giá đúng protocol | ✔ | `SAFEDRIVE_V4_N3_07A_EVALUATION_REPORT.md` |
| 5 | Bootstrap và Holm được xác minh bằng dữ liệu giả lập | ✔ (hiệu ứng thật được phát hiện; hiệu ứng 0 cho đúng 0; CI phủ 0 ở ≥ 8/10 bộ rỗng; Holm khớp ví dụ tính tay) | `SAFEDRIVE_V4_N3_07A_STATISTICAL_ANALYSIS.md` §5 |
| 6 | Chạy tiếp hoạt động | ✔ (test, và pilot thật: lần chạy lại bỏ qua 2/2 đơn vị trong 1.9 s) | `SAFEDRIVE_V4_N3_07A_RUNNER_REPORT.md` |
| 7 | Không rò rỉ | ✔ (`validate_unit` cho mọi đơn vị; test rò rỉ đạt). Rò rỉ cấu trúc của hướng S đã được công bố | — |
| 8 | Không truy cập held-out | ✔ (không cache held-out nào được nạp; `HeldOutAccess`) | — |
| 9 | Hash V3 không đổi | ✔ `frozen_v3_hashes.json` 1d15d1cc…; mô hình / đặc trưng / ngưỡng khớp cho cả `safedrive_v3` và `safedrive_v3_stabilized`; `src/ pages/ ui/ configs/` không đổi | — |

## 2. Thay đổi protocol (không âm thầm): `experiments/v4/n3_07a_protocol_amendments.json`
**File khoá không bị sửa.** `lock_sha256` vẫn được kiểm tra đạt: 2bd236bc….

| Mã | Nội dung | Trạng thái |
|---|---|---|
| **A1** | Cách rút khung huấn luyện ở giai đoạn 0. Con số 1.600 đã khoá không đạt được dưới giới hạn mỗi lô / tích luỹ (chỉ được 364 / 357). Hai lựa chọn: `spacing_only` (khuyến nghị) hoặc `locked_rules` | **CHỜ PHÊ DUYỆT** |
| A2 | Kiểm tra nhất quán giữa hai chiều; không chọn khi không nhất quán (theo yêu cầu B1.8) | Áp dụng |
| A3 | Seed mô hình / bootstrap của giai đoạn 0 (bản khoá chưa quy định) | Áp dụng trước khi chạy |
| A4 | NA khi mô hình suy biến hoặc thiếu lớp (theo yêu cầu B2.9) | Áp dụng |
| A5 | Cách phân tích khi hết ứng viên (cụ thể hoá bản khoá §2) | Áp dụng |
| A6 | Hash mã theo từng lần chạy; chạy tiếp với mã khác bị từ chối | Áp dụng |

## 3. Pilot cuối (đầu-cuối; không phải bằng chứng)
**Thiết lập.**
- `python -m safedrive_v4.n3_07a.runner --pilot --placeholder-u U-H --out experiments/v4/e9_pilot_20261129 --folds 1 --seeds 0,1
  --budgets 100,200,400`.
- 6 chiến lược, 5 thành viên, R có độ nhoè.
- U-H chỉ là **chỉ số tạm**, vì giai đoạn 0 chưa chạy.

| Kiểm tra | Kết quả |
|---|---|
| `prepare` fold 1 | 136 s; 38.364 ứng viên; 768 cửa sổ đánh giá (h0.5 / h1.0 / h1.5 / neg = 128 / 128 / 128 / 384) |
| Đơn vị | 69 s và 65 s; mọi chiến lược đều được đánh giá ở 100 / 200 / 400 |
| Ràng buộc / cạn / NA / mô hình suy biến | 0 / 0 / 0 / 0 |
| Thứ tự tiết lộ nhãn | 0 → 1 → 2 với mọi chiến lược |
| Chạy tiếp | Lần chạy lại: `ran = []`, bỏ qua 2 đơn vị, 1.9 s |
| Phân tích | Chạy hết (500 lần lặp, 16.5 s); đủ CI, p, p Holm, theo fold, theo mốc. Kết luận bị **tự động gắn nhãn "PILOT - not evidence"** |

**Không có con số hiệu quả nào của pilot được báo cáo hay diễn giải.** Lưu ý thêm: manifest của pilot ghi hash mã tại thời điểm chạy.
Sau đó `analysis.py` có đổi (thêm nhãn PILOT), nên runner sẽ từ chối chạy tiếp thư mục pilot này. Đó đúng là hành vi mong muốn.

**Ước lượng cho lần chạy chính:**
- khoảng 67 s mỗi đơn vị khi tới ngân sách 400;
- ngoại suy tới 3.200 khoảng 450 s mỗi đơn vị (pilot tài nguyên trước);
- 40 đơn vị ≈ **5 h**, cộng 4 × `prepare` (khoảng 9 phút);
- phân tích khoảng 20 phút.

## 4. Các bước để chuyển sang READY TO RUN
1. Phê duyệt A1 (chọn `spacing_only` hoặc `locked_rules`). Ghi vào `n3_07a_protocol_amendments.json` với
   `status = "APPROVED"` và `approved_option`.
2. Chạy `python -m safedrive_v4.n3_07a.stage0` (một lần).
   - `SELECTED` → cổng 3 đạt → **READY TO RUN**.
   - `INCONSISTENT` hoặc `FAILED_NOT_COMPUTABLE` → không chọn chỉ số thay thế; cần con người quyết định.
3. Chỉ sau đó mới chạy runner ở chế độ chính. Runner tự từ chối nếu thiếu kết quả giai đoạn 0, hoặc nếu cấu hình khác bản đăng ký.
