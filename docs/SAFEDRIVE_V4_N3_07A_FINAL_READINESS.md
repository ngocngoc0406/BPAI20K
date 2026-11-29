# SafeDrive V4: N3-07A (E9): Đánh giá sẵn sàng cuối cùng

**Ngày:** 2026-11-29.
**Nhánh:** `v4-ai-core` (commit cục bộ, chưa push).
**Trạng thái: READY TO RUN (hướng S).** Cập nhật 2026-11-29 13:15: A1 được phê duyệt (`spacing_only`); giai đoạn 0 đã chạy → `SELECTED`, chỉ số chính = **U-H**. Thí nghiệm chính **chưa chạy**.

## 1. Cổng READY TO RUN
| # | Điều kiện | Trạng thái | Bằng chứng |
|---|---|---|---|
| 1 | B1–B4 hoàn chỉnh | ✔ | `stage0.py`, `evaluation.py` + `loop.run_unit(evaluate=True)`, `runner.py`, `analysis.py`, `manifest.py` |
| 2 | Test đạt | ✔ **269 / 269** (228 trước đó + 28 E9 trước đó + 13 B1–B4) | `SAFEDRIVE_V4_N3_07A_TEST_REPORT.md` §5 |
| 3 | Chỉ số được chọn đúng quy tắc đã đăng ký | ✔ Giai đoạn 0 chạy một lần, chỉ trên fold 0: `SELECTED` U-H (tập hoà {U-H, U-SD, U-MG, U-TV} → thứ tự đăng ký), nhất quán ở cả hai chiều | `SAFEDRIVE_V4_N3_07A_STAGE0_REPORT.md` §4, `experiments/v4/n3_07a_stage0.json` |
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
| **A1** | Cách rút khung huấn luyện ở giai đoạn 0. Con số 1.600 đã khoá không đạt được dưới giới hạn mỗi lô / tích luỹ (chỉ được 364 / 357) | **ĐÃ PHÊ DUYỆT:** `spacing_only` (2026-11-29 13:11, trước khi chạy giai đoạn 0) |
| A7 | Đính chính tài liệu: U-H và U-MG chỉ có thứ hạng giống hệt khi p̄ nằm trong vùng không bị kẹp | Đính chính, không đổi định nghĩa hay mã |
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

## 4. Bước tiếp theo
- **Cổng 1–9 đều ĐẠT.** E9 hướng S ở trạng thái **READY TO RUN**.
- **Thí nghiệm chính chưa được chạy**, theo yêu cầu. Chỉ chạy khi có lệnh rõ ràng:
  ```
  python -m safedrive_v4.n3_07a.runner --out experiments/v4/e9_main      # khoảng 5 h CPU
  python -m safedrive_v4.n3_07a.analysis experiments/v4/e9_main --boot 2000
  ```
- **Runner tự khoá vào:**
  - kết quả giai đoạn 0 (sha của tệp; U-H);
  - file khoá (kiểm tra toàn vẹn);
  - file sửa đổi;
  - hash mã tại lúc bắt đầu.

  Không được sửa mã `safedrive_v4/n3_07a/` trong khi chạy, vì chạy tiếp với mã khác sẽ bị từ chối.
- **Hướng R** vẫn cần FrameLabel và hai người gán nhãn thật.
