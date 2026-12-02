# SafeDrive V4: N3-07A (E9): B3: Bộ chạy thí nghiệm

**Ngày:** 2026-11-29.
**Mã:** `safedrive_v4/n3_07a/runner.py`, `manifest.py`.

## 1. Chức năng
- **Phạm vi:** 4 fold đánh giá (1–4) × 10 seed × 6 chiến lược × ngân sách 100 → 3.200.
- **Dùng chung trong mỗi fold:**
  - `prepare` (tập ứng viên, đặc trưng, embedding, R có độ nhoè) chạy một lần mỗi fold;
  - `EvalSet` dựng một lần mỗi fold;
  - mọi chiến lược của một đơn vị dùng cùng tập ứng viên, cùng tập khởi đầu và cùng các mốc ngân sách.
- **Chỉ số bất định chính lấy từ tệp kết quả giai đoạn 0** (`status = SELECTED`). Runner không tự chọn lại ở từng fold.
- **Hai chế độ:**
  - **Chế độ chính:** bắt buộc có kết quả giai đoạn 0 đã chọn, và cấu hình phải đúng bản đã đăng ký (fold, seed, ngân sách, chiến
    lược, 5 thành viên, độ nhoè bắt buộc). Nếu không thì `ProtocolMismatch`.
  - **Chế độ pilot:** cho phép chỉ số tạm (`--placeholder-u`) và cấu hình thu nhỏ; được ghi `mode = "PILOT (not evidence)"`.

## 2. Checkpoint, chạy tiếp, chống trùng
| Cơ chế | Cách làm |
|---|---|
| Checkpoint | Sau mỗi đơn vị (fold, seed): `unit_k{k}_s{s}.json` + `_preds.npz`, ghi **nguyên tử** (tệp tạm rồi `os.replace`), **sau khi** đã kiểm tra hợp lệ |
| Chạy tiếp | Đơn vị đã có tệp hoàn chỉnh thì bỏ qua; chỉ chạy các đơn vị còn thiếu. Tệp tạm dở dang không bao giờ được coi là hoàn chỉnh |
| Không chạy trùng | Chạy lại cho `ran = []` (đã kiểm thử) |
| Không ghi đè | Chỉ ghi đè khi có `overwrite=<khoá đơn vị>` **và** `confirm=<cùng khoá>`; thiếu một trong hai → `ProtocolMismatch` |
| Manifest của lần chạy | `run_manifest.json` gồm cấu hình, chỉ số chính, sha của tệp giai đoạn 0, sha của file khoá (đã kiểm tra toàn vẹn), sha của file sửa đổi, hash mọi tệp mã `n3_07a/*.py`. Chạy tiếp với manifest khác (mã, file khoá, sửa đổi, giai đoạn 0, cấu hình) → **dừng** |
| Ghi lại theo đơn vị | Fold, seed, các khoá seed, chiến lược, ngân sách, id khung được chọn **theo từng vòng**, cấu hình mô hình, số thành viên, đánh giá theo mốc, log tiết lộ, kiểm tra ràng buộc, `exhausted_at`, sha của tập đánh giá, sha của manifest |

## 3. Dừng khi có rò rỉ (`validate_unit`, trước khi ghi)
Runner dừng **toàn bộ** lần chạy (`LeakageError`) nếu gặp bất kỳ trường hợp nào:
- video đánh giá nằm trong tập ứng viên;
- có video held-out;
- fold 0 được dùng làm fold đánh giá;
- tập khởi đầu khác nhau giữa các chiến lược;
- khung được chọn nằm ngoài tập ứng viên;
- vi phạm khoảng cách, giới hạn tích luỹ hoặc giới hạn mỗi lô;
- log tiết lộ không đúng thứ tự;
- tập đánh giá thay đổi.

## 4. Cạn ứng viên (sửa đổi A5)
- Chiến lược bị cạn sẽ dừng, và `exhausted_at` ghi lại mốc đầu tiên không đạt được.
- Phần phân tích bỏ mốc đó và các mốc sau cho **mọi** chiến lược của đơn vị.
- Số đơn vị bị ảnh hưởng được báo cáo. Nếu hơn 10 % đơn vị bị ảnh hưởng thì đó là sai lệch protocol.

## 5. Kiểm thử
| Kiểm tra | Test |
|---|---|
| Checkpoint; chạy tiếp chỉ đơn vị thiếu; chạy lại cho kết quả giống hệt (id khung đã chọn, mAP); không chạy trùng | `test_runner_checkpoint_resume_no_duplicates_and_guards` |
| Manifest không khớp → dừng; ghi đè không xác nhận → dừng; chế độ chính thiếu giai đoạn 0 → dừng; fold 0 → `LeakageError` | Như trên |
| Không truy cập held-out (không có cache held-out nào được nạp sau khi chạy) | Như trên |
| Kết quả bị sửa (khung ngoài tập ứng viên) → `LeakageError` | `test_runner_stops_on_leakage` |
| Toàn vẹn của file khoá (sửa file → `ProtocolMismatch`); hash mã | `test_protocol_hash_consistency` |

## 6. Lệnh chạy
```
python -m safedrive_v4.n3_07a.runner --out experiments/v4/e9_main         # chế độ chính (chỉ khi READY TO RUN)
python -m safedrive_v4.n3_07a.runner --pilot --placeholder-u U-H --out <dir> --folds 1 --seeds 0,1 --budgets 100,200,400
python -m safedrive_v4.n3_07a.analysis <dir> --boot 2000
```
Pilot cuối: xem `SAFEDRIVE_V4_N3_07A_FINAL_READINESS.md` §3.
