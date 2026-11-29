# SafeDrive V4: N3-07A (E9): B1: Giai đoạn 0 (chọn chỉ số bất định chính)

**Ngày:** 2026-11-29.
**Mã:** `safedrive_v4/n3_07a/stage0.py`.
**Trạng thái: ĐÃ CÀI ĐẶT VÀ KIỂM THỬ, CHƯA CHẠY.** Giai đoạn 0 chờ phê duyệt sửa đổi A1.

## 1. Quy trình (protocol lock §5 + sửa đổi A2, A3)
- **Chỉ dùng fold 0.**
  - Video fold 0 được chia thành nửa A / B, phân tầng theo nhãn clip (seed 10001). Hai nửa có 128 / 128 video.
  - Fold 1–4 **không bao giờ được nạp**. Có kiểm tra: `folds_loaded == [0]`; truyền vào video không thuộc fold 0 sẽ gây
    `Stage0Refused`.
- **Hai chiều:**
  - A → B: mô hình seed 10003, huấn luyện trên A, chấm **mọi** khung hướng S của B.
  - B → A: seed 10004.
- **Mô hình:** `FrameEnsemble` 5 thành viên, tham số V3. **Không dùng V3 đóng băng.**
- **Rút khung huấn luyện:** 1.600 khung hướng S lấy ngẫu nhiên (seed 10002), theo quy tắc của **sửa đổi A1** (đang chờ phê duyệt).
- **Lỗi:**
  - e₀.₅ = 1[(p̄ ≥ 0.5) ≠ y];
  - e_τ = 1[(p̄ ≥ τ) ≠ y], với τ = bách phân vị 99 của p̄ trên các khung âm của nửa huấn luyện.
- **Chỉ số:**
  - AUROC (`roc_auc_score`, hạng trung bình khi hoà) và AUPRC (average precision), cho 6 chỉ số × 2 loại lỗi;
  - **lưu riêng từng chiều**, và gộp cả hai chiều;
  - CI bootstrap theo video (2.000 lần, seed 10005) cho kết quả gộp.
- **Quyết định (đã khoá):**
  - điểm = trung bình AUROC(e₀.₅, e_τ) trên kết quả gộp;
  - tập hoà = các chỉ số có điểm cách mức cao nhất < 0.01;
  - người thắng = chỉ số đầu tiên trong tập hoà theo thứ tự U-H, U-SD, U-MI, U-MG, U-MGop, U-TV.
- **Khi thất bại thì không chọn chỉ số thay thế:**
  - `FAILED_NOT_COMPUTABLE`: có AUROC không tính được, ví dụ một loại lỗi chỉ có một lớp;
  - `INCONSISTENT` (A2): người thắng ở kết quả gộp không nằm trong tập hoà của **mỗi** chiều;
  - cả hai trường hợp → `primary_u = null`, cần con người quyết định.
- **Tệp kết quả** `experiments/v4/n3_07a_stage0.json` gồm:
  - cấu hình, seed, fold, hash của hai nửa và của tập khung huấn luyện;
  - bảng theo từng chiều và bảng gộp, CI;
  - quyết định;
  - sha của file khoá, sha của mã, và sha của chính tệp kết quả.

  Script chỉ chạy **một lần**: nếu tệp kết quả đã tồn tại thì nó từ chối.

## 2. Vướng mắc protocol: sửa đổi A1 (cần phê duyệt)
**Vấn đề.** Bản khoá §5 yêu cầu 1.600 khung "theo các quy tắc ở §2". Việc rút này chỉ là **một lô**, nên:
- giới hạn 4 khung / video / lô và giới hạn tích luỹ 8 khung / video chỉ cho **364 khung** (nửa A) và **357 khung** (nửa B);
- đây là kết quả chạy thử, chỉ đếm, không huấn luyện;
- con số 1.600 đã khoá **không thể đạt được**.

| Lựa chọn | Số khung (A / B) | Khung dương (A / B) | Tác động |
|---|---|---|---|
| **spacing_only** (khuyến nghị): giữ khoảng cách 1 s, không áp giới hạn mỗi lô / tích luỹ cho mẫu tham chiếu ngẫu nhiên này | 1.600 / 1.600 | 68 / 70 | Giữ cỡ mô hình đã đăng ký. Các giới hạn vốn để chống lặp lại giữa các lô học chủ động, không cần cho một mẫu ngẫu nhiên |
| **locked_rules**: áp mọi quy tắc §2 | 364 / 357 (cạn) | 108 / 101 | Mô hình yếu hơn mọi mô hình ở ngân sách ≥ 400 của thí nghiệm chính; bỏ con số 1.600 đã khoá |

Thí nghiệm chính **không** bị ảnh hưởng: mỗi lô có sức chứa 4 × 1.020 = 4.080 khung, lớn hơn mọi lô.

## 3. Kiểm thử
| Kiểm tra | Test |
|---|---|
| Quy tắc chọn: hoà U-H / U-MG; hoà trong 0.01 → U-H; người thắng rõ ràng; không nhất quán → không chọn; không tính được → không chọn | `test_stage0_decision_rule` |
| Từ chối chạy khi A1 chưa được phê duyệt | `test_stage0_refuses_without_approval` |
| Chỉ dùng fold 0; tách đôi tất định, rời nhau; video fold 1 bị từ chối; lưu kết quả cả hai chiều; tái lập (hai lần chạy cho JSON giống hệt) | `test_stage0_fold0_only_deterministic_and_complete` (tập con nhỏ, n_train 120) |

## 4. Kết quả
**Chưa có.** Giai đoạn 0 sẽ chạy ngay sau khi A1 được phê duyệt. Lệnh chạy:
```
python -m safedrive_v4.n3_07a.stage0
```
Thời gian dự kiến khoảng 5–10 phút.
