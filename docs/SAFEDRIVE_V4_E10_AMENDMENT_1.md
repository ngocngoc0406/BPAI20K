# SafeDrive V4: E10: Sửa đổi protocol số 1 (G1 / G2)

**Ngày phê duyệt:** 2026-11-30, do chủ dự án duyệt, **trước** mọi lần chạy E10. E10 **chưa chạy**.

**Tham chiếu:**
- Bản đăng ký gốc: `docs/SAFEDRIVE_V4_E10_PREREGISTRATION.md`, **giữ nguyên**, sha nằm trong khoá v1.
- Khoá v1: `experiments/v4/e10_preregistration/e10_protocol_lock.json` (lock_sha256 41c96f8b…), **giữ nguyên**.

**Phiên bản mới:**
- `protocol_v2.json`: protocol v1 cộng sửa đổi này.
- `provenance_v2.json`.
- Khoá v2 `e10_protocol_lock_v2.json`, trạng thái **`FROZEN_AMENDED_PENDING_CODE_LOCK`**. Khoá v2 tham chiếu sha của khoá v1, của
  protocol v1 và của tài liệu này.

**Không ở trạng thái READY_TO_RUN.**

## Không thay đổi
Giữ nguyên toàn bộ:
- ba nhánh, 40 đơn vị, seed manifest (cùng sha), ngân sách 100 → 3.200;
- chỉ số, họ so sánh P1 / P2 và họ phụ;
- bootstrap hai tầng 10.000 lần lặp, seed 20261201; Holm;
- quy tắc độ trùng (J > 0.90 → P1 không xác định được);
- dữ liệu, nhãn, quy tắc cạn ứng viên.

## G1: Quy tắc NA (phương án A, tương thích nguyên tắc A4 của E9)
**Điều kiện `NA_COMMON_SEED`.** Seed set chung 100 khung của đơn vị (fold, seed) không có khung nguy hiểm nào, nên **cả ba nhánh**
đều không huấn luyện được. Cụ thể, tại ngân sách seed:
- mỗi nhánh có mô hình suy biến (một lớp), mAP = NA, 0 khung dương trong tập huấn luyện;
- tập các ngân sách bị NA **giống hệt** nhau ở cả ba nhánh.

**Hệ quả:**
- Đơn vị **vẫn nằm** trong danh sách 40 đơn vị đã đăng ký, và được báo cáo: fold, seed, nguyên nhân, các ngân sách bị NA.
- Đơn vị bị loại **đồng bộ khỏi cả ba nhánh** trong các so sánh suy luận về mAP / AUC.
- Bootstrap và kiểm định ghép cặp chỉ dùng các đơn vị hợp lệ, tức có đủ kết quả ở cả ba nhánh.

**Không bao giờ:**
- thay seed hoặc rút seed mới;
- chạy lại với seed mới;
- coi NA là 0;
- cắt bớt ngân sách để tính AUC;
- loại riêng một nhánh.

**Thống kê phụ còn xác định được** (độ trùng, số khung nguy hiểm, độ bao phủ video, giá trị theo ngân sách khi có): **giữ** đơn vị NA.
Mỗi thống kê ghi rõ mẫu số của nó.

**NA khác:** NA chỉ ở một nhánh, NA không đồng nhất giữa các nhánh, NA không bắt đầu ở ngân sách seed, hoặc NA vì lý do khác mô hình
suy biến → **lỗi protocol**, phân tích dừng, không áp dụng quy tắc loại chung.

**Fold không còn đơn vị hợp lệ nào:** phân tích dừng, vì estimand đã đăng ký (trung bình theo fold) không xác định được. **Không**
đăng ký ngưỡng tối thiểu số đơn vị hợp lệ; mọi ngưỡng như vậy cần phê duyệt riêng.

**Báo cáo bắt buộc:** số đơn vị hợp lệ, số đơn vị NA, danh sách fold / seed và nguyên nhân.

## G2: Artifact dự đoán
- `experiments/v4/e10_main/r_unit_k{k}_s{s}_preds.npz` là artifact **bắt buộc** cho bootstrap theo video, mỗi đơn vị một tệp.
- **Nội dung:** `y`, `g`, `video` của các cửa sổ đánh giá của fold, và một mảng cho mỗi khoá `"<nhánh>|<ngân sách>"`. Phải có
  **đúng** các khoá ứng với ba nhánh và sáu ngân sách đã đăng ký.
- **Toàn vẹn:** sha256 được ghi trong `r_unit_k{k}_s{s}.json` (`eval_predictions_sha256`) và **kiểm tra trước khi phân tích**. Tên tệp
  và tên khoá gắn artifact với fold, seed, nhánh và ngân sách.
- **Không ghi đè:** `r_runner.write_unit` từ chối ghi đè tệp JSON hoặc tệp dự đoán đã có.
- **Không** thay đổi chỉ số, estimand hay quy tắc quyết định.
