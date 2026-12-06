# N3-07A, bước 2: E11, đăng ký trước

**Ngày:** 2026-12-03. Viết và khoá (hash trong `experiments/v4/e11/e11_lock.json`) **trước khi chạy** bất kỳ đơn vị chính thức nào.

**Dữ liệu:** chỉ video dev của Nexar; nhãn Nexar làm oracle mô phỏng; held-out không nạp.

**Phạm vi:** mô phỏng. Không nói gì về lái xe thật hay chi phí gán nhãn của người. Không gộp với E9 / E10.

## 1. Câu hỏi
Bước 1 (thăm dò) cho thấy hai điều:
- U-H trùng thứ tự với Top-p̄.
- Cả hai né các ảnh khó về nhận thức (vật nhỏ / ở xa, detector không chắc, không thấy vật nào), trong khi đây là nơi mô hình yếu nhất.

E11 hỏi hai câu:
- **Q1:** dùng bất định *epistemic* thật (U-MI, mức bất đồng giữa 5 thành viên ensemble) có tốt hơn Top-p̄ không?
- **Q2:** dành 1/2 mỗi lô cho ảnh khó về nhận thức có cải thiện recall trên nhóm đó không, và có làm hại kết quả chung không?

## 2. Thiết kế
**Đơn vị:**
- Fold đánh giá 1–4 × seed 0–4, tổng **20 đơn vị**.
- Khoá seed: seed_set 21000 + 100k + s, selection 22000 + 100k + s, model 23000 + s. Các khoá này khác E9, E10 và chẩn đoán trước E10.

**Dùng lại không sửa:**
- tập ứng viên hướng S (`dev_pool`, đặc trưng giống hệt E9/E10);
- cửa sổ đánh giá (`EvalSet`);
- `FrameEnsemble` 5 thành viên;
- `FrameSampler` (ràng buộc cách nhau 1 s, ≤ 4 khung / video / lô, ≤ 8 khung / video tích luỹ);
- `uncertainty.metrics`;
- `evaluate`.

**Ngân sách:** 100 (tập khởi đầu chung ngẫu nhiên) → 200 → 400 → 800 → 1.600 → 3.200 khung.

**Khởi đầu lạnh, giống E9/E10:**
- Dưới 10 khung nguy hiểm đã lộ nhãn: mọi nhánh có mô hình xếp theo p̄.
- Mô hình suy biến (chỉ học được một lớp): chọn ngẫu nhiên.

**Bốn nhánh:**

| Nhánh | Quy tắc chọn |
|---|---|
| `random` | Ngẫu nhiên có ràng buộc |
| `top_p` | Xếp theo p̄ |
| `mi` | Xếp theo U-MI |
| `hard_quota` | ⌈B/2⌉ khung đầu lô lấy từ tập ảnh khó nhận thức H (vật nhỏ / ở xa ∪ không thấy vật nào, định nghĩa K2 của bước 1), xếp theo p̄; phần còn lại xếp theo p̄ trên toàn bộ |

**Lưu ý nhánh `hard_quota`:** hai phần của lô được chọn bằng hai lần gọi sampler, nên giới hạn ≤ 4 khung / video áp cho **từng phần**. Giới hạn tích luỹ ≤ 8 và khoảng cách 1 s vẫn áp chung.

## 3. Đại lượng và quyết định
**Chính:**
- **P1:** AUC-mAP(`mi`) − AUC-mAP(`top_p`).
- **P2:** recall trên cửa sổ đánh giá thuộc H ở 3.200 khung, `hard_quota` − `top_p`. Recall tính ở ngưỡng báo động giả 10 % của cả fold.

**Phụ:**
- **S1:** AUC-mAP(`hard_quota`) − AUC-mAP(`top_p`), để kiểm tra có hại hay không.
- **S2:** AUC-mAP(`mi`) − AUC-mAP(`random`).
- **S3:** recall H(`mi`) − recall H(`top_p`).

**Thống kê:**
- Hiệu số ghép cặp theo đơn vị.
- Bootstrap phân tầng theo fold, lấy lại đơn vị trong từng fold, 10.000 lần, seed 20261203.
- CI 95 % percentile, p hai phía.
- Holm riêng cho {P1, P2} và riêng cho {S1, S2, S3}.

**Quy tắc quyết định:**
- **"Được ủng hộ":** p Holm < 0.05 và cận dưới CI > 0.
- **"Có hại":** cận trên CI < 0.
- **Còn lại: "không có bằng chứng"**, không bao giờ được hiểu là "tương đương".

**Bỏ qua dữ liệu:**
- Đơn vị nào có mAP không xác định ở bất kỳ ngân sách nào bị loại **ở mọi nhánh**, và phải liệt kê.
- Các đại lượng mô tả được báo cáo đầy đủ: mAP theo ngân sách, số khung nguy hiểm, số khung H trong tập huấn luyện.

## 4. Khác biệt so với E10 (khai báo trước)
- Bootstrap chỉ một tầng (đơn vị), không có tầng video. Lý do: 20 đơn vị, mục tiêu thăm dò–xác nhận nhẹ. CI vì vậy có thể hẹp hơn thực tế.
- Không có tệp uỷ quyền riêng: chủ dự án yêu cầu chạy trực tiếp ("làm lần lượt cho xong đi", 2026-12-03).
- Định nghĩa K2 được rút ra từ bước 1, mà bước 1 đã nhìn kết quả E10. Vì vậy E11 chỉ **xác nhận trên seed mới**, không phải trên dữ liệu
  mới: vẫn cùng video dev.

## 5. Thay đổi trước khi khoá (sau smoke test)
Smoke test chạy trên fold 1, seed 99 (không thuộc E11), ngân sách 100 → 400. Kết quả không được dùng.

**Vấn đề:** với H = vật nhỏ / ở xa ∪ detector không chắc ∪ không thấy vật nào, H chiếm 54 % tập ứng viên. Ở vòng 2, Top-p̄ tự nhiên đã
lấy 63/200 khung H, nên quota 1/3 (67 khung) gần như không tạo khác biệt.

**Sửa:**
- H chỉ còn **vật nhỏ / ở xa ∪ không thấy vật nào**, hai nhóm có recall thấp nhất ở bước 1.
- Quota tăng lên **1/2**.

**Căn cứ:** quyết định chỉ dựa trên **thành phần lô chọn** (số khung H), không dựa trên bất kỳ mAP hay recall nào.
