# N3-07A, bước 3: "Tìm thêm khung giống khung này"

**Ngày:** 2026-12-03.

**Loại:** công cụ kèm đánh giá **thăm dò**, chỉ dữ liệu dev.

**Mã và kết quả:**
- `safedrive_v4/n3_ext/similar.py`: công cụ.
- `scripts/n3_step3_similar_eval.py`: script đánh giá.
- `experiments/v4/n3_step3/summary.json`: kết quả.
- Test: `tests/test_n3_k3_similar.py`.

## 1. Ý tưởng
Người xem lại có thể đánh dấu một khung, ví dụ một ca nguy hiểm mà mô hình bỏ sót. Công cụ sẽ tìm trong kho **chưa gán nhãn** những khung
giống nó nhất, lấy từ **video khác**, để đưa vào hàng đợi gán nhãn.

**Không gian so sánh:** 528 đặc trưng cửa sổ v3 (signed-log, chuẩn hoá z, khoảng cách cosine).
- Không cần nhãn.
- Không cần giải mã lại ảnh.
- Khung cùng video bị loại, vì gần như trùng lặp và không mang thông tin mới.

## 2. Đánh giá
**Cách làm:**
- Với mỗi tập ứng viên (fold 1–4), lấy 300 khung nguy hiểm đã biết làm truy vấn.
- Lấy 10 khung gần nhất cho mỗi truy vấn.
- Nhãn chỉ dùng để **chấm** danh sách tìm được.

| Truy vấn | Khung nguy hiểm trong 10 khung tìm được | Mức nền trong kho | Hệ số |
|---|---|---|---|
| Khung nguy hiểm bất kỳ | 10,2 % | 4,3 % | ×2,4 |
| Khung nguy hiểm thuộc nhóm khó: tỉ lệ nguy hiểm **trong các khung tìm được thuộc nhóm khó** | 6,8 % | 2,1 % (trong nhóm khó) | ×3,3 |

**Thêm một quan sát:** khi truy vấn là khung nhóm khó, 71 % khung tìm được cũng thuộc nhóm khó (mức nền 54 %). Công cụ giữ được "kiểu
cảnh" của truy vấn.

**Định nghĩa nhóm khó ở bước này:** "nhóm khó" là vật nhỏ / ở xa ∪ detector không chắc ∪ không thấy vật nào, tức định nghĩa trước
khi E11 thu hẹp. Lý do: script chạy trước lần sửa đó. Vì vậy con số này không so trực tiếp được với nhóm khó của E11, vốn chỉ gồm vật
nhỏ / ở xa ∪ không thấy vật nào.

## 3. Đọc kết quả
- Tìm khung tương tự **có ích để khai thác** ca nguy hiểm: gấp 2–3 lần so với lấy ngẫu nhiên, kể cả trong nhóm khó.
- Tuy vậy, tỉ lệ tuyệt đối vẫn thấp: khoảng 7–10 khung nguy hiểm trên 100 khung đưa đi gán nhãn.
- Công cụ phù hợp để **bổ sung** cho Top-p̄, ví dụ khi người xem lại phát hiện một ca bị bỏ sót. Nó không thay được cách chọn chính.
- Đặc trưng v3 nghèo thông tin ở nhóm khó (bước 1, E11). Vì vậy embedding ảnh (CNN/CLIP) có thể tìm tốt hơn. Đó là hướng mở; hiện máy
  chưa cài CLIP.

## 4. Giới hạn
- Thăm dò, không đăng ký trước.
- Truy vấn là khung nguy hiểm **đã biết nhãn**. Trong thực tế truy vấn là ca bỏ sót do người phát hiện, nên phân bố có thể khác.
