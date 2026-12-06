# SafeDrive AI V4 – Trình bày tiến độ (ngắn gọn)

*Cập nhật 2026-12-03 · bản chốt v4.0-final, đã đẩy lên GitHub*

## 1. Dự án là gì
- **Bài toán:** dự đoán sớm nguy cơ va chạm từ video dashcam.
- **Yêu cầu thêm:** có giải thích và biết báo khi đầu vào kém tin cậy.
- **Dữ liệu:** 1.500 video Nexar, chia 1.276 dev và 224 held-out. Held-out chỉ dùng để chấm điểm cuối, không dùng để phát triển.
- **Chạy hoàn toàn trên máy (localhost):** laptop RTX 3050 4 GB.

## 2. Hệ thống gồm những gì
```
Camera / video → YOLO + tracking → đặc trưng chuyển động (10 Hz)
   → Mô hình v3 đóng băng (LightGBM ×5) → xác suất rủi ro
   → Đồ thị cảnh + đồ thị tri thức (10 luật) → giải thích "vì sao"
   → Chính sách cảnh báo: THẤP / VỪA / CAO / ĐẦU VÀO KÉM
   → Lưu sự kiện (mã hoá) → người xem lại xác nhận / bác bỏ
```
- **Vai trò của V4:** giải thích cho bộ dự đoán v3, không thay thế nó. Lý do: thử nghiệm cho thấy các biến thể V4 không dự đoán tốt hơn.
- **Web app tiếng Việt, gồm 8 trang:**
  - Live (khoảng 27 khung/giây);
  - phân tích video;
  - bộ nhớ suýt va chạm;
  - báo cáo chuyến đi;
  - chẩn đoán;
  - gán nhãn (2 vai trò).

## 3. Kết quả (đo trên held-out, báo trung thực)
| Cấu hình | mAP | ROC-AUC | Recall @ ~9 báo động giả/giờ |
|---|---|---|---|
| **v3 (đang dùng)** | **0.620** | **0.816** | **11.6 %** |
| v3 + đồ thị cảnh + KG (V4 đầy đủ) | 0.597 | 0.813 | 8.0 % |
| Chỉ đồ thị cảnh + KG | 0.436 | 0.701 | 1.8 % |

- **Kết luận:** thêm đồ thị không làm dự đoán tốt hơn, nên V4 dùng đồ thị để **giải thích**.
- **Độ đầy đủ của giải thích:** khoảng 47 % cảnh báo có chuỗi suy luận từ đồ thị tri thức.
- **Thí nghiệm E10 (chọn dữ liệu để gán nhãn, đăng ký trước):**
  - Chọn theo độ bất định tốt hơn chọn ngẫu nhiên: +0.055 AUC-mAP, có ý nghĩa thống kê.
  - So với chọn theo xác suất cao: không có khác biệt.
- **Chất lượng mã:** 683 test pass ở lần chạy đầy đủ gần nhất.
- **Điểm yếu chính:** phần lớn tình huống nguy hiểm vẫn bị bỏ sót, và dưới 5 % được báo trước 2 giây.

## 4. Demo
- **Video:** `reports/demo_v4_tong_hop.mp4` (khoảng 2 phút, phát chậm 0.5x), gồm 3 ca:
  - báo sớm 4 giây (00071);
  - bỏ sót (00947);
  - lái bình thường (01815).
- **Web:** `streamlit run safedrive_v4/app/Home.py --server.port 8502`, rồi mở `http://localhost:8502`.

## 5. Đang vướng
1. **Chưa có dữ liệu lái xe thực tế (0 giờ).** Bộ công cụ thu dữ liệu đã sẵn sàng (đồng thuận, mã hoá, sao lưu, che biển số), nhưng chưa có buổi chạy xe nào.
2. **Khả năng phát hiện của mô hình còn thấp.** Gốc lỗi nằm ở phía detector/tracker: khoảng 85 % khoảng trống theo dõi đến từ phía detector.
3. **Hình học chỉ dựa trên ảnh.** Chưa có làn đường, đèn tín hiệu hay khoảng cách thật.

## 6. Bước tiếp theo và câu hỏi cho mentor
- **Kế hoạch:**
  - thu ≥ 10 giờ lái thật để đánh giá ngoài phòng thí nghiệm;
  - cải thiện detector cho vật thể nhỏ và ở xa;
  - viết bài báo.
- **Câu hỏi cho mentor:**
  1. Nên ưu tiên **thu dữ liệu thật** hay **cải thiện mô hình** trên Nexar trước?
  2. Kết quả "không tốt hơn baseline" có đủ để viết bài không? Nếu đủ thì nên nộp hội nghị hoặc tạp chí nào?
  3. Mức recall khoảng 12 % ở 9 báo động giả mỗi giờ có chấp nhận được cho bản demo không, hay cần đặt mục tiêu tối thiểu?
