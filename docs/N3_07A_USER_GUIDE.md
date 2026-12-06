# N3-07A · USER GUIDE

Chạy từ thư mục gốc: `.\.venv\Scripts\streamlit.exe run safedrive_v4/app/Home.py --server.port 8502`. Trong nhóm N3-07A mở Studio chọn mẫu, chọn chiến lược và ngân sách, đặt khoảng cách/quota, nhấn Chạy lựa chọn. Kết quả ghi cả số thiếu. CSV có điểm chỉ giao điều phối viên. Nút chuẩn bị ảnh mù xuất ZIP ảnh không điểm và khóa JSON riêng; không gửi khóa cho annotator. Lô ảnh tùy chọn không phải bộ 200 clip K3.

Đối với K3, giao hai bản phiếu trắng và clip hoặc dùng Phiếu đánh giá mù trên hai phiên riêng. Tải phiếu và lịch sử trước khi đóng. Điều phối viên nhập hai phiếu ở Studio → Gói gán nhãn mù. Không dùng trang điều phối chung với người cần gán nhãn độc lập. Dashboard thí nghiệm đọc CSV từ pilot, không cần GPU.

Trong Studio, sau khi chọn lô, chọn ID rồi bấm xem box dự đoán. Hộp và ID track chỉ dành cho điều phối viên. Với dữ liệu box, xuất COCO từ CVAT, nhập hai tệp và danh sách ảnh đã được review đầy đủ trong tab QC; các cặp không khớp không được tự động tính là lỗi thật.
