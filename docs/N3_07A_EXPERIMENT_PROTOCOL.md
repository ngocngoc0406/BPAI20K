# Giao thức pilot N3 Studio (exploratory, không dùng để xác nhận)

Dùng tối đa 100 video dev theo hàm băm cố định của FrameStudy. Fold đánh giá 1, pool S loại unknown. Khởi tạo 160 khung random, sau đó chọn 48 khung mỗi vòng, 2 vòng. Seed 71. Cùng tập đầu, ensemble 3 thành viên và cùng đánh giá Nexar cho mọi nhánh. Giới hạn mỗi video 5 khung tổng cộng, cách nhau ít nhất 1 s kể cả tập khởi tạo. Không nới khi thiếu mẫu. Đối chiếu random, risk, MI, proxy lỗi, kết hợp MI/proxy và thêm ưu tiên ngữ cảnh chưa thấy. Báo cáo cả thiếu ngân sách, số video, chữ ký ngữ cảnh và mAP theo vòng. Chi phí là proxy 1 + số object dự đoán; không phải phút người. Không tối ưu trọng số trên fold đánh giá.

Đây không phải đánh giá detection, kiểm định KG hoặc xác nhận lỗi thật. Không mở lock box. Thí nghiệm xác nhận mới cần dữ liệu và endpoint độc lập.
