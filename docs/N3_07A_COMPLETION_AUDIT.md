# N3-07A · COMPLETION AUDIT

## Kiểm kê
- E5 chọn video; E9/E10/E11 chọn khung hình. Không gộp các ước lượng.
- E9: 40 đơn vị, đã ghi nhận sửa bootstrap phụ. E10: protocol v7. E11: 20 đơn vị. Không chạy lại protocol khóa.
- Pool pilot: 3.742 ứng viên từ 83 video khác fold đánh giá; so khớp đặc trưng với bộ tạo cũ trước khi huấn luyện. Cache thị giác không đồng nhất: chỉ 934 embedding đủ chiều và hữu hạn cho so sánh này.
- K3: có đủ 200 clip, phiếu trắng và khóa điều phối riêng. Chưa nhận hai phiếu người. Bộ này phân tầng 100:100; không đại diện cho tỉ lệ lỗi tự nhiên.
- Lỗi QC phát hiện: mã trùng từng bị ghi đè; hai giá trị thiếu từng có thể tính là đồng thuận. Đã sửa ở K3.
- Tái sử dụng: FrameStudy, oracle fork, FrameEnsemble, EvalSet, cache SG/KG, trang Annotation Intelligence. Bước 6 tăng sáng không phải đóng góp chọn mẫu; không phát triển thêm detector.
- Các file E11, n3_ext và K3 được commit cùng đợt 06/12/2026 (dữ liệu trong `data/` không đưa lên GitHub). Chưa xác minh workflow người thật, độ ổn định liên fold hoặc sử dụng ngoài Nexar.
