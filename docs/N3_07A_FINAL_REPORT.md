# N3-07A · FINAL REPORT

**Câu hỏi:** với ngân sách annotation hữu hạn, bất định có cung cấp thêm thông tin ngoài risk, và tăng độ phủ có cải thiện học? Đánh giá riêng phát hiện lỗi, diversity, utility, chi phí và khả năng vận hành. Khoảng trống ở đây là thiếu bằng chứng người thật liên kết các đại lượng đó, không phải thiếu công thức kết hợp.

[Kiến trúc và công thức](N3_07A_METHODOLOGY.md) · [Giao thức](N3_07A_EXPERIMENT_PROTOCOL.md) · [Kết quả](N3_07A_EXPERIMENT_RESULTS.md) · [Ablation](N3_07A_ABLATION_STUDY.md) · [Ví dụ thất bại](N3_07A_FAILURE_ANALYSIS.md).

Benchmark Nexar dev cho thấy chiến lược có thể tăng độ phủ mà không tăng mAP sự kiện. Pilot không đủ để chọn mô hình chung; E11 cho thấy lợi ích so random nhưng không chứng minh hơn risk. Phần sản phẩm cho phép lặp lại thí nghiệm và giao các mẫu có giải thích cho người đánh giá mà không đưa điểm vào phiếu mù. Đóng góp hiện tại là bằng chứng đối chứng và công cụ tái lập, không phải detector mới.

[Bối cảnh học thuật](N3_07A_RELATED_WORK.md) · [Chất lượng nhãn](N3_07A_QC_REPORT.md) · [Giới hạn và hướng tiếp theo](N3_07A_LIMITATIONS.md). Tiếp theo: thu hai phiếu độc lập, phân xử rồi đánh giá precision@K theo nhiệm vụ có GT; xác nhận trên nguồn độc lập theo protocol mới.

## Quyết định sau kiểm tra nhiều fold
Không chọn fusion làm thuật toán mặc định: trung bình bốn fold dev ở 256 khung là 0,563 so với 0,629 risk và 0,634 random. Giữ các nhánh trong Studio để so sánh; KG là tùy chọn giải thích/coverage. Bộ box tách rõ 200 ảnh sạch với 523 box dự đoán, sẵn sàng nhận GT thật.
