# N3-07A · QC REPORT

HUMAN_VALIDATION_PENDING. Kiểm tra vật lý: 200 clip. Phiếu K3 yêu cầu difficulty, lighting, small_objects, occlusion, motion_blur. Parser từ chối mã lặp, giá trị ngoài schema, phiếu dở dang; phân tích từ chối mã đã trả lời ngoài khóa. Cần ít nhất 20 nhiệm vụ có đủ hai đánh giá để chạy mô tả; không tự tạo cặp trả lời.

Báo cáo kappa có trọng số cho difficulty; exact agreement cho từng thuộc tính; tỷ lệ bất đồng = 1 − agreement. Nếu nhãn hằng số, kappa không xác định. Thời gian giao diện là thời gian trôi qua kể cả tạm dừng, không phải thời gian lao động đã xác minh. Phiếu có revision và lịch sử riêng. Mẫu 100:100 chỉ báo cáo theo tầng hoặc áp trọng số theo kích thước tầng thật; không suy rộng tỷ lệ lỗi thô. Chưa có IoU detector, annotation cost hoặc rework thực tế.

Có thể nhập hai tệp COCO do CVAT xuất: khớp box một-một theo IoU ≥0,5 rồi so lớp. Chỉ tính trên tên ảnh reviewer xác nhận đã rà đầy đủ. Không có ảnh trong manifest không phải ảnh âm. Hai box lệch mạnh có thể thành cặp unmatched; cần người phân biệt lỗi định vị với FP/FN. Không hỗ trợ crowd/ignore trong QC này. Fixture kiểm tra ảnh âm đã xác nhận và box trùng khít; chưa có số IoU thật.

### Phân xử
Sau khi nhập hai phiếu mù, reviewer xử lý từng thuộc tính bất đồng trên clip. Export JSON chỉ đánh dấu accepted khi mọi trường thống nhất hoặc đã phân xử; tách pending và missing_two_reviews. Có hash hai nguồn và bí danh reviewer. Đây là nhãn cảnh, không đưa vào classifier sự kiện. Với COCO, công cụ làm QC hình học; reviewer quyết định nguyên nhân ở cặp không khớp.
