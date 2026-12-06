# N3-07A · ANNOTATION GUIDELINE

Hai người nhận cùng bộ clip và phiếu trống, làm độc lập, không xem bảng xếp hạng, khóa hay câu trả lời của nhau. Chấm khung viền đỏ với ngữ cảnh clip theo [thang K3](N3_07A_BUOC5_KIEM_CHUNG_NGUOI_THAT.md). Không biết thì ghi lý do và chuyển reviewer thay vì đoán. Khi chưa đủ trường, giữ bản nháp, không đưa vào agreement.

Độ khó cảnh: vật nhỏ theo diện tích ảnh, che khuất khi vật bị vật khác chặn, thiếu sáng khi mất chi tiết, nhòe chuyển động khi có vệt, đông khi nhiều tác nhân tương tác. Cảnh hiếm phải nêu tình huống và tập tham chiếu. Không gọi vật nhỏ là vật xa nếu thiếu căn cứ.

Đánh giá detector là lượt riêng, sau khi khóa nhận xét cảnh: so box dự đoán với đối tượng nhìn thấy và lớp GT do người xác nhận. FP = box không có vật khớp; FN = vật cần gán nhãn không có box; localization = đúng vật nhưng sai vùng; classification = đúng vật nhưng sai lớp; tracking = ID đổi/đứt khi cùng vật vẫn quan sát được. Unknown khi không đủ bằng chứng. Không coi vật rời khỏi ảnh là FN. Lưu box, timestamp, phiên bản dự đoán, lý do và quyết định reviewer; K3 ordinal không thay cho dữ liệu box.

### Công cụ và dữ liệu mới cho box GT
`python -m scripts.n3_k3_predictions` dựng 200 ảnh đích sạch trong `data/n3_k3/box_review/blind_images` và 523 box **dự đoán** trong `coordinator/predictions.json`; chỉ cấp ảnh cho người vẽ box, không cấp dự đoán. Trong CVAT đặt nhãn Pedestrian, Bicycle, Car, Motorcycle, Bus, Truck và xuất COCO theo tên lớp; hai người hoàn tất cả ảnh không có vật và reviewer xác nhận inventory. Có thể so hai annotation hoặc GT với predictions qua Studio. Kho local không commit hình.
