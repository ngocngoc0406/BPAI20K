# N3-07A, bước 1: "Ảnh khó" là gì, và chọn mẫu chủ động có chạm tới chúng không?

**Ngày:** 2026-12-03.

**Loại:** phân tích **thăm dò**, mô tả, không đăng ký trước, không phải bằng chứng xác nhận.

**Dữ liệu và ràng buộc:**
- Chỉ video **dev** (FrameStudy, held-out không nạp).
- Kết quả E10 chỉ được **đọc**, không sửa.
- Không huấn luyện mô hình mới.

**Mã và kết quả:**
- `safedrive_v4/n3_ext/hard_groups.py`: đại lượng thay thế K2, không dùng nhãn.
- `scripts/n3_step1_hard_analysis.py`: script phân tích.
- `experiments/v4/n3_step1/summary.json`: kết quả.

## 1. Cách làm
**Nhóm khó K2.** Mỗi khung dev (2 Hz, t ≥ 1 s, 99.584 khung) được gắn các nhóm khó K2 theo bảng phân loại `SAFEDRIVE_V4_HARD_IMAGE_TAXONOMY.md`:
- Nguồn: kênh chuyển động của cache và siêu dữ liệu clip.
- Ngưỡng là phân vị trên toàn bộ khung dev, không dùng nhãn.
- Một khung có thể thuộc nhiều nhóm.

| Nhóm | Định nghĩa |
|---|---|
| Đêm / chạng vạng | `light_conditions` ∈ {Dark, Twilight} |
| Mưa / tuyết | `weather` ∈ {Rain, Snow, Fog} |
| Đông xe | số đối tượng ≥ phân vị 75 |
| Vật nhỏ / ở xa | có đối tượng và diện tích khung bao lớn nhất ≤ phân vị 25 |
| Detector không chắc | có đối tượng và độ tin cậy phát hiện trung bình ≤ phân vị 25 |
| Tracking chập chờn | track mới + track mất ≥ phân vị 90 |
| Cắt ngang | vận tốc ngang về phía làn xe mình ≥ phân vị 90 |
| Hai vật lao vào nhau | tốc độ khép lại của cặp đối tượng ≥ phân vị 90 |
| Không thấy vật nào | 0 đối tượng |
| Có xe hai bánh | có xe máy / xe đạp. Chỉ 0,3 % khung nên không phân tích |

**Hai câu hỏi phân tích**, trên đủ 40 đơn vị của E10:
- **A:** thành phần nhóm khó trong tập đã gán nhãn của từng nhánh.
- **B:** trên cửa sổ đánh giá của fold (dev), mô hình cuối (3.200 khung) của từng nhánh làm tốt tới đâu trong từng nhóm. Hai chỉ số:
  - ROC-AUC trong nhóm;
  - recall ở ngưỡng chung của fold, đặt sao cho tỉ lệ báo động giả là 10 %.

## 2. Kết quả A: chọn chủ động lấy gì vào tập gán nhãn (tỉ lệ khung, trung bình 40 đơn vị)
| Nhóm | Tập ứng viên | Khung nguy hiểm trong tập ứng viên | Random @3200 | Top-p̄ @3200 | U-H @3200 |
|---|---|---|---|---|---|
| Vật nhỏ / ở xa | 25,8 % | 8,6 % | 25,8 % | 10,4 % | 10,4 % |
| Detector không chắc | 22,7 % | 14,5 % | 22,4 % | 16,6 % | 16,5 % |
| Không thấy vật nào | 18,6 % | 7,7 % | 18,5 % | 5,8 % | 5,3 % |
| Đông xe | 21,9 % | 26,9 % | 21,5 % | 26,4 % | 26,7 % |
| Cắt ngang | 9,0 % | 12,5 % | 9,0 % | 15,1 % | 15,5 % |
| Hai vật lao vào nhau | 8,7 % | 11,7 % | 8,8 % | 13,1 % | 13,3 % |
| Tracking chập chờn | 12,6 % | 16,7 % | 12,4 % | 17,3 % | 17,3 % |
| Đêm / chạng vạng | 9,7 % | 8,1 % | 9,8 % | 7,6 % | 7,6 % |
| Mưa / tuyết | 3,6 % | 7,7 % | 3,6 % | 5,0 % | 5,0 % |

**Tỉ lệ khung nguy hiểm trong tập đã gán nhãn:**
- Random: 5,1 %.
- Top-p̄: 21,2 %.
- U-H: 21,2 %.

## 3. Kết quả B: mô hình cuối còn yếu ở đâu (trung bình 39–40 đơn vị)
| Nhóm | ROC-AUC Random | ROC-AUC Top-p̄ | ROC-AUC U-H | Recall Random | Recall Top-p̄ | Recall U-H |
|---|---|---|---|---|---|---|
| **Tất cả** | 0,795 | 0,805 | 0,803 | 45,2 % | 48,6 % | 49,4 % |
| **Vật nhỏ / ở xa** | 0,709 | 0,698 | 0,696 | **12,5 %** | **12,0 %** | **13,5 %** |
| **Không thấy vật nào** | 0,762 | 0,763 | 0,767 | **17,1 %** | **17,8 %** | **16,9 %** |
| **Detector không chắc** | 0,773 | 0,770 | 0,774 | 34,3 % | 37,0 % | 37,8 % |
| Mưa / tuyết | 0,756 | 0,732 | 0,746 | 45,4 % | 47,9 % | 48,8 % |
| Đêm / chạng vạng | 0,801 | 0,790 | 0,782 | 42,3 % | 43,8 % | 44,7 % |
| Tracking chập chờn | 0,755 | 0,767 | 0,766 | 51,5 % | 56,4 % | 57,1 % |
| Đông xe | 0,783 | 0,800 | 0,797 | 51,8 % | 59,6 % | 60,1 % |
| Hai vật lao vào nhau | 0,752 | 0,775 | 0,771 | 51,5 % | 54,0 % | 55,4 % |
| Cắt ngang | 0,819 | 0,840 | 0,840 | 59,4 % | 59,4 % | 59,9 % |

Recall ở đây là recall ở ngưỡng báo động giả 10 % của cả fold.

**Cỡ mẫu.** Mỗi fold trung bình có:

| Nhóm | Cửa sổ dương | Cửa sổ âm |
|---|---|---|
| Vật nhỏ / ở xa | 44 | 97 |
| Không thấy vật nào | 25 | 84 |
| Mưa / tuyết | 32 | 11 |

Nhóm "mưa / tuyết" có rất ít cửa sổ âm, nên số liệu của nhóm này không ổn định.

## 4. Đọc kết quả
1. **Chọn chủ động lấy về nhiều khung nguy hiểm hơn**, tăng từ 5 % lên 21 %. Những khung thêm vào chủ yếu thuộc các nhóm có tín hiệu
   chuyển động rõ: cắt ngang, hai vật lao vào nhau, đông xe, tracking chập chờn. Ở chính các nhóm này, recall tăng nhiều nhất so với
   Random, ví dụ đông xe +8 điểm phần trăm.
2. **Ảnh khó về nhận thức bị bỏ rơi:**
   - Cả Top-p̄ lẫn U-H đều **né** nhóm vật nhỏ / ở xa (10 % so với 26 % trong tập ứng viên) và nhóm không thấy vật nào (5–6 % so
     với 19 %).
   - Đây cũng là các nhóm mô hình yếu nhất: recall chỉ khoảng 12–18 %, so với khoảng 49 % trên toàn bộ.
   - Chọn chủ động **không** cải thiện các nhóm này so với Random.
3. **U-H và Top-p̄ cho kết quả như nhau ở mọi nhóm.** Điều này khớp với chẩn đoán trước E10: với bài toán nhị phân, U-H gần như cùng
   thứ tự với p̄.
4. **Giải thích khả dĩ, chưa kiểm chứng:**
   - Ở nhóm vật nhỏ / ở xa và nhóm không thấy vật nào, đặc trưng đầu vào gần như không có thông tin, vì detector không thấy hoặc thấy
     quá nhỏ. Khớp với P6: khoảng 85 % khoảng trống theo dõi đến từ phía detector.
   - Nếu đúng như vậy thì **gán nhãn thêm không cứu được**: phải cải thiện nhận thức trước.
   - Bước 2 (E11) kiểm tra trực tiếp câu hỏi "gán nhãn thêm ảnh khó có giúp không".

## 5. Giới hạn
- K2 chỉ là đại lượng thay thế, chưa được người xác nhận (K3, xem bước 5).
- Nhóm đêm và mưa lấy theo siêu dữ liệu **của cả clip**.
- Đây là phân tích hậu kiểm trên kết quả đã biết, nên chỉ dùng để **sinh giả thuyết** cho E11.
