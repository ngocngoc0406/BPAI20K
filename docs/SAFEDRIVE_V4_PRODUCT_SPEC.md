# SafeDrive AI V4: Đặc tả sản phẩm

## 1. Sản phẩm
**Một ứng dụng duy nhất:** trợ lý an toàn lái xe thông minh cho người lái xe cá nhân có camera hành trình.
- **Đầu vào:** camera, hoặc video dashcam đã ghi.
- **Chức năng:**
  - hiểu tình huống giao thông và ước lượng nguy cơ va chạm;
  - cho biết khi nào bằng chứng của nó yếu;
  - giải thích mọi cảnh báo bằng bằng chứng thật;
  - lưu lại các khoảnh khắc nguy hiểm để xem lại;
  - phân tích từng chuyến đi.

**Sản phẩm không phải là:**
- bộ điều khiển xe: không bao giờ phanh, đánh lái hay can thiệp;
- ADAS đã được chứng nhận, và không thể ngăn tai nạn;
- sản phẩm quản lý đội xe, và không có dashboard thứ hai.

Chạy: `streamlit run safedrive_v4/app/Home.py --server.port 8502 --server.address localhost` (chỉ localhost).

App v3 đóng băng (cổng 8501) là phiên bản trước, giữ nguyên cho chiến dịch thu thập dữ liệu. Nó không phải sản phẩm V4 thứ hai.

## 2. Màn hình
| # | Màn hình | Nội dung |
|---|---|---|
| 1 | Trợ lý lái xe trực tiếp | Camera (chỉ mở khi bấm Start) hoặc video demo. Video có khung và id theo vết; trạng thái rủi ro (5 trạng thái); FPS; độ trễ; chất lượng đầu vào; giải thích bằng chứng. Sự kiện được ghi kèm 5 s trước và 5 s sau |
| 2 | Phân tích video | Clip Nexar (nhận thức đã cache), hoặc file video / tải lên bất kỳ (nhận thức YOLO + ByteTrack đầy đủ). Dòng thời gian rủi ro, trạng thái và sự kiện |
| 3 | Đồ thị cảnh giao thông | Khung hình có khung bao. Đồ thị động tại mọi thời điểm (độ dày cạnh = độ tin cậy; di chuột: từ khi nào, belief, bất định, bằng chứng). Người tham gia giao thông đang tương tác với xe mình. "Tình hình có xấu đi không?" (xu hướng 3 s của bằng chứng rủi ro KG và bất định) |
| 4 | Giải thích rủi ro | Với mỗi cảnh báo: mức và lý do; tính toàn vẹn của vết; khung bằng chứng; người tham gia giao thông. Ba loại giải thích riêng biệt: mô hình (SHAP theo nhóm), bằng chứng (track đo được + khung hình bằng chứng của người đã phân xử), luật KG (đường suy luận kèm opinion). Cùng với đó là bất định, những gì hệ thống không xác định được, counterfactual khi được yêu cầu, và toàn bộ vết niêm phong |
| 5 | Bộ nhớ near-miss | Lọc theo loại và trạng thái. Clip có đoạn trước / sự kiện / sau; dòng thời gian rủi ro; lịch sử track. Xem xét (xác nhận / bác bỏ / đổi nhãn; collision cần bằng chứng viết); nhật ký xem xét; xuất JSON |
| 6 | Báo cáo chuyến đi | Số đếm: sự kiện, cần xem xét, near-miss đã xác nhận, báo động giả đã bác bỏ. Tỉ lệ thời gian theo trạng thái; yếu tố rủi ro thường gặp; dòng thời gian sự kiện; giới hạn; xuất PDF và JSON. **Không có điểm an toàn** |
| 7 | Chẩn đoán mô hình và hệ thống | Nguồn gốc và kiểm tra hash đóng băng; bảng benchmark held-out; kết luận giả thuyết; độ trễ theo chuyến; CPU / RAM / VRAM; trạng thái kho mã hoá; tỉ lệ trạng thái |
| 8 | Annotation Intelligence | Gán nhãn của người, có bằng chứng, bất định, nhiều người gán nhãn, phân xử và xuất (xem `SAFEDRIVE_V4_ANNOTATION_USER_GUIDE.md`) |

## 3. Trạng thái cảnh báo
| Trạng thái | Khi nào | Hiển thị |
|---|---|---|
| LOW | Rủi ro dưới ngưỡng MODERATE | 🟢 |
| MODERATE | p ≥ ngưỡng ở 20 FA/h (dev) trong 3 bước | 🟠 |
| HIGH | p ≥ ngưỡng ở 10 FA/h (dev) trong 3 bước | 🔴. Nếu nhận thức không đáng tin: 🔴 **độ tin cậy thấp (thận trọng)**. Rủi ro cao không bao giờ bị giấu |
| INSUFFICIENT_EVIDENCE | Không phải HIGH, và độ tin cậy nhận thức < 0.45, hoặc OOD, hoặc các thành viên mô hình bất đồng nhiều | ⚪ |
| DEGRADED_INPUT | Camera đứng hình / đen / cháy sáng / đóng băng / mờ | ⚫. Không diễn giải rủi ro; bộ đếm bắt đầu được đặt lại |

## 4. Sự kiện (Near-Miss Intelligence)
**Đề xuất tự động:**
- `potential_near_miss`: HIGH, không thận trọng, có bằng chứng rủi ro KG;
- `risk_event`: MODERATE, hoặc HIGH không có bằng chứng KG;
- `uncertain`: HIGH thận trọng.

**Loại do người gán:** collision (bắt buộc có bằng chứng viết), near_miss, risk_event, normal (báo động giả), uncertain. Mọi
lần xem xét đều được ghi log.

**Lưu trữ:** sự kiện và clip nằm **trong ổ phiên mã hoá** (VeraCrypt V:, cạnh `data/sessions`). Khi ổ chưa được mount, clip
không được ghi và việc tải lên bị từ chối.

## 5. Trung thực về dữ liệu
- **Loại dữ liệu.** Mỗi chuyến đi ghi lại loại dữ liệu. Chỉ `real_driving` (phiên chiến dịch có đồng thuận) mới được tính là lái
  xe thực tế; video Nexar và demo thì không bao giờ.
- **Chất lượng đo được.** Giới hạn đo được của mô hình được hiển thị trong app:
  - recall khoảng 12 % ở khoảng 9 FA/h;
  - dưới 5 % sự kiện được cảnh báo trước 2 s.
- **Điều chưa biết.** Mỗi cảnh báo đều liệt kê những gì hệ thống không xác định được.
