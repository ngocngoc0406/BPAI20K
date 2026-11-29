# SafeDrive V4: Khoảng trống nghiên cứu cho đề tài N3-07A (chọn dữ liệu khó theo độ bất định của mô hình)

**Ngày:** 2026-11-29.

**Lưu ý về nguồn.** Các tài liệu dưới đây được trích từ kiến thức sẵn có, **chưa được truy xuất và đối chiếu lại** trong phiên
này. Chúng được đánh dấu †. Phải kiểm tra tên, năm và hội nghị trước khi trích dẫn trong báo cáo hay bài báo.

## 1. Câu hỏi của đề tài
Chọn dữ liệu cần gán nhãn theo độ bất định của mô hình có giúp mô hình dự báo va chạm tốt hơn chọn ngẫu nhiên, ở cùng ngân sách
gán nhãn, hay không? Nếu có thì trong điều kiện nào?

## 2. Những gì đã có trong nghiên cứu
| Hướng | Công trình† | Ý chính | Liên quan tới SafeDrive |
|---|---|---|---|
| Tổng quan học chủ động | Settles 2009 (khảo sát); Ren và cộng sự 2021 (khảo sát deep AL) | Bất định, bất đồng giữa các mô hình, giảm lỗi kỳ vọng, đa dạng | Khung chung |
| Bất định Bayes | Houlsby và cộng sự 2011 (BALD); Gal, Islam, Ghahramani, ICML 2017 | Chọn theo mutual information (epistemic) | Chiến lược `disagreement` của E5 gần với nhóm này |
| Đa dạng | Sener & Savarese, ICLR 2018 (core-set / k-center) | Chọn lô phủ không gian đặc trưng | Baseline S3 |
| Kết hợp bất định + đa dạng | Ash và cộng sự, ICLR 2020 (BADGE); Citovsky và cộng sự, NeurIPS 2021 (Cluster-Margin) | Đa dạng trên embedding có trọng số bất định | **DCUS thuộc họ này**, không phải ý tưởng mới |
| Ngân sách thấp / khởi đầu lạnh | Hacohen, Dekel, Weinshall, ICML 2022 (TypiClust, "Active learning on a budget") | Ở ngân sách thấp, mẫu điển hình / đa dạng tốt hơn mẫu bất định; ở ngân sách cao thì ngược lại | Khớp với **quan sát** E5 (hybrid chỉ vượt từ 280 video), nhưng E5 chưa kiểm định điều này |
| Random là baseline mạnh | Mittal và cộng sự 2019 ("Parting with illusions about deep active learning"); Munjal và cộng sự, CVPR 2022 | Nhiều phương pháp AL không hơn random khi đánh giá cẩn thận | **Khớp với kết quả E5** |
| Mất cân bằng lớp | Aggarwal và cộng sự, WACV 2020; Kothawade và cộng sự, NeurIPS 2021 (SIMILAR) | Chọn mẫu có xét lớp hiếm / cân bằng | Baseline S4 và ràng buộc cân bằng của DCUS |
| AL cho lái xe | Haussmann và cộng sự, IEEE IV 2020 (AL quy mô lớn cho phát hiện đối tượng); Elezi và cộng sự, CVPR 2022 | AL cho phát hiện đối tượng trong dữ liệu lái xe | Bài toán khác: phát hiện khung bao, không phải dự báo va chạm theo thời gian |
| Dự báo va chạm từ dashcam | DSA (Chan 2016), UString (Bao 2020), DSTA (Karim 2022), Nexar (Moura 2025) | Mô hình và bộ dữ liệu | Không có công trình nào trong số này nghiên cứu cách **chọn dữ liệu để gán nhãn** |

## 3. Khoảng trống (khả dĩ, cần tra cứu thêm để xác nhận)
1. **Chưa thấy** nghiên cứu AL có hệ thống cho **dự báo va chạm / near-miss từ dashcam**, nơi:
   - đơn vị gán nhãn là cả video, còn mô hình học trên cửa sổ thời gian;
   - nhãn cửa sổ được suy ra từ mốc thời gian sự kiện;
   - giao thức mẫu âm dày đặc làm việc chọn video có sự kiện **đồng thời** đổi tỉ lệ lớp và giảm số cửa sổ huấn luyện (audit E5 A.2:
     −28 % cửa sổ âm với uncertainty).

   Cơ chế này không có trong bài toán phân loại ảnh, nơi phần lớn tài liệu AL được đánh giá.
2. **Siêu dữ liệu điều kiện (ánh sáng / thời tiết / bối cảnh) làm thước đo độ phủ độc lập** với embedding dùng để chọn. Đa số
   nghiên cứu đo đa dạng bằng chính không gian đặc trưng dùng để chọn.
3. **Báo cáo kết quả âm có đăng ký trước** trên một bộ dữ liệu công khai (Nexar), theo giao thức đánh giá chuẩn của bộ dữ liệu.

**Không tuyên bố:**
- "đầu tiên";
- "phương pháp mới";
- DCUS tốt hơn BADGE / Cluster-Margin. Các phương pháp đó chưa được chạy trên Nexar ở đây.

Nếu tra cứu sau này tìm thấy công trình AL cho dự báo va chạm, mục 3.1 phải được sửa.

## 4. Đóng góp dự kiến (nếu E7 được chạy)
- **Thực nghiệm:**
  - so sánh đăng ký trước, 40 cặp (4 fold × 10 seed);
  - 5 baseline + DCUS + 5 ablation;
  - báo cáo cả kết quả không có ý nghĩa.
- **Phân tích cơ chế:** tách ảnh hưởng của đa dạng, cân bằng lớp, độ hiếm và bất định bằng ablation. Hiện các yếu tố này chỉ là
  giả thuyết hậu kiểm.
- **Thực tiễn cho sản phẩm:** quyết định thứ tự mặc định của hàng đợi gán nhãn trên trang 8, dựa trên bằng chứng.
- **Kết quả âm cũng có giá trị:** nếu DCUS không hơn random, đó là bằng chứng thêm cho nhóm nghiên cứu "random là baseline mạnh"
  trong một miền mới.

## 5. Khác biệt so với đề bài N3-07A
- **Đề bài nói "ảnh".** SafeDrive làm việc với video và cửa sổ thời gian.
  - E7 giữ đơn vị video để so sánh công bằng với E5.
  - E8 (đơn vị đoạn 1 s) gần với "ảnh" hơn, nhưng cần quy tắc oracle riêng và tính chi phí theo giây video phải xem.
- **Cần thống nhất với mentor:** "ảnh" có thể hiểu là khung hình hoặc đoạn ngắn. Ghi rõ điều này trong báo cáo đề tài.

## 6. Rủi ro khoa học
- Hiệu ứng thật có thể nhỏ hơn mức phát hiện được (≈ 0.009 AUC-mAP với 40 cặp).
- Kết quả trên Nexar (Mỹ) có thể không chuyển sang giao thông Việt Nam (nhiều xe máy).
- Mô phỏng với nhãn clip bỏ qua nhiễu và chi phí thật của người gán nhãn. Phase D (giao thức người thật) cần để đo chi phí.
