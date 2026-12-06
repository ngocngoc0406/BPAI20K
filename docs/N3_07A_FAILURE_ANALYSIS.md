# N3-07A · FAILURE ANALYSIS

Hai ví dụ từ tập dev, không dùng held-out. Quy tắc chọn minh họa: cực đại theo điểm chính rồi ưu tiên điểm phụ thấp khi bằng nhau; không đại diện cho tần suất.
- [01041@00345](../experiments/v4/n3_studio/high-risk-low-proxy.jpg): risk 0,520; proxy 0,551. Risk cao nhất không đồng nghĩa khó nhất.
- [01661@00365](../experiments/v4/n3_studio/high-proxy-low-risk.jpg): proxy 0,995; risk 0,000145. Tín hiệu thiếu ổn định có thể xảy ra dù mô hình không dự báo nguy hiểm.

Không gọi hai ảnh này là FP/FN khi thiếu box GT. Quota tăng số mẫu khó nhưng cũng giảm số mẫu nguy hiểm; đây là thay đổi thành phần batch quan sát được, không chứng minh mọi mẫu khó là không học được. Sai nhãn, vật ra khỏi khung, che khuất và năng lực model vẫn là các giả thuyết.
