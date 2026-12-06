# N3-07A · ABLATION STUDY

[So sánh tại cùng trạng thái](../experiments/v4/n3_studio/graph_ablation.csv): 934 ứng viên có embedding hợp lệ, dùng 12 cụm CNN và chữ ký tập luật KG kích hoạt từ cache đồng bộ thời gian. Mỗi nhánh chọn 48 khung/20 video. Ưu tiên cụm thị giác: 12 cụm, 20 chữ ký graph, 39 cặp. Ưu tiên KG: 12/26/42. Kết hợp: 12/21/42. Tăng coverage trên chính đại lượng ưu tiên không chứng minh tăng hiệu quả huấn luyện. Không chọn KG làm mặc định.

Ablation học: bỏ MI khỏi fusion tương ứng proxy 0,793; bỏ proxy còn MI 0,871; fusion 0,937; thêm bonus bối cảnh metadata còn 0,745. Bối cảnh metadata không phải KG. Không so trực tiếp kết quả subset 934 với mAP trên pool 3.742.

### Kết quả bổ sung trên cùng tập con
Sau khi thêm một lô 48 vào cùng 160 khung đầu và huấn luyện lại, mAP visual / graph / kết hợp lần lượt 0,9196 / 0,9229 / 0,9181. Tỷ lệ cặp gần trùng cosine ≥0,995 trong cả ba lô bằng 0. Một fold duy nhất: không chọn graph làm mặc định dựa trên chênh lệch 0,0033. Selector có bộ lọc cosine tùy chọn khi cung cấp embedding đủ và hợp lệ; không bật ngầm trên toàn bộ pool thiếu embedding.

Bootstrap mô tả ghép cặp theo 15 video đánh giá, cố định hai mô hình đã train: graph−visual +0,0033 mAP; CI 95% [−0,1014; +0,1111], 996/1.000 lượt đủ lớp. Không phải CI cho mọi seed, fold hoặc dataset mới. [Artifact](../experiments/v4/n3_studio/graph_uncertainty.json).

### Kiểm tra thành phần temporal
[Thí nghiệm thêm một lô](../experiments/v4/n3_studio/temporal_ablation.csv) cùng ensemble đầu: MI + nhóm static đạt 0,8600, MI + nhóm temporal 0,6604, MI + trung bình hai nhóm 0,7571. Nhóm temporal đo thay đổi lớp/confidence của cùng track, gia tốc box trong ảnh, biến mất từ vùng trong và track xuất hiện lại. Chỉ dùng hiện tại và quá khứ. Không diễn giải là lỗi detection đã xác minh. [Tương quan giữa các proxy](../experiments/v4/n3_studio/proxy_correlations.csv).
