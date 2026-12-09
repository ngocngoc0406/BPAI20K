# SafeDrive V4 — Báo cáo giai đoạn tăng hiệu suất (dev, không dùng held-out)

Kế hoạch và tiêu chí khai báo trước: `docs/SAFEDRIVE_V4_PERF_PLAN.md`. Mọi số liệu là OOF trên 1.276 video dev, theo 5 fold của nghiên cứu V3 và định nghĩa metric của V3 (k = 3, ngưỡng thấp nhất có FA/h ≤ 5/10/20). So sánh dùng bootstrap ghép cặp theo video. V3 core (`src/`) không bị sửa.

## 1. Tối ưu mô hình trên bộ đặc trưng cũ (Giai đoạn 1)

| Nhánh | S | Recall@10 | EDR@2 s@10 | ΔS so với V3 (95 % CI) |
|---|---|---|---|---|
| V3 (tái lập, khớp tuyệt đối) | 0,160 | 0,166 | 0,036 | — |
| XGBoost mặc định / chỉnh | 0,131 / 0,142 | 0,127 / 0,141 | 0,025 / 0,027 | −0,029 / −0,019 |
| CatBoost mặc định / chỉnh | 0,145 / 0,155 | 0,166 / 0,154 | 0,036 / 0,020 | −0,015 / −0,005 |
| + rel_h / + ego_h / + cả hai | 0,164 / 0,144 / 0,157 | | | +0,004 / −0,016 / −0,003 |
| Bỏ diff / motion / rel | 0,155 / 0,135 / **0,097** | | | bỏ rel: −0,063 [−0,082; −0,022] |
| Giữ 50 % / 25 % đặc trưng quan trọng nhất | 0,145 / 0,123 | | | top 25 %: −0,038 [−0,052; −0,003] |
| Optuna lồng chéo (25 lần thử × 3 fold trong × 5 fold ngoài) | **0,122** | 0,122 | 0,019 | **−0,038 [−0,056; +0,002]**, P(tốt hơn) 3 % |
| Ensemble trung bình đều (V3, Optuna, XGB, Cat, lgbm_ms, TCN, V3-y11m; khai báo trước) | 0,173 | 0,183 | 0,028 | +0,013 [−0,001; +0,051], 97 % |
| Stacking (hồi quy logistic, lồng chéo) | 0,175 | 0,182 | 0,030 | +0,014 [−0,011; +0,061], 92 % |
| Ensemble Caruana (chọn tham lam, lồng chéo) | 0,170 | 0,174 | 0,027 | +0,010 [−0,017; +0,046] |
| Chọn lồng chéo trên tất cả 25 ứng viên | 0,148 | | | −0,012 [−0,034; +0,026] |

Optuna cải thiện S trên fold trong (trial 0 = V3 → tốt nhất: 0,145→0,175; 0,134→0,157; 0,158→0,194; 0,152→0,166; 0,132→0,138), nhưng tham số chọn ra lại **kém hơn V3 trên fold ngoài**. Đây là overfit vào một mục tiêu quá nhiễu (S chỉ dựa trên khoảng 65 cảnh báo sai ở 10 FA/h), và đúng là loại thiên lệch mà thiết kế lồng chéo được dựng ra để phát hiện. Ensemble cho mức tăng nhỏ (+0,01) nhưng khoảng tin cậy chứa 0, trong khi chi phí suy luận tăng lên nhiều lần.

Kết luận: đổi thuật toán, tinh chỉnh siêu tham số, chọn lại đặc trưng hay ensemble trên bộ đặc trưng cũ đều không vượt được V3 một cách đáng tin. Nhóm rel là nhóm quan trọng nhất. Nhiễu do seed của S lên tới khoảng ±0,013 (V3 ensemble 5 seed cho S = 0,147).

## 2. Phân tích lỗi của V3

Xem mục 7 trong tài liệu kế hoạch: 57 % video dương bị bỏ sót vì điểm thấp; 42 % đỉnh điểm xuất hiện trong 0,5 s cuối trước va chạm; chỉ 27 % sự kiện có mốc cảnh báo được gán nhãn sớm ≥ 2 s (đây là trần của EDR@2 s).

## 3. Thông tin đầu vào mới (Giai đoạn 2)

Nguồn mới:
- **rel2:** khớp quỹ đạo nhiều điểm có bù homography; TTC từ tốc độ giãn kích thước; dự báo cắt vào làn; lệch hướng so với hướng xuyên tâm; độ tin cậy tracking.
- **depth:** Depth Anything V2 Small, độ sâu tương đối, không phải mét.
- **dino:** DINOv2 Small (CLS, vùng phương tiện, vùng làn trước mặt), PCA học trong fold.
- **mb:** MobileNetV3.
- **flow:** optical flow dư sau khi bù chuyển động camera.

### 3.1 rel2 trên toàn bộ dev

| Nhánh | S | Recall@10 | EDR@2 s | mAP | ΔS (95 % CI), P(tốt hơn) |
|---|---|---|---|---|---|
| V3, 1 seed | 0,160 | 0,166 | 0,036 | 0,607 | — |
| V3 + rel2 early, 1 seed | 0,177 | 0,180 | 0,031 | 0,621 | +0,016 [−0,007; +0,054], 92 % |
| V3 + rel2 late / residual | 0,176 / 0,174 | 0,152 / 0,154 | 0,024 | 0,610 / 0,618 | +0,015 / +0,014 |
| V3, 5 seed | 0,147 | 0,150 | 0,027 | 0,617 | — |
| V3 + rel2 early, 5 seed | 0,179 | 0,177 | 0,038 | 0,629 | +0,031 [−0,003; +0,062], 96 % |

### 3.2 Pilot 400 video (chọn hướng)

Bảng pilot và lý do loại optical flow: xem Giai đoạn 2 trong tài liệu kế hoạch.

### 3.3 Toàn bộ dev (1.276 video), ensemble 5 seed cho mọi nhánh

| Nhánh | S | Recall@10 | EDR@2 s | Window mAP | ΔS so với V3 cùng 5 seed (95 % CI), P(tốt hơn) |
|---|---|---|---|---|---|
| V3, 5 seed | 0,147 | 0,150 | 0,027 | 0,617 | — |
| Đối chứng: V3 + V3 khác seed (late fusion) | 0,157 | 0,176 | 0,030 | 0,617 | +0,010 [−0,014; +0,027], 70 % |
| **rel2, early** | **0,179** | **0,177** | **0,038** | 0,629 | +0,031 [−0,003; +0,062], 96 % |
| rel2, late | 0,176 | 0,168 | 0,027 | 0,615 | +0,029 [−0,016; +0,050] |
| depth, early / late | 0,174 / 0,175 | 0,157 / 0,172 | 0,020 / 0,019 | 0,623 / 0,617 | +0,026 / +0,028 |
| dino, early / late | 0,171 / 0,160 | 0,177 / 0,147 | 0,036 / 0,019 | **0,653 / 0,657** | +0,024 / +0,013 |
| mb, early / late | 0,141 / 0,129 | 0,133 / 0,105 | 0,027 / 0,016 | 0,618 / 0,613 | −0,006 / −0,018 → loại |
| **all (rel2 + depth + dino + mb), early** *(khai báo trước)* | 0,176 | 0,158 | 0,031 | 0,648 | +0,028 [−0,009; +0,073], 93 % |
| **all, late** *(khai báo trước)* | **0,181** | 0,171 | 0,025 | **0,654** | +0,033 [−0,006; +0,069], 94 % |

Đọc kết quả:
- **Có thông tin mới thật.** DINOv2 nâng window mAP từ 0,617 lên 0,653–0,657 (+0,036 đến +0,040), gấp nhiều lần nhánh đối chứng (−0,001). rel2 và độ sâu cũng tăng S khoảng +0,026 đến +0,031, cao hơn đối chứng (+0,010).
- **Nhưng phần cải thiện chưa chuyển trọn sang cảnh báo dạng luồng.** S tốt nhất là 0,181 (all, late fusion). Không nhánh nào có khoảng tin cậy loại trừ 0, và EDR@2 s của các tổ hợp hình ảnh còn giảm. Mục tiêu S ≥ 0,200 chưa đạt.
- **Theo tiêu chí khai báo trước: không tích hợp, V3 giữ nguyên, không đề xuất mở held-out.**
- **Ứng viên tốt nhất để theo tiếp là rel2 early fusion.** Đây là nhánh duy nhất tăng đồng thời S (+0,031), Recall@10 (+0,027) và EDR@2 s (+0,011), lại không cần GPU vì chỉ tính từ track và homography đã có. Cần thêm dữ liệu để khẳng định.

Chi phí realtime (RTX 3050, fp16, 5 Hz): Depth Anything V2 S + DINOv2 S + MobileNet + giải mã khoảng 36 ms/khung (đo trong lúc trích xuất), tức khoảng 18 % GPU ở 5 Hz, cộng thêm YOLO. rel2 tốn khoảng 9 ms/khung trên CPU (Python, chưa tối ưu).

## 4. Kết luận và đề xuất

1. **Tối ưu mô hình trên đặc trưng cũ đã cạn.** Optuna thậm chí làm kết quả kém đi do overfit vào một mục tiêu nhiễu. Ensemble chỉ tăng khoảng +0,01 với chi phí ×7.
2. **Thông tin mới (rel2, độ sâu, DINOv2) có giá trị thật nhưng còn nhỏ:** S tăng từ 0,147–0,160 lên 0,176–0,181, khoảng +10–20 % tương đối, chưa đạt ngưỡng thống kê.
3. **Giới hạn nằm ở dữ liệu và nhãn, không ở mô hình:**
   - *Phép đo S quá nhiễu.* Ngưỡng 10 FA/h trên 6,5 giờ video âm chỉ tương ứng khoảng 65 cảnh báo sai, nên một vài video đã làm S lệch ±0,013 khi chỉ đổi seed. Muốn khoảng tin cậy hẹp đi một nửa cần khoảng **gấp 4 lần giờ lái xe bình thường** (khoảng 25 giờ video âm, tức 2.500–3.000 clip 30–40 s).
   - *Trần do nhãn.* Mốc "có thể cảnh báo" chỉ sớm hơn va chạm trung vị 1,4 s, và chỉ 27 % sự kiện có mốc này ≥ 2 s. Vì vậy EDR@2 s 10–15 % gần với giới hạn của bộ nhãn hiện tại.
   - *57 % sự kiện không có tín hiệu trước va chạm* với đặc trưng hiện có (điểm ngang lái xe bình thường), dù bộ phát hiện vẫn thấy xe (chỉ 5 % không thấy).
4. **Đề xuất dữ liệu và nhãn bổ sung, theo thứ tự ưu tiên:**
   1. **Thêm video âm**, khoảng 20 giờ dashcam lái bình thường, cùng phân bố camera và bối cảnh. Đây là cách rẻ nhất để làm phép đo đáng tin và để mô hình học được các tình huống dễ gây cảnh báo sai.
   2. **Gán lại mốc "tín hiệu nguy hiểm đầu tiên"** cho khoảng 300 video dương. Tiêu chí: thời điểm đầu tiên một người lái chú ý có thể nhận ra nguy cơ, như xe bắt đầu chuyển làn, đèn phanh, người bước xuống đường. Dùng 2 người gán nhãn độc lập để đo độ đồng thuận. Việc này cho mục tiêu học sớm hơn và cho biết EDR@2 s có thể đạt tới đâu.
   3. **Nhãn loại tình huống** (cắt ngang, xe trước phanh gấp, rẽ cắt mặt, người đi bộ, xe máy…) cho video dương, để tách phân tích lỗi và huấn luyện theo từng kiểu nguy cơ.
   4. **Tốc độ xe chủ (GPS/OBD)**, nếu nguồn dữ liệu có. Đây là thông tin camera đơn không suy ra được và quyết định TTC thật.
5. **Bước kỹ thuật tiếp theo khi có dữ liệu mới:** khoá trước cấu hình "V3 + rel2 (early, ensemble 5 seed)" làm ứng viên duy nhất, rồi đánh giá xác nhận trên phần dữ liệu mới. Chỉ khi đạt tiêu chí mới cân nhắc held-out.
