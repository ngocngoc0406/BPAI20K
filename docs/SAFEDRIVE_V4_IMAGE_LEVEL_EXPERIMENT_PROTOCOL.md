# SafeDrive V4: Giao thức thí nghiệm ở mức ảnh (E9, N3-07A)

> **Cập nhật 2026-11-29:** protocol đã được khoá trong `SAFEDRIVE_V4_N3_07A_PROTOCOL_LOCK.md`; khi có khác biệt, bản khoá có hiệu lực (ánh xạ khung `ceil`, giới hạn tích luỹ 8, giai đoạn 0 chỉ trên fold 0 có chia đôi, bootstrap hai tầng). Trạng thái thí nghiệm: xem `SAFEDRIVE_V4_N3_07A_FRAME_SAMPLER_REPORT.md` §6.

**Ngày:** 2026-11-29.
**Trạng thái:** đăng ký trước; **NOT READY TO RUN**. Mã chưa viết; hướng R cần người gán nhãn.
**Bản máy đọc được:** `experiments/v4/n3_07a_image_selection_design.json`.

## 1. Câu hỏi và giả thuyết
- **Câu hỏi chính:** ở cùng ngân sách gán nhãn (số khung), chọn khung theo độ bất định có cho mô hình rủi ro tốt hơn chọn ngẫu
  nhiên không?
- **Giả thuyết chính:**
  - **Q1:** AUC-mAP(I2 Uncertainty-only) > AUC-mAP(I1 Random).
  - **Q2:** AUC-mAP(I6 U+D+R) > AUC-mAP(I1 Random).
- **Giả thuyết phụ (thăm dò):**
  - **Q3:** I5 / I6 > I2 (đa dạng có thêm giá trị).
  - **Q4:** chọn theo bất định tìm được nhiều khung risk hơn ở cùng ngân sách.

Không giả định chiều của kết quả. Nhắc lại: E5 ở mức video cho thấy uncertainty **không** tốt hơn random. Ở mức khung, mất cân
bằng 1 : 22 có thể cho kết quả khác, nhưng đó chỉ là lý do để kiểm định, không phải dự đoán.

## 2. Dữ liệu
- **Chỉ dev Nexar** (1.276 video). Held-out không bao giờ được đọc.
- **Fold:** 5 fold theo video (seed 13, như v3). Khung của một video không bao giờ nằm ở hai phía tập ứng viên / tập đánh giá.
- **Fold 0** (đã dùng làm tập đánh giá của E5): chỉ dùng cho **giai đoạn 0** (chọn U chính).
- **Fold đánh giá của E9:** 1, 2, 3, 4, luân phiên. Với fold đánh giá k, tập ứng viên là khung 2 Hz của các fold còn lại, kể cả
  fold 0.
- **Hướng S:** tập ứng viên chỉ gồm khung **Labeled: risk** và **Confirmed normal (cấp clip)**.
  - Có rò rỉ cấu trúc: tập ứng viên bị lọc theo nhãn.
  - Kết luận chỉ là so sánh **nội bộ** giữa các chiến lược.
- **Hướng R:** gồm cả khung Unknown. Khung Unknown được chọn sẽ do người gán nhãn (FrameLabel).
  - Cho tới khi có người, hướng R **không chạy**.
  - Khi chạy, nhãn `uncertain` / `not_assessable` vẫn tiêu tốn ngân sách nhưng không thành mẫu huấn luyện.
- **Oracle của hướng S:**
  - khung trong [time_of_alert, time_of_event] của video có sự kiện → **risk (1)**;
  - khung của video bình thường → **normal (0)**.

  Đây là nhãn Nexar có sẵn. Lưu ý quy ước này khác L7 của v3 (0.3–2.0 s trước sự kiện): huấn luyện dùng khoảng do người Nexar xác
  định, còn đánh giá giữ nguyên giao thức v3.
- **Tập đánh giá:** cửa sổ `oof_ev[k]` theo giao thức v3, giống E5 (mẫu dương ở 0.5 / 1.0 / 1.5 s trước sự kiện, mẫu âm từ video bình
  thường). Giữ nguyên để so sánh được giữa các chiến lược.

## 3. Quy trình (giống nhau cho mọi chiến lược)
| Mục | Giá trị |
|---|---|
| Ứng viên | Lưới 2 Hz; bỏ t < 1.0 s |
| Ngân sách (số khung đã gán nhãn) | Tập khởi đầu 100; các điểm 100, 200, 400, 800, 1.600, 3.200 (lưới log, 6 điểm) |
| Tập khởi đầu | 100 khung ngẫu nhiên đều, **giống nhau cho mọi chiến lược** trong cùng (fold, seed). Có thể có ít khung risk (kỳ vọng khoảng 4): đó là điều kiện thật của khởi đầu lạnh |
| Ràng buộc chung | NMS theo thời gian 1.0 s trong mỗi video (so với cả khung đã gán nhãn); tối đa 4 khung mỗi video mỗi vòng |
| Huấn luyện | Mỗi khung đã gán nhãn = 1 cửa sổ 1 s kết thúc tại khung. LightGBM 5 thành viên, tham số v3, nhóm đặc trưng v3. Không có trọng số lớp trong phân tích chính (phân tích độ nhạy: có) |
| Chấm điểm | Mô hình nghiên cứu hiện tại, trên mọi khung ứng viên còn lại, sau mỗi vòng. **Không bao giờ dùng v3 đóng băng** |
| Seed | Tập khởi đầu 11000 + 100·k + s; chọn 12000 + 100·k + s; mô hình 13000 + s; s = 0..9 |
| Số đơn vị | 10 seed × 4 fold = **40 cặp** |

## 4. Giai đoạn 0: chọn đại lượng bất định (fold 0, trước giai đoạn chính)
1. Huấn luyện mô hình nghiên cứu (5 thành viên) trên các khung đã biết nhãn ở fold 1–4 (hướng S).
2. Chấm điểm các khung đã biết nhãn ở fold 0.
3. Tính AUROC của U-H, U-MI, U-SD, U-MG, U-MGop, U-TV trong việc phát hiện lỗi (\|y − p̄\| > 0.5), với CI bootstrap theo video.
4. **Quy tắc:** AUROC cao nhất → U chính. Nếu chênh nhau < 0.01 thì chọn U-H.
5. Ghi quyết định vào JSON **trước khi** chạy giai đoạn chính.

## 5. Chỉ số
- **Chính:** AUC-mAP, tức diện tích dưới đường mAP theo **log₂(ngân sách)**, chuẩn hoá.
- **Phụ:**
  - mAP ở 3.200 khung;
  - số khung risk tìm được theo ngân sách;
  - tỉ lệ khung cùng video;
  - thời gian chọn.
- **Mô tả:** phân bố các nhóm ảnh khó (taxonomy, K2) trong tập được chọn, so với tập ứng viên.
- **Hướng R (sau này):**
  - tỉ lệ khung Unknown được chọn;
  - phân bố nhãn người trên các khung đó;
  - thời gian gán nhãn mỗi khung;
  - K1 so với K3.

## 6. Thống kê
- **Ước lượng:** trung bình ± SD theo chiến lược; Δ ghép cặp so với I1.
- **CI 95 %:** bootstrap phân cụm (lấy mẫu lại seed trong từng fold, 10.000 lần).
- **Kiểm định:** Wilcoxon dấu hạng.
- **Bội số so sánh:** Holm trên {Q1, Q2}. Q3, Q4 và ablation là thăm dò; Holm riêng trong nhóm ablation.
- **Hiệu ứng nhỏ nhất đáng quan tâm:** ΔAUC-mAP = 0.010.

## 7. Ablation
| ID | Thay đổi so với I6 |
|---|---|
| B1–B5 | Thay U chính bằng từng đại lượng U còn lại (U-H, U-MI, U-SD, U-MG / U-MGop, U-TV) |
| B6 | Bỏ NMS theo thời gian và giới hạn mỗi video (chỉ trong ablation; chiến lược chính luôn có) |
| B7 | Bỏ quy tắc khởi đầu lạnh (dùng U ngay cả khi < 10 khung risk) |
| B8 | Bỏ R (= I5 với trọng số ½ / ½) |
| B9 | Trọng số lớp trong huấn luyện (kiểm tra biến gây nhiễu mất cân bằng) |
| B10 | Embedding CNN (ResNet-18) thay z_f từ đặc trưng cửa sổ (chỉ khi đã tính embedding) |

## 8. Tiêu chí quyết định (đăng ký trước)
| Kết luận | Điều kiện |
|---|---|
| **Uncertainty có ích** | Q1: cận dưới CI 95 % của ΔAUC-mAP (I2 − I1) > 0 sau Holm |
| **Phương pháp kết hợp có ích** | Q2 đạt **và** mAP ở 3.200 của I6 không kém I1 (cận dưới CI > −0.010) |
| **Không có bằng chứng** | CI chứa 0 |
| **Có hại** | Cận trên CI < 0 |
| **Thành phần có ích** | Ablation làm ΔAUC < 0 với CI loại 0 (Holm trong nhóm) |

Kết quả được báo cáo **dù thuận hay nghịch**. Không đổi quy tắc sau khi thấy kết quả.

## 9. Rò rỉ dữ liệu và cách chặn
| Nguy cơ | Biện pháp |
|---|---|
| v3 đóng băng đã học nhãn của mọi video dev, kể cả fold đánh giá | Không dùng v3 để chấm điểm hay làm độ bất định; chỉ dùng mô hình nghiên cứu huấn luyện trên tập đã gán nhãn |
| Khung cùng video ở cả hai phía tập ứng viên / tập đánh giá | Fold theo video; assert tập video rời nhau |
| Khung kề nhau gần như trùng | NMS 1.0 s, tối đa 4 khung mỗi video mỗi vòng |
| Tập ứng viên lọc theo nhãn (hướng S) | Công bố rõ; chỉ so sánh nội bộ; hướng R để kiểm chứng |
| Chuẩn hoá / PCA fit trên tập đánh giá | Chỉ fit trên đặc trưng của tập ứng viên |
| Chọn đại lượng U trên chính fold đánh giá | Giai đoạn 0 chỉ dùng fold 0 |
| Giả thuyết sinh ra từ E5 (fold 0) | Fold 0 không bao giờ là tập đánh giá của E9 |
| Held-out | Không đọc; assert các video không nằm trong test / test_ext |
| Nhãn của tập ứng viên được dùng trước khi chọn | Assert: oracle chỉ được gọi sau `select`; thuật toán chọn chỉ nhận đặc trưng và điểm |

## 10. Điều kiện READY TO RUN (hướng S)
1. Mã cho đơn vị khung (lưới, NMS, giới hạn, 6 chiến lược, 6 đại lượng U), có unit test, gồm test rò rỉ: oracle không bị gọi trước
   khi chọn; tập video rời nhau.
2. Bộ tạo ma trận đặc trưng cho mọi khung, có test khớp với `V4Study.matrix_video` trên ít nhất 5 video.
3. Chạy thử nhỏ (1 fold × 1 seed × 2 chiến lược) đạt, và đo thời gian.
4. JSON được cập nhật với hash mã và quyết định của giai đoạn 0.

Chỉ khi cả 4 điều kiện đạt mới đổi trạng thái sang **READY TO RUN (hướng S)**. Hướng R cần thêm FrameLabel, hai người gán nhãn và
giao thức của `SAFEDRIVE_V4_ANNOTATION_HUMAN_VALIDATION_PROTOCOL.md` mở rộng cho khung.
