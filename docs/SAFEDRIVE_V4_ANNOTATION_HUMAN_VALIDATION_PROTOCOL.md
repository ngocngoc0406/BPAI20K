# SafeDrive V4: Giao thức kiểm chứng với hai người gán nhãn thật (50 video dev)

**Ngày:** 2026-11-29.
**Trạng thái:** thiết kế; **chưa thực hiện**.
**Mục đích:** biến E1, E2, E3 và E6 từ NOT EVALUATED thành có số liệu.
- E4 **không** nằm trong giao thức này, vì chế độ "bằng chứng tuỳ chọn" chưa được cài đặt (xem §8).
- **Không tạo ground truth bằng AI.** Mô hình không gán nhãn, người gán nhãn không thấy đầu ra của mô hình, và không có nhãn nào
  được sinh tự động.

## 1. Vai trò và điều kiện
| Vai trò | Số người | Yêu cầu |
|---|---|---|
| Người gán nhãn A, B | 2 | Bí danh (ví dụ `ANN-A`, `ANN-B`) trong `data/campaign/access.json`. Đã đọc `SAFEDRIVE_V4_ANNOTATION_USER_GUIDE.md`. Đồng ý điều khoản Nexar Open Data License (không tái định danh, không phát tán). Không phải người phát triển mô hình |
| Điều phối viên | 1 | Có trong `coordinators`. Không gán nhãn 50 video này. Phân xử sau khi cả hai đã nộp |

## 2. Chọn video (trước khi bắt đầu; không dùng mô hình)
- **Nguồn:** dev Nexar (1.276 video). Không dùng held-out.
- **50 video, ngẫu nhiên phân tầng với seed cố định 20261201:**
  - 25 video có nhãn Nexar dương tính, 25 âm tính. Người gán nhãn không thấy nhãn này;
  - ít nhất 6 video Dark / Twilight và ít nhất 5 video Rain, nếu tầng đủ.
- **5 video luyện tập:** lấy riêng từ dev, không nằm trong 50 video. Có đáp án do điều phối viên chuẩn bị trước, theo quy trình huấn
  luyện của `SAFEDRIVE_V343_ANNOTATOR_TRAINING.md`.
- **Danh sách:** id video, tầng và seed được ghi vào `experiments/v4/human_validation_manifest.json` **trước khi** gán nhãn, và
  không đổi sau đó.
- **Thứ tự gán nhãn:** ngẫu nhiên riêng cho từng người (seed theo bí danh), để giảm hiệu ứng mệt mỏi theo thứ tự.

## 3. Lược đồ (ann-v4.0; đã cài đặt, không đổi)
| Nội dung | Bản ghi | Trường chính | Quy tắc |
|---|---|---|---|
| Sự kiện theo thời gian | `TemporalEvent` | category (normal / risk_event / near_miss / collision / uncertain), t_start, t_peak, t_end, actors, rationale, observation | Đỉnh bắt buộc với loại sự kiện; bắt đầu = lúc rủi ro bắt đầu thấy được; video không có sự kiện → một bản ghi `normal` |
| Danh tính đối tượng | `Actor` | label, cls, **track_id** (bắt buộc khi thấy được trên lớp phủ track), hoặc box + ref_frame_t | E6 cần track_id |
| Quan hệ tương tác | `Interaction` | subject, relation (9 loại), object (ego / đối tượng / không có với BRAKING), t_start, t_end, annotator_confidence, observation | ≥ 2 khung bằng chứng ở hai thời điểm khác nhau; ≥ 0.2 s |
| Mốc thời gian bằng chứng | `EvidenceRef` | t, frame_index, image_sha256, track_id, note | Mọi sự kiện / quan hệ đều phải có; ảnh được hash |
| Bất định | `Uncertainty` (trong sự kiện) | visibility, occlusion, motion_blur, lighting, annotation_confidence, uncertainty_reason | Bắt buộc lý do khi uncertain / độ tin cậy thấp / tầm nhìn kém |
| Đồng thuận | Tính bởi `agreement.py` | Xem §5 | Chỉ tính sau khi cả hai đã nộp |

**Cần bổ sung trước khi chạy** (thay đổi giao diện, không đổi lược đồ):
- **Lớp phủ id track trên khung hình của trang 8.** Track chỉ là đầu ra nhận thức (khung bao + id), không phải dự đoán rủi ro. Hiện
  trang 8 chưa vẽ track, nên người gán nhãn không biết track_id.
- **Lưu ý:** việc này phải được kiểm tra để chắc chắn trang **không** hiển thị xác suất rủi ro, mức cảnh báo hay SHAP.

## 4. Quy trình
1. **Huấn luyện (khoảng 2 giờ mỗi người).**
   - Đọc hướng dẫn, làm 5 video luyện tập, so với đáp án.
   - Đạt nếu κ có / không có sự kiện ≥ 0.6 và độ lệch ranh giới trung vị ≤ 1.5 s trên bộ luyện tập. Nếu chưa đạt, ôn lại một lần.
   - Kết quả luyện tập **không** được tính vào 50 video.
2. **Gán nhãn độc lập (mù).**
   - Mỗi người làm cả 50 video trên trang 8.
   - Không trao đổi về nội dung video với nhau.
   - Không thấy đầu ra mô hình. Không thấy nhãn của người kia; kho chỉ cho điều phối viên xem sau khi cả hai đã nộp.
3. **Ghi thời gian.**
   - Thời gian làm mỗi video = từ thao tác đầu tiên tới lúc nộp, lấy từ dấu thời gian `at` của nhật ký thao tác.
   - Người gán nhãn ghi thêm thời gian nghỉ dài (> 5 phút) vào ghi chú, để loại khỏi phép tính.
4. **Nộp.** Mỗi video nộp xong bị khoá. Sửa sau đó cần lý do, có trong lịch sử.
5. **Phân xử.**
   - Điều phối viên xem các bất đồng (`video_agreement.disagreements`).
   - Ghi accept_A / accept_B / unresolved, kèm ghi chú. Không sửa bản gốc.
6. **Khoá kết quả.** Chỉ số đồng thuận được tính **trên bản nộp gốc, trước phân xử**. Bản phân xử chỉ dùng cho E6 và làm ground
   truth.

## 5. Chỉ số và ngưỡng (đặt trước)
| Thí nghiệm | Chỉ số | Ngưỡng đạt (giả thuyết) |
|---|---|---|
| E1 sự kiện | κ có / không có sự kiện; F1 phát hiện sự kiện (tIoU ≥ 0.3); κ loại sự kiện (trên sự kiện ghép được, và tính cả "không có"); độ lệch ranh giới bắt đầu / đỉnh / kết thúc | κ ≥ 0.6; độ lệch trung vị ≤ 1 s |
| E2 tương tác | F1 ghép đối tượng; F1 quan hệ (cùng chủ thể, quan hệ, đối tượng, tIoU ≥ 0.3); κ loại quan hệ trên cặp đối tượng ghép được | F1 quan hệ ≥ 0.5 với APPROACHING / CUTTING_IN / FOLLOWING |
| E3 bất định | Tỉ lệ bất đồng ở sự kiện được đánh dấu uncertain / độ tin cậy thấp so với phần còn lại; κ có trọng số bậc hai cho thang thứ bậc | Chênh lệch > 0, CI bootstrap 90 % không chứa 0 |
| E6 scene graph | Precision / recall theo bước của quan hệ tự động so với tương tác đã phân xử (cùng track_id) | Không đặt ngưỡng: đây là phép đo mô tả. Kết quả dùng làm baseline để nghiệm thu bản sửa B1 |
| Chi phí | Thời gian trung vị mỗi video; thời gian mỗi sự kiện / quan hệ | Mô tả (thay cho giả định "chi phí mỗi video bằng nhau" của E5 / E7) |

- **Khoảng tin cậy:** bootstrap theo video, 2.000 lần.
- **Đối chiếu với Nexar (chỉ ở mức clip):** so có / không có sự kiện của từng người với nhãn Nexar.

## 6. Xử lý trường hợp đặc biệt
- **Video không đánh giá được** (hỏng, quá tối): ghi `uncertain` kèm lý do. Không bỏ video, không ép thành `normal`.
- **Người gán nhãn bỏ dở:** báo cáo số video hoàn thành của mỗi người. Chỉ tính đồng thuận trên video cả hai đã nộp. Không thay
  người giữa chừng.
- **Nghi vấn sai sót của Nexar:** ghi chú lại, không sửa nhãn Nexar.

## 7. Quyền riêng tư và lưu trữ
- Video Nexar là dữ liệu công khai có giấy phép. Dù vậy, mọi bản ghi và ảnh bằng chứng vẫn nằm trong kho mã hoá V:.
- **Không xuất ảnh.** Khi xuất (chỉ điều phối viên), chỉ có hash.
- Bí danh, không tên thật; không lưu thông tin cá nhân của người gán nhãn trong kho.

## 8. Những gì giao thức này không làm
- **E4** (bắt buộc so với tuỳ chọn bằng chứng): cần thêm một chế độ lược đồ và một nhóm video thứ hai. Sẽ thiết kế riêng sau khi có
  E1.
- **Không dùng nhãn người làm dữ liệu huấn luyện** cho V3, và không đổi V3.
- **Không dùng kết quả để tinh chỉnh E7.** E7 dùng nhãn Nexar làm oracle và độc lập với giao thức này.

## 9. Ước lượng tài nguyên (giả định, sẽ thay bằng số đo thật)
| Hạng mục | Ước tính |
|---|---|
| Huấn luyện | 2 người × 2 h = 4 h |
| Gán nhãn | 2 người × 50 video × khoảng 15 phút (giả định, chưa đo) = 25 h |
| Phân xử | Khoảng 5 h |
| Tính chỉ số, E6, báo cáo | Khoảng 2 h máy + 3 h người |
| **Tổng** | **Khoảng 35–40 giờ người**, trải trong khoảng 1–2 tuần |

## 10. Tiêu chí kết thúc
- Cả hai người đã nộp ≥ 45/50 video.
- Chuỗi hash và hash bằng chứng đều kiểm tra đạt (trang "Dataset quality").
- Danh sách video không đổi so với bản đã ghi trước.
- Chỉ số E1–E3 và E6 được báo cáo kèm CI, **kể cả khi dưới ngưỡng**.
