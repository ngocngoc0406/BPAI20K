# SafeDrive V4: N3-07A: Chọn ảnh khó theo độ bất định của mô hình: Thiết kế

> **Cập nhật 2026-11-29:** protocol đã được khoá trong `SAFEDRIVE_V4_N3_07A_PROTOCOL_LOCK.md`; khi có khác biệt, bản khoá có hiệu lực (ánh xạ khung `ceil`, giới hạn tích luỹ 8, giai đoạn 0 chỉ trên fold 0 có chia đôi, bootstrap hai tầng). Trạng thái thí nghiệm: xem `SAFEDRIVE_V4_N3_07A_FRAME_SAMPLER_REPORT.md` §6.

**Ngày:** 2026-11-29.
**Nhánh:** `v4-ai-core`.
**Trạng thái:** **chỉ audit và thiết kế. NOT READY TO RUN** (lý do ở §8). Chưa chạy, chưa huấn luyện, chưa đổi V3.

**Tài liệu đi kèm:**
- `SAFEDRIVE_V4_HARD_IMAGE_TAXONOMY.md`
- `SAFEDRIVE_V4_IMAGE_LEVEL_EXPERIMENT_PROTOCOL.md`
- `experiments/v4/n3_07a_image_selection_design.json`
- audit `experiments/v4/n3_07a_feasibility_audit.json` (script `safedrive_v4/evaluation/n3_07a_audit.py`, chỉ đọc)

## 1. Thiết kế DCUS (E7) hiện tại có khớp N3-07A không?
**Không khớp hoàn toàn.**

| Yêu cầu N3-07A | DCUS / E7 | Khoảng cách |
|---|---|---|
| Đơn vị là ảnh / khung hình | Video (40 s, khoảng 400 khung) | **Sai đơn vị** |
| Độ bất định là thành phần chính | Bất định chỉ là ⅓ trọng số, và bị tắt ở khởi đầu lạnh | Bất định không phải trọng tâm |
| Đánh giá cách tính độ bất định | Cố định entropy top-10, không kiểm định | Chưa đánh giá |
| Phân loại ảnh khó | Không có | Thiếu |
| Hiệu quả gán nhãn | Chi phí giả định bằng nhau cho mỗi video | Chưa có đơn vị chi phí cho ảnh |

E7 vẫn hữu ích như một nghiên cứu ở mức video, nhưng **không phải** thiết kế cho N3-07A. Thiết kế dưới đây thay thế nó cho mục
đích của đề tài. E7 được giữ lại như thí nghiệm phụ, không xoá.

## 2. Audit khả năng thực hiện (đo ngày 2026-11-29)
| Mục | Kết quả | Hệ quả |
|---|---|---|
| Video dev | 1.276 video, đều có tệp gốc. Mẫu 60 video: 1280×720, khoảng 30 fps (29.2–31.0, không đều), khoảng 40 s; khung đầu / giữa / cuối giải mã được 60/60 | Trích khung được |
| Lưới khung chính | Cache đặc trưng ở **10 Hz** (dt trung vị 0.100 s), 481.379 khung chính trong dev. Chỉ số khung = round(t · fps), hợp lệ ở 60/60 video mẫu | Mỗi "ảnh" = một khung chính, ánh xạ ngược được về (video, t, frame_index) |
| Đầu vào mô hình | Mô hình rủi ro (công thức v3) nhận **cửa sổ 1 s kết thúc tại khung đó** (528 đặc trưng). Không có mô hình chỉ dùng một ảnh. Cache không có embedding CNN (0 chiều) | "Ảnh khó" là khung chính cộng với 1 s bối cảnh. Phải nói rõ điều này trong báo cáo đề tài |
| Độ bất định theo khung | Tính được từ ensemble của mô hình nghiên cứu trên cửa sổ kết thúc tại khung đó (§4) | Khả thi; chi phí §6 |
| Held-out | 224 video, chỉ đếm, không đọc nhãn | — |

### 2.1 Trạng thái nhãn của từng khung chính (dev; định nghĩa trong `n3_07a_audit.py`)
| Trạng thái | Định nghĩa | Số khung | Tỉ lệ |
|---|---|---|---|
| **Labeled: risk** | Video có sự kiện, t ∈ [time_of_alert, time_of_event]: khoảng người gán nhãn Nexar xác định | 10.219 | 2.1 % |
| **Confirmed normal (cấp clip)** | Khung của video được người gán nhãn là "không va chạm / không suýt va chạm". Xác nhận ở **cấp clip**, không phải từng khung | 229.430 | 47.7 % |
| **Unknown: trước alert** | Video có sự kiện, t < time_of_alert. **Chưa được gán nhãn; không được coi là bình thường** | 105.927 | 22.0 % |
| **Unknown: sau sự kiện** | Video có sự kiện, t > time_of_event (hậu quả). Chưa được gán nhãn | 123.043 | 25.6 % |
| **Không chấm được** | t < 1.0 s: chưa đủ cửa sổ 1 s | 12.760 | 2.7 % |

**Unlabeled** theo nghĩa học chủ động là các khung có nhãn **bị giấu** với thuật toán chọn trong mô phỏng. Đó là tập con của
Labeled ∪ Confirmed normal. Còn **Unknown** là khung mà **không ai có nhãn**.

**Kết luận audit:**
- **47.6 % số khung là Unknown.**
- Trong phần đã biết nhãn, khung rủi ro chỉ chiếm 4.3 % (10.219 / 239.649), tức mất cân bằng khoảng 1 : 22.
- Ground truth ở cấp khung do con người xác nhận **không tồn tại**. Độ khó do con người xác nhận cũng **không tồn tại**.

## 3. Hai hướng thực nghiệm
| Hướng | Tập ứng viên | Oracle | Có chạy được ngay không |
|---|---|---|---|
| **S: mô phỏng, tập giới hạn** | Chỉ các khung Labeled ∪ Confirmed normal | Nhãn Nexar có sẵn | Về dữ liệu thì được; **chưa có mã cho đơn vị khung** (§8) |
| **R: thực tế, có người** | Mọi khung chấm được, **kể cả Unknown** | Khung Unknown được chọn → người gán nhãn (FrameLabel, §5.2) | **Không**: cần người gán nhãn và giao thức §5.2 |

**Nguy cơ của hướng S** (rò rỉ cấu trúc). Tập ứng viên bị lọc **theo nhãn**: mọi khung còn lại của video có sự kiện đều nằm trong
khoảng rủi ro. Cách lọc này dùng thông tin nhãn và làm phân bố tập ứng viên khác với thực tế. Vì vậy:
- **Được dùng** để so sánh **nội bộ** giữa các chiến lược, vì mọi chiến lược dùng cùng tập ứng viên.
- **Không được dùng** để kết luận về hiệu quả khi triển khai thật. Kết luận đó cần hướng R.

## 4. Độ bất định được tính thế nào
**Nguyên tắc.** Không dùng mô hình v3 đóng băng để chấm điểm chọn mẫu: v3 được huấn luyện trên **toàn bộ dev**, kể cả fold đánh
giá, nên dùng nó là rò rỉ. Thay vào đó, mỗi vòng huấn luyện **mô hình nghiên cứu** chỉ trên các khung đã gán nhãn (LightGBM
**5 thành viên** bagging, tham số và đặc trưng của v3), rồi chấm điểm các khung ứng viên.

Các ứng viên cho độ bất định, với p_m là xác suất của thành viên m và p̄ là trung bình:

| Mã | Đại lượng | Công thức | Ghi chú |
|---|---|---|---|
| U-H | Entropy dự đoán | H(p̄) | Tổng bất định |
| U-MI | Mutual information (BALD) | H(p̄) − mean_m H(p_m) | Phần epistemic; có thể yếu khi chỉ có 5 thành viên bagging |
| U-SD | Độ lệch chuẩn giữa thành viên | std_m(p_m) | Bất đồng |
| U-MG | Biên | 1 − \|2p̄ − 1\| | Gần ngưỡng 0.5. Lưu ý: ngưỡng hoạt động thật của v3 là 0.90–0.94, nên có thêm U-MGop = 1 − \|p̄ − τ\| / max(τ, 1 − τ), với τ = ngưỡng 10 FA/h của mô hình hiện tại trên tập đã gán nhãn |
| U-TV | Bất ổn theo thời gian | \|p̄_t − p̄_{t−0.5 s}\| | Đặc thù của video |

**Không giả định** đại lượng nào phản ánh đúng "ảnh khó". Giai đoạn 0 của giao thức kiểm định chúng trên **fold 0**: fold 0 đã
được dùng làm tập đánh giá của E5, nên chỉ dùng cho các quyết định phát triển.
- Chỉ số kiểm định: AUROC của từng đại lượng trong việc phát hiện **lỗi của mô hình** (|y − p̄| > 0.5) trên các khung đã biết nhãn
  của fold 0.
- Quy tắc chọn (đăng ký trước): đại lượng có AUROC cao nhất trở thành **U chính**. Nếu chênh nhau < 0.01 thì chọn U-H (đơn giản
  nhất).
- Mọi đại lượng khác vẫn được báo cáo, và được so sánh như ablation.
- **Bằng chứng trước đó.** Trong AI core audit (A4, held-out, mô tả), entropy có AUROC 0.70, MI 0.65, độ tin cậy SL 0.52. Đó là v3
  trên held-out nên **không** được dùng để chọn.

## 5. Phương pháp
### 5.1 Chiến lược (cùng ngân sách, cùng tập khởi đầu, cùng quy trình)
| ID | Chiến lược | Điểm / quy tắc |
|---|---|---|
| I1 | Random Image Sampling | Đều trên tập ứng viên |
| I2 | Uncertainty-only | Top-B theo U chính |
| I3 | Diversity-only | k-center tham lam trên embedding khung z_f |
| I4 | Class-balanced | Tầng theo xu hướng q = p̄: ½B từ top 10 % q, ½B từ phần còn lại (không dùng nhãn) |
| I5 | Uncertainty + Diversity | Tham lam: ⅔·rk(U) + ⅓·rk(D(f \| L ∪ S)) |
| I6 | Uncertainty + Diversity + Rarity | Tham lam: ½·rk(U) + ¼·rk(D) + ¼·rk(R) |

- **Uncertainty là thành phần chính.** Trọng số được chọn trước theo yêu cầu đề tài, không tinh chỉnh.
- **Quy tắc chung cho mọi chiến lược** (để công bằng):
  - lưới ứng viên 2 Hz (mỗi 0.5 s);
  - **NMS theo thời gian**: không chọn hai khung cùng video cách nhau < 1.0 s, kể cả so với khung đã gán nhãn;
  - tối đa 4 khung mỗi video trong một vòng.
- **z_f:** vector 528 đặc trưng cửa sổ của khung, chuẩn hoá và PCA 32 chiều, fit trên tập ứng viên (không nhãn). Embedding ảnh
  (CNN) là phần mở rộng, chưa có trong cache (§6).
- **R:** độ hiếm tổ hợp điều kiện của clip, cộng độ hiếm của các đại lượng thay thế cho độ khó tại khung (taxonomy). R không dùng
  nhãn.
- **Khởi đầu lạnh:** khi đã gán nhãn < 10 khung risk, I2, I5 và I6 thay U bằng **xu hướng q** (khai thác lớp hiếm). Quy tắc này
  được kiểm tra bằng ablation.

### 5.2 Hướng R: gán nhãn khung bởi người (lược đồ đề xuất ann-v4.1 `FrameLabel`; **chưa cài đặt**)
- **Trường:**
  - `video_id`, `annotator`, `t`, `frame_index`, `context_s` (mặc định 3 s trước khung);
  - `label` ∈ {risk, normal, uncertain, not_assessable};
  - độ khó do người xác nhận: `lighting`, `weather_visibility`, `motion_blur`, `occlusion`, `small_objects`, `density`,
    `interaction_complexity` (thang thứ bậc);
  - `rationale`, `evidence` (EvidenceRef của khung, có hash), `observation`, `annotation_seconds`.
- **Quy trình:** gán nhãn mù, khoá khi nộp, hai người, phân xử. Giống ann-v4.0.
- **Đồng thuận:** κ cho `label`, κ có trọng số cho các thang độ khó.

### 5.3 Tích hợp SafeDrive V4 (đặc tả; chưa xây dựng)
**Tab mới "Hard Image Queue" trên trang 8, chỉ dành cho điều phối viên:**

| Cột | Nội dung |
|---|---|
| Khung | Ảnh thu nhỏ, video, t, frame_index |
| Điểm | U chính và hạng; các đại lượng U khác |
| Lý do chọn | Hạng U / D / R; cờ độ khó thay thế (ban đêm, mưa, đông xe, đối tượng nhỏ, che khuất, tương tác) |
| Siêu dữ liệu | Ánh sáng, thời tiết, bối cảnh |
| Trạng thái nhãn | Unknown / Unlabeled / đã gán nhãn bởi A / B / đã phân xử |
| Thao tác | Gửi vào hàng đợi gán nhãn; xem SHAP của mô hình nghiên cứu (chỉ điều phối viên) |

- **Gán nhãn mù.** Người gán nhãn chỉ thấy khung và đoạn bối cảnh, **không** thấy điểm, lý do hay SHAP. Đây là nguyên tắc đã có
  của trang 8.
- **Tái sử dụng:**
  - kho bằng chứng (`save_evidence` cho khung);
  - kho chỉ-ghi-thêm và đồng thuận (thêm loại `frame`);
  - KG: `frame:<sha> HAS_DIFFICULTY night` có nguồn gốc, tách biệt với độ khó do mô hình ước lượng;
  - XAI: SHAP của mô hình nghiên cứu cho khung được chọn.

## 6. Ước lượng tài nguyên
| Hạng mục | Ước tính |
|---|---|
| Ma trận đặc trưng cho mọi khung 2 Hz trong dev (khoảng 96.000 khung; hướng S dùng khoảng 47.900) | Một lần, khoảng 15–25 phút CPU, khoảng 0.2 GB |
| Một lần chạy (6 điểm ngân sách, chấm điểm cả tập ứng viên mỗi vòng, 5 thành viên) | Khoảng 1–2 phút |
| Giai đoạn 0 (fold 0) | Khoảng 30 phút |
| Hướng S chính: 6 chiến lược × 10 seed × 4 fold = 240 lần | Khoảng 4–8 h |
| Ablation (§ giao thức) khoảng 200 lần | Khoảng 4–7 h |
| Embedding CNN cho khung (tuỳ chọn) | Khoảng 96.000 khung × ResNet-18 trên RTX 3050: khoảng 0.5–1 h GPU (ước tính) |
| Hướng R | Ngân sách 1.000 khung × 2 người × khoảng 20 s/khung (giả định) ≈ 11 giờ người, cộng phân xử |

## 7. Đóng góp nghiên cứu dự kiến
- **Đánh giá có đăng ký trước** về chọn ảnh khó theo độ bất định cho **dự báo va chạm từ dashcam**:
  - đơn vị là khung chính có bối cảnh;
  - mất cân bằng lớp cao (1 : 22);
  - so sánh 5 cách tính độ bất định;
  - 6 chiến lược, ablation, 40 cặp.
- **Tách ba khái niệm "khó":**
  - độ khó mô hình cảm nhận (độ bất định);
  - độ khó thực nghiệm (lỗi sau khi có nhãn);
  - độ khó con người xác nhận (FrameLabel).

  Kèm theo là đo mức độ ba khái niệm này trùng nhau. Phần con người cần hướng R.
- **Đo chi phí theo khung** thay vì giả định chi phí mỗi video bằng nhau.
- **Không phải thuật toán mới.** Các thành phần đều thuộc họ đã có (xem `SAFEDRIVE_V4_N3_07A_RESEARCH_GAP.md`).

## 8. Trạng thái: NOT READY TO RUN
| Điều kiện để READY | Trạng thái |
|---|---|
| Dữ liệu khung trích được, ánh xạ được | ✔ (audit) |
| Ground truth cho hướng S | ✔ cho 49.8 % số khung (Labeled ∪ Confirmed normal); có rò rỉ cấu trúc đã công bố |
| Ground truth cho hướng R | ✘ cần FrameLabel + hai người gán nhãn |
| Mã chọn mẫu theo khung (lưới 2 Hz, NMS, giới hạn mỗi video, k-center, 5 đại lượng U) | ✘ chưa viết, chưa kiểm thử |
| Bộ tạo ma trận đặc trưng cho mọi khung + kiểm tra khớp với `matrix_video` của v3 | ✘ chưa viết |
| Đại lượng thay thế cho độ khó cần giải mã khung (độ nhoè, chói) | ✘ chưa viết |
| Thử nghiệm nhỏ để đo thời gian thực | ✘ chưa làm |
| Giao thức và quy tắc quyết định đã đóng băng (JSON + hash) | ✔ `n3_07a_image_selection_design.json` |

**Khi nào hướng S chuyển sang READY TO RUN:** khi 4 mục ✘ về mã đã được viết, có test (gồm test chống rò rỉ), và chạy thử nhỏ đạt.
**Hướng R** chỉ READY khi có hai người gán nhãn và FrameLabel đã được cài đặt.
