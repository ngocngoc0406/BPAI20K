# SafeDrive V4: Kiểm toán M3, chất lượng tracker và ảnh hưởng tới scene graph

| | |
|---|---|
| Ngày | 2026-12-02 |
| Nhánh | `v4-ai-core` (sau commit `1f85da6`); **chưa commit** |
| Phép đo | `python -m safedrive_v4.evaluation.tracker_audit_m3 --tag m3_tracker_audit --workers 10` → `experiments/v4/ai_core_benchmark/m3_tracker_audit.json` (11.8 phút) |
| Dữ liệu | **Chỉ dev:** 1.276 video có cache đặc trưng v3 (train + val + dev_new), 800.2 phút. **0 tệp held-out được mở** (hook kiểm tra ở tiến trình chính và mọi worker) |
| Thay đổi | **Không có.** Không sửa hay hiệu chỉnh tracker, detector, V3, ngưỡng, policy, C2, E10. Chỉ thêm script phân tích (tệp mới) |
| Tái lập | Bảng A1 của audit gốc được tái lập đúng 8/8 chỉ số (trung vị theo video: 2.74 phát hiện/khung, conf 0.58, conf < 0.4 là 20 %, độ dài track 8, track < 3 bước 23 %, proxy đổi id 3.0/phút, mất track giữa khung 9.1/phút, 0.27 lần đổi lớp/track). Provenance (SHA-256 của 9 tệp code, cấu hình và split) khớp với code hiện tại |

**Phạm vi của kết luận.** Đây là **audit chẩn đoán trên tập dev**, dùng đại lượng thay thế và các phép sửa phản thực tế. Nó
**không xác nhận hiệu quả thực tế** của bất kỳ cải tiến nào. Độ đặc hiệu khi lái bình thường cũng chưa được đo.

**Khoảng tin cậy.** Mọi khoảng tin cậy là 95 %, tính bằng bootstrap theo cụm video (2.000 lần lấy mẫu lại). Mỗi tỉ lệ được ghi
kèm tử số và mẫu số. Định nghĩa đầy đủ của từng metric nằm trong trường `definitions` của tệp JSON.

## 0. Tóm tắt
1. **Nguyên nhân lớn nhất của nhấp nháy là khoảng hở ngắn bên trong track, không phải đổi ID.**
   - Track mất khớp ở một vài khung rồi được ByteTrack tìm lại với cùng id: 98 lần/phút, tức 1.13 lần trên mỗi track. 44 % số
     khoảng hở chỉ dài 1 bước (0.1 s).
   - Lấp các khoảng hở ≤ 1 s rồi chạy lại builder **không đổi**: nhấp nháy của nhóm quan hệ động học giảm 5.6 điểm % (CI −5.9 đến
     −5.4).
2. **Nhiễu đo bbox là nguyên nhân thứ hai.**
   - Nhiễu của log √diện tích qua 3 bước có trung vị 0.027. Từ đó độ lệch chuẩn của g hai điểm vào khoảng 0.09/s, so với ngưỡng
     0.15/s.
   - Mô hình nhiễu này dự đoán 12.5 % số bước của vật đứng yên vượt ngưỡng; mức quan sát được với g thô là 12.3 %.
   - Làm mượt box (oracle) giảm nhấp nháy 4.0 điểm % (CI −4.2 đến −3.7).
3. **Phát hiện ngoài tracker: phép bù camera của builder làm lệch g một cách hệ thống.**
   - Khi xe mình đang chạy, g sau khi bù thấp hơn g thô trung bình 0.19/s (CI −0.20 đến −0.18), lớn hơn cả ngưỡng 0.15. Khi xe
     đứng yên, độ lệch gần bằng 0.
   - Kết quả là MOVING_AWAY xuất hiện trên 18.4 % số bước của vật mà tham chiếu cho là đứng yên, trong khi g thô chỉ cho 5.6 %.
     Khoảng một nửa số cạnh MOVING_AWAY phụ thuộc vào phép bù này.
4. **Đổi ID và phân mảnh track** có xảy ra (12.7 lần nối mảnh/phút), nhưng gần như không gây nhấp nháy: gộp mảnh chỉ giảm
   0.3 điểm %. Nhấp nháy theo độ tin cậy cũng vậy (−0.3 điểm %).
5. **Sửa hoàn hảo mọi lỗi tracking (oracle) vẫn không đạt mục tiêu audit.**
   - Nhấp nháy nhóm động học giảm từ 23.6 % xuống 9.4 %, nhưng thời gian duy trì trung vị chỉ tăng từ 0.2 s lên 0.4 s, chưa tới
     0.8 s.
   - Phần còn lại nằm ở cách builder định nghĩa quan hệ: đạo hàm hai điểm k = 3, duy trì 2 trong 3, ngưỡng cứng.
   - Bằng chứng APPROACHING trước sự kiện không đổi qua mọi phép sửa (90 % trên 638 video dương tính).

## 1. Track trong cache thực chất là gì (đã kiểm tra trên code và dữ liệu)
- **Detector.** YOLOv8n với `conf = 0.25`, chạy trên khung lưới 10 Hz (nguồn 28.9 fps), ảnh rộng 640.
- **Tracker.** ByteTrack của ultralytics 8.3.40 với `bytetrack.yaml`: `track_high_thresh 0.25`, `track_low_thresh 0.1`,
  `new_track_thresh 0.25`, `track_buffer 30`, `match_thresh 0.8`.
- **Bước liên kết thứ hai của ByteTrack không bao giờ chạy.** Detector đã lọc ở 0.25, và conf nhỏ nhất trong cache là 0.2500.
  Bước liên kết box conf thấp (0.1–0.25), vốn là ý tưởng cốt lõi của ByteTrack, vì thế không có hiệu lực.
- **Box là trạng thái hậu nghiệm của Kalman** (không gian xyah), không phải box detection thô. Track không khớp ở một bước thì
  không được xuất ra ở bước đó, tạo thành khoảng hở.
- **Dòng `track_id = −1` chỉ xuất hiện khi tracker không trả track nào** trong khung đó (0/1.015 khung có lẫn track thật, mẫu 60
  video). Ở mọi khung khác, detection chưa được liên kết bị bỏ, **không có trong cache**.
- **Hệ quả:** khi track có khoảng hở, cache **không phân biệt được** detector bỏ sót với liên kết thất bại.
- **Bộ ổn định lớp v3.4.2 không có trong cache offline** (đã ghi ở audit M3 gốc).
- **Giới hạn chung.** Nexar không có ground truth cho box hay danh tính, nên mọi chỉ số tracker dưới đây là **đại lượng thay
  thế** (proxy).

## 2. Phân mảnh track (1)
| Chỉ số | Giá trị | CI 95 % | Tử / mẫu |
|---|---|---|---|
| Track mỗi phút | 86.8 | 83.8–90.0 | 69.480 track / 800.2 phút |
| Độ dài track (bước 0.1 s), trung vị (p25–p75) | 8 (3–22) | | |
| Track < 1 s | 54.4 % | 53.8–55.1 | 37.821 / 69.480 |
| Track < 3 bước | 22.4 % | 22.0–22.9 | 15.588 / 69.480 |
| Khoảng hở trong track (cùng id được tìm lại), mỗi phút | **98.2** | 94.6–101.8 | 78.565 |
| Khoảng hở trong track, mỗi track | 1.13 | 1.11–1.16 | |
| Độ dài khoảng hở: 1 bước / ≤ 3 bước / ≤ 10 bước | 43.6 % / 68.1 % / 89.3 % | | 78.565 khoảng hở |
| Bối cảnh lúc bắt đầu khoảng hở: không rõ / chạm mép / conf thấp (≤ 0.35) / bị che | 53.7 % / 19.4 % / 18.0 % / 8.8 % | | |

**Nhận xét.**
- Track tách thành nhiều đoạn chủ yếu do mất khớp ngắn rồi được tìm lại với cùng id, **không phải do id mới**.
- Hơn một nửa số khoảng hở bắt đầu khi box không ở mép, không bị che, và conf không thấp ngay trước đó.
- Vì cache không chứa detection chưa liên kết (§1), không xác định được phần nào là detector bỏ sót, phần nào là IoU không khớp.

## 3. Đổi ID (2)
| Chỉ số | Giá trị | CI 95 % | Ghi chú |
|---|---|---|---|
| Nối mảnh (track mới nối tiếp track cũ), mỗi phút | 12.7 | 12.1–13.4 | 10.186 lần nối |
| … trong đó đổi id ngay, không có khoảng hở (1 bước) | 0.58/phút | 0.50–0.66 | 461 |
| … trong đó mất rồi nhận diện lại thất bại (≥ 2 bước) | 12.2/phút | 11.6–12.8 | 9.725 |
| Nối mảnh chặt (IoU ≥ 0.5, khoảng hở ≤ 10) | 3.6/phút | 3.3–4.0 | độ nhạy của định nghĩa |
| Hoán đổi id giữa hai track đồng thời | 0 | 0–0 | tiêu chí: nhảy IoU < 0.2 về box của track khác (IoU ≥ 0.5) |
| Cặp track trùng (cùng nhóm lớp, IoU > 0.6, ≥ 2 bước) | 4.2/phút | 3.8–4.6 | **53.7 % khác lớp** (ví dụ car/truck trên cùng xe): NMS của YOLO tách theo lớp |
| Đổi lớp mỗi track (cache không có bộ ổn định) | 0.46 | 0.43–0.49 | đổi khác nhóm: 0.010 |

**Ảnh hưởng tới quan hệ.**
- Khi track bị phân mảnh, quan hệ gắn với id cũ kết thúc, và sau 1 s có thể xuất hiện lại trên id mới. Metric nhấp nháy theo
  từng khoá không thấy được trường hợp này.
- Số lần như vậy (APPROACHING / MOVING_AWAY / POTENTIAL_CONFLICT): 45 / 106 / 19. So với số lần nhấp nháy nhìn thấy được
  (8.195 / 10.876 / 2.187), con số này nhỏ.
- Gộp mảnh phản thực tế (§7) chỉ đổi nhấp nháy nhóm động học −0.3 điểm % (CI −0.4 đến −0.2).
- **Kết luận: đổi ID là lỗi tracker có thật, nhưng ảnh hưởng nhỏ tới nhấp nháy scene graph.**

## 4. Mất track (3)
**Mỗi lần kết thúc track được gán một nguyên nhân**, theo thứ tự ưu tiên trong `definitions`. Tổng cộng có 65.228 lần mất
track, không tính những track kết thúc ở cuối video.

| Nguyên nhân kết thúc | Tỉ lệ | CI 95 % | Có khả năng là |
|---|---|---|---|
| Chạm mép ảnh | 33.0 % | 32.0–33.8 | chuyển động thật |
| Quá nhỏ (< 0.002) | 18.1 % | 17.4–18.7 | thật, hoặc giới hạn của detector |
| Nối mảnh (id mới) | 15.6 % | 15.1–16.1 | lỗi tracker |
| Bị che | 5.0 % | 4.8–5.2 | thật, nhưng tracker không giữ được |
| Conf thấp trước khi mất | 3.4 % | 3.2–3.6 | detector |
| **Không rõ**, giữa khung | 25.0 % | 24.3–25.7 | detector hoặc tracker (không tách được, §1) |

- **Tổng hợp.** Mất track 81.5/phút (CI 78.6–84.5). Mất giữa khung (nối mảnh + che + conf thấp + không rõ) 39.9/phút
  (38.5–41.4).
- **Định nghĩa khác audit A1.** A1 cho 9.1/phút vì chỉ đếm box lớn hơn 0.01 và không tính trường hợp đổi id.

**Theo tuổi track** (số lần mất trên mỗi track-giây):
| Tuổi | Mọi nguyên nhân | Giữa khung | Track-giây |
|---|---|---|---|
| 0–1 s | 0.67 (0.66–0.68) | 0.37 (0.36–0.38) | 49.281 |
| 1–2 s | 0.37 (0.36–0.38) | 0.17 (0.17–0.18) | 29.894 |
| 2–3 s | 0.34 (0.33–0.35) | 0.14 (0.13–0.14) | 20.481 |
| ≥ 3 s | 0.18 (0.17–0.18) | 0.07 (0.07–0.07) | 80.722 |

Track dưới 1 s mất giữa khung nhiều hơn track ≥ 3 s khoảng 5 lần (0.37 so với 0.07); tính mọi nguyên nhân thì khoảng 3.7 lần.

**Theo loại đối tượng** (mất giữa khung trên mỗi track-phút):
- xe 12.6 (12.3–13.0);
- **người đi bộ 20.9** (19.1–23.1);
- xe hai bánh 33.9 (24.8–47.3; chỉ 151 track).

**Theo điều kiện cảnh** (mỗi phút video; tử và mẫu đầy đủ trong JSON):
| Nhóm | Video | Mất giữa khung/phút | Khoảng hở/phút | Track < 1 s | Track/phút |
|---|---|---|---|---|---|
| Ánh sáng thường | 1.153 | 40.7 (39.2–42.1) | 100.1 | 54.2 % | 88.9 |
| Chạng vạng | 72 | 40.1 (35.2–44.9) | 97.4 | 56.8 % | 85.9 |
| **Tối** | 41 | 17.8 (11.9–24.0) | 43.9 | **64.8 %** (61.8–68.4) | **30.6** |
| Mưa | 69 | 43.9 (37.8–49.9) | **120.2** (105.1–135.3) | 54.9 % | 83.1 |
| Đô thị / cao tốc | 669 / 318 | 47.8 / 29.2 | 117.4 / 72.7 | 54.4 % / 56.5 % | 102.6 / 58.6 |

**Lưu ý khi đọc theo phút.** Ban đêm có ít track hơn gần 3 lần, nên số lần mất mỗi phút thấp hơn, nhưng track ngắn hơn. Mưa làm
khoảng hở tăng khoảng 20 %. Ở mọi điều kiện, **chỉ số theo track nên được ưu tiên hơn chỉ số theo phút**.

## 5. Rung bbox (4)
**Cách đo.** 29.181 đoạn liên tục ≥ 11 bước, không chạm mép, tổng 969.142 bước.
- **Nhiễu:** dùng sai phân bậc hai, loại được chuyển động vận tốc không đổi.
- **Chuyển động thật:** độ dốc của bộ lọc Savitzky–Golay (SG) đối xứng, 11 bước.

| Chỉ số (trung vị theo đoạn) | Tất cả | Box nhỏ (√A < 0.05) | conf 0.4–0.6 | Tối | Box lớn (√A ≥ 0.15) |
|---|---|---|---|---|---|
| Nhiễu tâm x (bề rộng ảnh) | 0.0005 | 0.0003 | 0.0005 | 0.0006 | 0.0006 |
| Nhiễu tâm theo kích thước box (x / y) | 0.7 % / 0.9 % | 0.9 % / 1.3 % | 0.8 % / 1.1 % | 0.7 % / 1.0 % | 0.3 % / 0.5 % |
| Nhiễu log w / log h | 0.012 / 0.012 | 0.015 / 0.016 | 0.014 / 0.015 | 0.015 / 0.016 | 0.008 / 0.008 |
| Nhiễu log √A, sai phân bậc hai (CI) | 0.0119 (0.0117–0.0121) | 0.0154 | 0.0144 | 0.0150 | 0.0078 |
| **Nhiễu Δlog √A qua 3 bước** | **0.027** | 0.034 | 0.033 | 0.035 | 0.019 |
| ⇒ độ lệch chuẩn của g hai điểm | **0.090/s** | 0.115 | 0.108 | 0.116 | 0.063 |
| Tự tương quan bậc 1 của Δlog √A | +0.16 | +0.10 | +0.08 | +0.12 | +0.20 |
| \|g thật\| (độ dốc SG) | 0.21/s | 0.13 | 0.16 | 0.18 | 0.17 |

**Tách nhiễu đo với chuyển động thật.**
- **Nhiễu có tương quan theo thời gian.**
  - Tự tương quan dương (+0.16): nhiễu trắng thuần sẽ cho −0.5.
  - Nhiễu đo qua 3 bước gấp 1.6 lần dự đoán nhiễu trắng (0.027 so với √2 · 0.0119 = 0.017).
  - Cách giải thích phù hợp: box đã qua Kalman nên nhiễu bị kéo dài thành dao động chậm. Bộ lọc ngắn không loại được loại nhiễu
    này.
- **Rung camera** (phần chung của các track cùng bước) giải thích tối đa 21 % (x) và 38 % (y) phương sai phần dư. Đây là cận
  trên. Phần còn lại là nhiễu riêng của từng box.
- **Kiểm chứng định lượng.** Mô hình nhiễu (Gaussian, theo từng track) dự đoán 12.5 % số bước của vật đứng yên vượt ngưỡng
  \|g\| > 0.15. Trên 205.867 bước có tham chiếu \|g_ref\| < 0.05, **g thô vượt ngưỡng 12.3 %** (APPROACHING 6.7 %, MOVING_AWAY
  5.6 %). Mức độ nhiễu đo được giải thích gần hết số lần vượt ngưỡng của g thô trên vật đứng yên.
- **Chuyển động thật.** \|g\| trung vị 0.21/s, so với độ lệch chuẩn nhiễu 0.09/s, tức tỉ số tín hiệu/nhiễu khoảng 2.3 ở baseline
  0.3 s. Box nhỏ, conf trung bình và ban đêm có tỉ số kém hơn.

### 5b. Phát hiện ngoài tracker: phép bù camera làm lệch g
| Chỉ số (bước của đối tượng đã qua cổng, trong hành lang / vùng kề) | Giá trị | CI 95 % | Mẫu |
|---|---|---|---|
| g của builder − g thô (cùng công thức hai điểm), trung bình | −0.152/s | −0.160 đến −0.144 | 857.129 bước |
| … khi xe mình đang chạy (flow > 0.01) | **−0.193/s** | −0.201 đến −0.185 | 674.677 |
| … khi xe mình đứng yên | −0.001/s | −0.0014 đến −0.0007 | 182.452 |
| Vật đứng yên theo tham chiếu: g builder > 0.15 / < −0.15 | 4.5 % / **18.4 %** | 4.3–4.8 / 16.9–20.0 | 205.867 |
| Vật đứng yên theo tham chiếu: g thô > 0.15 / < −0.15 | 6.7 % / 5.6 % | 6.3–7.1 / 5.3–6.0 | 205.867 |

**Giải thích.**
- Homography được ước lượng trên nền ảnh. Khi xe tiến lên, nền "phóng to", và phép bù trừ đi mức phóng to đó. Vì vậy g của
  builder là tốc độ phóng to **so với cảnh tĩnh**. Tài liệu scene graph ghi đúng như vậy ("tương đối với cảnh").
- Nhưng quan hệ APPROACHING và MOVING_AWAY được định nghĩa là obj→ego, và `tau = 1/g` được trình bày là time-to-contact theo Lee.
  Hai đại lượng này đúng với tốc độ phóng to **thô**, tức so với camera.
- Ví dụ: một xe phía trước chạy cùng tốc độ với xe mình (khoảng cách không đổi) sẽ có g sau bù âm. Nó bị gắn MOVING_AWAY dù
  khoảng cách tới xe mình không đổi.
- **Biến thể chẩn đoán: builder giữ nguyên, chỉ không đưa biến đổi camera vào.**
  - Số bước có cạnh MOVING_AWAY mỗi phút: 210 → 101.
  - Số bước có cạnh APPROACHING mỗi phút: 218 → 345.
  - Nhấp nháy: MOVING_AWAY −8.0 điểm %, APPROACHING +4.2, nhóm động học không đổi (0.0, CI −0.3 đến +0.3).
  - Bằng chứng APPROACHING trước sự kiện: 90.1 % → 92.3 %.
- **Không có ground truth, nên chưa thể nói phiên bản nào đúng.** Đây là câu hỏi về ngữ nghĩa và cần quyết định trước khi làm C2b
  hoặc H3. Nó nằm trong builder của V4, không thuộc tracker hay V3.

## 6. Ngưỡng bật/tắt (5)
Các cổng của builder được đo trên từng đối tượng đang hiện diện; số lần chuyển được chuẩn hoá theo đối tượng-phút. Tử và mẫu đầy
đủ ở `gate_toggles` trong JSON.

| Cổng | Chuyển trạng thái / đối tượng-phút | Đảo lại trong ≤ 3 bước (chatter) | Sát ngưỡng lúc chuyển | Giảm khi làm mượt box | Giảm khi conf cố định |
|---|---|---|---|---|---|
| conf ≥ 0.30 | 20.3 (19.7–20.9) | 41 % | 77 % (± 0.05) | 0 % | → 0 |
| diện tích ≥ 0.002 | 7.2 (6.9–7.4) | 25 % | 96 % (± 25 %) | −28 % (chatter 25 % → 5 %) | 0 |
| vùng (hành lang / kề / ngoài) | 12.8 (12.4–13.3) | 3 % | 91 % (< 0.02) | −1 % | 0 |
| có vận tốc (cần box ở s−3) | 41.2 (40.5–42.1) | 25 % | — | 0 | 0; **lấp khoảng hở: −52 %** |
| g > 0.15 | 57.7 (56.6–58.7) | 45 % | 48 % (± 0.10) | **−40 %** (chatter 45 % → 28 %) | 0 |
| g < −0.15 | 61.5 (60.3–62.8) | 45 % | 52 % | −39 % | 0 |

**Nguyên nhân bật/tắt theo từng cổng:**
- **Cổng vận tốc:** chủ yếu do khoảng hở của track. Lấp khoảng hở loại được một nửa số lần chuyển.
- **Hai cổng g:** chủ yếu do nhiễu bbox. Làm mượt loại được 40 %.
- **Cổng conf:** dao động quanh 0.30 (77 % số lần chuyển xảy ra sát ngưỡng).
- **Cổng diện tích và cổng vùng:** đối tượng nằm sát ranh giới cố định. Đổi vùng hiếm khi đảo lại ngay (3 %), nên phần lớn là
  chuyển động thật qua ranh giới.

## 7. Lỗi tracking có thực sự gây ra nhấp nháy scene graph không (6)
Để không dừng ở mức "cùng xuất hiện", kiểm toán dùng hai mức bằng chứng.

**Mức 1: quy nguyên nhân theo cơ chế.**
- Builder là hàm tất định. Vì vậy với mỗi lần một cạnh tắt, có thể xác định **chính xác** điều kiện đã không thoả ở bước đó.
- Thứ tự ưu tiên: track vắng > không có vận tốc > cổng conf > cổng diện tích > rời vùng > đổi xe dẫn đầu > điều kiện động học.
- Với APPROACHING và MOVING_AWAY, lần tắt do điều kiện động học được tách thêm theo tham chiếu không nhân quả:
  - "nhiễu" nếu tham chiếu vẫn thoả điều kiện;
  - "thật hoặc sát ngưỡng" nếu tham chiếu không thoả.

Kết quả (cột cuối có CI 95 %):

| Lần nhấp nháy gây bởi | APPROACHING (8.195) | MOVING_AWAY (10.876) | POTENTIAL_CONFLICT (2.187) | Nhóm động học (CI 95 %) |
|---|---|---|---|---|
| Track vắng hoặc không có vận tốc (khoảng hở, phân mảnh) | 25.1 % | 26.0 % | 26.3 % | **30.5 %** (29.6–31.5) |
| … trong đó khoảng hở cùng id | 12.6 % | 13.7 % | 13.6 % | |
| Cổng conf / diện tích / vùng / xe dẫn đầu | 4.1 % | 10.3 % | 15.3 % | 19.2 % (18.4–19.9) |
| Điều kiện động học | 70.8 % | 63.7 % | 58.5 % | 50.3 % (49.1–51.5) |
| … do nhiễu (tham chiếu vẫn thoả) | **46.0 %** | 12.6 % | (không tách được) | 14.7 % (14.0–15.4) |
| … thật hoặc sát ngưỡng | 6.4 % | **39.6 %** | | |
| … không có tham chiếu (track ngắn) | 18.4 % | 11.5 % | | |

- FOLLOWING nhấp nháy chủ yếu do **đổi xe dẫn đầu** (31.8 %).
- **Giả thuyết, chưa đo trực tiếp:** phần lớn MOVING_AWAY "thật hoặc sát ngưỡng" là các trường hợp g dao động quanh ngưỡng sau
  khi bị phép bù kéo lệch. Giả thuyết này khớp với §5b: tham chiếu dùng box thô, còn builder dùng g đã bù.

**Mức 2: can thiệp phản thực tế.**
- Sửa track trong cache theo từng loại lỗi, rồi chạy lại builder **không đổi** trên cùng 1.276 video. Hiệu ứng là chênh lệch
  ghép cặp.
- Các phép sửa dùng thông tin tương lai (oracle), nên đây là **cận trên** của lợi ích có thể đạt được khi sửa loại lỗi đó, không
  phải một phương pháp triển khai được.

| Phép sửa | Nhấp nháy động học (gốc 23.6 %) | Δ (CI 95 %) | APPROACHING Δ | MOVING_AWAY Δ | POTENTIAL_CONFLICT Δ | Duy trì trung vị | APPROACHING trước sự kiện (638) |
|---|---|---|---|---|---|---|---|
| Gốc | 23.6 % | — | — | — | — | 0.2 s | 90.1 % |
| Lấp khoảng hở cùng id ≤ 1 s | 18.0 % | **−5.6** (−5.9; −5.4) | −3.3 | −5.0 | −2.9 | 0.2 s | 90.8 % |
| Gộp mảnh (đổi ID) | 23.3 % | −0.3 (−0.4; −0.2) | +0.1 | 0.0 | +0.1 | 0.2 s | 90.6 % |
| Làm mượt box (SG 11 bước) | 19.7 % | **−4.0** (−4.2; −3.7) | −6.4 | −5.8 | −2.3 | 0.3 s | 89.2 % |
| conf cố định theo track | 23.3 % | −0.3 (−0.4; −0.2) | −0.2 | −0.5 | −0.1 | 0.2 s | 90.4 % |
| **Tất cả** | **9.4 %** | **−14.2** (−14.6; −13.8) | −12.6 | −15.8 | −8.4 | **0.4 s** | 90.3 % |

**Kết luận về quan hệ nhân quả.**
- **Khoảng hở trong track gây nhấp nháy: đã chứng minh trong phạm vi builder**, ở cả hai mức.
  - Mức 1: 30.5 % số lần nhấp nháy là do track vắng hoặc thiếu vận tốc.
  - Mức 2: lấp khoảng hở giảm 5.6 điểm %.
- **Nhiễu bbox gây nhấp nháy: đã chứng minh trong phạm vi builder.**
  - Mức 1: 46 % nhấp nháy APPROACHING là do nhiễu.
  - Mức 2: làm mượt giảm 4.0 điểm %.
  - Mô hình nhiễu dự đoán đúng tỉ lệ vượt ngưỡng (12.5 % so với 12.3 %).
- **Đổi ID và dao động conf:** quan hệ nhân quả có, nhưng nhỏ (−0.3 điểm % mỗi loại).
- **Giới hạn của "nhân quả":**
  - Không có ground truth, nên chưa chứng minh được rằng mỗi lần nhấp nháy là *sai* so với thực tế.
  - Phép sửa giả định box sau khi sửa gần với sự thật hơn. Điều này hợp lý về vật lý (một vật tồn tại liên tục không biến mất
    trong 0.1 s), nhưng vẫn là giả định.
  - Nguyên nhân *phía trên* của khoảng hở (detector bỏ sót, hay liên kết thất bại do lọc conf 0.25 và tốc độ 10 Hz) **chỉ là tương
    quan hoặc giả thuyết**, chưa được kiểm chứng (§1).
- **Tín hiệu không bị phá:** bằng chứng APPROACHING trước sự kiện giữ nguyên ở 89–91 % qua mọi phép sửa.

**Theo nhóm** (tỉ lệ nhấp nháy trong số lần cạnh tắt, quan hệ gốc):
| Nhóm | APPROACHING | MOVING_AWAY | POTENTIAL_CONFLICT |
|---|---|---|---|
| Track ngắn (< 1 s) có / không | 21.2 % (8.328) / 18.7 % | 20.9 % / 28.8 % | 14.7 % / 19.1 % |
| **Track vừa mất (khoảng hở trong 1 s)** có / không | **25.3 %** (8.206) / 17.7 % | **32.0 %** / 26.7 % | **24.5 %** / 16.6 % |
| Xe mình rẽ có / không | 20.2 % (4.096) / 19.0 % | 26.4 % / 28.0 % | 15.9 % / 18.5 % |
| **Chuyển động ngang** có / không | **42.9 %** (3.494) / 17.0 % | 29.3 % / 27.8 % | 17.2 % / 18.5 % |

**Ánh sáng.** Ban đêm có track ngắn hơn (65 % < 1 s, so với 54 %) và nhiễu bbox lớn hơn (độ lệch chuẩn g 0.116 so với 0.090), nên
dự kiến nhấp nháy cao hơn. Nhấp nháy scene graph **chưa được tách theo ánh sáng** trong lần chạy này; đây là một giới hạn.

## 8. Nguyên nhân gốc, xếp hạng
| # | Nguyên nhân gốc | Ảnh hưởng (bằng chứng) | Độ tin cậy | Nằm ở đâu |
|---|---|---|---|---|
| 1 | **Khoảng hở ngắn trong track** (98/phút, 44 % dài 1 bước) làm track vắng hoặc thiếu box ở s−3, nên cạnh tắt | Lớn nhất: −5.6 điểm % (oracle), 30 % số lần nhấp nháy, cổng vận tốc −52 % | **Cao** cho chuỗi khoảng hở → nhấp nháy. **Thấp / trung bình** cho nguyên nhân phía trên (lọc conf 0.25 vô hiệu bước liên kết thứ hai; tracking ở 10 Hz): tương quan, chưa kiểm chứng | Đầu ra tracker v3; có thể xử lý phía V4 |
| 2 | **Nhiễu đo bbox có tương quan thời gian** (độ lệch chuẩn g ≈ 0.09 so với ngưỡng 0.15) | −4.0 điểm %; 46 % nhấp nháy APPROACHING; cổng g −40 %; mô hình dự đoán đúng 12.5 % so với 12.3 % | **Cao** | Box Kalman của v3; xử lý phía V4 |
| 3 | **Phép bù camera làm lệch g −0.19 khi xe chạy** (ngữ nghĩa "so với cảnh" khác obj→ego / TTC) | MOVING_AWAY trên vật đứng yên 18 % so với 6 %; khoảng một nửa số cạnh MOVING_AWAY; dời ngưỡng thực tế của cả hai quan hệ | **Cao** về độ lệch. **Chưa xác định** được phiên bản nào đúng (không có ground truth) | Builder V4 (không phải tracker) |
| 4 | **Định nghĩa quan hệ của builder** (đạo hàm hai điểm, duy trì 2 trong 3, ngưỡng cứng, xe dẫn đầu theo y2) | Sửa hoàn hảo tracking vẫn còn duy trì 0.4 s (< 0.8 s) và nhấp nháy 9.4 %; FOLLOWING 32 % do đổi xe dẫn đầu | **Cao** rằng sửa tracking một mình không đủ | Builder V4 |
| 5 | **Đổi ID / phân mảnh, dao động conf, track trùng do NMS tách theo lớp** | Có thật (12.7 lần nối/phút; conf 20 lần chuyển/phút, 77 % sát ngưỡng; 4.2 cặp trùng/phút) nhưng chỉ −0.3 điểm % mỗi loại | **Cao** rằng ảnh hưởng nhỏ tới scene graph | Tracker / detector v3 |

## 9. Đề xuất cải thiện độc lập với V3 frozen core (chưa triển khai)
**Ràng buộc quan trọng.** Track của v3 cũng là đầu vào của đặc trưng v3 đóng băng. Vì vậy không đổi tracker hay detector của v3.
Mọi đề xuất dưới đây là **xử lý phía V4 trên bản sao track**, chỉ dùng cho scene graph và phần giải thích; V3 vẫn nhận track gốc.

| # | Đề xuất | Nhắm vào nguyên nhân | Kỳ vọng (từ oracle) | Rủi ro |
|---|---|---|---|---|
| P1 | **Bắc cầu khoảng hở nhân quả trong V4:** giữ track vắng ≤ 2–3 bước bằng dự đoán vận tốc không đổi, đánh dấu "dự đoán" và giảm độ tin cậy; kinematics hai điểm dùng box gần s−3 nhất (s−2…s−4) thay vì đúng s−3 | 1 | ≤ −5.6 điểm % (nhân quả sẽ thấp hơn) | Giữ quan hệ cho vật đã thật sự biến mất; cần tiêu chí đăng ký trước |
| P2 | **Quyết định ngữ nghĩa của g cho quan hệ obj→ego:** dùng g thô, hoặc chỉ bù xoay / tịnh tiến mà không bù phóng to; giữ g "so với cảnh" làm một thuộc tính riêng | 3 | Đổi lượng APPROACHING / MOVING_AWAY rất lớn (§5b); nhấp nháy tổng không đổi | Ảnh hưởng mọi luật dùng g và tau; phải đánh giá lại R02 / R03; là điều kiện tiên quyết cho C2b và H3 |
| P3 | **Ngưỡng có xét nhiễu:** điều kiện g > ngưỡng + z·σ_g (σ_g ước lượng theo track, cao hơn với box nhỏ, ban đêm, conf trung bình) hoặc baseline dài hơn khi nhiễu lớn. Khác C2 (C2 làm mượt đều mọi trường hợp) | 2 | ≤ −4.0 điểm % | Trễ khi đổi hướng (bài học từ C2) |
| P4 | Hysteresis nhỏ cho cổng conf / diện tích (77–96 % số lần chuyển sát ngưỡng) | 5 (gate) | nhỏ (oracle conf −0.3 điểm %) | Thấp |
| P5 | Nối mảnh id phía V4 (IoU với box dự đoán) và gộp track trùng khác lớp | 5 | nhỏ (−0.3 điểm %) | Nối nhầm hai vật |
| P6 | **Thí nghiệm chẩn đoán (cần duyệt riêng):** chạy lại YOLO conf 0.1 + ByteTrack trên một mẫu video dev thô, chỉ để đo bao nhiêu khoảng hở được bước liên kết thứ hai cứu. Chỉ dùng cho một kênh nhận thức V4 tách biệt; không đổi cache hay đặc trưng v3 | 1 (nguyên nhân phía trên) | chưa biết | Chạy detector (tốn GPU); kết quả không dùng cho V3 |

**Hệ quả với kế hoạch tiếp theo:**
- **Mục tiêu duy trì ≥ 0.8 s không đạt được chỉ bằng sửa tracking** (oracle: 0.4 s). Mục tiêu này cần được xem lại, hoặc phải đi
  kèm thay đổi định nghĩa quan hệ trong builder.
- **C2b, nếu làm, nên dựa trên P1 + P2 + P3**, không phải làm mượt LSQ đơn thuần. Trước hết cần quyết định P2.

## 10. Giới hạn
- **Không có ground truth** cho box, danh tính hay quan hệ. Mọi chỉ số tracker là proxy, và mọi kết luận "sai" đều so với một
  tham chiếu không nhân quả, không phải sự thật.
- **Cache thiếu một số thông tin:**
  - không có detection chưa liên kết;
  - không có box detection thô (chỉ có trạng thái Kalman);
  - không có bộ ổn định lớp.
- **Phép sửa phản thực tế dùng tương lai**, và làm mượt có thể xoá cả chuyển động nhanh thật. Bằng chứng trước sự kiện không đổi,
  nhưng đó chỉ là một kiểm tra.
- **Nối mảnh dùng heuristic** (lan truyền box và IoU); độ nhạy được ghi ở phiên bản chặt (3.6/phút so với 12.7/phút).
- **Nhóm nhỏ:** xe hai bánh có 151 track, ban đêm 41 video. CI rộng.
- **Nhấp nháy scene graph chưa tách theo ánh sáng hay thời tiết.** Phần tracking và rung bbox đã có các nhóm này.
- Chỉ đo cấu hình mặc định `two_point`. C2 không được chạy lại.
