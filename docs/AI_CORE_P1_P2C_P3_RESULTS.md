# SafeDrive V4: Kết quả P1, P2c và P3 (đánh giá trên dev, theo đăng ký trước)

| | |
|---|---|
| Ngày | 2026-12-02 |
| Nhánh | `v4-ai-core` (sau `3fb39ae`) |
| Đăng ký trước | `docs/AI_CORE_P1_P2C_P3_PREREGISTRATION.md`, SHA-256 `e0bbce89d8730412005f222135b78882d31cd79b233e634926e56ea04f586a7a`. Viết và khoá lúc 15:07, trước mọi phép đo. Hash này có trong cả ba JSON |
| Kết quả | `experiments/v4/ai_core_benchmark/p1_track_bridging.json`, `p2c_ground_lateral.json`, `p3_adaptive_threshold.json` |
| Script | `safedrive_v4/evaluation/p1_track_bridging.py`, `p2c_ground_lateral.py`, `p3_adaptive_threshold.py` (tệp mới, chỉ để đánh giá) |
| Ràng buộc | Chỉ dev (1.276 video: 638 dương tính, 638 âm tính); **0 tệp held-out được mở**. Detector, tracker, builder, pipeline, policy, V3 và đầu vào V3 không đổi; E10 không chạy |

## 0. Kết luận
| Phần | Kết luận | Lý do chính |
|---|---|---|
| **P1** bắc cầu track (N = 2) | **KHÔNG ĐẠT** (5 / 9 tiêu chí) | Tiêm lỗi rất tốt: khôi phục đúng 98 %. Nhấp nháy giảm 3.2 điểm %. Nhưng 34.7 % số bước bắc cầu là "ma", 7.6 % bước cạnh chỉ nhờ dự đoán, số lần bắt đầu quan hệ trên video âm tính **tăng 10.4 %**, và cạnh sai / cạnh khôi phục là 0.16 |
| **P2c** chuyển động ngang trên mặt đường (G2) | **KHÔNG ĐẠT trên tổng hợp** (5 / 6). **Chưa xác minh được trên dev** | Recall CUTTING_IN 0.75 (< 0.80), dù precision 0.99 và vượt xa R0 / R1. Rất nhạy với giả định đường chân trời và với đáy box bị che. Trên dev, kiểm tra nhất quán khoảng cách cho thấy giả định hình học **không khớp** camera Nexar (chỉ 22 % trong [0.8, 1.25], trung vị 0.64) |
| **P3** ngưỡng theo nhiễu | **KHÔNG ĐẠT** (3 / 5) | Ở cùng ngân sách false positive, ngưỡng thích ứng **không** giảm nhấp nháy so với ngưỡng cố định: −0.07 điểm %, rồi −0.1 và 0.0 điểm % ở hai ngân sách thăm dò. TP của MOVING_AWAY thấp hơn |

Không phương án nào được coi là cải thiện. Theo đúng điều kiện đã duyệt, **chưa có cơ sở để thiết kế C2b từ P1 hoặc P3**. P2c gợi ý một hướng cho
CUTTING_IN / CROSSING, nhưng chỉ trên tổng hợp, và trên dev thì giả định hiệu chuẩn lại bị bác bỏ.

## 1. P1: bắc cầu track bằng dự đoán quá khứ
**Tiêm lỗi** (mẫu A2: 300 video, 11.730 lần xoá; ground truth nội tại):
| | L = 1 | L = 2 | L = 3 |
|---|---|---|---|
| Số bước bị xoá | 3.960 | 7.744 | 11.694 |
| N = 2: khôi phục đúng / sai / không khôi phục | 98.7 % / 0.3 % / 1.0 % | 97.6 % / 0.8 % / 1.5 % | 65.2 % / 0.5 % / 34.3 % (vượt N) |
| N = 2, L ≤ 2 | đúng **98.0 %** (97.5–98.4); sai **0.6 %** (0.5–0.8) | | |

Mức quan hệ, cửa sổ [đầu khoảng xoá, cuối khoảng xoá + 3], N = 2:
- 44.371 cạnh bị mất do xoá; bắc cầu khôi phục 33.086 (**74.6 %**);
- sinh 5.207 cạnh **không có ở bản gốc**, tức tỉ lệ cạnh sai / cạnh khôi phục là **0.157** (tiêu chí ≤ 0.10).
- Như vậy dự đoán vị trí rất tốt, nhưng box dự đoán vẫn làm nảy sinh quan hệ mới. Một nguyên nhân khả dĩ: box dự đoán trơn hơn box
  thật, nên đổi giá trị g và vận tốc.

**Trên dev** (1.276 video):
| Chỉ số | Gốc | N = 1 | **N = 2** | N = 3 |
|---|---|---|---|---|
| Bước bắc cầu / phút | — | 94 | **158** | 211 |
| Nhấp nháy nhóm động học | 23.6 % | 21.0 % | **20.5 %** (Δ −3.2 điểm %, CI −3.4 đến −3.0) | 20.5 % |
| Bước cạnh chỉ nhờ nút dự đoán | — | 4.5 % | **7.6 %** | 10.2 % |
| Bước cạnh do bắc cầu "ma" | — | 1.4 % | **2.8 %** | 4.1 % |
| Vật đứng yên: có APPROACHING / MOVING_AWAY (Δ so với gốc) | 16.5 % | +0.3 | **+0.4** (CI tới +0.47) | +0.5 |
| Video âm tính: số lần bắt đầu A / M / PC mỗi phút (thay đổi tương đối) | 241.7 | +6.0 % | **+10.4 %** | +13.9 % |
| APPROACHING trong 5 s trước sự kiện (638 video) | 90.1 % | 91.2 % | **91.2 %**; trung vị thay đổi thời điểm 0 s | 91.2 % |
| Đối chứng P6 (72 video): bước bắc cầu có detection thô IoU ≥ 0.5 | — | 68 % | **59 %** | 52 % |

**Phân loại bước bắc cầu (N = 2):**
- nối lại đúng danh tính 27.7 %;
- nối lại không nhất quán 2.1 %;
- quay lại muộn hơn cửa sổ 28.3 %;
- mất, thành id mới (phân mảnh) 7.2 %;
- **"ma" 34.7 %**: id không quay lại trong 30 bước và không có liên kết mảnh.
- 7.703 lần bắc cầu bị chặn vì box dự đoán trùng một track khác. Đây là nguy cơ tạo bản sao hoặc đổi id, đã được ngăn lại.

**Tiêu chí (N = 2):**

| Tiêu chí | Kết quả |
|---|---|
| a. Khôi phục đúng | ✓ |
| b. Khôi phục sai | ✓ |
| c. Cạnh sai / cạnh khôi phục | **✗** (0.157) |
| d. Nhấp nháy | ✓ (−3.2 điểm %) |
| e. Bước cạnh chỉ nhờ dự đoán | **✗** (7.6 % > 5 %) |
| f. Bước cạnh do bắc cầu "ma" | **✗** (2.8 % > 2 %) |
| g. Vật đứng yên | ✓ |
| h. Số lần bắt đầu trên video âm tính | **✗** (+10.4 % > 5 %) |
| i. Bằng chứng trước sự kiện | ✓ |

**Nhận định.**
- Bắc cầu làm scene graph trông ổn định hơn: nhấp nháy giảm 3.2 điểm %. Nhưng nó cũng sinh thêm quan hệ: trên video âm tính, số
  lần bắt đầu quan hệ tăng 10 %, và hơn một phần ba số bước bắc cầu là vật không quay lại.
- Theo nguyên tắc đã thống nhất, đây **không phải cải thiện**.
- N = 1 đạt e và f, nhưng vẫn trượt c và h. Nó chỉ được xem để đánh giá độ nhạy, không dùng để chọn.

## 2. P2c: chuyển động ngang trên mặt đường từ điểm tiếp đất
**Dữ liệu tổng hợp:** 51 tình huống × 20 seed = 1.020 lượt. Nhiễu mức 1 (M3), đường chân trời đúng.
| Phương án | MAE vận tốc ngang, Z ≤ 15 m (m/s) | Đúng dấu (\|v\| ≥ 0.5) | Sai số vị trí ngang (m) | CUTTING_IN P / R / F1 | CROSSING_PATH P / R / F1 | Độ trễ trung vị CUT / CROSS (s) |
|---|---|---|---|---|---|---|
| R0 (builder, không bù) | 1.26 | 0.75 | — | 0.80 / 0.07 / 0.12 | 0.01 / 0.00 / 0.00 | 0.0 / 0.8 |
| R1 est_urban (builder hiện tại) | 0.96 | 0.90 | — | 0.44 / 0.08 / 0.14 | – / 0.00 / 0.00 | 0.0 / – |
| R1 est_open | 0.98 | 0.87 | — | 0.28 / 0.09 / 0.13 | 0.00 / 0.00 / 0.00 | 0.0 / – |
| G1 | 0.37 | 0.90 | 0.21 | 0.99 / 0.74 / 0.85 | 1.00 / 0.88 / 0.94 | 0.2 / 0.2 |
| **G2** (G1 + bù xoay) | **0.21** | **0.97** | 0.21 | **0.99 / 0.75 / 0.86** | **1.00 / 0.88 / 0.94** | 0.1 / 0.2 |
| G3 (điểm tiếp đất qua H) | 0.29 | 0.93 | 0.21 | 0.99 / 0.74 / 0.85 | 1.00 / 0.90 / 0.95 | 0.1 / 0.15 |

- Tỉ lệ số đoạn sinh ra / số đoạn đúng của G2 là 1.00 (CUT) và 1.03 (CROSS).
- R0 và R1 gần như không phát hiện được cut-in và crossing theo luật vật lý: ngưỡng ảnh của builder quá cao so với tốc độ ngang thật.

**Độ nhạy của G2** (precision / recall):
| Điều kiện | CUTTING_IN | CROSSING_PATH | MAE ≤ 15 m |
|---|---|---|---|
| Nhiễu ×2 | 0.99 / 0.75 | 0.99 / 0.87 | 0.25 |
| Đường chân trời +1° | **0.82 / 0.53** | **0.69 / 0.67** | 0.32 |
| Đường chân trời −1° | 0.98 / **0.54** | 1.00 / 0.80 | 0.28 |
| Đáy box bị che 25 % | **0.68 / 0.50** | 1.00 / **0.59** | 0.27 |
| Homography est_open | 0.99 / 0.73 | 1.00 / 0.88 | 0.21 |

Theo khoảng cách (8 / 15 / 25 m), G2 có MAE 0.22 / 0.22 / 0.26 m/s và recall CUTTING_IN 0.73 / 0.74 / 0.78. Khi xe mình rẽ, MAE của
G2 là 0.41 m/s, so với R0 5.6 m/s.

**Tiêu chí G2 trên tổng hợp:**

| Tiêu chí | Kết quả |
|---|---|
| a. MAE vận tốc ngang | ✓ (0.21) |
| b. Đúng dấu | ✓ (0.97) |
| c. CUTTING_IN | **✗**: recall 0.75 < 0.80 (precision 0.99, F1 vượt R0 / R1) |
| d. CROSSING_PATH | ✓ |
| e. Độ trễ | ✓ |
| f. Số đoạn | ✓ |

→ **KHÔNG ĐẠT.**

**Trên dev (không có ground truth, chỉ kiểm tra tính hợp lý):**
- Điểm tiếp đất không hợp lệ: 12.6 % gần hoặc trên đường chân trời giả định; 3.8 % bị che; 0.1 % đáy bị cắt.
- **Nhất quán khoảng cách (xe):** khoảng cách tính từ điểm tiếp đất so với khoảng cách suy từ chiều cao box chỉ nằm trong [0.8, 1.25]
  ở **22.4 %** số bước (CI 20.9–23.9). Tỉ số có p10 / p50 / p90 = 0.26 / **0.64** / 1.42.
  - Kết quả này nghĩa là giả định đường chân trời 0.5 và độ cao camera 1.3 m **không phù hợp** với phần lớn camera Nexar, hoặc khác
    nhau giữa các video. Đây chính là điều kiện mà độ nhạy ±1° cho thấy G2 phụ thuộc mạnh.
- Video âm tính (số lần bắt đầu mỗi phút; G2 so với builder):
  - CUTTING_IN: **7.6 so với 5.5** (cao hơn);
  - CROSSING_PATH: 0.67 so với 0.41.
- Nhấp nháy: G2 thấp hơn (CUTTING_IN 7.2 % so với 15.9 %; CROSSING_PATH 16.8 % so với 33.7 %).
- **Kết luận theo quy tắc đã đăng ký: chưa xác minh được trên dev.** Ngoài ra, kiểm tra nhất quán còn cho thấy giả định hiệu chuẩn bị vi
  phạm trên dữ liệu thật.

## 3. P3: ngưỡng động học theo nhiễu từng track
**Thiết kế.** Cross-fit 5 fold theo video. Chạy builder một lần trên 1.276 video, được 1.94 triệu bước-nút. g thô là đại lượng chính.

**Vấn đề của quy tắc đăng ký trước** (ghi nhận, **không** sửa bản đăng ký):
- AD = max(0.15, z · sd_g) và BF = t ≥ 0.15 không bao giờ cho nhiều false positive hơn B0.
- Vì vậy quy tắc "lấy giá trị nhỏ nhất trong ngân sách của B0" luôn chọn t = 0.15 và z = 0.5, và cả BF lẫn AD gần trùng với B0.
- Phép so sánh đăng ký trước được báo cáo đúng như vậy. Ngoài ra có thêm hai ngân sách **thăm dò, không đăng ký trước**: 0.75× và 0.5×
  mức FP của B0, để so sánh có thông tin.

| Ngân sách FP | Tham số chọn (5 fold) | FP APPROACHING / MOVING_AWAY | Nhấp nháy A + M | AD − BF nhấp nháy (CI) | AD − BF TP (A / M) | Video âm tính, số lần bắt đầu/phút (AD so với BF) |
|---|---|---|---|---|---|---|
| **B0 (đăng ký trước)** | BF t = 0.15; AD z = 0.5 | AD 3.24 % / 2.58 % (B0 3.34 % / 2.70 %) | B0 22.05 %, AD 21.99 % | −0.07 điểm % (−0.13; 0.00) | −0.4 / **−1.0** điểm % | −0.85 % |
| 0.75× (thăm dò) | t = 0.18; z = 1.0 | 2.46 % / 1.88 % | BF 21.6 %, AD 21.5 % | −0.10 (−0.34; +0.15) | +0.6 / **−1.7** | +1.2 % |
| 0.5× (thăm dò) | t = 0.22; z = 1.5 | 1.60 % / 1.23 % | BF 20.9 %, AD 20.8 % | 0.00 (−0.33; +0.34) | +0.6 / **−3.5** | +1.9 % |

**Tiêu chí (đăng ký trước, g thô):**

| Tiêu chí | Kết quả |
|---|---|
| a. FP | ✓ |
| b. Nhấp nháy | **✗** |
| c. TP | **✗** (MOVING_AWAY −1.04 điểm %) |
| d. Video âm tính | ✓ |
| e. Bằng chứng trước sự kiện | ✓ |

→ **KHÔNG ĐẠT.**

- Trên g của builder (chỉ để tham khảo) kết quả tương tự: nhấp nháy AD − BF −0.16 điểm %.

**Nhận định.**
- Ở cùng ngân sách false positive, ngưỡng thích ứng theo nhiễu **không** tốt hơn việc nâng ngưỡng cố định, và làm mất TP của
  MOVING_AWAY.
- Ngay cả nâng ngưỡng cố định từ 0.15 lên 0.22 cũng chỉ giảm nhấp nháy 1.2 điểm %.
- Như vậy nhấp nháy của quan hệ động học **không** được giải quyết bằng cách điều chỉnh ngưỡng. Điều này khớp với M3: nhấp nháy đến từ
  khoảng hở track và độ dao động của chuỗi g quanh bất kỳ ngưỡng nào, không phải từ vị trí của ngưỡng.

## 4. Sai lệch so với đăng ký trước và các điểm cần biết
1. **P3:** quy tắc chọn tham số bị suy biến (xem §3). Kết quả đăng ký trước được báo cáo nguyên vẹn. Hai ngân sách thăm dò được ghi rõ là
   **không đăng ký trước**, và không cho kết luận đạt hay không.
2. **P2c:** bản đăng ký ghi "homography bước-tới-bước" cho G2 nhưng không nói rõ dùng bộ ước lượng nào. Script dùng **est_urban làm chính**
   và báo cáo est_open ở phần độ nhạy, trong đó kết quả gần như giống nhau.
3. **Lỗi phát hiện ở bản chạy thử, trước khi có kết quả chính thức:**
   - P2c: nhiễu tâm box dùng nhầm toạ độ y; lỗi ghi JSON.
   - P1: chỉ số video âm tính khi mẫu không có video âm tính.
   - P3: kích thước mảng.

   Các lỗi này đã được sửa trước lượt chạy chính thức. Không có tiêu chí hay tham số nào thay đổi.
4. **Đối chứng P6** chỉ là đối chứng: detection thô không phải ground truth. Nhãn vật đứng yên hay đang chuyển động trên dev đến từ tham
   chiếu không nhân quả, không phải ground truth.
5. **Tái lập:** cả ba script tất định. Chạy lại cả ba vào tag tạm cho kết quả **trùng khớp hoàn toàn** với tệp gốc (chỉ khác tag, thời điểm
   tạo và thời gian chạy). Các tệp tạm đã được xoá, và script không ghi đè artifact gốc.

## 5. Hệ quả cho C2b
- **P1:** bắc cầu thuần bằng dự đoán không đủ an toàn. Nếu thử lại, cần đi kèm điều kiện có bằng chứng quan sát cho bước bắc cầu (ví dụ
  detection điểm thấp của P6, vốn hỗ trợ 59 % bước bắc cầu ở N = 2) để giảm bắc cầu "ma". Đó sẽ là một thiết kế mới, cần đăng ký mới.
- **P3:** không nên đưa ngưỡng thích ứng vào C2b. Hướng làm mượt hoặc đổi định nghĩa quan hệ (M3, mục 8.4) vẫn là lựa chọn còn mở.
- **P2c:** hướng điểm tiếp đất cho CUTTING_IN / CROSSING_PATH có tiềm năng trên tổng hợp. Nhưng nó **phụ thuộc hiệu chuẩn**: đường chân
  trời, độ cao camera, và điểm tiếp đất không bị che. Trước khi dùng cần một cách ước lượng đường chân trời theo từng video, và một kiểm
  chứng có nhãn trên video thật. Hiện chưa có dữ liệu như vậy.
