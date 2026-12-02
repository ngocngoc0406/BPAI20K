# SafeDrive V4: Đăng ký trước cho P1, P2c và P3 (chỉ đánh giá trên dev)

| | |
|---|---|
| Ngày | 2026-12-02. Viết **trước** khi chạy bất kỳ phép đo nào của P1, P2c hay P3 |
| Nhánh | `v4-ai-core` (sau `3fb39ae`) |
| Ràng buộc | Chỉ dev; không đọc held-out; không sửa detector, tracker, builder, pipeline, policy hay V3; không đổi đầu vào V3; không chạy E10; chưa commit trước khi được duyệt |
| Cách khoá | SHA-256 của tệp này được ghi vào mọi JSON kết quả. Nếu tệp bị sửa sau khi chạy, hash sẽ không khớp |

**Quy tắc chung:**
- Mọi tham số ghi dưới đây là **cố định**. Không chọn lại sau khi xem kết quả.
- Một phương án chỉ được coi là **đạt** nếu thoả **mọi** tiêu chí của nó.
- Giảm nhấp nháy mà tăng quan hệ sai, giảm độ đặc hiệu hoặc làm trễ bằng chứng thì **không** được coi là cải thiện.
- Không có ground truth thật trên dev. Đại lượng thay thế nào cũng ghi rõ là đại lượng thay thế.
- CI = bootstrap theo cụm video, 2.000 lần lấy mẫu lại, 95 %.

## P1: bắc cầu track bằng dự đoán quá khứ
**Thuật toán** (phía V4, trên **bản sao** track của cache; builder không đổi, chỉ nhận box dự đoán như một detection):
- Điều kiện bắc cầu: track vắng ở bước s, đã có ≥ 3 bước quan sát, box quan sát cuối không chạm mép ảnh (theo định nghĩa border
  của M3), và số bước đã bắc cầu liên tiếp < N.
- Box dự đoán: ngoại suy tuyến tính của cx, cy, log w, log h. Đường thẳng được khớp bằng bình phương tối thiểu trên ≤ 5 bước
  **quan sát** gần nhất (chỉ quá khứ, không dùng bước dự đoán). conf = conf quan sát cuối.
- Không bắc cầu nếu box dự đoán có IoU ≥ 0.5 với một track quan sát khác ở cùng bước. Trường hợp này được ghi là "bị chặn bởi
  track khác".
- Khi id quay lại, ngừng bắc cầu. **Quyết định bắc cầu không dùng tương lai.** Thông tin tương lai chỉ dùng để đánh giá.
- **N = 2 là phương án chính.** N = 1 và N = 3 chỉ báo cáo để xem độ nhạy, không dùng để chọn.

**Phân loại mỗi bước được bắc cầu (chỉ để đánh giá):**
1. Được dự đoán, không có detection (mọi bước bắc cầu đều thuộc loại này).
2. Nối lại đúng danh tính: cùng id quay lại ngay sau đợt bắc cầu, và box dự đoán ngoại suy tới bước quay lại có IoU ≥ 0.5 với
   box quan sát.
3. Nối lại không nhất quán, có thể sai danh tính: id quay lại nhưng IoU < 0.5. Hoặc trong đợt bắc cầu có một track khác (id mới)
   chồng lên box dự đoán với IoU ≥ 0.5, tức tạo bản sao hoặc nguy cơ đổi id.
4. Không khôi phục: id không quay lại trong 30 bước, và không có liên kết mảnh M3. Đây là bắc cầu "ma".

Thêm hai đại lượng:
- Số bước cạnh động học mà nút nguồn là nút dự đoán, tức quan hệ **chỉ được duy trì nhờ dự đoán**.
- Trên 72 video của P6: tỉ lệ bước bắc cầu có detection thô (conf ≥ 0.10) với IoU ≥ 0.5. Đây là **đối chứng, không phải ground
  truth**.

**Phép tiêm lỗi** (có ground truth nội tại):
- Dữ liệu: các đoạn track liền mạch ≥ 15 bước, không bị cắt mép, trong mẫu A2 (300 video dev, rng 3).
- Xoá L ∈ {1, 2, 3} bước liên tiếp, mỗi đoạn tối đa một lần cho mỗi 15 bước, rng 11.
- Với mỗi bước bị xoá, đo ba tỉ lệ:
  - khôi phục đúng: box dự đoán có IoU ≥ 0.5 với box thật đã xoá;
  - khôi phục sai: có dự đoán nhưng IoU < 0.5;
  - không khôi phục.
- Mức quan hệ, trên cửa sổ [đầu khoảng xoá, cuối khoảng xoá + 3]: so cạnh của track bị xoá giữa ba bản (gốc, đã xoá, đã xoá rồi
  bắc cầu):
  - cạnh khôi phục = có ở bản gốc và ở bản bắc cầu, nhưng không có ở bản đã xoá;
  - cạnh sai = có ở bản bắc cầu nhưng không có ở bản gốc.

**Tiêu chí đạt (N = 2), phải thoả tất cả:**
| # | Tiêu chí | Ngưỡng |
|---|---|---|
| P1-a | Tiêm lỗi, L ≤ 2: tỉ lệ khôi phục đúng | ≥ 0.80 |
| P1-b | Tiêm lỗi, L ≤ 2: tỉ lệ khôi phục sai | ≤ 0.10 |
| P1-c | Tiêm lỗi: cạnh sai / cạnh khôi phục | ≤ 0.10; và cạnh khôi phục ≥ 50 % số cạnh mất do xoá |
| P1-d | Dev (1.276 video): nhấp nháy nhóm động học (bắc cầu − gốc) | ≤ −2.0 điểm %, cận trên CI < 0 |
| P1-e | Bước cạnh động học chỉ nhờ nút dự đoán | ≤ 5 % số bước cạnh động học |
| P1-f | Bước cạnh động học do bắc cầu "ma" (loại 4) | ≤ 2 % số bước cạnh động học |
| P1-g | Vật đứng yên theo tham chiếu (\|g_ref\| < 0.05): tỉ lệ APPROACHING hoặc MOVING_AWAY | không tăng quá +0.5 điểm % (cận trên CI của chênh lệch) |
| P1-h | Video âm tính: số lần **bắt đầu** đoạn APPROACHING / MOVING_AWAY / POTENTIAL_CONFLICT mỗi phút | không tăng quá 5 % (ước lượng điểm, tương đối) |
| P1-i | Video dương tính: tỉ lệ có APPROACHING trong 5 s trước sự kiện | ≥ gốc − 1 điểm %; trung vị chênh lệch thời điểm bắt đầu (ghép cặp) ≤ 0 s |

## P2c: chuyển động ngang trên mặt đường từ điểm tiếp đất của box
**Đại lượng so sánh:**
- R0: vx thô của builder (không bù), với luật của builder.
- R1: vx hiện tại của builder (bù đầy đủ, mô phỏng v3: `est_urban` và `est_open`), với luật của builder.
- **G1:** vị trí ngang trên mặt đường X/h = (x_c − 0.5) · (16/9) / (y_b − y_h).
  - Điểm tiếp đất là trung điểm cạnh đáy box. Pixel vuông, nên tiêu cự tự triệt tiêu.
  - y_h = 0.5 (giả định đường chân trời), h = 1.3 m (giả định chiều cao camera).
  - Vận tốc là hệ số góc bình phương tối thiểu nhân quả trên 0.5 s quá khứ (≥ 4 điểm), trong hệ xe mình.
- **G2:** G1 trừ phần do xe mình xoay. Độ dịch ngang của điểm (0.5, y_h) qua homography bước-tới-bước được đổi thành độ dịch ngang
  ở độ sâu của vật.
- **G3:** điểm tiếp đất ở s−3 được ánh xạ bằng homography tích luỹ **hiện có**, rồi lấy chênh lệch X/h với hiện tại chia cho 0.3 s.
- Điểm tiếp đất **không hợp lệ** khi: đáy box bị cắt (y_b > 0.995), y_b − y_h < 0.02, hoặc box bị một box khác có đáy thấp hơn
  che (IoU ≥ 0.2). Khi đó G1 / G2 / G3 không cho giá trị và không sinh quan hệ.

**Luật vật lý dùng cho G\* và cho nhãn đúng** (cùng luật duy trì 2/3 như builder):
- Làn xe mình: \|X\| < 1.8 m. Làn bên: 1.8 ≤ \|X\| < 5.4 m. Chỉ xét Z ≤ 30 m.
- **CUTTING_IN:** xe trong làn bên, tốc độ ngang hướng vào ≥ 0.5 m/s, và (\|X\| − 1.8) / tốc độ ≤ 1.5 s.
- **CROSSING_PATH:** người đi bộ hoặc xe đạp, \|X\| < 5.4 m, \|tốc độ ngang\| ≥ 0.5 m/s, và (\|X\| < 1.8 hoặc đang đi vào).
- Nhãn đúng dùng vị trí và vận tốc ngang **riêng** thật của vật (lat_own, theo P2b).

**Tình huống tổng hợp** (cùng hình học P2 / P2b, 20 seed mỗi tình huống):
- Xe mình: đứng yên, thẳng 10 m/s, rẽ 0.15 rad/s.
- Vật: đứng yên (làn bên, lề đường), đi ngang (người), đổi làn vào (xe nhanh hơn, cùng tốc độ, chậm hơn), tiến gần theo chiều dọc,
  và xe làn bên cùng tốc độ.
- Khoảng cách lúc đánh giá: khoảng 8, 15, 25 m.
- Chuyển động ngang bắt đầu ở t = 1.0 s để đo độ trễ.
- **Nhiễu box:**
  - mức 1 (M3 dev): σ log w = σ log h = 0.012, σ tâm = 0.008 × √(diện tích box);
  - mức 2: gấp đôi.
- **Độ nhạy:**
  - sai giả định đường chân trời ±1°, tương đương y_h ± 0.0155;
  - đáy box bị che 25 % chiều cao (điểm tiếp đất sai);
  - homography `est_urban` và `est_open`.

**Chỉ số** (theo bảng tiêu chí đã thống nhất):
- MAE vị trí ngang (m) và MAE vận tốc ngang (m/s);
- tỉ lệ đúng dấu khi \|vận tốc thật\| ≥ 0.5 m/s;
- precision, recall và false positive của CUTTING_IN và CROSSING_PATH;
- độ trễ phát hiện so với lúc nhãn đúng bắt đầu;
- nhấp nháy (số đoạn so với số đoạn đúng) và độ nhạy theo khoảng cách.

**Tiêu chí đạt trên dữ liệu tổng hợp (G2 là phương án chính, nhiễu mức 1, đường chân trời đúng):**
| # | Tiêu chí | Ngưỡng |
|---|---|---|
| P2c-a | MAE vận tốc ngang (m/s), các tình huống ≤ 15 m | ≤ 0.30 |
| P2c-b | Đúng dấu khi \|v\| ≥ 0.5 m/s | ≥ 0.90 |
| P2c-c | CUTTING_IN: precision / recall (theo bước) | ≥ 0.85 / ≥ 0.80, và hơn R0 lẫn R1 ở F1 |
| P2c-d | CROSSING_PATH: precision / recall (theo bước) | ≥ 0.85 / ≥ 0.80, và hơn R0 lẫn R1 ở F1 |
| P2c-e | Độ trễ phát hiện (trung vị, theo tình huống có sự kiện) | ≤ 0.6 s |
| P2c-f | Số đoạn sinh ra / số đoạn đúng | ≤ 1.5 |

**Trên dev** (1.276 video): không có ground truth cho vị trí hay vận tốc ngang. Chỉ đo được tính nhất quán và tính hợp lý:
- Khoảng cách từ điểm tiếp đất so với khoảng cách suy từ chiều cao box (xe, giả định cao 1.5 m): tỉ lệ bước xe có tỉ số trong
  [0.8, 1.25].
- Video âm tính: số lần bắt đầu đoạn CUTTING_IN / CROSSING_PATH mỗi phút (G2 so với builder hiện tại).
- Nhấp nháy của các quan hệ này.
- Tỉ lệ điểm tiếp đất không hợp lệ.

Quy tắc kết luận đã chốt trước:
- Kể cả khi các chỉ số dev hợp lý, kết luận về độ chính xác trên dữ liệu thật vẫn là **"chưa xác minh được trên dev"**.
- P2c chỉ được ghi là "đạt trên tổng hợp" nếu P2c-a…f đều đạt.

## P3: ngưỡng động học theo nhiễu từng track
**Dữ liệu:**
- Một lượt chạy builder **mặc định** trên 1.276 video dev, lưu chuỗi theo nút.
- Luật APPROACHING / MOVING_AWAY được tính lại **bên ngoài** builder: cùng cổng (conf, diện tích, có vận tốc, hành lang hoặc làn
  bên) và cùng luật duy trì 2 / 3.

**Đại lượng g:**
- **Chính:** g hai điểm thô, không bù. P2 cho thấy đây là ngữ nghĩa đúng cho quan hệ obj→ego.
- **Phụ:** g hiện tại của builder (có bù).
- Tham chiếu không nhân quả g_ref (định nghĩa của C2) chỉ dùng để đánh giá.

**Ba phương pháp:**
- **B0:** ngưỡng cố định 0.15 (hiện tại).
- **BF:** ngưỡng cố định t, chọn trên fold huấn luyện để **cùng ngân sách false positive** với B0.
- **AD:** ngưỡng thích ứng max(0.15, z · sd_g).
  - sd_g = s3 / 0.3, với s3 = 1.4826 · MAD(Δ₃ log √A) trên ≤ 20 bước quan sát **quá khứ** của track (cần ≥ 6 hiệu).
  - Track chưa đủ dữ liệu dùng trung vị sd_g của fold huấn luyện.
  - z được chọn trên fold huấn luyện để cùng ngân sách false positive với B0.

**Chọn tham số:**
- 5 fold theo video (rng 2026), lưới cố định: t ∈ {0.15, 0.16, …, 0.40}, z ∈ {0.50, 0.75, …, 4.00}.
- **Ngân sách false positive:** tỉ lệ bước-đối tượng đã qua cổng có tham chiếu đứng yên (\|g_ref\| < 0.05) mà quan hệ được sinh ra.
  Tính riêng cho APPROACHING và MOVING_AWAY, bằng mức của B0 trên fold huấn luyện.
- Lấy giá trị nhỏ nhất của t hoặc z có FP trên fold huấn luyện ≤ ngân sách.
- Chỉ số được tính trên fold giữ lại (cross-fit). **Không hiệu chỉnh trên dữ liệu đánh giá.**

**Chỉ số:**
- FP theo đại lượng thay thế;
- TP theo đại lượng thay thế: tỉ lệ bước có g_ref > 0.15 sinh APPROACHING, và g_ref < −0.15 sinh MOVING_AWAY;
- nhấp nháy và thời gian duy trì;
- video âm tính: bước cạnh và số lần bắt đầu đoạn APPROACHING / MOVING_AWAY mỗi phút;
- video dương tính: bằng chứng APPROACHING trong 5 s trước sự kiện, và thời điểm bắt đầu.

**Tiêu chí đạt (AD so với BF, trên g thô, cross-fit), phải thoả tất cả:**
| # | Tiêu chí | Ngưỡng |
|---|---|---|
| P3-a | FP trên fold giữ lại so với B0 (APPROACHING và MOVING_AWAY) | ≤ B0 + 0.5 điểm % |
| P3-b | Nhấp nháy (APPROACHING + MOVING_AWAY), AD − BF | ≤ −2.0 điểm %, cận trên CI < 0 |
| P3-c | TP, AD − BF | ≥ −1.0 điểm % |
| P3-d | Video âm tính: số lần bắt đầu đoạn mỗi phút, AD so với BF | không cao hơn quá 5 % (tương đối) |
| P3-e | Bằng chứng trước sự kiện: tỉ lệ AD so với BF | ≥ BF − 1 điểm %; trung vị chênh lệch thời điểm bắt đầu (ghép cặp) ≤ +0.1 s |

AD so với B0 và kết quả trên g của builder được báo cáo để tham khảo, không dùng để kết luận đạt hay không.
