# SafeDrive V4: Đăng ký trước vòng 2, ổn định nhấp nháy của quan hệ scene graph

| | |
|---|---|
| Trạng thái | **KHOÁ** (2026-12-02). Người dùng uỷ quyền quyết định. Phụ lục A đạt 9 / 9; Phụ lục B đã sinh. SHA-256 của tệp này được ghi trong `experiments/v4/ai_core_benchmark/round2_prereg_lock.json` và trong mọi kết quả. Mọi thay đổi sau khoá chỉ được ghi vào mục sai lệch của báo cáo kết quả, không sửa tệp này |
| Ngày | 2026-12-02 |
| Nhánh | `v4-ai-core` (sau `3d1c7e8`) |
| Cơ sở | Phân rã nhấp nháy (`experiments/v4/ai_core_benchmark/flicker_decomposition.json`). Tín hiệu dao động (c) chiếm 46.4 % tổng thể và 59–64 % ở APPROACHING / MOVING_AWAY. Hở track (a) chiếm 16 %, lên khoảng 30 % nếu tính cả hở ở bước s−3, và 25 % ở CUTTING_IN / CROSSING. Đổi ID (b) 7 %. FOLLOWING: 28 % do đổi xe dẫn đầu |
| Bài học từ vòng 1 | C2: hysteresis kèm grace ở tầng builder làm trễ và mất bằng chứng. P1: bắc cầu bằng box dự đoán sinh quan hệ "ma". P3: quy tắc "giá trị nhỏ nhất trong ngân sách" bị suy biến, và nâng ngưỡng không giảm được nhấp nháy |
| Sửa lần 1 | Sửa rò rỉ hộp khoá (§1, §2.6); định nghĩa BF (§2.5); quy tắc ổn định giữa các fold (§2.7); đặc tả khoá B1–B5 (§3.2); tách `logical_end_step` và `online_visible_end_step` (§2.4); khoá quy trình tiêm lỗi (§4.3). Ngưỡng đạt / bác bỏ **không đổi** |
| Sửa lần 3 (trước khi khoá; Claude quyết định theo uỷ quyền của người dùng, 2026-12-02) | (1) Nhánh A: đặc tả bước quay lại khi vận tốc chưa có vì cửa sổ s−3 rơi vào khoảng hở (§4.2, "Quay lại sau khoảng hở"). (2) Nhánh A dùng tín hiệu của builder, nên A0 = cạnh của builder; B dùng g / v thô như §2.1 (§4.2). (3) M8 đo trên cài đặt từng bước (§2.6). (4) Kỳ vọng của S2 trong Phụ lục A được viết chính xác trước khi chạy. Ngưỡng, seed, fold, ngân sách và tiêu chí **không đổi** |
| Sửa lần 2 (nhất quán) | BF ngoài lưới thì B-2 "không đánh giá được" (§2.5, §3.4); LB không chạy lại để kiểm tra tái lập, tái lập chỉ trên DEV80 / tổng hợp (§1, §6, §8); tách M5 thành ba kết cục, có ánh xạ ngưỡng A-6 (§2.6, §4.3, §4.5); đặc tả T3 (§4.3); đơn vị và hiệp phương sai của Kalman B4 (§3.2); ghi rõ hysteresis khởi tạo (§3.2). Ngưỡng, seed, fold, ngân sách và tiêu chí **không đổi** |

## 0. Ràng buộc
- Chỉ dùng dev: 1.276 video có cache v3 (train + val + dev_new). **Không mở hay đọc held-out**; một hook kiểm tra đếm mọi lần mở tệp, và kết quả phải bằng 0. **Không chạy E10.**
- **Không sửa:**
  - V3 frozen core;
  - mặc định `two_point`;
  - builder, tracker, detector, pipeline, warning policy;
  - ngưỡng hiện hành;
  - kết quả và protocol E9 / E10 đã khoá.
- Phương pháp mới chỉ nằm trong **lớp hậu xử lý tách riêng** (`safedrive_v4/evaluation/`). Lớp này đọc snapshot của builder mặc định, hoặc track trong cache, rồi tính lại luật quan hệ bên ngoài builder.
- Không dùng tương lai trong thuật toán. Tương lai chỉ được dùng cho tham chiếu đánh giá và cho phân loại sau sự việc.
- Detection thô của P6 **không phải ground truth**; chỉ được dùng làm đối chứng (A3).
- Kết quả chỉ áp dụng cho dev Nexar và các đại lượng thay thế định nghĩa dưới đây.

## 1. Chia dữ liệu, tách phát triển và hộp khoá
- **Hộp khoá (LB):** 20 % video dev, khoảng 255 video. Chọn bằng `numpy.random.default_rng(20261202)`, phân tầng theo (nhãn dương / âm) × (ánh sáng Normal / Twilight / Dark / Bright). Trong mỗi tầng lấy `round(0.2·n)` video; tầng có < 5 video thì toàn bộ vào phần phát triển.
- **Phần phát triển (DEV80):** 80 % còn lại, chia 4 fold theo video (`default_rng(2026)`, cùng cách phân tầng).
- **Mọi chia tách đều theo video.** Không có bước hay cửa sổ nào của cùng một video nằm ở hai phía.

**Phân tách chỉ số:**
| Loại | Dữ liệu | Dùng để |
|---|---|---|
| **Chỉ số phát triển** (DEV-) | Chỉ DEV80 | Mọi quy tắc chọn (§3.3, §4.4, §5), mọi ràng buộc khả thi, chọn BF (§2.5), phép tiêm lỗi để chọn (§4.3), đánh giá độ ổn định giữa các fold (§2.7), báo cáo cross-fit |
| **Chỉ số hộp khoá** (LB-) | Chỉ LB | **Chỉ** tiêu chí đạt / bác bỏ (B-1…B-9, A-1…A-8, F-1a…e) và phân tích theo nhóm trên LB |

- Không chỉ số nào dùng để chọn được tính trên LB, kể cả M3 / M4 và mọi ràng buộc của nhánh A.

**Đóng băng trước khi chấm LB:**
- Mọi cấu hình cuối, gồm phương pháp, tham số, ngưỡng BF, N, δ và m, được ghi vào `round2_frozen_config.json`. SHA-256 của tệp này được ghi lại **trước** lượt chấm LB.
- Script chấm LB:
  - chỉ đọc `round2_frozen_config.json`;
  - không chứa đoạn code chọn tham số nào;
  - từ chối chạy nếu hash của bản đăng ký hoặc của tệp cấu hình khác hash đã ghi.

**LB chỉ được chấm một lần**, sau khi cấu hình cuối đã được đóng băng.
- Chạy lại chỉ được phép khi có lỗi kỹ thuật làm script dừng trước khi ghi bất kỳ chỉ số nào. Mọi lần chạy, kể cả lần lỗi, được ghi vào nhật ký kèm thời điểm.
- Sau khi có số liệu LB, không được đổi cấu hình hay tiêu chí.
- **Không chạy lại LB để kiểm tra tái lập.** Tính tất định của script chấm được kiểm tra **trước** lượt chấm LB, như sau:
  - chạy chính script chấm, với `round2_frozen_config.json`, hai lần trên DEV80 vào tag tạm, và yêu cầu trùng khớp;
  - chạy hai lần trên dữ liệu tổng hợp của Phụ lục A, và yêu cầu trùng khớp.

## 2. Định nghĩa dùng chung
### 2.1 Quan hệ, luật và đối chứng
- Luật của builder mặc định được tái tạo bên ngoài builder, gồm: cổng (có vận tốc, conf ≥ 0.30, diện tích ≥ 0.002, vùng hoặc xe dẫn đầu), ngưỡng, và duy trì "đúng ở bước hiện tại và ≥ 2 trong 3 bước gần nhất; bước khoá không được đánh giá tính là sai".
- **Đối chứng B0 / A0 / F0 = luật mặc định trên cùng đầu vào.** Kết quả tái tạo phải khớp **100 %** với cạnh của builder trên DEV80 (đối chiếu trên g của builder); nếu không khớp thì dừng.
- **Đại lượng g chính** cho APPROACHING / MOVING_AWAY / tau: g hai điểm thô (P2). g của builder là phân tích phụ.
- POTENTIAL_CONFLICT dùng vận tốc ảnh thô (P2b).
- Phương pháp mới **chỉ thay điều kiện động học** (tín hiệu và / hoặc trạng thái). Cổng và luật duy trì 2 / 3 giữ nguyên.

### 2.2 Nhấp nháy
- Một lần nhấp nháy: khoá (nguồn, đích, quan hệ) tắt, rồi bật lại trong ≤ 3 bước. Tỉ lệ = số lần nhấp nháy / số đoạn kết thúc.
- Thêm các lần đổi ID theo định nghĩa của phân rã nhấp nháy (IoU ≥ 0.3, hoặc khoảng cách tâm ≤ 0.5·√diện tích và tỉ lệ kích thước trong [0.67, 1.5], trong ≤ 10 bước).
- Tính trên **dòng thời gian hiển thị online** (§2.4).

### 2.3 Tham chiếu không nhân quả (đại lượng thay thế, không phải ground truth)
- g_ref, vx_ref, vy_ref: hiệu trung bình của cửa sổ [t+0.5, t+1.0] s và [t−1.0, t−0.5] s trên box không bị cắt (định nghĩa C2).
- **Nhãn thay thế:**
  - APPROACHING dương: g_ref > 0.15;
  - MOVING_AWAY dương: g_ref < −0.15;
  - âm: |g_ref| < 0.05;
  - vùng 0.05 ≤ |g_ref| ≤ 0.15 bị bỏ qua.
  - POTENTIAL_CONFLICT dương nếu điều kiện mặc định đúng khi thay g_ref, vx_ref, vy_ref vào; âm nếu điều kiện sai và |g_ref| < 0.05.

### 2.4 Hai thời điểm kết thúc
- **`logical_end_step`:** bước đầu tiên mà quan hệ, theo logic của phương pháp, được coi là không còn hiệu lực. Với A2, nếu đối tượng không quay lại, đây là bước bắt đầu hở (đóng hồi tố).
- **`online_visible_end_step`:** bước đầu tiên mà một hệ thống chạy online **ngừng hiển thị** quan hệ.
  - B, F, A0: trùng với `logical_end_step`.
  - A2 / A2b (không quay lại): `online_visible_end_step` = bắt đầu hở + N.
  - A1: toàn bộ đầu ra trễ N bước. Trạng thái tại bước logic s được hiển thị ở bước thật s + N.
- **Chỉ số dùng thời điểm nào:**
| Chỉ số | Dòng thời gian |
|---|---|
| M1 nhấp nháy, M3 số lần bắt đầu trên video âm tính, M4 độ đặc hiệu | **Online hiển thị.** Với A1, trạng thái hiển thị là trạng thái logic dời N bước; số lần bật / tắt bằng nhau |
| M2 precision / recall (B, F theo tham chiếu; A theo tiêm lỗi) | **Online hiển thị, căn theo chỉ số bước logic.** Các bước giữ hiển thị mà đối tượng không quay lại được tính là dương giả. Độ trễ cố định N của A1 không tính vào M2 mà tính vào M6 |
| M6 độ trễ xuất hiện | Bước thật bắt đầu hiển thị (A1 cộng N) − bước bắt đầu của tham chiếu |
| M6 độ trễ biến mất | **`online_visible_end_step`** − kết thúc tham chiếu (chỉ số chính). `logical_end_step` − kết thúc tham chiếu được báo kèm |
| A-3 (giữ mà đối tượng không quay lại) | Số bước hiển thị trong [`logical_end_step`, `online_visible_end_step`) / tổng số bước-quan hệ hiển thị |
| M7 bằng chứng trước sự kiện | Bước thật bắt đầu hiển thị |

### 2.5 BF: ngưỡng cố định ở cùng ngân sách false positive
- **Lưới:**
  - APPROACHING / MOVING_AWAY: t ∈ {0.15, 0.16, …, 0.40} (26 giá trị). Điều kiện là g > t, hoặc g < −t.
  - POTENTIAL_CONFLICT: ngưỡng tau τ ∈ {2.0, 1.9, …, 1.0} (11 giá trị, chặt dần). Điều kiện "chạm vùng ego" giữ mặc định.
- **Chọn** (chỉ trên DEV80, theo từng quan hệ):
  - Gọi FP_sel là FP (M4) của cấu hình B cuối, tính trên toàn DEV80.
  - BF = giá trị **đầu tiên theo thứ tự lưới** (t tăng dần; τ giảm dần) có DEV-FP ≤ FP_sel.
  - Nếu hoà về FP, giá trị đầu tiên theo thứ tự lưới thắng. Quy tắc này tất định.
- **Không có giá trị phù hợp** (cả giá trị chặt nhất vẫn có DEV-FP > FP_sel):
  - gắn cờ **`BF ngoài lưới`**;
  - **không** có đối chứng cùng FP; giá trị chặt nhất không được dùng thay;
  - **B-2 ghi "không đánh giá được"**;
  - theo §3.4, quan hệ đó **không thể được tuyên bố đạt toàn bộ tiêu chí B**;
  - các tiêu chí B khác vẫn được chấm và báo cáo như bình thường.
- **BF đóng băng** cùng cấu hình B (§1). **Không chọn lại trên LB.**
- Cùng quy tắc áp cho BF trong từng fold cross-fit (chỉ để báo cáo).

### 2.6 Chỉ số bắt buộc
CI = bootstrap theo cụm video, 2.000 lần lấy mẫu lại, 95 %. Tiền tố DEV- / LB- theo §1.

| # | Chỉ số | Định nghĩa |
|---|---|---|
| M1 | Tỉ lệ nhấp nháy | §2.2, theo từng quan hệ |
| M2 | Precision / recall (thay thế) | B, F: theo bước-đối tượng trên nhãn §2.3. A: theo bước-quan hệ trên **phép tiêm lỗi** (§4.3). **CUTTING_IN / CROSSING / INTERACTING trên video thật không có nhãn: "chưa đo được"** (§7) |
| M3 | Quan hệ sai trên video âm tính | Số lần bắt đầu mỗi phút trên các video âm tính **của phần đang đo** (DEV80 khoảng 510 video; LB khoảng 128). B / F thêm: số lần bắt đầu trái tham chiếu mỗi phút (bắt đầu tại bước có nhãn âm) |
| M4 | Độ đặc hiệu | 1 − tỉ lệ bước-đối tượng có nhãn âm mà quan hệ được hiển thị (FP = 1 − M4) |
| M5 | Kết cục danh tính | A, trên các lần tiêm T2 / T3 (§4.3). Mỗi lần tiêm có đúng một kết cục: **`correct_identity_recovery`**, **`safe_abstention`**, **`wrong_identity_association`**, hoặc `unclassified` (định nghĩa ở §4.3). Giữ rồi đóng quan hệ **không** được tính là khôi phục đúng ID |
| M6 | Độ trễ xuất hiện / biến mất | §2.4; chỉ với đoạn tham chiếu ≥ 3 bước. Báo trung vị và p90 |
| M7 | Bằng chứng APPROACHING trước sự kiện | Tỉ lệ video dương tính có APPROACHING hiển thị trong [t_sự kiện − 5 s, t_sự kiện), và chênh lệch thời điểm bắt đầu (ghép cặp với đối chứng) |
| M8 | Chi phí | Thời gian xử lý thêm mỗi bước (ms), trung bình và p95. Đo trên cùng máy, các phương pháp xen kẽ theo video, trong cùng tiến trình. Phần ổn định tín hiệu (B) và máy trạng thái giữ (A, F) được cài **từng bước một**, như chạy online. Thời gian = thời gian của phần đó ở mỗi bước khung; phần luật dùng chung với đối chứng không tính vào. p95 lấy trên các bước khung |

### 2.7 Ổn định lựa chọn giữa 4 fold (chỉ DEV80)
Với mỗi fold k (k = 1…4), chạy quy tắc chọn (§3.3, §4.4, §5) trên 3 fold còn lại, được cấu hình c_k hoặc "không khả thi". Cấu hình cuối c* được chọn trên **toàn bộ** DEV80.

- **Không ổn định về phương pháp:**
  - Gọi M* là phương pháp của c*. Phương pháp được xác định bằng ID: B1, B2, B3, B4, B5; A1, A2, A2b; F-1.
  - Đếm số fold có phương pháp của c_k **khác** M*. "Không khả thi" tính là khác.
  - Nếu số này **≥ 3** thì kết quả là "**không kết luận được**".
- **Biên lưới:** chỉ định nghĩa cho tham số có **≥ 3 giá trị** trong lưới; tham số có 2 giá trị không xét biên.
| Phương pháp | Tham số có biên (giá trị biên) | Không xét biên |
|---|---|---|
| B1 | α (0.3, 0.7) | — |
| B2 | — | m (2 giá trị) |
| B3 | — | θ_off, d (đều 2 giá trị) |
| B4 | q (0.25, 4) | — |
| B5 | — | α, θ_off (đều 2 giá trị); d cố định |
| A1 / A2 / A2b | — | N (2 giá trị) |
| F-1 | δ (0.01, 0.04) | m (2 giá trị) |
- **Không ổn định về biên:** ≥ 3 trong 4 c_k nằm ở biên, tức có ít nhất một tham số có biên mang giá trị biên. Kết quả là "**không kết luận được**". c* nằm ở biên chỉ bị gắn cờ, không tự nó gây "không kết luận được".
- "Không kết luận được" **không** được tính là đạt. Tiêu chí này cố định, không đổi sau khi xem kết quả.

### 2.8 Quy tắc thiếu dữ liệu
- Track < 3 bước, hoặc thiếu box ở s−3: không có g, không sinh quan hệ (như builder).
- Bước không có tham chiếu: bị loại khỏi M2 / M4, nhưng vẫn tính trong M1 / M3.
- Video không có quan hệ loại đang xét: đóng góp 0 vào cả tử lẫn mẫu.
- Homography không hợp lệ: dùng ma trận đơn vị.
- Fold không có sự kiện: bỏ chỉ số đó cho fold ấy và ghi lại.
- **LB có < 30 đoạn tham chiếu của một quan hệ** (với A: < 30 đoạn quan hệ ở A0): quan hệ đó **"không đủ dữ liệu để kết luận"**, không tính là đạt.
- **Chỉ số tiêm lỗi có mẫu số bằng 0** (bổ sung trước khi khoá, sau lượt chạy đầu của Phụ lục A). Ví dụ: không có lần tiêm T1 nào đủ điều kiện, hoặc không có lần tiêm T3 nào có vật cạnh tranh. Khi đó chỉ số là "**không đánh giá được**", **không** được thay bằng 0 hay 1.
  - Khi chọn tham số (§4.4), ràng buộc dùng chỉ số đó coi cấu hình là **không khả thi** (thận trọng).
  - Khi chấm LB (A-5, A-6), quan hệ đó là "**không đủ dữ liệu để kết luận**".

### 2.9 Phân tích theo nhóm (chỉ mô tả; báo cáo trên LB, kèm số tương ứng trên DEV80; bỏ nhóm < 30 đoạn)
- khoảng cách thay thế: tertile của √diện tích box, với ranh giới tertile tính trên DEV80;
- ánh sáng: Normal / Twilight / Dark;
- chuyển động camera: đứng yên (flow ≤ 0.01), đi thẳng, rẽ (|flow_dx_median| > 0.02);
- chất lượng track: tuổi < 1 s, có hở trong 1 s gần nhất, tertile nhiễu bbox (s3 theo M3; ranh giới tính trên DEV80).

## 3. Nhánh B: ổn định tín hiệu động học (APPROACHING, MOVING_AWAY, POTENTIAL_CONFLICT)
### 3.1 Giả thuyết và đối chứng
- **H-B:** phần nhấp nháy loại (c) đến chủ yếu từ dao động ngắn hạn của g quanh ngưỡng: trung vị độ sâu g lọt qua ngưỡng là 0.055, biên độ trung vị 0.30.
- Làm mượt nhân quả, hoặc hysteresis kèm thời gian tối thiểu cho mỗi trạng thái, sẽ giảm nhấp nháy ở cùng FP nhiều hơn so với chỉ nâng ngưỡng. Đồng thời không làm giảm recall MOVING_AWAY quá 2 điểm % và không làm trễ bằng chứng.
- **Đối chứng:** B0 (luật mặc định trên g thô) và BF (§2.5).

### 3.2 Đặc tả khoá B1–B5
**Quy tắc chung:**
- Tín hiệu đầu vào theo từng track id.
  - g hai điểm thô: gₜ = (√(Aₜ / Aₜ₋₃) − 1) / 0.3, chỉ có khi track có box ở t và t−3.
  - vx, vy hai điểm thô: hiệu tâm box giữa t và t−3, chia 0.3.
- **Đoạn liên tục:** dãy bước mà track có box ở **mọi** bước liên tiếp.
  - Track hở ≥ 1 bước: mọi trạng thái của phương pháp (EMA, bộ đệm trung vị, trạng thái hysteresis, bộ đếm, Kalman) bị **reset**.
  - Reset cũng xảy ra ở bước đầu của track.
- **Khởi tạo sau reset:** giá trị đầu tiên có định nghĩa của tín hiệu khởi tạo trạng thái.
  - EMA: g̃ = g.
  - Trung vị: bộ đệm chỉ chứa giá trị này.
  - Hysteresis: trạng thái OFF, bộ đếm = d, nên có thể bật ngay. **Đây là chủ đích của thiết kế:** bộ đếm ban đầu = d cho phép chuyển OFF → ON ngay ở tín hiệu hợp lệ đầu tiên thoả gₜ > θ_on. Thời gian tối thiểu vì thế chỉ hạn chế các lần chuyển **sau** lần chuyển đầu, và không làm trễ lần xuất hiện đầu tiên của quan hệ.
- **Bước có box nhưng chưa có g** (không có box ở t−3, ví dụ ít hơn 3 bước kể từ đầu track): trạng thái không đổi và không có quan hệ. g, vx, vy có định nghĩa **khi và chỉ khi** có box ở t và t−3, giống cổng vận tốc của builder, kể cả khi giữa hai bước đó có khoảng hở. Reset trạng thái chỉ ảnh hưởng tới **bộ làm mượt và máy trạng thái**, không ảnh hưởng tới việc g có định nghĩa hay không.
- **Cổng và luật duy trì 2 / 3 giữ nguyên.** Phương pháp chỉ thay "điều kiện động học đúng tại bước t".

| ID | Tín hiệu và điều kiện | Lưới |
|---|---|---|
| B1 | EMA: g̃ₜ = α·gₜ + (1 − α)·g̃ₜ₋₁ (trong đoạn liên tục). Điều kiện: g̃ₜ > 0.15 (APPROACHING) hoặc g̃ₜ < −0.15 (MOVING_AWAY) | α ∈ {0.3, 0.5, 0.7} |
| B2 | Trung vị của ≤ m giá trị g có định nghĩa gần nhất trong đoạn liên tục (ít hơn m thì lấy trung vị của số đang có). Điều kiện như B1 | m ∈ {3, 5} |
| B3 | Hysteresis trên gₜ, theo từng (track, quan hệ). Xem quy tắc riêng bên dưới | θ_on = 0.15 (cố định); θ_off ∈ {0.05, 0.10}; d ∈ {2, 3} |
| B4 | g, vx, vy tính bằng công thức hai điểm trên **box đã qua Kalman** (bước t và t−3). Điều kiện như B0 | q ∈ {0.25, 1, 4} |
| B5 | EMA (như B1) rồi hysteresis (như B3) trên g̃ | α ∈ {0.5, 0.7} × θ_off ∈ {0.05, 0.10}; d = 2 cố định |

**Hysteresis (B3, B5):**
- Trạng thái ∈ {OFF, ON}.
- **Bộ đếm** = số bước có g định nghĩa trong đoạn liên tục kể từ lần chuyển trạng thái gần nhất. Bộ đếm tăng 1 mỗi bước như vậy, và về 0 ngay khi chuyển trạng thái.
- **Chuyển trạng thái với APPROACHING:**
  - OFF → ON nếu gₜ > θ_on **và** bộ đếm ≥ d;
  - ON → OFF nếu gₜ < θ_off **và** bộ đếm ≥ d.
- **Bằng nhau** (gₜ = θ) không gây chuyển trạng thái (so sánh chặt).
- **MOVING_AWAY:** đối xứng, dùng −gₜ.
- **Điều kiện động học tại t** = (trạng thái = ON).

**Kalman (B4):**
- Mô hình: bốn chiều độc lập (cx, cy, log w, log h), mỗi chiều là vận tốc không đổi với trạng thái [p, v].
  - Δt = (bước hiện tại − bước trước) / 10. Trong đoạn liên tục, Δt = 0.1.
  - F = [[1, Δt], [0, 1]].
  - Q = (a·√q)²·[[Δt⁴/4, Δt³/2], [Δt³/2, Δt²]], với a = 0.05 /s² cho tâm và 0.3 /s² cho log kích thước.
- **Đơn vị:**
  - cx, cy là toạ độ ảnh chuẩn hoá: cx theo bề rộng ảnh, cy theo chiều cao ảnh, đều trong [0, 1] (như cache v3);
  - log w, log h là logarit tự nhiên của bề rộng và chiều cao box đã chuẩn hoá (không đơn vị);
  - vận tốc tính theo đơn vị đó trên giây.
- **R là ma trận hiệp phương sai đo, dùng σ²** (một chiều nên R vô hướng):
  - R = (0.007·√Aₜ)² cho cx và cy, với Aₜ = w·h là diện tích chuẩn hoá của box hiện tại, chặn dưới 1e−6;
  - R = 0.012² cho log w và log h (theo M3).
- **P₀ là ma trận hiệp phương sai trạng thái ban đầu:** P₀ = diag(R₀, 1.0), trong đó R₀ là R tại lần đo đầu tiên, còn 1.0 là phương sai của vận tốc ban đầu (đơn vị²/s²).
- **Khởi tạo:** p = đo đầu tiên, v = 0.
- **Box không hợp lệ** (w ≤ 0, h ≤ 0, hoặc có toạ độ không hữu hạn): coi là **không có quan sát** ở bước đó, tức là track hở, và áp quy tắc reset. Box có diện tích dương nhưng < 1e−6 vẫn dùng được; khi tính R, diện tích được chặn dưới 1e−6.
- **Track hở:** reset, không dự đoán qua khoảng hở.
- **Đầu ra:** box từ trạng thái hậu nghiệm.
- **q = 4 không phải mặc định;** q được chọn theo §3.3.

**Áp dụng cho POTENTIAL_CONFLICT.** Điều kiện mặc định là (chạm vùng ego: |x + vx·1.5 − 0.5| < 0.20 và y + vy·1.5 > 0.75, khi đối tượng ở hành lang hoặc vùng kề) **hoặc** (tau = 1/g < 2.0 và đối tượng ở hành lang).
- **B1 / B2 / B5:** cùng bộ làm mượt (cùng α hoặc m) áp **độc lập** cho g, vx và vy, rồi đưa vào điều kiện mặc định.
- **B4:** g, vx, vy đều tính từ box Kalman.
- **B3 / B5:** hysteresis áp cho **cả điều kiện PC**.
  - Điều kiện bật = điều kiện mặc định.
  - Điều kiện tắt = điều kiện mặc định **nới lỏng** bởi λ = θ_off / 0.15 (θ_off = 0.10 cho λ = 2/3; θ_off = 0.05 cho λ = 1/3):
    - tau < 2.0 / λ (3.0 s hoặc 6.0 s);
    - |x + vx·1.5 − 0.5| < 0.20 + (0.15 − θ_off) (0.25 hoặc 0.30);
    - y + vy·1.5 > 0.75 − (0.15 − θ_off) (0.70 hoặc 0.65).
  - Trạng thái chuyển ON → OFF khi điều kiện tắt **sai** và bộ đếm ≥ d. Chuyển OFF → ON khi điều kiện bật **đúng** và bộ đếm ≥ d.
  - B5: tín hiệu đi vào hysteresis là g, vx, vy đã qua EMA.

### 3.3 Quy tắc chọn (chỉ DEV80, riêng từng quan hệ)
1. **Ràng buộc khả thi** (tính trên dữ liệu chọn: DEV80 cho c*, 3 fold cho c_k):
   - DEV-FP ≤ DEV-FP(B0);
   - DEV-recall ≥ DEV-recall(B0) − 2.0 điểm %;
   - trung vị độ trễ xuất hiện tăng ≤ 0.2 s so với B0.
2. Trong các cấu hình khả thi của **mọi** phương pháp B1–B5, chọn cấu hình có **DEV-nhấp nháy thấp nhất**. Hoà: theo thứ tự B1 < B2 < B3 < B4 < B5, rồi theo thứ tự lưới.
   - (Sửa trước khi khoá, sau lượt chạy 3 của Phụ lục A: bản trước dùng DEV-M8 làm tiêu chí phân xử hoà đầu tiên. Thời gian đo được dao động theo lần chạy, làm lựa chọn **không tái lập được**, nên bị bỏ. M8 vẫn được chấm ở B-9.)
3. **Không có cấu hình khả thi:** "BÁC BỎ, không có cấu hình khả thi". Không lùi về B0.
4. Mỗi quan hệ chỉ có **một** cấu hình cuối. Giữa ba quan hệ, tiêu chí CI của B-1 dùng hiệu chỉnh Holm (α tổng 0.05).
5. Lưới đã loại mọi cấu hình tương đương B0: không có α = 1, m = 1, θ_off = θ_on, hay d = 0.

### 3.4 Tiêu chí đạt (chỉ LB; theo từng quan hệ; tất cả phải đạt; không đổi so với bản trước)
| # | Tiêu chí | Ngưỡng |
|---|---|---|
| B-1 | Nhấp nháy, so với B0 | Giảm ≥ 3.0 điểm %; cận trên CI (Holm) < 0 |
| B-2 | Nhấp nháy, so với BF (§2.5, đóng băng từ DEV80) | Giảm ≥ 2.0 điểm %; cận trên CI < 0. Nếu `BF ngoài lưới`: "**không đánh giá được**" (không phải đạt) |
| B-3 | FP (M4), so với B0 | Không tăng quá 0.3 điểm % (cận trên CI của chênh lệch) |
| B-4 | Recall thay thế, so với B0 | Giảm ≤ 2.0 điểm % với mọi quan hệ, **riêng MOVING_AWAY giảm ≤ 2.0 điểm %** (ước lượng điểm), và cận dưới CI ≥ −3.0 điểm % |
| B-5 | Precision thay thế | ≥ B0 − 1.0 điểm % |
| B-6 | Video âm tính: số lần bắt đầu mỗi phút, và số lần bắt đầu trái tham chiếu mỗi phút | Không cao hơn B0 (ước lượng điểm), cận trên CI ≤ +3 % |
| B-7 | Độ trễ xuất hiện | Trung vị tăng ≤ 0.2 s; p90 tăng ≤ 0.5 s |
| B-7b | Độ trễ biến mất (`online_visible_end_step`) | Trung vị tăng ≤ 0.3 s |
| B-8 | Bằng chứng APPROACHING trước sự kiện (chỉ APPROACHING) | Tỉ lệ ≥ B0 − 1.0 điểm %; trung vị chênh lệch thời điểm bắt đầu ≤ +0.1 s; p90 ≤ +0.5 s |
| B-9 | Chi phí | Thêm ≤ 0.5 ms / bước trung bình và ≤ 1.0 ms p95 |

**Điều kiện bác bỏ** (cho quan hệ đó):
- (i) Không có cấu hình khả thi.
- (ii) Một trong B-1…B-9 không đạt trên LB.
- (iii) B-2 không đạt, kể cả khi B-1 đạt.
- (iii-b) B-2 "không đánh giá được" (`BF ngoài lưới`). Kết quả không phải bác bỏ, nhưng **không được tuyên bố đạt toàn bộ tiêu chí B**. Báo cáo ghi "đạt B-1, B-3…B-9 (nếu có), B-2 không đánh giá được".
- (iv) Không ổn định theo §2.7: kết quả "không kết luận được".
- (v) Nhấp nháy giảm nhưng số lần bắt đầu trái tham chiếu trên video âm tính tăng.

## 4. Nhánh A: giữ quan hệ khi mất quan sát (CUTTING_IN, CROSSING_PATH, INTERACTING_WITH)
### 4.1 Giả thuyết và đối chứng
- **H-A:** ở các quan hệ này, khoảng 25 % nhấp nháy là do hở track: 25.1 % với CUTTING_IN, 25.2 % với CROSSING_PATH, 25.7 % với INTERACTING_WITH. Ngoài ra 14–18 % thuộc loại (d) do thiếu vận tốc vì hở ở s−3 (CUTTING_IN 17.2 %, CROSSING 14.3 %, INTERACTING 18.2 %).
- Giữ trạng thái **ở tầng quan hệ**, không sinh box dự đoán và không cập nhật tín hiệu, sẽ giảm nhấp nháy mà không tạo quan hệ "ma" hay quan hệ chỉ nhờ dự đoán.
- **Đối chứng:** A0 (luật mặc định).

### 4.2 Phương pháp
| ID | Phương pháp | Tham số |
|---|---|---|
| A1 | **Bắc cầu có xác nhận.** Khoảng hở của một track chỉ được lấp, cho **trạng thái quan hệ** (giữ nguyên trạng thái tại bước trước hở; không tạo box), nếu cùng ID xuất hiện lại trong ≤ N bước. Đầu ra online trễ N bước (§2.4) | N ∈ {2, 3} |
| A2 | **Giữ ở tầng quan hệ.** Khi đối tượng vắng, quan hệ đang hiển thị chuyển sang "giữ". Trong lúc giữ: không khởi tạo quan hệ mới cho đối tượng đó, không cập nhật g hay v, không có box dự đoán. Cùng ID quay lại trong ≤ N bước thì tiếp tục, và bước quay lại được đánh giá bình thường. Không quay lại thì `logical_end_step` = bắt đầu hở, còn `online_visible_end_step` = bắt đầu hở + N | N ∈ {2, 3} |
| A2b | Như A2, cho phép **nối lại sang ID mới** khi trong ≤ N bước xuất hiện một track mới mà box đầu tiên khớp box cuối của đối tượng (IoU ≥ 0.3, hoặc khoảng cách tâm ≤ 0.5·√diện tích và tỉ lệ kích thước trong [0.67, 1.5]). Nhiều ứng viên khớp: lấy IoU lớn nhất; hoà thì lấy track bắt đầu sớm nhất. Không áp dụng cho INTERACTING_WITH | N ∈ {2, 3} |
| A3 | (Tuỳ chọn, chỉ trên các video P6 thuộc phần đang đo) A2, kèm gắn detection điểm thấp (0.10–0.25) vào **track đang có** nếu IoU với box cuối ≥ 0.5. **Không khởi tạo track.** Chỉ báo cáo đối chứng, không dùng để kết luận và không tham gia chọn | N = 2 |

**Tín hiệu của nhánh A.** A dùng chính vận tốc và vùng của snapshot builder mặc định. Vì vậy **A0 = cạnh CUTTING_IN / CROSSING_PATH / INTERACTING_WITH của builder**, và phải khớp 100 %. Phương pháp A chỉ thay trạng thái hiển thị và bộ đệm duy trì 2 / 3, không thay tín hiệu.

**Quay lại sau khoảng hở** (A1, A2, A2b):
- Trong lúc giữ, bộ đệm duy trì 2 / 3 của khoá bị **đóng băng**: không thêm "sai" cho các bước vắng.
- Khi đối tượng quay lại (cùng ID; hoặc ID mới với A2b), vận tốc hai điểm chưa có trong tối đa k = 3 bước, vì box ở s−3 nằm trong khoảng hở. Trong các bước đó, khoá **tiếp tục ở trạng thái giữ** (hiển thị như trước, bộ đệm đóng băng). Các bước này được ghi là "giữ có quan sát, chưa có tín hiệu".
- Ở bước đầu tiên có vận tốc, luật được đánh giá bình thường, nối tiếp bộ đệm đã đóng băng. Nếu quan hệ không còn hợp lệ, `logical_end_step` = bước đó.
- Tổng thời gian giữ (vắng + chờ tín hiệu) tối đa là N + 3 bước. Quá giới hạn thì đóng như trường hợp không quay lại.
- Các bước "giữ có quan sát, chưa có tín hiệu" **không** thuộc loại (3), vì đối tượng đã quay lại, nhưng được báo cáo riêng.

**Phân loại mỗi bước giữ hoặc lấp:**
- (1) duy trì với đúng ID: cùng ID quay lại, hoặc (chỉ A2b) nối lại đúng sang ID mới của cùng đối tượng;
- (2) duy trì với sai ID: chỉ A2b, chỉ đo được trên tiêm lỗi;
- (3) duy trì chỉ nhờ trạng thái giữ mà đối tượng không quay lại: các bước hiển thị trong [`logical_end_step`, `online_visible_end_step`);
- (4) không khôi phục được.

### 4.3 Quy trình tiêm lỗi (khoá)
**Phạm vi.**
- **Tập chọn:** sinh trên DEV80; dùng cho quy tắc chọn và cho cross-fit.
- **Tập chấm:** sinh trên LB; chỉ dùng cho A-5, A-6. Cả hai tập sinh bằng cùng quy trình và cùng seed gốc.

**Đoạn đủ điều kiện:**
- Track liền mạch ≥ 15 bước, mọi box không chạm mép (tiêu chí border của M3) và không bị cắt.
- **Có quan hệ:** ở bản gốc chưa tiêm, track có ≥ 1 quan hệ A (CUTTING_IN, CROSSING_PATH hoặc INTERACTING_WITH) hiển thị tại bước bắt đầu tiêm. Đây là tầng chính.
- **Không điều kiện:** không cần có quan hệ. Tầng phụ, như P1.

**Ba loại tiêm, độc lập, mỗi loại trên một bản sao riêng của dữ liệu, không kết hợp:**
| Loại | Cách tạo | Số lượng |
|---|---|---|
| T1 xoá | Xoá L bước liên tiếp, L ~ Đều{1, 2, 3} | Mỗi đoạn chia thành các khối 15 bước liên tiếp từ đầu đoạn. Mỗi khối đầy đủ có tối đa 1 lần tiêm; vị trí bắt đầu = đầu khối + Đều{5, …, 14 − L} |
| T2 đổi ID giả | Từ bước u, gán ID mới = (ID lớn nhất trong video) + 1000 + số thứ tự cho phần đuôi của track. Không xoá bước nào | Đoạn ≥ 20 bước; u ~ Đều{8, …, độ dài − 8} tính từ đầu đoạn; 1 lần mỗi đoạn |
| T3 đổi ID có vật gần | Đặc tả bên dưới | 1 lần mỗi đoạn đủ điều kiện |

**Đặc tả T3** (đối tượng A, đoạn liên tục của A, bước u lấy như T2):
1. **Điều kiện, xét trên dữ liệu trước khi tiêm:**
   - A có box ở cả u, u+1 và u+2;
   - tại bước u có một track thật C ≠ A với IoU(box A, box C) ∈ (0.1, 0.5) hoặc khoảng cách tâm ≤ 1.0·√diện tích A;
   - **C được xác định từ dữ liệu trước tiêm.** Nhiều ứng viên thì lấy IoU lớn nhất; hoà thì lấy ID nhỏ nhất.
2. **Lưu trước khi xoá:** box gốc của A tại u và u+1 được ghi vào danh sách tiêm, để làm ground truth.
3. **Tiêm:** xoá box của A tại u và u+1. Từ **u+2** trở đi, phần đuôi của A mang ID mới = (ID lớn nhất trong video) + 1000 + số thứ tự. Track C không bị sửa.
4. **Ground truth theo danh tính đối tượng gốc:**
   - các quan hệ đúng sau tiêm là quan hệ của A ở bản gốc, nay mang ID mới;
   - nối sang C (hoặc bất kỳ track nào khác ngoài ID mới) là **nối nhầm**.
5. **C biến mất:** nếu C không được quan sát tại u+2 thì không còn ứng viên cạnh tranh lúc nối lại.
   - Lần tiêm vẫn được giữ và vẫn tính vào M5.
   - Nó được gắn cờ `no_competitor_at_relink`, và **bị loại khỏi mẫu số của tỉ lệ nối nhầm** của T3.
   - Tỉ lệ nối nhầm được báo cáo cả có lẫn không có các lần tiêm này.

**Giới hạn:**
- Tối đa 3 lần tiêm mỗi track cho mỗi loại, tối đa 20 lần mỗi video cho mỗi loại.
- Duyệt track theo ID tăng dần và khối theo thời gian. Dừng khi đạt giới hạn.
- Các lần tiêm cùng loại trong một bản sao cách nhau ≥ 15 bước, và không chồng nhau.

**Seed:**
- `default_rng(11 + int(video_id))`, đổi theo loại: +0 cho T1, +100000 cho T2, +200000 cho T3.
- Hàm sinh tất định, chỉ phụ thuộc track trong cache và seed.

**Danh sách tiêm dùng chung:**
- Danh sách cụ thể (video, track, bước, L, loại, ID mới, track C) được sinh **một lần** cho mỗi tập.
- Lưu thành `round2_injection_manifest_{dev80,lb}.json`, ghi SHA-256.
- **Mọi phương pháp và mọi N dùng chung danh sách này.**
- Danh sách cho DEV80 được sinh **sau khi khoá bản đăng ký và trước lượt chạy chọn**. Danh sách cho LB được sinh trong lượt chấm LB.
- Cả hai chỉ phụ thuộc track và seed, không phụ thuộc kết quả.

**Ground truth nội tại và chỉ số:**
- **T1:** quan hệ ở bản gốc tại các bước [bắt đầu xoá, kết thúc xoá + 3] là chuẩn.
  - Precision = số bước-quan hệ hiển thị trùng bản gốc / số bước-quan hệ hiển thị;
  - Recall = số bước trùng / số bước-quan hệ của bản gốc, chỉ với L ≤ N.
- **T2, T3:** quan hệ đúng là quan hệ của đối tượng gốc, bây giờ mang ID mới. Mỗi lần tiêm có đúng một kết cục:
  - **`correct_identity_recovery`:** trong ≤ N bước, quan hệ của A được **nối sang đúng ID mới** của A, và không có bước nào gắn với track khác. Chỉ A2b làm được điều này.
  - **`wrong_identity_association`:** quan hệ của A, tại bất kỳ bước nào, bị nối hoặc chuyển sang một track **khác** ID mới của A (với T3: thường là C).
  - **`safe_abstention`:** không nối sang track nào, và quan hệ được **đóng đúng**. Nghĩa là `logical_end_step` = bước mất quan sát (u với T2, u với T3), `online_visible_end_step` ≤ u + N, và không có quan hệ nào của A được hiển thị trên track khác. Đây là kết cục của A1 / A2, và của A2b khi không nối. **Không được tính là khôi phục đúng ID.**
  - **`unclassified`:** mọi trường hợp còn lại, ví dụ quan hệ vẫn hiển thị trên ID cũ sau u + N. Được báo cáo riêng.
- **Tỉ lệ nối nhầm** (A-6, ràng buộc §4.4) = `wrong_identity_association` / số lần tiêm T3, đã loại các lần gắn cờ `no_competitor_at_relink`.

### 4.4 Quy tắc chọn (chỉ DEV80)
- Chọn phương án (A1 / A2 / A2b) và N có **DEV-nhấp nháy thấp nhất** trong các cấu hình khả thi. Ràng buộc khả thi, đều tính trên DEV80 và trên tập tiêm lỗi DEV80:
  - tiêm lỗi T1: precision ≥ 0.95;
  - T3: nối nhầm ≤ 2 %;
  - bước loại (3) ≤ 1 % số bước-quan hệ hiển thị;
  - DEV-M3 (số lần bắt đầu trên video âm tính) không tăng so với A0.
- Hoà: theo thứ tự A2 < A2b < A1, rồi N nhỏ hơn. (Sửa trước khi khoá: bỏ chi phí khỏi quy tắc phân xử hoà, cùng lý do như §3.3. Chi phí vẫn được chấm ở A-8.)
- Không có cấu hình khả thi: **BÁC BỎ**.

### 4.5 Tiêu chí đạt (chỉ LB; từng quan hệ; tất cả phải đạt; không đổi)
| # | Tiêu chí | Ngưỡng |
|---|---|---|
| A-1 | Nhấp nháy so với A0 | Giảm ≥ 3.0 điểm %; cận trên CI (Holm giữa 3 quan hệ) < 0 |
| A-2 | Bước-quan hệ được tạo khi không có quan sát (quan hệ mới hoặc box dự đoán) | **= 0** do cách xây dựng. Kiểm tra bằng đếm; một vi phạm là bác bỏ |
| A-3 | Bước loại (3) | ≤ 1.0 % số bước-quan hệ hiển thị |
| A-4 | Video âm tính: số lần bắt đầu mỗi phút | Không tăng (ước lượng điểm ≤ A0), cận trên CI ≤ +2 % |
| A-5 | Tiêm lỗi (tập LB): precision và recall của bước-quan hệ khôi phục | Precision ≥ 0.95; recall ≥ 0.70 (L ≤ N) |
| A-6 | Tiêm lỗi (tập LB, T2 + T3): **`identity_safe_rate`** = (`correct_identity_recovery` + `safe_abstention`) / số lần tiêm; nối nhầm (T3) | ≥ 0.95; ≤ 2 % (ngưỡng không đổi). `correct_identity_recovery` được báo cáo riêng, không có ngưỡng |
| A-7 | Độ trễ biến mất (`online_visible_end_step`) | ≤ N bước theo cách xây dựng; báo cáo phân bố; trung vị tăng ≤ 0.3 s |
| A-8 | Chi phí | Thêm ≤ 0.5 ms trung bình, ≤ 1.0 ms p95 |

**Ánh xạ của A-6 (không đổi ngưỡng).**
- Ở bản trước, M5 "duy trì đúng ID" gộp hai trường hợp: "nối sang đúng ID mới" (A2b) và "được giữ rồi đóng đúng" (A1 / A2). Ngưỡng ≥ 0.95 áp cho đại lượng gộp đó.
- Bản này tách đại lượng thành ba kết cục, nhưng ngưỡng ≥ 0.95 vẫn áp cho **đúng đại lượng gộp cũ**, nay gọi là `identity_safe_rate` = `correct_identity_recovery` + `safe_abstention`.
- Ý nghĩa và mức độ khó của tiêu chí không đổi. Chỉ có tên gọi được sửa, để giữ rồi đóng quan hệ **không** bị gọi là "khôi phục đúng ID".
- Ngưỡng nối nhầm ≤ 2 % không đổi.

**Điều kiện bác bỏ:** bất kỳ A-1…A-8 nào không đạt; A-2 > 0; không có cấu hình khả thi; không ổn định theo §2.7; nhấp nháy giảm nhưng số lần bắt đầu trên video âm tính tăng.

## 5. Nhánh F: đổi xe dẫn đầu (FOLLOWING), phân tích riêng
- **H-F:** 28 % nhấp nháy FOLLOWING là do đổi xe dẫn đầu, và phần lớn xảy ra khi hai ứng viên trong hành lang có y₂ chênh nhau rất ít, nên đổi qua lại.

**F-0 (chỉ mô tả; đo trên DEV80 để quyết định có chạy F-1 hay không).** Tại mỗi lần đổi xe dẫn đầu, đo:
- chênh lệch y₂ giữa hai ứng viên đứng đầu;
- việc xe dẫn đầu cũ có còn trong hành lang không;
- việc xe dẫn đầu cũ có bị hở track không;
- độ dài đoạn của xe dẫn đầu mới.

**H-F được ủng hộ nếu** ≥ 50 % số lần đổi xe dẫn đầu trên DEV80 có chênh lệch y₂ < 0.02 và có xe dẫn đầu cũ vẫn còn trong hành lang. Nếu không đạt mức này thì **không chạy F-1** và báo cáo kết quả âm tính. Số liệu F-0 trên LB chỉ được báo cáo cùng lượt chấm LB.

**F-1 (chỉ khi H-F được ủng hộ).**
- **Phương pháp:** hysteresis cho việc chọn xe dẫn đầu. Chỉ đổi khi ứng viên mới có y₂ lớn hơn y₂ của xe dẫn đầu hiện tại ít nhất δ trong ≥ m bước liên tiếp. Nếu xe dẫn đầu hiện tại rời hành lang hoặc vắng thì đổi ngay.
- **Lưới:** δ ∈ {0.01, 0.02, 0.04}, m ∈ {2, 3}.
- **Chọn** trên DEV80: nhấp nháy FOLLOWING thấp nhất trong các cấu hình khả thi. Ràng buộc khả thi: tỉ lệ khớp với xe dẫn đầu tham chiếu ≥ F0, và trung vị độ trễ đổi xe dẫn đầu ≤ 0.3 s. Hoà: δ nhỏ hơn, rồi m nhỏ hơn. Không có cấu hình khả thi thì bác bỏ.
- **Tham chiếu xe dẫn đầu:** xe dẫn đầu theo y₂ đã làm mượt không nhân quả (trung bình ±0.5 s).
- **Tiêu chí (chỉ LB):**
  - F-1a: nhấp nháy FOLLOWING giảm ≥ 20 % tương đối, cận trên CI < 0;
  - F-1b: tỉ lệ khớp với xe dẫn đầu tham chiếu ≥ F0;
  - F-1c: trung vị độ trễ đổi xe dẫn đầu ≤ 0.3 s;
  - F-1d: số lần bắt đầu FOLLOWING / SAME_DIRECTION trên video âm tính không tăng quá 3 %;
  - F-1e: chi phí như B-9.
- **Bác bỏ** nếu bất kỳ tiêu chí nào không đạt, hoặc không ổn định theo §2.7.

## 6. Ma trận thí nghiệm
| ID | Nhánh | Quan hệ | Phương pháp | Đối chứng | Lưới | Chọn (DEV80) | Chỉ số chính (LB) | Đạt (LB) | Bác bỏ |
|---|---|---|---|---|---|---|---|---|---|
| B-APP | B | APPROACHING | B1–B5 (chọn 1) | B0; BF đóng băng | §3.2 | §3.3 | M1 so với B0 và BF | B-1…B-9 | §3.4 (i)–(v) |
| B-MOV | B | MOVING_AWAY | B1–B5 | B0; BF | §3.2 | §3.3 | M1; recall MOVING_AWAY | B-1…B-7b, B-9 | §3.4 |
| B-PC | B | POTENTIAL_CONFLICT | B1–B5 (g, vx, vy; hysteresis cho cả điều kiện) | B0; BF (τ) | §3.2 | §3.3 | M1 | B-1…B-7b, B-9 | §3.4 |
| A-CUT | A | CUTTING_IN_FRONT_OF | A1 / A2 / A2b | A0 | N ∈ {2, 3} | §4.4 | M1, M5, A-2 | A-1…A-8 | §4.5 |
| A-CROSS | A | CROSSING_PATH | như trên | A0 | như trên | §4.4 | như trên | A-1…A-8 (dễ "không đủ dữ liệu": 147 lần nhấp nháy trên toàn dev) | §4.5 |
| A-INT | A | INTERACTING_WITH | A1 / A2 | A0 | như trên | §4.4 | như trên | A-1…A-8 | §4.5 |
| A3 | A (đối chứng) | CUT / CROSS / INT trên các video P6 | A2 kèm detection điểm thấp | A2 | N = 2 | không chọn | mô tả | không kết luận | — |
| F-0 | F | FOLLOWING | mô tả | — | — | — | Tỉ lệ đổi xe dẫn đầu có chênh y₂ < 0.02 (DEV80) | H-F ≥ 50 % | < 50 %: không chạy F-1 |
| F-1 | F | FOLLOWING | Hysteresis xe dẫn đầu | F0 | δ, m | §5 | M1, khớp tham chiếu | F-1a…e | §5 |
| SUB | tất cả | — | theo nhóm (§2.9) | — | — | — | mô tả | không kết luận | — |
| REPRO | tất cả | — | chạy lại vào tag tạm, **chỉ trên DEV80 và dữ liệu tổng hợp, trước khi chấm LB**; LB không được chạy lại | — | — | — | trùng khớp (trừ thời gian) | bắt buộc trước khi chấm LB | khác thì dừng, không chấm LB |

## 7. Những gì vòng này không chứng minh được
- **Không có nhãn thật cho quan hệ trên video thật.** M2 của B / F dựa trên tham chiếu không nhân quả; của A dựa trên tiêm lỗi.
- **"Đạt" nghĩa là ổn định hơn mà không xấu đi trên các đại lượng thay thế đã đăng ký**, không phải "đúng hơn với thực tế".
- **Đo precision / recall thật của CUTTING_IN / CROSSING** cần một tập gán nhãn từ dev, không lấy từ held-out. Đề xuất (chưa làm, không tự gán nhãn):
  - **Ứng viên:** 50–100 sự kiện cut-in và 50–100 đoạn không phải cut-in, cùng điều kiện cảnh, lấy ra từ cả builder lẫn G2 của P2c.
  - **Gán nhãn:** hai người gán nhãn độc lập xem đoạn video ±3 s; đo đồng thuận κ; người thứ ba quyết định khi bất đồng.
  - **Cỡ mẫu:** 100 sự kiện cho khoảng tin cậy recall khoảng ±0.09 khi recall ≈ 0.75.
- **C1 / C2** (ước lượng đường chân trời theo video, tín hiệu ngang không phụ thuộc thang đo) **không nằm trong vòng này.**

## 8. Tái lập và khoá
- **Đầu vào được băm và ghi vào mọi JSON:**
  - SHA-256 của `data/processed/splits_full.json`;
  - danh sách video của LB và của từng fold DEV80, kèm hash (Phụ lục B);
  - SHA-256 từng tệp cache v3 được dùng (manifest);
  - `config_hash` của `v4_default.json` (`8f82a62f…`);
  - SHA-256 của `builder.py` và của mọi script đánh giá;
  - SHA-256 của `round2_frozen_config.json` và của các danh sách tiêm lỗi;
  - phiên bản Python, numpy, opencv;
  - các seed: LB 20261202, fold 2026, tiêm lỗi 11 (+100000 / +200000).
- **Hash bản đăng ký** được ghi vào mọi JSON. Script **từ chối chạy** nếu hash hiện tại khác hash đã khoá.
- **Chạy lại để kiểm tra tái lập** chỉ làm trên DEV80 và dữ liệu tổng hợp, **trước** khi chấm LB; kết quả phải trùng khớp. LB không bao giờ được chạy lại để kiểm tra tái lập.
- **Thứ tự:**
  1. duyệt bản này;
  2. Phụ lục A (chỉ trên dữ liệu tổng hợp);
  3. sinh Phụ lục B (danh sách ID video, chỉ đọc nhãn và ánh sáng từ tệp nhãn, không đọc chỉ số);
  4. tính hash và khoá;
  5. sinh danh sách tiêm lỗi DEV80;
  6. chạy chọn trên DEV80 và cross-fit;
  7. đóng băng `round2_frozen_config.json`;
  8. kiểm tra tái lập: chạy hai lần lượt chọn và script chấm (với cấu hình đã đóng băng) trên DEV80 và trên dữ liệu tổng hợp, yêu cầu trùng khớp;
  9. chấm LB **một lần**;
  10. báo cáo.

## Phụ lục A: phép thử chống suy biến cho quy tắc chọn (BẮT BUỘC TRƯỚC KHI KHOÁ, CHƯA CHẠY)
- **Mục đích:** chứng minh mọi quy tắc chọn ở §2.5, §3.3, §4.4, §5 không rơi về cấu hình hiện tại (lỗi P3), và trả "không khả thi" khi dữ liệu không ủng hộ.
- **Dữ liệu:** chuỗi tổng hợp sinh bằng mô hình hình học P2 / P2c, với nhiễu box theo M3. Các kịch bản có đáp án biết trước:
  - **S1:** g thật dao động nhỏ quanh ngưỡng, kèm nhiễu. Một cấu hình B phải được chọn và khác B0; BF phải là ngưỡng có FP ≤ FP của cấu hình đó.
  - **S2:** g thật thay đổi nhanh theo bước, gần như không nhiễu. Kỳ vọng, viết trước khi chạy:
    - mọi cấu hình B1 / B2 / B4 / B5 làm trung vị độ trễ xuất hiện tăng > 0.2 s phải bị ràng buộc độ trễ loại;
    - cấu hình được chọn, nếu có, phải là B3 (hysteresis không làm trễ lần bật đầu tiên, §3.2) hoặc là "không khả thi";
    - tuyệt đối không có cấu hình tương đương B0.
  - **S3 (A):** hở track có cùng ID quay lại. A phải được chọn.
  - **S4 (A):** hở track vĩnh viễn. Ràng buộc loại (3) phải loại các cấu hình gây vi phạm.
  - **S5 (F):** hai xe dẫn đầu có y₂ sát nhau đổi qua lại. F-1 phải được chọn, với δ không nằm ngoài lưới.
  - **S6 (§2.7):** dữ liệu tạo ra lựa chọn khác nhau giữa các fold. Quy tắc phải báo "không kết luận được".
- **Kết quả cần ghi vào phụ lục này trước khi khoá:**
  - cấu hình được chọn ở mỗi kịch bản;
  - xác nhận không cấu hình nào trùng B0 / A0 / F0;
  - xác nhận S2 và S6 cho kết quả mong đợi.
- Nếu một quy tắc thất bại, phải sửa quy tắc **trước** khi khoá, và ghi rõ thay đổi vào phụ lục.

### Kết quả Phụ lục A (đã chạy trước khi khoá; chỉ dữ liệu tổng hợp)
- **Script:** `safedrive_v4/evaluation/round2_appendixA.py` (SHA-256 `643fd75e…`).
- **Kết quả:** `experiments/v4/ai_core_benchmark/round2_appendixA.json` (SHA-256 `8f18e89c…`). Chạy lại cho kết quả trùng khớp.
- **Lịch sử chạy** (giữ nguyên, không xoá):
| Lượt | Tệp | Kết quả | Thay đổi sau lượt này |
|---|---|---|---|
| 1 | `round2_appendixA_run1.json` | 8 / 9. S3 trượt: không cấu hình A nào khả thi | Hai nguyên nhân: (i) kịch bản S3 / S4 có xe chỉ dài 14 bước, nên không có lần tiêm T1 nào đủ điều kiện; (ii) code trả precision = 0 khi mẫu số bằng 0. Sửa: quy tắc mẫu số bằng 0 (§2.8) và code; kéo dài kịch bản |
| 2 | `round2_appendixA_run2.json` | 8 / 9. S3 trượt | Tốc độ ngang của kịch bản (0.075 / s) thấp hơn ngưỡng cut-in 0.08, nên gần như không có quan hệ. Chỉ sửa kịch bản |
| 3 | `round2_appendixA_run3.json` | 9 / 9 | Phát hiện quy tắc phân xử hoà bằng thời gian đo được, nên lựa chọn không tái lập được. Sửa §3.3 / §4.4: phân xử hoà theo thứ tự tất định |
| **4 (chính thức)** | `round2_appendixA.json` | **9 / 9** | — |

- **Lượt 4:** S1 chọn `B4_q4.0` (APPROACHING và MOVING_AWAY), có BF hợp lệ. S2 chọn `B3_off0.05_d2`; các bộ làm mượt gây trễ đều bị loại. S3 chọn `A1_N2`. S4 chọn `A1_N2`; A2 / A2b bị loại vì vi phạm loại (3). S5 chọn `F1_d0.01_m2`. Quy tắc §2.7 báo "không kết luận được" đúng ở cả ba trường hợp thử.
- **Không** lựa chọn nào trùng B0 / A0 / F0.

## Phụ lục B: danh sách video LB và các fold DEV80
- **Script:** `safedrive_v4/evaluation/round2_split.py` (SHA-256 `4bd39819…`). Chỉ đọc ID video, nhãn và điều kiện ánh sáng.
- **Kết quả:** `experiments/v4/ai_core_benchmark/round2_split.json` (SHA-256 `a1489e42…`).
- **LB:** 256 video (128 âm tính); SHA-256 danh sách `e006f7fe5e3451122ca911dc5a0b30131de17463d683c3c39d0e658f9006dc38`.
- **DEV80:** 1.020 video (510 âm tính); SHA-256 `819c5b1f839d2c5f3a934b642ff08dbaa0f4b7ed425417d1b878e7909318328f`.
- **4 fold:** 258 / 258 / 254 / 250 video; SHA-256 `a721a2cc1df0782fc73d9712c00bb15a33196fafd359f38d620e8312e5963105`.
- **Kiểm tra tái tạo trước khi khoá:** trên 15 video **DEV80** (không đụng LB), lớp hậu xử lý tái tạo **100 %** cạnh của builder cho APPROACHING, MOVING_AWAY, POTENTIAL_CONFLICT, CUTTING_IN, CROSSING_PATH, INTERACTING_WITH và FOLLOWING. Kiểm tra trên toàn DEV80 là bắt buộc trong lượt chạy chọn.
