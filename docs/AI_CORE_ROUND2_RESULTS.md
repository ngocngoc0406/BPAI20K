# SafeDrive V4: Kết quả vòng 2, ổn định nhấp nháy (theo đăng ký trước)

| | |
|---|---|
| Ngày | 2026-12-02 |
| Đăng ký trước | `docs/AI_CORE_ROUND2_PREREGISTRATION.md`, SHA-256 `dc2ff06272a87f43b42a9e54708af880666a043f71ed45035dcac955ecbc99e0`. Khoá lúc 20:22 (commit `03a05dc`), trước mọi phép đo trên video thật ngoài phép kiểm tra tái tạo trên 15 video DEV80 |
| Cấu hình đóng băng | `experiments/v4/ai_core_benchmark/round2_frozen_config.json`, SHA-256 `e507154e959632a5beaec0eeac02f13d264a1a679ea022a88045b258458340ff`. Ghi lại trước khi chấm LB |
| Kết quả | `round2_dev80.json` (chọn, cross-fit), `round2_dev80_per_video.json` (1,76 GB, chỉ có trên máy, không vào git), `round2_lockbox.json` (chấm LB), `round2_lb_run_log.txt` (một lần chấm: START 21:07:56, METRICS_WRITTEN 21:11:49) |
| Dữ liệu | DEV80: 1.020 video dev. LB: 256 video dev (128 âm tính). **0 tệp held-out và 0 tệp của phần kia được mở** (hook kiểm tra). Tái tạo cạnh builder: **100 %** trên toàn DEV80 và toàn LB (APPROACHING, MOVING_AWAY, POTENTIAL_CONFLICT, CUTTING_IN, CROSSING, INTERACTING, FOLLOWING) |
| Không đổi | Detector, tracker, builder, pipeline, policy, V3, ngưỡng mặc định. E10 không chạy |

## 0. Kết luận
| Quan hệ | Cấu hình (chọn trên DEV80) | Kết quả trên LB | Lý do |
|---|---|---|---|
| **APPROACHING** | **B2_m5** (trung vị 5 giá trị g thô gần nhất) | **ĐẠT** (B-1…B-9) | Xem §1 |
| MOVING_AWAY | B2_m5 | **BÁC BỎ** | B-7b: lúc biến mất trễ thêm 0.6 s (giới hạn 0.3 s). Mọi tiêu chí khác đạt |
| POTENTIAL_CONFLICT | B4_q0.25 (g, v từ box Kalman) | **Không kết luận được** | Lựa chọn không ổn định theo §2.7: cả 4 fold đều chọn q = 0.25, là biên lưới. Số đo LB tốt (nhấp nháy −5.2 điểm %) nhưng không được tính |
| CUTTING_IN_FRONT_OF | — | **BÁC BỎ** (không có cấu hình khả thi trên DEV80) | Precision tiêm lỗi T1 0.80–0.91 < 0.95. A2 / A2b còn vượt giới hạn loại (3) (6–9 %) |
| CROSSING_PATH | — | **BÁC BỎ** (không khả thi) | T1 precision 0.91–0.93 < 0.95; loại (3) 4.6–6.4 % |
| INTERACTING_WITH | — | **BÁC BỎ** (không khả thi) | T1 precision 0.77–0.91; loại (3) đến 22 % |
| FOLLOWING (F) | F-1 không chạy | Âm tính ở F-0 | H-F không được ủng hộ: chỉ **24.0 %** lần đổi xe dẫn đầu có chênh y₂ < 0.02 và xe cũ vẫn trong hành lang (cần ≥ 50 %; 27.437 lần đổi trên DEV80). 37 % lần đổi là do xe cũ **vắng** (hở track) |

## 1. APPROACHING (B2_m5), chấm trên LB
| Tiêu chí | Kết quả | Ngưỡng | Đạt |
|---|---|---|---|
| B-1 nhấp nháy so với B0 | **−7.45 điểm %** (CI −8.40; −6.47), Holm có ý nghĩa | ≤ −3.0, CI < 0 | ✓ |
| B-2 so với BF cùng FP (t = 0.17, đóng băng từ DEV80) | **−7.02 điểm %** (CI −7.98; −6.06) | ≤ −2.0, CI < 0 | ✓ |
| B-3 FP | −0.58 điểm % (CI −0.78; −0.35) | cận trên ≤ +0.3 | ✓ |
| B-4 recall thay thế | **+3.37 điểm %** (CI +2.88; +3.88) | ≥ −2.0, cận dưới ≥ −3.0 | ✓ |
| B-5 precision thay thế | 0.953 so với 0.943 | ≥ B0 − 0.01 | ✓ |
| B-6 video âm tính | số lần bắt đầu −18.6 % (CI −20.6; −16.9); bắt đầu trái tham chiếu **−50.9 %** (CI −56.6; −44.3) | không tăng; cận trên ≤ +3 % | ✓ |
| B-7 độ trễ xuất hiện | trung vị +0.0 s, p90 +0.1 s (2.674 đoạn ghép cặp) | ≤ 0.2 / ≤ 0.5 s | ✓ |
| B-7b độ trễ biến mất | trung vị +0.2 s | ≤ 0.3 s | ✓ |
| B-8 bằng chứng trước sự kiện | 94.5 % so với 95.3 %; trung vị chênh 0.0 s, p90 +0.2 s (121 video ghép cặp) | ≥ −1.0 điểm %; ≤ 0.1 / 0.5 s | ✓ |
| B-9 chi phí | 0.042 ms / bước (p95 0.064 ms) | ≤ 0.5 / 1.0 ms | ✓ |
| Ổn định lựa chọn (DEV80) | 4 / 4 fold chọn B2_m5, không ở biên | §2.7 | ✓ |

**Theo ánh sáng** (mô tả, nhấp nháy phương pháp so với B0):
- Normal: 18.6 % so với 26.3 % (231 video);
- Twilight: 17.4 % so với 23.3 % (15 video);
- Dark: 25.3 % so với 29.1 % (9 video, 179 đoạn).

**Cách hiểu đúng.** "Đạt" nghĩa là: trên các đại lượng thay thế đã đăng ký (tham chiếu không nhân quả), APPROACHING ổn định hơn rõ rệt, ít quan hệ trái tham chiếu hơn trên video lái bình thường, và không trễ bằng chứng.
- Đây **không** phải bằng chứng trên nhãn thật.
- **Phương án dùng g thô** (không bù camera), đúng theo ngữ nghĩa P2 cho quan hệ obj→ego, **khác với g của builder hiện tại**.

## 2. MOVING_AWAY và POTENTIAL_CONFLICT
- **MOVING_AWAY (B2_m5).** B-1…B-7 và B-9 đều đạt: nhấp nháy −5.4 điểm %, so với BF −4.6 điểm %, recall +2.9 điểm %, số lần bắt đầu trái tham chiếu trên video âm tính −56 %. Nhưng **B-7b không đạt: lúc biến mất trễ thêm 0.6 s** (trên DEV80 cũng là +0.6 s). Theo §3.4 (ii): **bác bỏ**.
  - Quy tắc chọn đã đăng ký không ràng buộc độ trễ biến mất. Trên DEV80, trong các cấu hình khả thi:
    - B1_a0.7 (+0.1 s) và B2_m3, B4_q0.25 (+0.3 s) có độ trễ biến mất nằm trong giới hạn;
    - nhưng nhấp nháy của chúng cao hơn B2_m5 (17.7–20.5 % so với 16.7 %), nên không được chọn.
  - Các cấu hình B3 có nhấp nháy thấp nhất (11–13 %) đều **không khả thi** vì làm tăng FP.
  - Không được chọn lại sau khi xem LB.
- **POTENTIAL_CONFLICT (B4_q0.25).** Mọi tiêu chí trên LB đạt (nhấp nháy −5.2 điểm %, so với BF −4.1 điểm %). Nhưng cả 4 fold đều chọn q = 0.25, là biên lưới, nên theo §2.7 kết quả là **không kết luận được**. Kết quả gợi ý rằng lưới q nên mở rộng xuống dưới 0.25 nếu có một vòng sau.

## 3. Sai lệch so với đăng ký trước (ghi nhận, không sửa bản đăng ký)
1. **Kiểm tra tái lập trước khi chấm LB** chạy trên **200** video DEV80 đầu, không phải toàn DEV80. Lý do: thời gian (mỗi lượt đầy đủ khoảng 30 phút).
   - Tính toán theo video: 200 / 200 trùng khớp.
   - Script chấm hai lần: trùng khớp, chỉ khác phần đo thời gian.
2. **Phân tích theo nhóm (§2.9)** chỉ làm cho **ánh sáng** (mức video). Khoảng cách, chuyển động camera và chất lượng track **chưa làm**. Phần này không ảnh hưởng tiêu chí.
3. **Tầng tiêm lỗi "không điều kiện"** (tầng phụ, §4.3) không chạy; chỉ chạy tầng chính "có quan hệ" (DEV80: 3.026 T1, 1.223 T2, 593 T3).
4. **Cách tính B-7 / B-7b:** hiệu trung vị (và p90) của độ trễ giữa phương pháp và B0, trên các đoạn tham chiếu mà cả hai cùng phát hiện (ghép cặp). Bản đăng ký không nói rõ cách ghép.
5. **Holm cho B-1 / A-1:** dùng p một phía từ bootstrap (tỉ lệ mẫu có chênh lệch ≥ 0), ngưỡng 0.025 / (m − i).
6. **M8 / B-9** đo thời gian của phần ổn định tín hiệu, cài từng bước một trong cùng tiến trình chạy song song 10 worker, nên tuyệt đối có thể khác khi chạy một mình. Biên độ an toàn so với ngưỡng là hơn 10 lần.

## 4. Áp dụng vào sản phẩm
- Phương án đạt nằm tại `safedrive_v4/scene_graph/approaching_stabilizer.py` (`ApproachingStabilizer`, `ApproachingEdgeReplacer`).
  - Trên dữ liệu tổng hợp: khớp từng bước với B2_m5.
  - Trên 20 video DEV80 thật: 3.657 bước-quan hệ, sai khác 0.
- **Đã bật trong sản phẩm** (bản `v4.0-final`, người dùng yêu cầu hoàn tất).
  - `V4Pipeline` tự bật khi dùng model v3 đóng băng, và từ chối bật với ResearchModel (vốn được huấn luyện trên cạnh builder cũ).
  - Trang xem lại scene graph trong app dùng cùng bộ ổn định.
  - Builder không đổi. Tắt được bằng `V4Pipeline(..., stabilize_approaching=False)`.
  - Từ bản này, APPROACHING dùng g thô (ngữ nghĩa obj→ego theo P2); R02 / R03 đọc tau từ cạnh đã ổn định.
- V3, cảnh báo và ngưỡng không bị ảnh hưởng: scene graph chỉ phục vụ giải thích.
