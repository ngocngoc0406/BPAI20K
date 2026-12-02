# SafeDrive V4: P2b, xác minh ngữ nghĩa vận tốc ngang trong scene graph

| | |
|---|---|
| Ngày | 2026-12-02 |
| Nhánh | `v4-ai-core` (sau `e06f96f`); **chưa commit** |
| Phép đo | `python -m safedrive_v4.evaluation.p2b_lateral_semantics --tag p2b_lateral_semantics` → `experiments/v4/ai_core_benchmark/p2b_lateral_semantics.json` (tất định; chạy lại cho kết quả trùng khớp) |
| Phạm vi | **Chỉ phân tích.** Gồm 13 tình huống tổng hợp × 6 cách bù camera (cùng hình học và bộ ước lượng mô phỏng như P2), chạy qua **builder không đổi**. Không đổi builder, tracker, detector, policy hay V3 |
| Giới hạn chính | Hình học tổng hợp: đường phẳng, không pitch hay rung, box không nhiễu. Kết luận là về **định nghĩa đại lượng**, chưa phải bằng chứng hiệu quả trên video thật |

## 1. Câu hỏi
- Vận tốc ảnh `v = (vx, vy)` của builder được tính giống g: box ở s−3 được ánh xạ qua homography tích luỹ, rồi sai phân lùi trên
  0.3 s. Có ba nhóm quan hệ dùng nó, và mỗi nhóm cần một đại lượng khác nhau:
  - **POTENTIAL_CONFLICT** ngoại suy **vị trí ảnh** 1.5 s, nên cần **vận tốc ảnh thực** (v_img).
  - **CUTTING_IN_FRONT_OF** và **CROSSING_PATH** hỏi "vật **tự** di chuyển ngang vào đường của xe mình", nên cần **chuyển động
    ngang riêng** của vật (lat_own).
    - Khi xe mình đi thẳng, lat_own trùng với chuyển động ngang trong hệ xe mình (lat_ego).
    - Khi xe mình rẽ, hai đại lượng khác nhau: xe đỗ có lat_own = 0 nhưng lat_ego ≠ 0.
- Ảnh có một thành phần **phóng to**: x − 0.5 = fx·X/Z, suy ra dx/dt = fx·Ẋ/Z + (x − 0.5)·g. Vì vậy một vật đứng yên lệch tâm
  vẫn trôi ra ngoài trên ảnh khi xe mình tiến tới.
- **Kỳ vọng** = áp chính luật và ngưỡng của builder, nhưng thay vào vận tốc đúng (cut-in và crossing dùng lat_own; POTENTIAL_CONFLICT
  dùng v_img).

## 2. Kết quả tổng
| Cách bù | Đúng (13 tình huống) | CUTTING_IN: đúng / bỏ sót / sai (3 cần có) | CROSSING_PATH: đúng / bỏ sót (2 cần có) | POTENTIAL_CONFLICT: đúng / bỏ sót (4 cần có) |
|---|---|---|---|---|
| none (không bù) | 11 | 2 / 1 / 0 | 1 / 1 | **4 / 0** |
| rotation_ideal (chỉ bù xoay) | 11 | 2 / 1 / 0 | 1 / 1 | **4 / 0** |
| est_road (bị v3 loại → như không bù) | 11 | 2 / 1 / 0 | 1 / 1 | 4 / 0 |
| road_ideal (bù đầy đủ, lý tưởng) | 7 | 3 / 0 / **2** | 1 / 1 | **0 / 4** |
| est_urban (bù đầy đủ, mô phỏng v3) | 7 | 2 / 1 / **1** | 1 / 1 | **0 / 4** |
| est_open (bù đầy đủ, mô phỏng v3) | 8 | 2 / 1 / **1** | 1 / 1 | 1 / 3 |
| Ứng viên giải tích (không bù; vx − (x − 0.5)·g cho cut-in và crossing) | 10 | 3 / 0 / **1** | 0 / 2 | 4 / 0 |

## 3. Tình huống tiêu biểu (vx của builder, đơn vị bề rộng ảnh/s; quan hệ sinh ra)
| Tình huống | Đúng | none | rotation | est_urban | est_open |
|---|---|---|---|---|---|
| L02 xe mình 10 m/s, **xe làn bên cùng tốc độ, không đổi làn** | không cut-in (lat_own 0) | 0.00 – | 0.00 – | **−0.13 CUT** | **−0.18 CUT** |
| L03 xe làn bên cùng tốc độ, đổi làn vào 2 m/s | CUT (−0.125) | −0.13 CUT | −0.13 CUT | −0.30 CUT | −0.20 CUT |
| L03b **xe làn bên chậm hơn (6 m/s), đổi làn vào 2 m/s** | CUT (−0.122) | **+0.02 –** | **+0.02 –** | −0.05 – | −0.06 – |
| L04 xe đỗ ở làn bên | không cut-in | +0.27 – | +0.27 – | +0.19 – | +0.18 – |
| L07 xe mình 10 m/s, **người chạy băng ngang 2 m/s** | CROSS + PC (lat 0.111) | 0.08 PC | 0.08 PC | 0.10 – | 0.08 – |
| L08 xe mình 10 m/s, người đứng bên đường trong hành lang | PC (tau < 2 s) | PC | PC | **–** | **–** |
| L10 xe mình rẽ, xe đỗ phía trước | PC | +0.11 PC | +0.01 PC | **–** | **–** |
| L11 xe mình rẽ, xe trước cùng cung | không có quan hệ | 0.00 – | +0.10 – | +0.08 – | +0.09 – |

## 4. Kết luận theo từng quan hệ (chưa đổi code)
| Quan hệ | Đại lượng cần | Bằng chứng | Ghi chú |
|---|---|---|---|
| **POTENTIAL_CONFLICT** | **Vận tốc ảnh thô** (không bù, hoặc chỉ bù xoay), và tau từ g thô | Không bù / bù xoay: 4/4. Bù đầy đủ: 0–1/4 | Bù đầy đủ triệt tiêu chính chuyển động ảnh mà phép ngoại suy cần |
| **CUTTING_IN_FRONT_OF** | Chuyển động ngang riêng, **tách khỏi thành phần phóng to** | **Không đại lượng nào đã thử đúng hết.** Không bù bỏ sót xe chậm hơn đổi làn vào (L03b: phóng to triệt tiêu chuyển động ngang). Bù đầy đủ sinh cut-in sai cho xe cùng tốc độ (L02). Ứng viên giải tích sửa được cả hai nhưng sinh cut-in sai cho xe đỗ ở cự ly gần (L04: −0.24, đúng là 0) | Cần một đại lượng khác, ví dụ vị trí ngang trên mặt đường suy ra từ điểm tiếp đất của box. Phải xác minh riêng trước khi thiết kế C2b |
| **CROSSING_PATH** | Chuyển động ngang riêng | Camera đứng yên: mọi cách bù đều đúng (L06). Xe mình chạy: **mọi cách đều bỏ sót** (L07, 0.08 so với đúng 0.111, ngưỡng 0.10) | Nguyên nhân chính là **độ trễ của sai phân lùi 0.3 s** khi vật đang tiến nhanh lại gần, không phải phép bù. Ứng viên giải tích còn bỏ sót cả L06 (0.100, đúng tại ngưỡng) |
| Khi xe mình rẽ | Cut-in / crossing: lat_own (bù xoay đưa xe đỗ về ~0, L10 / L12). POTENTIAL_CONFLICT: vị trí ảnh thô | Bù xoay vẫn giữ POTENTIAL_CONFLICT 4/4 | Bù xoay cho xe trước cùng cung (L11) một vx giả 0.10. Không sinh quan hệ sai ở đây, nhưng sát ngưỡng |

**Trả lời câu hỏi của bạn.** Bỏ toàn bộ phép bù **không** giải quyết đúng cả hai nhóm:
- Với g, tau và POTENTIAL_CONFLICT: không bù hoặc chỉ bù xoay là đúng.
- Với CUTTING_IN: cả không bù lẫn bù đầy đủ đều sai, theo hai hướng ngược nhau. Ứng viên sửa bằng g của chính vật lại mong manh ở cự
  ly gần.
- Với CROSSING_PATH: vấn đề chính là độ trễ của đạo hàm hai điểm và ngưỡng, không phải phép bù.

**Hệ quả cho thiết kế (chưa triển khai).** Builder cần **đại lượng riêng cho từng quan hệ**, không dùng một phép bù chung:
- g và v thô (hoặc chỉ bù xoay) cho các quan hệ obj→ego, tau và POTENTIAL_CONFLICT;
- một ước lượng chuyển động ngang riêng được xác minh riêng cho CUTTING_IN và CROSSING_PATH.

Phần thứ hai chưa có lời giải đã kiểm chứng. Nó cần thêm một vòng xác minh, trong đó có kiểm tra độ nhạy theo pitch và đường dốc
nếu dùng điểm tiếp đất.

## 5. Phát hiện phụ
- **Độ trễ của sai phân lùi 0.3 s là sai số hệ thống.** Nó làm g bị ước lượng cao khoảng 13 % khi vật tiến lại (P2), và vận tốc ngang
  thấp hơn 28–34 % khi vật ở gần và đang tiến nhanh (L07: 0.079 so với 0.109, thấp hơn 28 %; L04: 0.27 so với 0.41, thấp hơn 34 %). Vấn đề này độc lập với phép
  bù, và liên quan trực tiếp tới P3 / C2b.
- **Ngưỡng cố định trong đơn vị ảnh** (cut-in 0.08, crossing 0.10 bề rộng ảnh/s) phụ thuộc khoảng cách. Một người đi bộ 1.5 m/s chỉ
  vượt ngưỡng crossing khi ở gần hơn khoảng 7.5 m. Đây là vấn đề định nghĩa ngưỡng, ghi lại để xem xét sau.

## 6. Giới hạn
- **Mô hình hình học:** đường phẳng, camera giả định (cao 1.3 m, góc 90°), không pitch hay rung, box là khung bao của hộp 3D và không
  có nhiễu detector. Bộ ước lượng homography mô phỏng dùng điểm nền tổng hợp.
- **Ít tình huống:** 13 tình huống tất định; mỗi loại quan hệ chỉ có 2–4 trường hợp cần có. Bảng cho thấy **hướng sai lệch**, không
  phải tỉ lệ lỗi.
- Ứng viên giải tích được đánh giá bên ngoài builder, với luật duy trì 2/3 tái tạo lại, không phải code sản phẩm.
