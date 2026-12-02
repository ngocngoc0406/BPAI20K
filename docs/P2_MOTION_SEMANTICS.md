# SafeDrive V4: P2, xác minh ngữ nghĩa của tốc độ phóng to g trong scene graph

| | |
|---|---|
| Ngày | 2026-12-02 |
| Nhánh | `v4-ai-core` (sau `26af5a4`); **chưa commit** |
| Phép đo | `python -m safedrive_v4.evaluation.p2_motion_semantics --tag p2_motion_semantics` → `experiments/v4/ai_core_benchmark/p2_motion_semantics.json` |
| Giới hạn chính | **Chỉ xác minh tốc độ phóng to g** (APPROACHING / MOVING_AWAY / tau). **Chưa xác minh vận tốc ngang** (CUTTING_IN_FRONT_OF, CROSSING_PATH, POTENTIAL_CONFLICT), vốn cũng đi qua cùng phép bù camera. Không được suy ra rằng bỏ phép bù sẽ đúng cho cả hai nhóm |
| Quyết định sau duyệt | Audit được duyệt; **builder không đổi**, `two_point` và phép bù hiện tại được giữ nguyên |
| Phạm vi | **Chỉ xác minh.** Gồm 14 tình huống tổng hợp × 6 cách bù camera, chạy qua **builder không đổi** (cấu hình mặc định, two_point, k = 3). Thêm một thống kê homography trên cache dev (1.276 video, 0 tệp held-out). **Không đổi code sản phẩm** |

## 1. Câu hỏi
- Quan hệ APPROACHING / MOVING_AWAY (obj→ego) và `tau = 1/g` (time-to-contact theo Lee) cần tốc độ phóng to **so với camera**:
  - g_cam = −(dZ/dt)/Z, với Z là độ sâu của vật trong hệ camera;
  - g_cam > 0 nghĩa là vật tiến lại gần xe mình.
- Builder hiện ánh xạ box ở bước s−3 qua homography tích luỹ của v3. Câu hỏi là g mà nó trả ra gần với **g_cam** hay gần với
  **g_scene**:
  - g_scene là phần g do **chuyển động riêng của vật trong thế giới** gây ra;
  - xe đỗ có g_scene = 0, dù xe mình làm gì.

## 2. Thiết kế
- **Camera.** Pinhole, cao 1.3 m, góc nhìn ngang 90°, tỉ lệ 1280×720, toạ độ ảnh chuẩn hoá như cache v3, 10 Hz.
- **Vật.** Hộp 3D đặt trên mặt đường: ô tô 1.8×1.5×4.5 m, người 0.6×1.7×0.4 m. Box detector là khung bao của 8 đỉnh chiếu lên ảnh,
  **không có nhiễu**, vì ở đây chỉ kiểm tra ngữ nghĩa.
- **Lúc đánh giá,** vật cách 10–20 m, diện tích ảnh vượt cổng `min_area` 0.002.
- **Sáu cách bù camera đưa vào builder:**
  - `none`: không bù.
  - `rotation_ideal`: homography chỉ gồm phép xoay, K R K⁻¹. Bù phần xe rẽ, không bù phần tịnh tiến.
  - `road_ideal`: homography đúng của mặt đường.
  - `est_road` / `est_urban` / `est_open`: **mô phỏng bộ ước lượng của v3**. Gồm RANSAC homography 2 px trên ảnh 320×180, nhiễu
    0.3 px, che đối tượng và vùng nắp capo 12 %, cùng điều kiện hợp lệ |det − 1| < 0.5 của v3. Điểm nền lấy từ:
    - chỉ mặt đường;
    - mặt đường và mặt tiền nhà;
    - mặt đường và cảnh xa.

## 3. Kết quả tổng tình huống
| Cách bù | Quan hệ đúng theo ego (14 tình huống) | Sai số tuyệt đối trung bình so với g_cam | so với g_scene |
|---|---|---|---|
| none | **14/14** | **0.055** | 0.436 |
| rotation_ideal | **14/14** | **0.054** | 0.435 |
| est_road | 13/14 | 0.072 | 0.428 |
| road_ideal | 9/14 | 0.276 | 0.139 |
| est_urban | 7/14 | 0.276 | 0.147 |
| est_open | 8/14 | 0.259 | 0.186 |

- Không bù, hoặc chỉ bù xoay, thì g của builder bám theo **g_cam**: nó đo đúng "tiến lại hay ra xa xe mình".
- Bù đầy đủ (gồm cả phóng to do xe tiến lên) thì g bám theo **g_scene**: nó đo chuyển động của vật so với cảnh tĩnh.
- `est_road` gần với không bù vì một lý do đặc biệt. Khi xe chạy, homography của riêng mặt đường bị điều kiện hợp lệ của v3 loại
  ở 15/15 bước, nên builder nhận ma trận đơn vị.

## 4. Các tình huống tiêu biểu (g của builder, và quan hệ builder sinh ra)
| Tình huống | g_cam (đúng theo ego) | g_scene | none | rotation | road_ideal | est_urban | est_open |
|---|---|---|---|---|---|---|---|
| C01 camera đứng, xe đứng | 0 | 0 | 0.00 | 0.00 | 0.00 | 0.01 | 0.01 |
| C02 camera đứng, xe tiến lại 5 m/s | +0.25 | +0.25 | 0.28 A | 0.28 A | 0.28 A | 0.29 A | 0.28 A |
| C04 xe mình 10 m/s, **xe đỗ phía trước** | **+0.50** | 0 | 0.56 A | 0.56 A | 0.18 A | **−0.04 –** | **0.12 –** |
| C05 xe mình 10 m/s, **xe trước cùng tốc độ** | **0** | −0.50 | 0.00 – | 0.00 – | **−0.38 M** | −0.13 – | **−0.32 M** |
| C06 xe mình 10 m/s, xe trước 5 m/s (**đang thu hẹp**) | **+0.25** | −0.25 | 0.28 A | 0.28 A | −0.10 – | −0.14 – | **−0.23 M** |
| C07 xe trước 15 m/s (đang giãn ra) | −0.25 | −0.75 | −0.28 M | −0.28 M | −0.67 M | −0.74 M | −0.83 M |
| C09 xe mình rẽ 0.2 rad/s, xe đỗ phía trước | +0.47 | 0 | 0.62 A | 0.53 A | 0.22 A | 0.12 – | 0.03 – |
| C10 rẽ, xe trước cùng cung và tốc độ | 0 | −0.37 | 0.00 – | 0.07 – | −0.26 M | −0.29 M | −0.49 M |
| C12 xe mình 10 m/s, người băng ngang | +0.83 | 0 | 0.79 A | 0.79 A | 0.29 A | 0.13 – | 0.41 A |
| C13 xe mình 3 m/s, xe trước cùng tốc độ | 0 | −0.25 | 0.00 – | 0.00 – | −0.20 M | −0.20 M | −0.22 M |

A = APPROACHING, M = MOVING_AWAY, – = không có quan hệ. Bảng đủ 14 × 6 nằm trong JSON.

**Khi bù đầy đủ, quan hệ sai so với ego theo bốn cách:**
- xe đỗ mà xe mình đang lao tới (C04, C09) **không** được gắn APPROACHING;
- xe phía trước giữ khoảng cách không đổi (C05, C10, C13) bị gắn **MOVING_AWAY**;
- xe phía trước đang thu hẹp khoảng cách (C06) bị gắn **MOVING_AWAY**;
- `tau = 1/g` khi đó không còn là time-to-contact với xe mình.

## 5. Dữ liệu thật trên dev: v3 có bù cả phần phóng to không?
| Đại lượng (1.276 video dev) | Xe mình chạy (401.373 bước) | Xe mình đứng (78.730 bước) |
|---|---|---|
| Tỉ lệ bước có homography hợp lệ | 98.9 % | 99.2 % |
| Tốc độ phóng to homography áp lên điểm (0.5, 0.6) ở hành lang, /s | trung vị **0.149** (p25 0.048, p75 0.303); trung bình **0.207** | trung vị 0.000; trung bình 0.002 |

- Homography thật của v3 **có chứa thành phần phóng to** khi xe chạy. Lý do: nền thật gồm cả mặt tiền nhà, cây và xe đỗ, không chỉ
  mặt đường, nên điều kiện hợp lệ hầu như luôn thoả.
- Trung bình 0.21/s khớp với độ lệch đo được ở M3: g của builder thấp hơn g thô 0.19/s khi xe chạy.
- Vậy trên dữ liệu thật, g của builder là **đại lượng lai**, lệch rõ về phía g_scene. Độ lệch phụ thuộc vào cảnh và tốc độ, lớn
  hơn khi chạy nhanh và khi có nhiều vật thể đứng gần.

## 6. Kết luận (theo bằng chứng, chưa đổi code)
| Quan hệ / đại lượng | Đại lượng phù hợp | Bằng chứng |
|---|---|---|
| APPROACHING / MOVING_AWAY (obj→ego), tau, các luật TTC (R02, R03, POTENTIAL_CONFLICT theo tau) | **g so với camera (g_cam):** g thô, hoặc chỉ bù xoay để giảm ảnh hưởng khi rẽ (C09: thô 0.62, xoay 0.53, đúng 0.47) | Không bù hoặc bù xoay đúng 14/14; bù đầy đủ chỉ đúng 7–9/14; v3 thật có bù phóng to |
| "Vật đang tự di chuyển hay đứng yên trong cảnh" (chưa có quan hệ nào dùng) | g_scene (bù đầy đủ) | Bù đầy đủ bám g_scene (sai số 0.14–0.19) |

- **Cách tính hiện tại không khớp với định nghĩa obj→ego** khi xe mình đang chạy. Tài liệu scene graph ghi đúng là "tương đối với
  cảnh", nhưng tên quan hệ và `tau` lại hàm ý "tương đối với xe mình".
- **Chưa chọn cách tính mới.** Theo yêu cầu, cách cũ được giữ nguyên. Đổi sang g_cam sẽ làm thay đổi lượng APPROACHING /
  MOVING_AWAY rất lớn: M3 đo trên dev 218 → 345 và 210 → 101 bước/phút. Thay đổi đó ảnh hưởng mọi luật dùng g. Vì vậy cần một bước
  được duyệt riêng, đăng ký tiêu chí trước, và đo cả độ đặc hiệu khi lái bình thường.
- **Lưu ý phụ:** g hai điểm dùng sai phân lùi 0.3 s, nên ước lượng cao hơn g_cam khoảng 13 % khi vật tiến lại (C02: 0.28 so với
  0.25). Đây là một sai số hệ thống nhỏ, riêng biệt với vấn đề bù.

## 7. Giới hạn
- **Mô hình hình học đơn giản:** không có pitch hay rung, mặt đường phẳng, camera giả định. Bộ ước lượng mô phỏng dùng điểm nền tổng
  hợp, không phải KLT trên ảnh thật.
- **Chỉ xác minh g.** Vận tốc ngang (CUTTING_IN, CROSSING_PATH) cũng đi qua cùng phép bù nhưng **chưa được xác minh** ngữ nghĩa.
- Box là khung bao của hộp 3D, nên một vật băng ngang có g ảnh khác 0 dù khoảng cách không đổi (C11: −0.10).
- Kết luận về đại lượng phù hợp là về **định nghĩa**. Nó chưa phải bằng chứng rằng cảnh báo hay giải thích sẽ tốt hơn.
