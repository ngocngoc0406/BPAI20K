# SafeDrive V4: Đánh giá AI core (Phase A)

| | |
|---|---|
| Ngày | 2026-11-23 |
| Nhánh | `v4-ai-core` (khởi tạo git cho công việc này; commit gốc `a898dca` trên `master`; dữ liệu, mô hình và tệp riêng tư không đưa vào git) |
| Phép đo | `python -m safedrive_v4.evaluation.core_audit` → `experiments/v4/core_audit.json` (4.9 phút) |
| Thay đổi mô hình / ngưỡng / nhãn | **Không có** (chỉ đánh giá) |

## 0. Ground truth
Nexar cung cấp nhãn ở mức clip (va chạm / suýt va chạm, thời điểm sự kiện và cảnh báo) và điều kiện (ánh sáng, thời tiết, bối
cảnh). Nó **không có khung bao, id track hay nhãn quan hệ**.

- **Không tính được:** precision / recall / mAP của phát hiện, IDF1 / HOTA, và độ chính xác quan hệ. Các chỉ số này **không được
  tính**, và không có nhãn tự động nào được tạo ra.
- **Dùng đại lượng thay thế.** Chỗ nào dùng đại lượng thay thế thì ghi rõ.
- **Sử dụng dữ liệu.**
  - Chẩn đoán chỉ dùng video **dev**.
  - Số liệu về hiệu chỉnh, bất định và nhất quán XAI trên **held-out** chỉ mang tính mô tả: dùng ensemble v3 đóng băng, không
    chọn tham số nào.

## 1. Pipeline thực tế (như đã cài đặt)
```
video ─► [v3] YOLOv8n (conf 0.25, lớp người tham gia giao thông) ─► ByteTrack ─► mỗi bước 10 Hz:
          ├─ đặc trưng chuyển động đối tượng (28 kênh; MỌI phát hiện kể cả conf thấp / chưa theo vết)  ┐
          ├─ optical flow (4 kênh), hiệu khung hình (20 kênh), độ sáng (điểm ảnh)                       ├─► [v3] thống kê cửa sổ (W = 1 s, 8 thống kê)
          ├─ tín hiệu tương tác (18 kênh, từ track, chưa bù chuyển động)                                 ┘      ─► LightGBM ×5 ─► Platt ─► p
          └─ chuyển động ego (homography; chỉ tính cho V4)
[V4] track + homography ─► scene graph (sai phân hữu hạn k = 3, duy trì 2-trong-3) ─► luật R01–R10
     ─► (a) phát hiện thường (tích độ tin cậy)  (b) opinion subjective logic ─► chuỗi giải thích, loại sự kiện
[V4] quyết định: p (v3 đóng băng) + độ tin cậy SL + chất lượng đầu vào ─► LOW / MODERATE / HIGH(+thận trọng) / INSUFFICIENT / DEGRADED
[V4] SHAP (TreeSHAP của các thành viên v3) khi cảnh báo bắt đầu ─► vết niêm phong
```

**Mức gắn kết.**
- **Quyết định rủi ro hoàn toàn do mô hình v3 đóng băng.**
- Scene graph và KG chỉ ảnh hưởng tới giải thích, loại sự kiện và các trạng thái INSUFFICIENT / thận trọng.
- **Cổng độ tin cậy.** Trạng thái INSUFFICIENT và thận trọng phụ thuộc vào độ tin cậy SL (§A4).
- **Cổng OOD.** Tài liệu ghi là đang hoạt động, nhưng chưa được nối vào code (§A7).

## 2. Phát hiện theo module (đã đo)

### A1. Nhận thức: đại lượng thay thế, 1.276 video dev (cache gốc, trích xuất trước bộ ổn định lớp v3.4.2)
| Đại lượng thay thế (trung vị theo video) | Tất cả | Ánh sáng thường (1.153) | Chạng vạng (72) | **Tối (41)** | Mưa |
|---|---|---|---|---|---|
| Số phát hiện mỗi khung | 2.74 | 2.80 | 2.53 | **0.61** | — |
| Độ tin cậy detector trung bình | 0.58 | 0.58 | 0.57 | **0.44** | 0.56 |
| Tỉ lệ phát hiện có conf < 0.4 | 0.20 | | | | |
| Độ dài track trung vị (bước 0.1 s) | 8 | 8 | 7 | **4.75** | |
| Track ngắn (< 3 bước) | 0.23 | 0.23 | 0.24 | **0.33** | 0.24 |
| Dấu hiệu đổi id (track cùng lớp bắt đầu lại trong 0.3 s với IoU > 0.3), mỗi phút | 3.0 | 3.0 | 3.0 | 0.0 | 3.0 |
| Mất track giữa khung (khung lớn, không ở mép), mỗi phút | 9.1 | 9.2 | 10.4 | 3.4 | **14.8** |
| Số lần đổi lớp mỗi track | 0.27 | | | | |

**Các đại lượng thay thế cho thấy:**
- **Nhận thức suy giảm mạnh vào ban đêm:** số phát hiện ít hơn 4.6 lần, và track ngắn hơn.
- **Mưa làm số lần mất track giữa khung tăng gấp đôi.**
- **Độ tin cậy:** cứ 5 phát hiện thì có 1 có conf < 0.4, và đặc trưng chuyển động đối tượng của v3 dùng tất cả (ngưỡng 0.25).
- **Điều kiện camera:** nhoè chuyển động, rung và rớt khung đã được đo ở v3 (`experiments/latest/robustness_v3*.json`) và không
  lặp lại ở đây.

### A2. Scene graph: 300 video dev, 186 phút
| Quan hệ | Mỗi phút | Thời gian tồn tại trung vị | Bách phân vị 10 | Tỉ lệ nhấp nháy (xuất hiện lại ≤ 0.3 s sau khi biến mất) |
|---|---|---|---|---|
| APPROACHING | 215 | **0.2 s** | 0.1 s | 0.18 |
| MOVING_AWAY | 217 | 0.2 s | 0.1 s | 0.28 |
| CUTTING_IN_FRONT_OF | 33 | 0.3 s | 0.1 s | 0.16 |
| CROSSING_PATH | 2.5 | 0.3 s | 0.1 s | 0.25 |
| FOLLOWING | 262 | 0.3 s | 0.1 s | **0.35** |
| NEAR | 821 | 0.2 s | 0.1 s | **0.35** |
| POTENTIAL_CONFLICT | 64 | 0.2 s | 0.1 s | 0.18 |
| INTERACTING_WITH | 88 | 0.2 s | 0.1 s | 0.19 |
| OCCLUDING | 48 | 0.2 s | 0.1 s | 0.19 |
| SAME_DIRECTION | 19 | 0.1 s | 0.1 s | 0.22 |

- **Bất biến cấu trúc: 0 vi phạm** (kiểm tra bằng chương trình ở mọi bước):
  - không có cạnh tham chiếu tới nút không tồn tại, không lệch dấu thời gian;
  - độ tin cậy cạnh không bao giờ vượt độ tin cậy nút;
  - nhiều nhất một xe phía trước; không có APPROACHING cùng lúc với MOVING_AWAY trên cùng một cặp.
- **Ổn định theo thời gian: kém.**
  - **Thời gian tồn tại.** Quan hệ tồn tại trung vị 0.2–0.3 s.
  - **Nhấp nháy.** 16–35 %.
  - **Đối xứng do nhiễu.** APPROACHING và MOVING_AWAY xuất hiện với tần suất ngang nhau.
  - **Nguyên nhân.** Các quan hệ động học bị nhiễu ước lượng chi phối: tốc độ phóng to và vận tốc là sai phân hữu hạn 3 bước của
    các khung bao bị rung, và điều kiện duy trì chỉ là 2-trong-3.
- **Các nhóm quan hệ** (mô tả trong tài liệu scene graph):
  - hình học: NEAR, OCCLUDING, LOCATED_IN, FOLLOWING (xe phía trước = khung thấp nhất trong hành lang);
  - động học: APPROACHING, MOVING_AWAY, CUTTING_IN, CROSSING, SAME_DIRECTION;
  - suy diễn: POTENTIAL_CONFLICT, INTERACTING_WITH.

### A3. Đánh giá rủi ro: luồng OOF dev của v3 (= A0, tái lập chính xác), ngưỡng ở 10 FA/h
| | Giá trị |
|---|---|
| Mẫu dương được cảnh báo 0–5 s trước sự kiện | 106 / 638 (16.6 %) |
| Chỉ được cảnh báo **sau** sự kiện (muộn) | 49 (7.7 %) |
| **Bỏ sót** | 483 (75.7 %) |
| Thời gian báo trước của các lần trúng: trung vị [IQR] | **0.78 s** [0.39, 1.52] |
| p đã hiệu chỉnh trung vị tại −3 / −2 / −1 / −0.5 s | 0.52 / 0.60 / 0.71 / 0.77 (rủi ro chỉ bắt đầu thấy được trong khoảng 1 s cuối) |
| Tín hiệu đơn tốt nhất, AUROC đơn biến (cửa sổ OOF dev) | lead_gap_rate 0.68, looming_all 0.67, lead_bottom_y 0.64, res_tau_center 0.63, **tau_center 0.62**, ego_ttr 0.60, điểm cắt làn 0.56, lateral-in 0.51 |
| Lái xe bình thường: số lần chuyển mức / phút, số đợt / giờ (20 FA/h), bắt đầu lại trong 2 s | 0.85 / 19.3 / 4 % |

- **Rủi ro tức thời thì thấy được; rủi ro đang hình thành thì không.**
  - Khả năng phân biệt đến từ tín hiệu của giây cuối: looming, khoảng cách tới xe trước thu hẹp.
  - Tín hiệu cắt làn và chuyển động ngang hầu như không phân biệt được.
- **TTC dựa trên ảnh.** TTC ảnh (tau) là tín hiệu yếu (AUROC 0.62). Không chỗ nào giả định khoảng cách vật lý, và cũng không có
  thông tin đó.
- **Hiệu chỉnh.**
  - OOF dev: ECE 0.287 khi chưa hiệu chỉnh, 0.016 sau Platt.
  - Held-out (mô hình đóng băng): ECE 0.028, Brier 0.176.

### A4. Bất định (cửa sổ held-out, ensemble v3 đóng băng, mang tính mô tả)
| Tín hiệu | AUROC phát hiện lỗi | Tỉ lệ lỗi ở độ phủ 100 / 70 / 50 % |
|---|---|---|
| Entropy (tổng) | **0.70** | 0.262 / 0.185 / 0.146 |
| Aleatoric (entropy − MI) | 0.69 | — |
| Mutual information (epistemic) | 0.65 | 0.262 / 0.213 / 0.179 |
| **1 − độ tin cậy nhận thức SL (V4)** | **0.52** | 0.262 / 0.257 / 0.247 (gần như không có lợi ích chọn lọc) |

**Phản ứng của độ tin cậy SL với lỗi nhận thức được tiêm vào** (dev, 300 video, cùng các bước):
- trung bình 0.570 khi sạch, 0.561 khi có nhiễu;
- AUROC giữa bước có nhiễu và bước sạch 0.52.

**Tín hiệu độ tin cậy nhận thức của V4 không phản ánh lỗi nhận thức và không dự đoán được lỗi của mô hình.** Hiện nó điều khiển
INSUFFICIENT_EVIDENCE và cờ HIGH thận trọng qua một ngưỡng **chưa được kiểm chứng** (0.45). Các tham số bất định khác cũng được
chọn mà không kiểm chứng:
- u > 0.5 / 0.8 cho "thiếu bằng chứng";
- suy giảm theo thời gian 0.8, suy giảm bằng chứng 0.9, tỉ lệ cơ sở 0.1;
- độ tin cậy cơ sở của các luật.

Ngược lại, entropy của ensemble có mang thông tin: lỗi chọn lọc giảm từ 26 % xuống 15 % ở độ phủ 50 %.

### A5. Knowledge graph (luật R01–R10; thống kê luật trên dev như trong tài liệu KG)
- **Luật trùng.** R03 **chỉ** kích hoạt khi R02 kích hoạt (tập con 100 %, Jaccard 0.58), tức R03 là R02 với ngưỡng chặt hơn.
  Noisy-OR của bộ máy thường đếm trùng nó; bộ máy SL giữ giá trị lớn nhất cho mỗi đối tượng.
- **Luật chồng lấp.** R06 chồng lấp R02 / R03 (Jaccard 0.20–0.21), vì POTENTIAL_CONFLICT bao gồm điều kiện "tau < 2 s trong hành
  lang".
- **R09 (thiếu bằng chứng)** kích hoạt ở 34–36 % số bước, cả khi lái bình thường lẫn trước sự kiện. Nó không mang thông tin.
- **R04 (người đi bộ băng qua)** hầu như không kích hoạt trên Nexar, nên chưa được kiểm định.
- **R10 (tương tác phía trước)** yếu (lift 1.2).
- **Nguồn gốc.**
  - Các bộ ba ontology được đánh dấu "hypothesis".
  - Độ tin cậy cơ sở của luật (0.4–0.9) được đặt bằng tay, không có nguồn gốc từ dữ liệu.
  - Không luật nào tạo sự kiện khi không có cạnh: 0 phát hiện rủi ro không có cạnh.
- **Thông tin còn thiếu.** Track chưa đủ 3 bước không sinh quan hệ (đã kiểm thử). Bóng tối chỉ kích hoạt R08 (nhận thức suy giảm),
  không bao giờ kích hoạt luật rủi ro.

### A6. XAI
| Kiểm tra | Kết quả |
|---|---|
| SHAP trung thực với cách tính của v3 | Có: độ chính xác cục bộ 1e-14; bài kiểm tra xoá đạt 100 % |
| Nhất quán theo thời gian của SHAP (các bước liên tiếp trong 3 s trước sự kiện, 40 mẫu dương held-out) | Nhóm đứng đầu không đổi ở 86 % số bước; Spearman thứ hạng nhóm 0.82 |
| Chuỗi luật trung thực với mô hình | **Không**: mô hình v3 không dùng chúng. Chúng là bằng chứng quan sát, nhưng giao diện hiển thị dưới mục "Why" / "Reasoning path" mà không nói rằng mô hình không dùng chúng. *(Đã sửa ở vòng gán nhãn: trang 4 giờ tách ba loại giải thích)* |
| Độ phủ giải thích | SHAP 100 %; chuỗi KG 47 % cảnh báo |
| Chế độ trực tiếp | **Không có SHAP** (vết chỉ có bằng chứng đồ thị) |
| Nhãn nhóm | Nhóm "v3_motion" trộn kênh chuyển động đối tượng (track) với kênh optical flow / độ sáng (điểm ảnh), nên nhãn gây hiểu nhầm |
| Liên kết tới khung / thời điểm / đối tượng / track | Có (toàn vẹn vết 100 %) |

### A7. Bộ máy quyết định (xem mã + luồng dev)
- **INSUFFICIENT ghi đè.** INSUFFICIENT_EVIDENCE thay thế cảnh báo MODERATE mỗi khi độ tin cậy SL < 0.45. Tín hiệu này không mang
  thông tin (A4), nên việc này giấu cảnh báo MODERATE mà không có lý do đã kiểm chứng.
- **Cổng OOD chưa được nối.** Tài liệu ghi (UNCERTAINTY.md: "OOD ≥ 0.99 → INSUFFICIENT") nhưng code **chưa nối**: pipeline luôn
  truyền `ood=None`. Tài liệu và code không khớp.
- **Vết trùng.** Không có hysteresis hay thời gian dừng tối thiểu. Mỗi lần đổi mức lại tạo một vết, nên dao động MODERATE ↔ HIGH
  tạo ra vết trùng.
- **Sự kiện trùng.** Đợt sự kiện bị tách ra chỉ vì một bước bị hụt.
- **Những điều đã đúng.**
  - Bất định cao không bao giờ làm tăng mức (đã kiểm thử).
  - DEGRADED_INPUT ghi đè mọi trạng thái khác.
  - Khi lái bình thường, hiếm khi bắt đầu lại trong 2 s (4 %).
- **Tên mức.** "HIGH" của V4 là mức WARNING của v3 (10 FA/h). Mức HIGH riêng của v3 (5 FA/h) không được dùng.
- **Phát hiện đầu vào suy giảm khi phát lại** chỉ gần đúng: đen / cháy sáng / đóng băng được phát hiện từ kênh cache, còn mờ và
  đứng hình thì không.

## 3. Vấn đề theo mức độ nghiêm trọng
| ID | Mức độ | Module | Vấn đề | Bằng chứng |
|---|---|---|---|---|
| C1 | **Nghiêm trọng** | Bất định / Quyết định | Độ tin cậy nhận thức SL không mang thông tin nhưng lại làm cổng cho cảnh báo (INSUFFICIENT thay MODERATE; HIGH thận trọng), với ngưỡng chưa kiểm chứng | AUROC phát hiện lỗi 0.52; 0.52 với lỗi tiêm vào |
| C2 | **Nghiêm trọng** | Scene graph | Quan hệ động học bị nhiễu chi phối (tồn tại trung vị 0.2 s, nhấp nháy tới 35 %, APPROACHING ≈ MOVING_AWAY); mọi chuỗi, luật và loại sự kiện đều thừa hưởng điều này | Bảng A2 |
| H1 | Cao | Quyết định / tài liệu | Cổng OOD có trong tài liệu nhưng chưa nối vào code | `pipeline.step` truyền `ood=None` |
| H2 | Cao | XAI | Bằng chứng luật được hiển thị là "Why" mà không tách khỏi giải thích mô hình; không có SHAP khi chạy trực tiếp | A6. *Phần tách giải thích đã sửa ở vòng gán nhãn; SHAP trực tiếp chưa có* |
| H3 | Cao | Bất định / KG | Mọi tham số bất định và luật đều chưa được kiểm chứng | A4, A5 |
| H4 | Cao | Rủi ro | 76 % sự kiện bị bỏ sót và 8 % chỉ được cảnh báo sau sự kiện ở 10 FA/h; báo trước 0.78 s; rủi ro đang hình thành không được nắm bắt (giới hạn năng lực của đặc trưng v3) | A3 |
| H5 | Cao | Nhận thức | Ban đêm: ít phát hiện hơn 4.6 lần, track ngắn; không có trạng thái đầu vào "tối" nào ảnh hưởng tới quyết định | A1 |
| M1 | Trung bình | KG | Luật trùng / chồng lấp (R03 ⊂ R02, R06 ∩ R02); R09 không mang thông tin; R04 chưa kiểm định | A5 |
| M2 | Trung bình | Quyết định | Không có hysteresis / thời gian dừng; vết trùng khi đổi mức; sự kiện bị tách khi hụt một bước | A7 |
| M3 | Trung bình | Nhận thức | Dấu hiệu đổi id 3 / phút; mất track giữa khung 9 / phút (15 / phút khi mưa); 23 % track ngắn. Cache offline có trước bộ ổn định lớp (chế độ trực tiếp thì có), dẫn tới lệch giữa offline và trực tiếp | A1 |
| M4 | Trung bình | Nhận thức / đặc trưng | Đặc trưng chuyển động v3 dùng phát hiện có conf tới 0.25 (20 % < 0.4); scene graph dùng 0.30; công thức độ tin cậy nút mang tính tuỳ tiện | A1 |
| M5 | Trung bình | XAI | Nhóm SHAP "v3_motion" trộn kênh chuyển động đối tượng và kênh điểm ảnh | A6 |
| M6 | Trung bình | Hệ thống | Khác biệt giữa V4 trực tiếp và offline (lấy mẫu theo đồng hồ thực) chưa được định lượng | Báo cáo kiểm thử |
| L1 | Thấp | XAI / Giao diện | Hiển thị hai khái niệm độ tin cậy (độ tin cậy cạnh và belief SL) | — |
| L2 | Thấp | Quyết định | Tên mức của V4 khác v3 | — |
| L3 | Thấp | Bất định | Phát hiện đầu vào suy giảm khi phát lại chỉ gần đúng | — |

## 4. Thứ tự công việc đề xuất và tiêu chí nghiệm thu (Phase B; chưa cài đặt mục nào)
Mỗi bước có baseline, ablation, đo độ trễ và kiểm tra hồi quy. Mọi lựa chọn đều làm trên OOF dev; held-out chỉ đánh giá một lần
ở cuối. Mô hình và ngưỡng v3 giữ đóng băng.

| # | Sửa | Phương pháp (giả thuyết) | Tiêu chí nghiệm thu |
|---|---|---|---|
| 1 | C2 | Động học bền: khớp bình phương tối thiểu trong 1 s cho tỉ lệ và vị trí, thay cho sai phân 3 bước; hysteresis khi vào / ra cho quan hệ động học | Trên dev: nhấp nháy động học < 10 %; thời gian tồn tại trung vị ≥ 0.8 s; APPROACHING / MOVING_AWAY bất đối xứng trong 2 s trước sự kiện; lift của luật không thấp hơn; độ trễ < +1 ms / bước |
| 2 | C1, H3 | Kiểm chứng hoặc thay độ tin cậy nhận thức. Dựng các tín hiệu ứng viên (tuổi track, xu hướng độ tin cậy, độ rung khung, độ tối, số phát hiện) và kiểm tra chúng trên dev với (a) lỗi tiêm vào và (b) lỗi của mô hình. Chỉ dùng tín hiệu nếu AUROC phát hiện lỗi trên dev vượt entropy, với ngưỡng chọn theo đường rủi ro–độ phủ trên dev. Nếu không, bỏ cổng độ tin cậy và hiển thị entropy ensemble thay thế | Báo cáo AUROC dev; bật / tắt cổng theo quy tắc; held-out một lần |
| 3 | H1 | Nối bách phân vị OOD với ngưỡng kiểm chứng trên dev (rủi ro–độ phủ), hoặc xoá nó khỏi tài liệu và code | Code khớp tài liệu; báo cáo kiểm chứng dev |
| 4 | H2, M5 | Tách "giải thích mô hình (SHAP của v3)" khỏi "bằng chứng theo luật (mô hình không dùng)" trong vết và giao diện; tách nhóm SHAP (chuyển động đối tượng / camera & điểm ảnh / tương tác); tính SHAP bất đồng bộ khi chạy trực tiếp | Lược đồ vết có cả hai, mỗi loại có nhãn; vết trực tiếp có SHAP; độ trễ đường cảnh báo không đổi |
| 5 | M2 | Hysteresis cho quyết định (thời gian dừng tối thiểu; gộp các đợt có khoảng hở ≤ 1 s; mỗi đợt một vết) | Luồng dev: recall và FA/h không đổi (cùng thời điểm bắt đầu); vết và sự kiện trùng = 0 |
| 6 | M1 | Dọn luật: R03 thành một mức độ nghiêm trọng của R02; bỏ phần tau trùng khỏi R06; định nghĩa lại hoặc bỏ R09; chạy lại thống kê luật | Không có luật trùng (Jaccard giữa các luật rủi ro < 0.3); báo cáo lại thống kê luật |
| 7 | H5, M3, M4 | Nhận thức: trạng thái đầu vào tối / ít phát hiện, kiểm chứng với siêu dữ liệu ánh sáng Nexar (dev); định lượng lệch offline / trực tiếp do bộ ổn định lớp; đặc trưng có trọng số theo độ tin cậy chỉ như một biến thể v4 có kiểm định (v3 đóng băng) | Có bằng chứng dev cho từng mục; không thay đổi v3 |
| 8 | Phase C | Bộ kịch bản AI core (track tổng hợp có hành vi kỳ vọng). Kịch bản trên video thật chờ có ground truth do người xác nhận | Mỗi kịch bản ghi lại kỳ vọng so với thực tế |

**Không dự kiến:**
- bộ dự đoán mới, GNN, Transformer hay LLM: H1 cho thấy không có cải thiện, và chưa có giả thuyết mới nào biện minh cho việc đó;
- bất kỳ thay đổi nào với v3.

**Trạng thái ngày 2026-11-29:** mục 1 (B1, sửa scene graph) **chưa được áp dụng**. Mục 4 được thực hiện một phần ở vòng gán nhãn:
trang 4 tách ba loại giải thích.
