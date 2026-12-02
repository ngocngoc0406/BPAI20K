# SafeDrive AI v4: Dynamic Traffic Scene Graph (lược đồ sg-1.0)

Mã nguồn:
- `safedrive_v4/scene_graph/schema.py` (kiểu dữ liệu)
- `safedrive_v4/scene_graph/builder.py` (bộ dựng tăng dần)

Kiểm thử: `tests/test_v4_graph_reasoning.py`.

## 1. Đầu vào và hệ toạ độ
- **Đầu vào.** Ở mỗi bước (10 Hz), lấy các phát hiện đã theo vết của nhận thức v3 (YOLO rồi ByteTrack), dạng
  `[track_id, coco_class, conf, x1, y1, x2, y2]` theo toạ độ khung hình đã chuẩn hoá.
- **Chuyển động ego.**
  - Biến đổi camera của bước đó: homography do v3 ước lượng (`src/features/ego_motion.py`).
  - Ngữ cảnh cảnh: độ lớn optical flow, flow ngang trung vị, độ sáng, độ tin cậy trung bình của detector.
- **Chỉ trên mặt phẳng ảnh.**
  - Vận tốc là chuyển động ảnh *tương đối với cảnh*: khung bao tại t−k được ánh xạ qua biến đổi camera tích luỹ, và phần chênh
    với khung quan sát được là chuyển động riêng của đối tượng.
  - Tốc độ phóng to `g` tính theo 1/s.
  - `tau_s = 1 / g` là đại lượng thay thế cho time-to-contact trên ảnh (Lee 1976), chỉ đúng khi tốc độ tiến lại không đổi.
- **Không tuyên bố.** Không có khoảng cách, tốc độ hay TTC vật lý nào được tuyên bố. Giá trị chưa biết để là `None`; ví dụ track
  chưa đủ k = 3 bước thì không có vận tốc.

## 2. Nút
| Loại | Có được tạo? | Thuộc tính |
|---|---|---|
| EgoVehicle | Luôn có (`ego`) | Đại lượng thay thế cho chuyển động tiến (độ lớn flow) và cho rẽ (flow ngang trung vị); dựa trên ảnh |
| Car, Bus, Truck, Motorcycle, Bicycle, Pedestrian | Từ track | object_id, lớp, độ tin cậy, bbox, tâm, vận tốc, tốc độ phóng to, gia tốc, tau, lịch sử track có giới hạn (≤ 20 bước), tuổi track, tầm nhìn (visible / partially_occluded / truncated / new), bất định 0..1, vùng |
| RoadRegion | Luôn có: `ego_corridor` (\|x − 0.5\| < 0.2, y > 0.35), `left_adjacent`, `right_adjacent` | **Vùng ảnh cố định**, không phát hiện làn đường |
| TrafficLight | **Không bao giờ**: detector v3 chỉ giữ người tham gia giao thông | Chỉ có chỗ trong lược đồ |
| RiskEvent | Do pipeline tạo cho một cảnh báo (vết bằng chứng), không do bộ dựng tạo | — |

**Bất định của nút** = 1 − độ tin cậy.
- Độ tin cậy = hệ số độ tin cậy detector × hệ số tuổi track × độ ổn định vận tốc × (0.8 nếu bị cắt mép).
- Bị che một phần thì cộng thêm 0.2 vào bất định.

## 3. Cạnh
Mỗi cạnh có:
- nguồn, đích, loại quan hệ và độ tin cậy;
- dấu thời gian;
- `evidence_features`: các con số đã kích hoạt nó;
- `temporal_validity`: first_seen, last_seen, valid_since và độ ủng hộ (m trên n).

**Điều kiện sinh cạnh:**
- cả hai track đều lớn hơn k bước tuổi (đã có vận tốc);
- độ tin cậy ≥ 0.30 và diện tích ≥ 0.002;
- điều kiện đúng ở **≥ 2 trong 3 bước gần nhất, kể cả bước hiện tại**.

| Quan hệ | Điều kiện (dựa trên ảnh) | Bằng chứng |
|---|---|---|
| APPROACHING (obj→ego) | Trong hành lang / vùng kề, g > 0.15 /s. **Sản phẩm (từ v4.0-final):** g thô (so với camera) lấy trung vị 5 bước, thay cạnh của builder qua `V4Pipeline` (vòng 2, `docs/AI_CORE_ROUND2_RESULTS.md`) | scale_growth, tau_s |
| MOVING_AWAY (obj→ego) | Trong hành lang / vùng kề, g < −0.15 /s | scale_growth |
| CUTTING_IN_FRONT_OF (obj→ego) | Ô tô hoặc xe máy ở vùng kề, di chuyển vào trong > 0.08 khung/s, tới hành lang trong vòng 1.5 s | lateral_in, gap, time_to_corridor |
| CROSSING_PATH (obj→ego) | Người đi bộ hoặc xe đạp trong vùng đường đi, tốc độ ngang > 0.10 khung/s | Tốc độ ngang |
| NEAR (obj→ego) | Mép dưới > 0.85 trong hành lang / vùng kề | bottom_y, diện tích |
| NEAR (obj↔obj) | Khoảng cách tâm < 1.5 × kích thước khung trung bình | Khoảng cách tương đối |
| FOLLOWING (ego→xe trước) | Xe trước = khung thấp nhất trong hành lang, ít chuyển động ngang | lateral_in, bottom_y |
| SAME_DIRECTION (xe trước→ego) | Xe mình đang chạy (flow > 0.01) và kích thước xe trước gần như không đổi | g, flow ego |
| OPPOSITE_DIRECTION | **Mặc định tắt** (`enable_opposite_direction=false`): ảnh một camera, không có làn hay hướng, không đủ để suy ra | — |
| POTENTIAL_CONFLICT (obj→ego) | Dự đoán ảnh với vận tốc không đổi tới vùng ego trong vòng 1.5 s, hoặc tau < 2 s trong hành lang | Điểm dự đoán, tau |
| INTERACTING_WITH (obj↔obj) | Cặp đang hội tụ, thời gian gặp nhau trên ảnh < 2 s | Tốc độ tiến lại, thời gian gặp |
| OCCLUDING (trước→sau) | IoU > 0.2; đối tượng phía trước = mép dưới thấp hơn | IoU |
| LOCATED_IN (obj→vùng) | Thuộc vùng | Tâm |

**Độ tin cậy** = min(độ tin cậy các nút) × (độ ủng hộ / n) × độ mạnh của bằng chứng, cắt về 0..1.

## 4. Đồ thị theo thời gian
| Cơ chế | Cài đặt |
|---|---|
| Cửa sổ thời gian trượt | Đặc trưng cửa sổ dùng các bước trong (t − W, t], với W ∈ {0.5, 1, 2} s được so sánh trong ablation |
| Chuỗi snapshot đồ thị | Mỗi bước một `Snapshot`, dùng bởi bộ máy suy luận và GNN (tensor theo bước) |
| Cập nhật cạnh theo thời gian | Mỗi (nguồn, đích, quan hệ) có một hàng đợi duy trì. Khoá nào bị đánh giá sai thì được ghi thêm một lần trượt; khi toàn bộ là sai thì khoá bị bỏ |
| Lịch sử tương tác theo track | Mỗi track có hàng đợi 20 bước (vị trí, vận tốc, tốc độ phóng to); track mất sẽ bị quên sau 20 bước |

**Tăng dần và có giới hạn.** Mỗi bước chỉ xử lý track của bước đó, nên bộ nhớ không tăng theo độ dài video. Chi phí đo trên
1.500 video: **0.99 ms mỗi bước** trên CPU (`experiments/v4/precompute.log`).

## 5. Giới hạn đã biết
- Vùng hành lang cố định: ở khúc cua và giao lộ, "đường đi" chỉ gần đúng.
- Quan hệ trên mặt phẳng ảnh: một đối tượng ở xa và một đối tượng ở gần có thể cho cùng chuyển động ảnh.
- Không quan sát được hướng đi, nên quan hệ cùng / ngược chiều yếu hoặc bị tắt.
- Track bị đổi id sẽ tạo nút mới không có lịch sử. Không quan hệ nào được sao chép giữa các id (đã kiểm thử).
- **Quan hệ không ổn định** (AI core audit, C2): thời gian tồn tại trung vị của quan hệ là 0.2 s. Một nguyên nhân là track có
  nhiều khoảng trống. Phase B1 (bình phương tối thiểu trên 1 s + hysteresis) chưa được áp dụng.
