# SafeDrive AI v4: Knowledge Graph giao thông và suy luận (kg-1.0)

Mã nguồn:
- `safedrive_v4/knowledge_graph/ontology.py`
- `safedrive_v4/reasoning/rules.py`
- `safedrive_v4/reasoning/engine.py`

## 1. Lựa chọn cách biểu diễn
| Phương án | Đánh giá |
|---|---|
| RDF / OWL | Chuẩn và dễ liên thông, nhưng cần rdflib và một bộ suy luận (chưa cài). v4 không dùng suy luận logic mô tả, nên chi phí không đáng |
| Đồ thị thuộc tính (trong tiến trình) | Nút và cạnh có kiểu, kèm thuộc tính; khớp với mô hình dữ liệu của scene graph |
| NetworkX | **Được chọn.** Đã cài sẵn (3.7), chạy trong tiến trình, dễ kiểm tra, xuất được ra JSON node-link và bộ ba chủ ngữ–vị ngữ–tân ngữ |
| Neo4j | Một máy chủ cơ sở dữ liệu cho đồ thị chỉ khoảng 70 nút; không cần nhiều người dùng hay lưu bền. **Không dùng** |

File xuất (đều do `knowledge_graph.ontology.export` ghi):
- `traffic_kg.nodelink.json`
- `traffic_kg.triples.tsv`

## 2. Ontology
Các lớp (phân cấp SUBCLASS_OF):
- **Người tham gia giao thông.**
  - RoadUser → Vehicle → {EgoVehicle, Car, Bus, Truck, Motorcycle}.
  - RoadUser → {Bicycle, Pedestrian}.
- **Kịch bản và tương tác.**
  - RoadScenario → {CutInScenario, CarFollowingScenario, CrossingScenario}.
  - TrafficInteraction.
- **Yếu tố rủi ro.** RiskFactor → {LowTTC, HighClosingSpeed, LateralIntrusion, TrajectoryConflict, VulnerableRoadUserInPath,
  LeadDeceleration, Occlusion, PerceptionDegradation}.
- **Mức rủi ro.** RiskLevel → {PotentialCollisionRisk, ElevatedRisk, LowRisk}.
- **Luật giao thông.** TrafficRule → {KeepSafeDistance, YieldToPedestrians, SafeLaneChange}.
- **Khác.** Evidence, Warning, và Uncertainty → {ObservationReliability, InsufficientEvidence}.

Mỗi quan hệ scene graph là một thể hiện (INSTANTIATES) của một khái niệm trong ontology. Ví dụ: `rel:CUTTING_IN_FRONT_OF` →
CutInScenario.

**Các bộ ba miền là giả thuyết** (trạng thái `hypothesis`) cần kiểm định, không phải ground truth. Ví dụ:
- `Motorcycle CAN_PERFORM CutInScenario`
- `LowTTC INDICATES PotentialCollisionRisk`
- `Occlusion REDUCES ObservationReliability`
- `HighClosingSpeed INCREASES PotentialCollisionRisk`
- `ObservationReliability CONDITIONS Warning` (theo thiết kế: độ tin cậy thấp cho ra "thiếu bằng chứng", không phải "rủi ro cao")

## 3. Luật
Mỗi luật có:
- id, điều kiện kích hoạt, đầu vào;
- các quan hệ KG được dùng;
- độ tin cậy cơ sở;
- mẫu giải thích, chỉ được điền **bằng giá trị đo được**;
- các ngoại lệ.

Luật chỉ tạo ra **phát hiện**, không bao giờ tạo cảnh báo.

| ID | Loại | Điều kiện | Quan hệ KG dùng | Độ tin cậy cơ sở | Ngoại lệ |
|---|---|---|---|---|---|
| R01 cắt làn | Rủi ro | CUTTING_IN_FRONT_OF hợp lệ | Vehicle CAN_PERFORM CutInScenario; LateralIntrusion INCREASES PotentialCollisionRisk | 0.80 | Xe mình đang rẽ ×0.5; bị che / cắt mép ×0.7 |
| R02 tiến lại nhanh | Rủi ro | APPROACHING, tau < 2.5 s | LowTTC INDICATES PotentialCollisionRisk | 0.70 | tau dựa trên ảnh; bị che ×0.7; đang rẽ ×0.5 |
| R03 TTC thấp + tiến lại nhanh | Rủi ro | tau < 1.5 s và g > 0.5 /s | HighClosingSpeed INCREASES …; LowTTC INDICATES … | 0.85 | Như R02 |
| R04 người yếu thế băng qua | Rủi ro | CROSSING_PATH (người đi bộ / xe đạp) | VulnerableRoadUserInPath INCREASES … | 0.75 | Đối tượng ở xa ×0.5; bị che ×0.7 |
| R05 dấu hiệu xe trước giảm tốc | Rủi ro | FOLLOWING, tốc độ phóng to của xe trước tăng > 1 /s mỗi giây | CarFollowingScenario CAN_INVOLVE LeadDeceleration | 0.60 | Không phát hiện đèn phanh; xe mình tăng tốc cũng có thể tạo dấu hiệu giống vậy |
| R06 xung đột quỹ đạo | Rủi ro | POTENTIAL_CONFLICT hợp lệ | TrajectoryConflict INDICATES … | 0.60 | Giả định vận tốc ảnh không đổi |
| R07 bị che | Độ tin cậy | OCCLUDING gần đường đi | Occlusion REDUCES ObservationReliability | 0.60 | — |
| R08 nhận thức suy giảm | Độ tin cậy | Khung tối, độ tin cậy detector thấp hoặc track không ổn định | PerceptionDegradation REDUCES ObservationReliability | 0.80 | — |
| R09 thiếu bằng chứng | Thiếu bằng chứng | Có đối tượng trong hành lang nhưng chưa có ước lượng chuyển động đáng tin | ObservationReliability CONDITIONS Warning | 0.90 | — |
| R10 tương tác phía trước | Rủi ro (yếu) | INTERACTING_WITH giữa các đối tượng trong vùng đường đi | TrafficInteraction INCREASES ElevatedRisk | 0.40 | Không liên quan tới xe mình |

**Bộ máy suy luận.**
- *Xung đột.*
  - Bằng chứng rủi ro trên đối tượng bị che một phần bị giảm ×0.8.
  - TTC thấp trên đối tượng đồng thời được đánh giá SAME_DIRECTION (cùng chuyển động) bị giảm ×0.5.
- *Điểm tổng hợp.*
  - risk_evidence là noisy-OR của các phát hiện rủi ro và **không** phải xác suất.
  - reliability bằng 1 − noisy-OR của các phát hiện độ tin cậy.
  - Cờ `insufficient` được bật khi R09 kích hoạt.
- *Chi phí.* 0.045 ms mỗi bước.

**Những điều KG không được làm, và không làm:**
- suy ra sự kiện không quan sát được (đèn giao thông, vạch kẻ làn, khoảng cách);
- biến việc một luật kích hoạt thành cảnh báo.

Việc luật có mang tín hiệu hay không được đo bằng ablation (A2, A5).

## 4. Đánh giá các luật
Xem kế hoạch thí nghiệm, §5:
- cấu hình A2 (v3 + đặc trưng KG) và A5 (chỉ đặc trưng KG);
- tỉ lệ SHAP của đặc trưng KG;
- thống kê tần suất kích hoạt của từng luật trên cửa sổ dương so với âm.

## 5. Suy luận có xét bất định (vòng sản phẩm V4)
**Opinion.** Mọi cạnh và nút đều mang một opinion subjective logic. Bộ máy `reasoning/uncertain_engine.py` kết hợp chúng bằng:
- phép hội (các tiền đề);
- chiết khấu (ngoại lệ, độ tin của luật);
- hợp nhất tích luỹ (các đối tượng độc lập);
- suy giảm theo thời gian.

Chi tiết: [SAFEDRIVE_V4_UNCERTAINTY.md](SAFEDRIVE_V4_UNCERTAINTY.md).

**Vai trò của KG trong sản phẩm (tiêu chí nghiệm thu 4).**
- KG tham gia vào:
  - suy luận;
  - giải thích;
  - xác định loại sự kiện (potential near-miss cần bằng chứng rủi ro KG);
  - cổng bằng chứng tuỳ chọn.
- Khi dùng làm đầu vào cho bộ dự đoán, KG đã được thử (A2, A3, A5) và không giúp ích (kế hoạch thí nghiệm §3–4).

**Thống kê luật** (chỉ dev, `experiments/v4/rule_stats_dev.json`):

| Luật | 2 s trước sự kiện | Lái xe bình thường | Lift | Số lần bắt đầu / phút (bình thường) |
|---|---|---|---|---|
| R01 cắt làn | 0.079 | 0.039 | 2.0 | 4.9 |
| R02 tiến lại nhanh | 0.277 | 0.139 | 2.0 | 19.1 |
| R03 TTC thấp + tiến lại | 0.155 | 0.081 | 1.9 | 14.0 |
| R04 người yếu thế băng qua | 0.001 | 0.003 | 0.2 | 0.3 |
| R05 xe trước giảm tốc | 0.069 | 0.025 | 2.7 | 11.9 |
| R06 xung đột quỹ đạo | 0.137 | 0.067 | 2.0 | 10.3 |
| R07 bị che | 0.046 | 0.042 | 1.1 | 8.3 |
| R08 nhận thức suy giảm | 0.212 | 0.298 | 0.7 | 24.3 |
| R09 thiếu bằng chứng | 0.355 | 0.341 | 1.0 | 51.0 |
| R10 tương tác phía trước | 0.071 | 0.058 | 1.2 | 7.9 |

**Cách đọc bảng.**
- Các luật rủi ro có mang tín hiệu: chúng kích hoạt khoảng gấp 2 lần ngay trước sự kiện.
- Chúng quá thường xuyên để dùng làm báo động: 5–19 lần mỗi phút, trong khi ngân sách báo động là 5–20 lần mỗi giờ.
- Giả thuyết "VulnerableRoadUserInPath INCREASES risk" **chưa được kiểm định** trên Nexar, vì R04 hầu như không kích hoạt.

## 6. Bộ ba từ annotation của con người (vòng gán nhãn)
`safedrive_v4/annotation/kg_link.py` chuyển các bản ghi của con người (đã phân xử, hoặc theo từng người có đánh dấu) thành bộ ba
có bằng chứng và nguồn gốc. Lược đồ chi tiết ở `SAFEDRIVE_V4_ANNOTATION_DATA_SCHEMA.md` §4. Các bộ ba này tách biệt với KG
tự động. Đầu ra mô hình không bao giờ trở thành bộ ba annotation.
