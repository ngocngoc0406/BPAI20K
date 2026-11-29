# SafeDrive V4 Annotation: Thí nghiệm E1–E6

## Quy tắc chung
- Không mô phỏng số liệu của con người. Thí nghiệm nào cần người gán nhãn thật thì ghi **NOT EVALUATED** cho đến khi có ít
  nhất hai người gán nhãn đã qua đào tạo, mỗi người đã nộp độc lập trên cùng các video.
- Không thí nghiệm annotation nào dùng tập held-out (224 video).
- v3 giữ nguyên: trọng số, đặc trưng, ngưỡng, hiệu chỉnh và `frozen_v3_hashes.json`.
- Mô hình không bao giờ tự ghi nhãn, và người gán nhãn không thấy đầu ra của mô hình.

**Trạng thái ngày 2026-11-29.** Kho annotation **chưa có nhãn nào của con người** trên video thật. Bản ghi duy nhất là của các
bài kiểm thử tổng hợp, nằm trong thư mục tạm.

| Thí nghiệm | Câu hỏi | Trạng thái |
|---|---|---|
| E1 | Sự kiện theo thời gian: hai người gán nhãn đồng thuận đến đâu về có / không có sự kiện, loại và ranh giới? | **NOT EVALUATED** (chưa có người gán nhãn) |
| E2 | Tương tác: có đồng thuận về đối tượng và quan hệ không? | **NOT EVALUATED** |
| E3 | Độ bất định: bất đồng có tập trung ở các nhãn uncertain / độ tin cậy thấp không? | **NOT EVALUATED** |
| E4 | Gắn bằng chứng: bắt buộc khung hình bằng chứng có thay đổi độ đồng thuận hoặc thời gian gán nhãn không? | **NOT EVALUATED** |
| E5 | Gán nhãn chủ động so với chọn ngẫu nhiên, cùng ngân sách | **Chưa có kết quả hoàn chỉnh**: lần chạy bị dừng (xem bên dưới) |
| E6 | Scene graph tự động có đúng so với tương tác do người gán không? | **NOT EVALUATED** (cần tương tác của người, có id theo vết) |

## E1: Đồng thuận về sự kiện theo thời gian
- **Giả thuyết** (đặt trước khi có dữ liệu): κ có / không có sự kiện ≥ 0.6, và độ lệch ranh giới trung vị ≤ 1 s.
- **Dữ liệu:**
  - ≥ 50 video dev, phân tầng theo nhãn có sẵn: 25 dương tính và 25 âm tính Nexar. Người gán nhãn không thấy nhãn này.
  - Mỗi video do 2 người gán nhãn độc lập.
- **Chỉ số** (`agreement.video_agreement` / `dataset_agreement`):
  - F1 phát hiện sự kiện (ghép tham lam với tIoU ≥ 0.3);
  - tIoU trung bình của các sự kiện ghép được;
  - κ về loại sự kiện, tính hai cách: trên sự kiện ghép được, và tính cả sự kiện không ghép được là "không có";
  - κ có / không có sự kiện;
  - độ lệch ranh giới (bắt đầu, đỉnh, kết thúc).
- **Baseline:** mức đồng thuận của từng người với nhãn clip Nexar có sẵn (chỉ ở mức clip).
- **Khoảng tin cậy:** bootstrap theo video, 1.000 lần lấy mẫu lại.
- **Phân tích lỗi:** điều phối viên đọc danh sách bất đồng.
- **Kết quả:** NOT EVALUATED.

## E2: Đồng thuận về tương tác
- **Chỉ số:**
  - F1 ghép đối tượng: cùng id theo vết, hoặc IoU khung bao ≥ 0.3 trong vòng 0.5 s;
  - F1 quan hệ: cùng chủ thể, quan hệ, đối tượng, với tIoU ≥ 0.3;
  - κ về loại quan hệ trên các cặp đối tượng ghép được.
- **Giả thuyết:** F1 quan hệ ≥ 0.5 với APPROACHING / CUTTING_IN / FOLLOWING.
- **Kết quả:** NOT EVALUATED.

## E3: Tính hữu ích của độ bất định
- **Giả thuyết:** tỉ lệ bất đồng ở các sự kiện mà một trong hai người đánh dấu uncertain / độ tin cậy thấp cao hơn phần còn
  lại. Mức chênh phải > 0 và khoảng bootstrap 90 % không chứa 0.
- **Chỉ số:**
  - κ có trọng số bậc hai cho các trường thứ bậc;
  - tỉ lệ uncertain và tỉ lệ độ tin cậy thấp;
  - tỉ lệ bất đồng theo từng tầng.
- **Kết quả:** NOT EVALUATED.

## E4: Gắn bằng chứng
- **Ablation:** bắt buộc khung hình bằng chứng (quy tắc hiện tại) so với bằng chứng tuỳ chọn. Hai điều kiện dùng hai tập video
  khác nhau, cùng người gán nhãn.
- **Chỉ số:**
  - độ đồng thuận (các chỉ số E1);
  - thời gian gán nhãn mỗi video;
  - tỉ lệ nhãn bị rút lại về sau.
- **Kết quả:** NOT EVALUATED, vì hai lý do:
  - thí nghiệm cần người gán nhãn;
  - thiết lập lược đồ thứ hai chưa được cài đặt. Kho hiện bắt buộc bằng chứng với các loại sự kiện.

## E5: Gán nhãn chủ động so với ngẫu nhiên (mô phỏng)
- **Câu hỏi nghiên cứu:** với cùng ngân sách gán nhãn, việc chọn video cần gán nhãn bằng độ ưu tiên không dùng nhãn có cho
  kết quả tốt hơn chọn ngẫu nhiên không? "Tốt hơn" được đo theo ba mặt: mô hình nghiên cứu tốt hơn, nhiều sự kiện hơn, hoặc
  phủ nhiều điều kiện hơn.
- **Oracle:** **nhãn clip Nexar có sẵn do con người gán** của các video dev được chọn. Đây là mô phỏng: không tạo nhãn mới,
  không có nhãn do AI gán.
- **Dữ liệu:**
  - Tập ứng viên: dev fold 1–4 (~1.020 video).
  - Tập đánh giá: các cửa sổ theo giao thức v3 của dev fold 0 (không bao giờ được chọn).
  - Không dùng tập held-out.
- **Mô hình:**
  - LightGBM nghiên cứu, 3 thành viên bagging;
  - nhóm đặc trưng v3, nhãn v3 L7;
  - huấn luyện lại sau mỗi vòng.

  Đây không phải v3 và không bao giờ được triển khai.
- **Giao thức:**
  - Mọi chiến lược dùng cùng tập khởi đầu ngẫu nhiên 40 video.
  - Mỗi vòng thêm 40 video, cho đến 360.
  - Lặp với 5 seed.
- **Chiến lược:**
  - `random`;
  - `uncertainty`: entropy cửa sổ top-10 của mô hình nghiên cứu hiện tại;
  - `disagreement`: độ lệch chuẩn giữa các thành viên, top-10;
  - `rarity`: nghịch đảo tần suất của tổ hợp ánh sáng × thời tiết × bối cảnh, cộng với tần suất các luật hiếm R01 / R04 / R05;
  - `hybrid`: trung bình hạng của uncertainty và rarity.
- **Chỉ số:**
  - mAP đánh giá (giao thức Nexar) theo ngân sách, và diện tích dưới đường mAP;
  - tỉ lệ video có sự kiện được chọn;
  - số tổ hợp điều kiện khác nhau được phủ;
  - chênh lệch AUC ghép cặp so với random, theo từng seed.

### Kết quả E5
**Trạng thái: CHƯA HOÀN THÀNH.** Lần chạy (`python -m safedrive_v4.evaluation.annotation_e5 --seeds 5`, ước tính ~75 phút) bị
dừng khi phiên làm việc kết thúc. Nó mới xong seed 0 cho 2/5 chiến lược:

| Seed 0, ngân sách 360 video | mAP đánh giá cuối | Tỉ lệ video có sự kiện | Số tổ hợp điều kiện |
|---|---|---|---|
| random | 0.572 | 0.49 | 29 |
| uncertainty | 0.529 | 0.61 | 25 |

Một seed **không đủ để kết luận**. Chọn theo độ bất định lấy được nhiều video có sự kiện hơn, nhưng mAP thấp hơn và phủ ít điều
kiện hơn ở seed này. Cần chạy lại đủ 5 seed, rồi mới báo cáo chênh lệch AUC và khoảng biến thiên theo seed
(`experiments/v4/annotation_e5.json`).

## E6: Kiểm chứng scene graph bằng tương tác của con người
- **Phương pháp:** `kg_link.scene_graph_validation` so sánh quan hệ obj→ego tự động với khoảng tương tác do người gán trên
  cùng id theo vết. Kết quả là precision và recall theo bước thời gian, cho từng loại quan hệ.
- **Scene graph không mô hình hoá:** BRAKING, YIELDING, BLOCKING, COLLISION_INTERACTION.
- **Kiểm tra mã:** đã kiểm thử trên snapshot tổng hợp. Precision và recall đều nằm giữa 0 và 1, đúng như dữ liệu được dựng.
- **Kết quả trên dữ liệu thật:** NOT EVALUATED, vì chưa có tương tác nào của người có id theo vết.
- **Ưu tiên:** đây là phép đo có giá trị nhất nên làm đầu tiên khi có người gán nhãn, vì bản đánh giá AI core cho thấy quan hệ
  không ổn định (thời gian tồn tại trung vị 0.2 s, mục C2).

## Cần gì để đánh giá E1–E4 và E6
- Hai người gán nhãn đã qua đào tạo, có bí danh trong `access.json`.
- Mỗi người 50 video dev, làm độc lập.
- Một điều phối viên để phân xử.

Mã nguồn, chỉ số và giao diện đã sẵn sàng và đã được kiểm thử trên bản ghi tổng hợp.
