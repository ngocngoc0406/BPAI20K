# SafeDrive V4: Báo cáo tổng hợp: Gán nhãn thông minh dựa trên bằng chứng

**Ngày:** 2026-11-29.
**Nhánh:** `v4-ai-core` (gộp vào `main`).
**Tài liệu liên quan:**
- `SAFEDRIVE_V4_ANNOTATION_DESIGN.md`, `_DATA_SCHEMA.md`, `_USER_GUIDE.md`
- `_EXPERIMENTS.md`, `SAFEDRIVE_V4_E5_REPORT.md`
- `SAFEDRIVE_V4_ANNOTATION_TEST_REPORT.md`
- Related work §8

## Tóm tắt
- **Hạ tầng gán nhãn đã xong và đã kiểm thử**, tích hợp thành trang 8 của app V4: lược đồ, kho, đồng thuận, phân xử, KG, gán
  nhãn chủ động, xuất dữ liệu.
- **Chỉ E5 đánh giá được**, và chỉ dưới dạng mô phỏng với nhãn Nexar có sẵn. Chọn theo độ bất định **không tốt hơn** chọn ngẫu
  nhiên.
- **E1–E4 và E6 là NOT EVALUATED**, vì chưa có hai người gán nhãn thật. Chưa có nhãn nào của con người trên video thật.
- **v3 không đổi:** trọng số, đặc trưng, ngưỡng, hiệu chỉnh, `frozen_v3_hashes.json`; đã kiểm tra bằng hash ngày 2026-11-29.

## Trả lời 7 câu hỏi nghiệm thu

### 1. Đã cài đặt những gì?
| Thành phần | Tệp | Trạng thái |
|---|---|---|
| A. Sự kiện theo thời gian (bắt đầu / đỉnh / kết thúc, 5 loại, lý do, quan sát) | `annotation/schema.py` | Xong, kiểm thử |
| B. Tương tác (9 quan hệ, ≥ 2 khung bằng chứng, ≥ 0.2 s) và đối tượng (track id hoặc khung bao) | `schema.py` | Xong, kiểm thử |
| C. Bất định (5 thang thứ bậc, bắt buộc lý do) | `schema.py` | Xong, kiểm thử |
| D. Bằng chứng (ảnh JPEG theo hash SHA-256, kiểm tra toàn vẹn) | `store.py` | Xong, kiểm thử |
| E. Counterfactual (chỉ nghiên cứu, phải dựa trên bản ghi có bằng chứng của chính người đó, không bao giờ xuất) | `schema.py`, `store.py`, `export.py` | Xong, kiểm thử |
| F. Gán nhãn chủ động (random / uncertainty / disagreement / rarity / hybrid) và mô phỏng E5 | `active.py`, `evaluation/annotation_e5*.py` | Xong, E5 đã chạy |
| Kho chỉ-ghi-thêm có chuỗi hash, lịch sử, rút lại, khôi phục, khoá khi nộp, gán nhãn mù, phân xử tách riêng | `store.py` | Xong, kiểm thử |
| Đồng thuận theo loại nhãn (κ, tIoU/F1, độ lệch ranh giới, F1 đối tượng / quan hệ, κ có trọng số) | `agreement.py` | Xong, kiểm thử trên dữ liệu tổng hợp |
| Tích hợp KG + XAI (bộ ba có bằng chứng / nguồn gốc, kiểm chứng scene graph E6, ba loại giải thích riêng ở trang 4) | `kg_link.py`, `explainability/views.py` | Xong, kiểm thử |
| Xuất có phiên bản (JSON, CSV, danh sách bằng chứng, nguồn gốc, tập chia), có cổng quyền riêng tư | `export.py` | Xong, kiểm thử |
| Giao diện trang 8, 10 chức năng | `app/views/labeling.py` (trang Gán nhãn & kiểm duyệt) | Xong, kiểm thử bằng AppTest |

### 2. Thành phần nào thật sự mới?
**Không có thành phần nào là tính mới nghiên cứu.** Theo so sánh ở Related work §8, mọi thành phần riêng lẻ đều đã có:
- sự kiện theo thời gian, quan hệ, bất định;
- đồng thuận, học chủ động;
- counterfactual video, nguồn gốc dữ liệu.

Phần **mới đối với dự án** (lựa chọn kỹ thuật, không phải đóng góp khoa học) là cách ghép chúng cho nhãn rủi ro dashcam:
- bằng chứng khung hình **bắt buộc và có hash** cho mọi sự kiện / quan hệ;
- nhật ký chỉ-ghi-thêm có chuỗi hash, kết hợp khoá khi nộp và gán nhãn mù với đầu ra mô hình;
- liên kết nhãn người vào KG, có nguồn gốc tới từng thao tác;
- kiểm chứng scene graph tự động bằng nhãn người;
- tách ba loại giải thích.

Lưu ý: các nguồn ở §8 trích từ kiến thức, chưa tra lại (†).

### 3. Thành phần nào đã có trong nghiên cứu trước?
| Thành phần | Đã có ở |
|---|---|
| Sự kiện theo thời gian và nguyên nhân trong video lái xe | HDD (Ramanishka 2018), DoTA (Yao 2022) |
| Nhãn có cấu trúc tác nhân–hành động / quan hệ theo thời gian | ROAD (Singh 2022), Action Genome (Ji 2020) |
| Lý do bằng văn bản | BDD-X (Kim 2018) |
| Counterfactual trên video | SUTD-TrafficQA (Xu 2021), CLEVRER (Yi 2020) |
| Đồng thuận nhiều người gán nhãn | Cohen κ, Krippendorff α, Dawid–Skene |
| Học chủ động theo bất định / đa dạng | Settles 2009, BALD (Houlsby 2011), core-set (Sener 2018) |
| Nguồn gốc dữ liệu | W3C PROV |
| Công cụ gán nhãn video | CVAT, Label Studio |
| TreeSHAP; scene graph cho rủi ro | Lundberg 2020; Yu / Malawade 2022 |

### 4. Kết quả thí nghiệm nào có bằng chứng?
| Kết quả | Bằng chứng |
|---|---|
| **E5: uncertainty sampling không tốt hơn random** (mô phỏng, dev, 5 seed). Δ AUC-mAP −0.031, t-CI 95 % [−0.043, −0.019], 0/5 seed tốt hơn. Δ mAP cuối −0.028, không có ý nghĩa (bootstrap [−0.070, +0.012]). Xác nhận lại khi rút mẫu đúng v3 | `experiments/v4/annotation_e5_declared_20261129_094015/`, `…_v3sampler_…/`, `SAFEDRIVE_V4_E5_REPORT.md` |
| E5 tái lập được: 25/25 kết quả trùng lần chạy trước | So sánh log |
| Uncertainty chọn nhiều video có sự kiện hơn (64 % so với 50 %), nhưng ít đa dạng điều kiện hơn (25.2 so với 28.4) | `analysis.json` |
| Tính đúng của kho, chỉ số đồng thuận, bộ ba KG, cổng xuất, gán nhãn mù trên trang 8 | 24 test annotation (dữ liệu tổng hợp) |
| v3 không đổi | Kiểm tra hash ngày 2026-11-29 |

### 5. Điều gì chưa được kiểm chứng?
- **E1–E4 và E6:** NOT EVALUATED. Chưa có hai người gán nhãn thật, nên chưa biết độ đồng thuận thật, giá trị của trường bất
  định, tác dụng của việc bắt buộc bằng chứng, và độ đúng của scene graph so với người.
- **Thời gian và chi phí gán nhãn của người.** Chưa đo; E5 chỉ đếm số video và số giây video.
- **Khả năng sử dụng của trang 8** với người dùng thật.
- **Xuất dữ liệu chiến dịch thật** qua cổng quyền riêng tư (mới thử với video công khai trong test).
- **Hybrid tốt hơn random?** Chỉ là dấu hiệu thăm dò (5/5 seed ở mAP cuối, CI chứa 0).
- **Chọn theo khung hình / đoạn** thay vì theo video (đúng với chữ "ảnh" của đề tài N3-07A): chưa làm.
- **Các nguồn related work §8:** chưa tra lại.

### 6. Annotation có giúp chất lượng AI Core không?
**Chưa có bằng chứng là có.**
- **Mặt đã đo (E5).** Chọn dữ liệu thông minh theo độ bất định **không** làm mô hình nghiên cứu tốt hơn ở cùng ngân sách; trên
  đường học nó còn kém hơn. Chọn theo độ hiếm thì ngang random.
- **Mặt chưa đo.** Lợi ích lớn nhất có thể có của annotation là **ground truth cho quan hệ và sự kiện**, thứ Nexar không có. Nó
  sẽ cho phép:
  - đo được lỗi C2 (quan hệ scene graph không ổn định) bằng E6;
  - nghiệm thu bản sửa B1;
  - kiểm chứng độ tin cậy nhận thức (C1) trên nhãn người.

  Những điều này cần nhãn thật, nên hiện chỉ là tiềm năng, không phải kết quả.
- **Ảnh hưởng tới v3:** không có. v3 không đổi và không được huấn luyện lại.

### 7. Bước tiếp theo có giá trị cao nhất?
1. **Có 2 người gán nhãn làm 50 video dev độc lập, kèm tương tác có track id.** Việc này mở khoá cùng lúc E1, E2, E3 và E6. E6
   là thước đo khách quan đầu tiên cho lỗi C2 và là tiêu chí nghiệm thu cho bản sửa B1. Đây là bước duy nhất biến hạ tầng
   annotation thành bằng chứng.
2. **Cho đề tài N3-07A:** một thí nghiệm mới **công bố trước**, gồm:
   - chọn theo đoạn 1 s hoặc khung hình;
   - các chiến lược random, uncertainty, hybrid có ràng buộc đa dạng / cân bằng lớp;
   - ≥ 10 seed;
   - hiệu chỉnh so sánh bội.

   Mục tiêu là kiểm tra dấu hiệu của hybrid, không phải để "cứu" uncertainty.
3. Sau đó mới đến B1 (sửa scene graph), nghiệm thu bằng E6.

## Trạng thái kiểm thử và hồi quy
Xem `SAFEDRIVE_V4_ANNOTATION_TEST_REPORT.md`.
