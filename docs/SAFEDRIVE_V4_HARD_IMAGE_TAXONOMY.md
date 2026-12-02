# SafeDrive V4: Phân loại ảnh khó (Hard Image Taxonomy) cho N3-07A

**Ngày:** 2026-11-29.
**Trạng thái:** thiết kế. Chưa có số liệu kiểm chứng nào: mọi mối liên hệ giữa đại lượng thay thế và độ khó thật đều là **NOT
EVALUATED**.

## 1. Ba khái niệm "khó", luôn tách riêng
| Khái niệm | Nguồn | Khi nào có | Dùng để |
|---|---|---|---|
| **K1: độ khó mô hình cảm nhận** | Độ bất định của mô hình nghiên cứu hiện tại (U-H / U-MI / U-SD / U-MG / U-TV) | Mọi khung, không cần nhãn | **Chọn mẫu** (N3-07A) |
| **K2: độ khó đo bằng pipeline** (đại lượng thay thế, không phải mô hình rủi ro) | Siêu dữ liệu, độ sáng, track, scene graph, giải mã khung | Mọi khung, không cần nhãn | Độ hiếm R, giải thích lý do chọn, phân tầng khi phân tích |
| **K3: độ khó do người xác nhận** | FrameLabel (ann-v4.1, đề xuất): người gán nhãn đánh giá thang độ khó | Chỉ khung đã được người gán nhãn | **Kiểm chứng** K1 và K2 |
| (K0: độ khó thực nghiệm) | Lỗi của mô hình sau khi biết nhãn, \|y − p̄\| | Chỉ khung có nhãn | Kiểm chứng K1 (giai đoạn 0) |

Không nhóm nào trong số này được dùng làm ground truth cho nhóm khác. K3 không bao giờ được tạo tự động.

## 2. Các nhóm ảnh khó
| Nhóm | Đại lượng thay thế K2 (không dùng nhãn) | Dữ liệu | Thuộc tính K3 do người xác nhận | Cách kiểm chứng (sau khi có K3) |
|---|---|---|---|---|
| Ban đêm / thiếu sáng | `light_conditions` ∈ {Dark, Twilight} của clip; kênh độ sáng theo bước trong cache | Có sẵn (dev: Dark 3.2 %, Twilight 5.6 % số video) | `lighting` (good / low / very_low / glare) | Siêu dữ liệu và độ sáng so với `lighting`: κ có trọng số, AUROC |
| Mưa / sương / chói | `weather` ∈ {Rain, Snow, Fog} của clip; chói = tỉ lệ điểm ảnh cháy sáng (cần giải mã) | Siêu dữ liệu có sẵn; chói **cần giải mã khung** | `weather_visibility` | Như trên |
| Nhoè chuyển động | Phương sai Laplacian của khung (cần giải mã); kênh hiệu khung hình (yếu) | **Cần giải mã khung** | `motion_blur` (none / mild / severe) | AUROC của phương sai Laplacian đối với `motion_blur` ≥ mild |
| Che khuất | Cạnh OCCLUDING của scene graph tại bước đó; IoU giữa các khung bao | Có sẵn (kênh SG của v4) | `occlusion` (none / partial / heavy) | κ có trọng số |
| Đối tượng nhỏ | Diện tích khung bao chuẩn hoá nhỏ nhất / trung vị của track tại bước | Có sẵn (track trong cache) | `small_objects` (none / some / many) | Spearman |
| Giao thông đông | Số người tham gia giao thông được theo vết tại bước | Có sẵn | `density` (low / medium / high) | Spearman, κ |
| Tương tác phức tạp | Số quan hệ CUTTING_IN / CROSSING / INTERACTING_WITH / POTENTIAL_CONFLICT tại bước; số luật KG kích hoạt | Có sẵn (kênh SG / KG). **Lưu ý:** quan hệ không ổn định (C2, trung vị 0.2 s) | `interaction_complexity` | Spearman |
| Kịch bản hiếm | Nghịch đảo tần suất tổ hợp ánh sáng × thời tiết × bối cảnh của clip; luật hiếm R01 / R04 / R05 | Có sẵn | Người ghi `rationale` + `uncertain` nếu không quen | Mô tả |
| Bất đồng của mô hình | U-SD / U-MI của mô hình nghiên cứu hiện tại (K1, **không phải** K2) | Tính khi chạy | Không có thuộc tính trực tiếp; so với bất đồng giữa **hai người** (K3: κ trên `label`) | Bất đồng mô hình so với bất đồng người: AUROC |

## 3. Quy tắc
- **Đại lượng thay thế không phải nhãn.** "Dark" trong siêu dữ liệu không có nghĩa là khung đó khó với người.
- **Siêu dữ liệu ở cấp clip.** Áp cho mọi khung của clip, nên không phân biệt được các khung trong cùng một clip.
- **Mỗi nhóm được báo cáo riêng.** Không gộp thành một "điểm khó" duy nhất mà không có bằng chứng K3.
- **Không dùng v3 đóng băng làm K1.** Lý do rò rỉ: xem tài liệu thiết kế §4.
- **Đầu ra mô hình không bao giờ ghi vào trường K3.** Người gán nhãn không thấy K1 hay K2 khi đánh giá K3 (gán nhãn mù).

## 4. Phân tích dự kiến
- **Không cần người:**
  - phân bố các nhóm K2 trong tập được chọn của từng chiến lược, so với tập ứng viên;
  - K1 so với K0 (giai đoạn 0, fold 0).
- **Cần người (hướng R):**
  - K1 và K2 so với K3;
  - tỉ lệ khung "khó theo mô hình" mà người cũng thấy khó;
  - thời gian gán nhãn theo nhóm.

Hiện tất cả các phân tích này là **NOT EVALUATED**.
