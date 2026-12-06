# N3-07A: tổng kết các bước "chọn ảnh khó theo độ bất định · tạo và tìm dữ liệu"

**Ngày:** 2026-12-04, cập nhật 2026-12-06 (thêm bước 6 và phần Studio).

**Ràng buộc trong mọi bước:**
- Chỉ video dev, held-out không nạp.
- Không sửa V3 đóng băng, E9, E10 hay các khoá cũ.
- Mã mới nằm trong `safedrive_v4/n3_ext/`, nên khoá mã E10 vẫn kiểm tra đạt.

## Kết luận một câu
Chọn dữ liệu có định hướng giúp rõ rệt so với ngẫu nhiên (+0,05 AUC-mAP), nhưng cách đo bất định gần như không quan trọng. Ảnh khó về
nhận thức (vật nhỏ / ở xa, không thấy vật nào) **không** cải thiện được bằng cách gán nhãn thêm. Nút thắt nằm ở detector, nên bước tiếp
theo của đề tài là cải thiện nhận thức rồi mới tối ưu việc chọn dữ liệu. Bước 6 cho thấy việc này không làm được "từ bên ngoài":
tăng sáng ảnh trước detector làm hại mô hình rủi ro đóng băng, nên muốn cải thiện nhận thức thì phải huấn luyện lại mô hình rủi ro.

## Năm bước
| Bước | Việc | Loại | Kết quả chính | Tài liệu |
|---|---|---|---|---|
| 1 | Ảnh khó là gì, chọn chủ động có chạm tới không | Thăm dò, dùng lại E10 | Top-p̄ / U-H né nhóm vật nhỏ / ở xa (10 % so với 26 % trong kho). Đó lại là nhóm yếu nhất: recall khoảng 12–13 % so với khoảng 49 % chung | [N3_07A_BUOC1_PHAN_TICH_ANH_KHO.md](N3_07A_BUOC1_PHAN_TICH_ANH_KHO.md) |
| 2 | E11: U-MI và quota ảnh khó, so với Top-p̄ / Random | **Đăng ký trước**, 20 đơn vị | U-MI − Top-p̄ = +0,003 (không có bằng chứng). Quota ảnh khó: gấp 3 lần khung khó nhưng recall nhóm khó không tăng, AUC-mAP −0,004 (có hại). U-MI − Random = +0,050 (được ủng hộ) | [N3_07A_E11_RESULTS.md](N3_07A_E11_RESULTS.md) |
| 3 | Tìm khung tương tự để gán nhãn | Công cụ + thăm dò | Khung tìm được nguy hiểm gấp 2,4 lần mức nền (gấp 3,3 lần trong nhóm khó), nhưng tỉ lệ tuyệt đối chỉ 7–10 % | [N3_07A_BUOC3_TIM_DU_LIEU_TUONG_TU.md](N3_07A_BUOC3_TIM_DU_LIEU_TUONG_TU.md) |
| 4 | Tạo ảnh khó (tối, nhoè) và đo tác động | Thăm dò, 40 video | Làm tối mất 49 % đối tượng phát hiện được, p trên khung sự kiện giảm một nửa, AUC 0,975 → 0,846. Nhoè: mất 40 % đối tượng, AUC 0,938. Bằng chứng can thiệp rằng nút thắt nằm ở nhận thức | [N3_07A_BUOC4_TAO_ANH_KHO.md](N3_07A_BUOC4_TAO_ANH_KHO.md) |
| 5 | Kiểm chứng độ khó bằng người thật | Gói gán nhãn mù, 200 khung + clip | Đã sẵn sàng. **Cần 2 người gán nhãn** | [N3_07A_BUOC5_KIEM_CHUNG_NGUOI_THAT.md](N3_07A_BUOC5_KIEM_CHUNG_NGUOI_THAT.md) |
| 6 | Tăng sáng trước detector (giữ nguyên v3) | Thăm dò, 38 video đêm thật + 80 video đối chứng | Thêm khoảng 10 % đối tượng nhưng **có hại**: AUC ở video đêm thật −0,113 (CI [−0,21; −0,03]), báo động giả tăng; video ban ngày −0,048. Không đưa vào sản phẩm | [N3_07A_BUOC6_TANG_SANG.md](N3_07A_BUOC6_TANG_SANG.md) |

**Phần Studio và pilot chọn mẫu** (Studio, phiếu đánh giá mù, pilot 6 chiến lược × 4 fold, ablation KG): xem
[N3_07A_FINAL_REPORT.md](N3_07A_FINAL_REPORT.md) và [N3_07A_FINAL_STATUS.md](N3_07A_FINAL_STATUS.md). Kết quả chính: ở 256 khung, chưa
chiến lược nào thắng rõ (random 0,634, risk 0,629, fusion 0,562; độ lệch chuẩn giữa các fold khoảng 0,2).

## Việc còn lại
1. **Bước 5:** tìm 2 người gán nhãn cho 200 clip, rồi chạy `analyse`.
2. **Nhận thức:** tăng sáng cổ điển đã thử ở bước 6 và có hại. Hướng còn lại là detector tốt hơn cho vật nhỏ, xa và ảnh tối (YOLO lớn
   hơn, độ phân giải cao hơn), **kèm huấn luyện lại mô hình rủi ro** trên đặc trưng mới. Việc này rời khỏi V3 đóng băng nên cần chủ dự án
   quyết định. Sau đó lặp lại bước 1 và bộ biến thể của bước 4.
3. **Tìm dữ liệu bằng embedding ảnh** (CNN/CLIP) thay cho đặc trưng v3, rồi so với kết quả bước 3.
4. **Viết bài:** với bằng chứng của E10 + E11, có thể viết một bài "negative / careful-evaluation" về active learning cho dự báo va chạm
   từ dashcam.
