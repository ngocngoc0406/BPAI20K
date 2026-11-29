# SafeDrive V4 Annotation: Báo cáo kiểm thử (2026-11-29)

## 1. Toàn bộ bộ test
Lệnh: `python -m pytest -q -p no:cacheprovider`, chạy sau E5.

| Bộ | Số lượng | Kết quả |
|---|---|---|
| Test hiện có v1–v3.4.4 | 164 | **164 đạt** |
| Test V4 (vòng nghiên cứu + sản phẩm) | 40 | **40 đạt** |
| Test annotation V4 | 24 | **24 đạt** |
| **Tổng** | **228** | **228 đạt, 0 lỗi**, 8 cảnh báo (thư viện altair / numpy), 177.8 s |

## 2. Test annotation
| File | Số lượng | Kiểm tra |
|---|---|---|
| `test_v4_annotation_store.py` | 6 | Quy tắc hợp lệ của lược đồ; phát hiện ảnh bằng chứng bị sửa; lịch sử / khôi phục / phát hiện sửa chuỗi hash; gán nhãn mù, khoá khi nộp, phân xử không sửa bản gốc; danh sách quyền xem video gốc; từ chối kho không mã hoá |
| `test_v4_annotation_agreement.py` | 4 | Hai bản giống nhau cho đồng thuận hoàn hảo; các loại bất đồng (F1 sự kiện 0.5, lệch ranh giới 0.5, ghép đối tượng theo track, F1 quan hệ 0, κ quan hệ 0, tỉ lệ uncertain 0.5); κ có trọng số phân biệt gần / xa; NOT EVALUATED cho tới khi cả hai đã nộp |
| `test_v4_annotation_kg.py` | 4 | Bộ ba có bằng chứng, nguồn gốc và hiệu lực thời gian; quan hệ một ngôi gắn với khung bằng chứng; tra cứu bằng chứng phát hiện ảnh bị sửa; kiểm chứng scene graph (E6) trên snapshot tổng hợp; ba loại giải thích tách riêng và không tự lấp đầy |
| `test_v4_annotation_active_export.py` | 6 | Chọn mẫu cùng ngân sách và tất định; độ hiếm ưu tiên điều kiện hiếm; hàng đợi đặt video đã đồng thuận xuống cuối; lý do chỉ dành cho điều phối viên; counterfactual phải dựa trên bằng chứng của chính người đó; cổng xuất (không phải điều phối viên / không công khai / tắt chia sẻ đều bị từ chối và không ghi gì); counterfactual không bao giờ bị xuất; ảnh không bị sao chép; tập chia đánh dấu held-out |
| `test_v4_annotation_page.py` | 4 | Trang 8 với vai trò người gán nhãn (không có tab điều phối, không thấy nhãn của người khác, nút ±0.1 s hoạt động); vai trò điều phối viên; bí danh không phải điều phối viên bị từ chối; từ chối khi chưa mount ổ mã hoá |

Mọi test annotation dùng **kho tạm** và **dữ liệu tổng hợp**. Không test nào ghi vào kho thật trên V:, và không test nào tạo nhãn
cho video thật.

## 3. Hồi quy v3 (kiểm tra sau E5)
| Kiểm tra | Kết quả |
|---|---|
| `models/safedrive_v3`: hash mô hình / đặc trưng / ngưỡng so với bản đóng băng | Khớp / khớp / khớp; eligible |
| `models/safedrive_v3_stabilized` | Khớp / khớp / khớp; eligible |
| `configs/frozen_v3_hashes.json` | SHA-256 1d15d1cc…, mtime 2026-11-21 11:42 (không đổi) |
| Hash phần mềm (`src/`, `pages/`, `ui/`) | 2032bf7b…, giống mục cuối của `SAFEDRIVE_SOFTWARE_CHANGELOG.md` (v3.4.4c) |
| `git diff` trên `src/ pages/ ui/ configs/ app.py` | Không có thay đổi |
| Tái lập A0 = v3 | Có trong bộ test (`test_a3_v3_readonly_predictions_equal_v3_and_files_untouched`, `test_v4_does_not_touch_v3_artefacts`) và đạt |

## 4. Kiểm tra E5
| Kiểm tra | Kết quả |
|---|---|
| Chạy thử (1 seed, ngân sách 80) trước lần chạy thật | Đạt |
| Assert rò rỉ dữ liệu (ứng viên ∩ đánh giá = ∅; held-out không được dùng; lô không trùng, đúng 40 video) | Đạt ở mọi vòng của cả hai lần chạy |
| Tái lập lần chạy trước | 25/25 tổ hợp seed × chiến lược trùng (mAP cuối, tỉ lệ dương tính, số tổ hợp điều kiện) |
| Lỗi tìm thấy | (1) `np.trapz` đã bị gỡ khỏi numpy 2.5: đã sửa. (2) Hai lần rút mẫu huấn luyện trùng nhau: giữ nguyên trong giao thức chính và kiểm tra bằng lần chạy độ nhạy; kết luận không đổi |

## 5. Ngoài phạm vi (chỉ báo cáo, không sửa)
- **B1** (sửa scene graph, lỗi C2) chưa áp dụng. Các lỗi C1, H1–H5, M1–M6 trong AI core audit vẫn mở, trừ phần tách giải thích
  của H2.
- **Cảnh báo `RuntimeWarning: Mean of empty slice`** trong `agreement.dataset_agreement` khi một loại chỉ số không có dữ liệu (ví
  dụ không có cặp quan hệ nào ghép được). Kết quả là NaN, đúng ý nghĩa "không đánh giá được". Không ảnh hưởng tới kết quả,
  nhưng nên thay bằng giá trị `None` có ghi chú.
- **`.gitignore`** bỏ qua `experiments/**/*.log` và `*.npz`. Riêng log và file dự đoán của E5 được thêm bằng `git add -f` để tái
  lập phần phân tích (dưới 1 MB, chỉ chứa id video Nexar công khai và các con số).
