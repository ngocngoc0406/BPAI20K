# N3-07A, bước 2: kết quả E11

**Ngày chạy:** 2026-12-03 → 2026-12-04.

**Đăng ký trước và khoá:**
- Đăng ký trước: `docs/N3_07A_E11_PREREGISTRATION.md`.
- Khoá: `experiments/v4/e11/e11_lock.json`, viết trước khi chạy.
- Phân tích kiểm tra lại khoá: khớp.

**Kết quả:**
- Kết quả từng đơn vị: `experiments/v4/e11/unit_k*_s*.json` (20 tệp) và `*_preds.npz`.
- Phân tích: `analysis.json`.
- Nhật ký chạy: `run.log`.

**Phạm vi:** mô phỏng, chỉ video dev của Nexar, nhãn Nexar làm oracle. Held-out không nạp. Không nói gì về lái xe thật.

## 1. Tính hợp lệ
- Đủ 20/20 đơn vị: 4 fold × 5 seed. Không đơn vị nào bị loại.
- Không nhánh nào hết ứng viên giữa chừng (shortfall 0).

## 2. Kết quả chính
| So sánh | Ước lượng | CI 95 % | p Holm | Quyết định |
|---|---|---|---|---|
| **P1:** U-MI − Top-p̄ (AUC-mAP) | +0,0027 | [−0,0000; +0,0056] | 0,107 | **Không có bằng chứng** |
| **P2:** quota ảnh khó − Top-p̄ (recall nhóm khó @3200) | −0,0089 | [−0,034; +0,015] | 0,478 | **Không có bằng chứng** |

## 3. Kết quả phụ
| So sánh | Ước lượng | CI 95 % | p Holm | Quyết định |
|---|---|---|---|---|
| **S1:** quota ảnh khó − Top-p̄ (AUC-mAP) | −0,0042 | [−0,0066; −0,0018] | 0,001 | **Có hại** |
| **S2:** U-MI − Random (AUC-mAP) | +0,0504 | [+0,041; +0,059] | < 0,001 | **Được ủng hộ** |
| **S3:** U-MI − Top-p̄ (recall nhóm khó) | +0,0094 | [−0,009; +0,030] | 0,355 | Không có bằng chứng |

## 4. Mô tả (trung bình 20 đơn vị)
| Nhánh | AUC-mAP | mAP @3200 | Recall chung @3200 | Recall nhóm khó @3200 | Khung nguy hiểm trong tập huấn luyện | Khung nhóm khó trong tập huấn luyện |
|---|---|---|---|---|---|---|
| Random | 0,484 | 0,587 | 46,7 % | 16,4 % | 165 | 1.419 |
| Top-p̄ | 0,531 | 0,619 | 48,2 % | 12,8 % | 678 | 515 |
| U-MI | 0,534 | 0,620 | 49,8 % | 13,8 % | 652 | 549 |
| Quota ảnh khó | 0,527 | 0,623 | 50,0 % | 11,9 % | 578 | 1.550 |

Recall tính ở ngưỡng báo động giả 10 % của fold. "Nhóm khó" là vật nhỏ / ở xa ∪ không thấy vật nào.

## 5. Kết luận
1. **Bất định epistemic (U-MI) không tốt hơn Top-p̄ một cách có ý nghĩa.** Ước lượng dương nhưng rất nhỏ (+0,003), và CI chạm 0.
   Kết luận của E10 vẫn đúng với một thước đo bất định "thật": lợi ích chính là chọn có định hướng thay vì ngẫu nhiên (+0,05). Cách đo
   bất định cụ thể không tạo thêm khác biệt.
2. **Gán nhãn thêm ảnh khó không cải thiện nhóm khó.**
   - Nhánh quota đưa gấp 3 lần khung nhóm khó vào tập huấn luyện (1.550 so với 515), vậy mà recall trên nhóm khó không tăng
     (11,9 % so với 12,8 %).
   - Kết quả chung còn giảm nhẹ nhưng có ý nghĩa (S1 "có hại"), vì ít khung nguy hiểm hơn được đưa vào.
3. **Hệ quả cho đề tài:**
   - Với vật nhỏ / ở xa và khung không thấy vật nào, đặc trưng đầu vào không chứa đủ thông tin. Nút thắt nằm ở **nhận thức**
     (detector / tracker), không nằm ở **chọn dữ liệu**.
   - Điều này khớp với P6 (khoảng 85 % khoảng trống theo dõi đến từ phía detector) và với bước 4 (ảnh tối / nhoè làm detector mất đối
     tượng).
   - Hướng đúng: cải thiện detector cho vật nhỏ, xa và tối, rồi mới chọn dữ liệu.
4. **Quan sát mô tả, chưa kiểm định:** Random có recall nhóm khó cao nhất (16,4 %). Một giả thuyết cho bước sau: tập huấn luyện ngẫu
   nhiên chứa nhiều khung âm của nhóm khó, nên mô hình ít báo động giả ở đó và ngưỡng chung có lợi hơn cho nhóm này.

## 6. Giới hạn
- Bootstrap một tầng theo đơn vị, nên CI có thể hẹp hơn thực tế (đã khai báo trước).
- Nhóm khó là đại lượng thay thế K2, chưa được người xác nhận (bước 5).
- Định nghĩa nhóm khó rút ra từ bước 1 trên cùng video dev. E11 dùng seed mới nhưng không dùng dữ liệu mới.
