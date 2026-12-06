# N3-07A, bước 5: kiểm chứng "độ khó" bằng người thật (K3)

**Ngày:** 2026-12-03.

**Trạng thái:** gói gán nhãn **đã tạo**. **Chưa có người gán nhãn**: phần này cần chủ dự án tổ chức. Kết quả K3 không bao giờ được
tạo tự động.

**Mã:**
- `safedrive_v4/n3_ext/k3_validation.py`
- `scripts/n3_step5_build_k3.py`
- `scripts/n3_step5_export_clips.py`
- Test: `tests/test_n3_k3_similar.py`.

## 1. Mục đích
Bước 1–4 dùng "nhóm khó" K2, là đại lượng máy đo được (vật nhỏ / ở xa, không thấy vật nào, đêm...). Bước này kiểm tra xem **con người
có thấy những khung đó khó thật không**. Nếu không, mọi kết luận về "ảnh khó" phải nói lại cho chính xác.

## 2. Gói đã tạo (trong `data/n3_k3/`, không đưa lên git)
| Tệp | Ai được xem |
|---|---|
| `annotator_sheet.csv`: 200 nhiệm vụ, cột trả lời để trống | Người gán nhãn (mỗi người một bản sao) |
| `clips/<task_id>.mp4`: 3 giây trước khung + 0,5 giây sau; khung cần đánh giá có viền đỏ | Người gán nhãn |
| `coordinator/coordinator_key.json`: task → khung, nhóm K2 | **Chỉ điều phối viên** |
| `coordinator/salt.txt`: khoá băm | **Chỉ điều phối viên** |

**Cách chọn 200 khung:**
- 100 khung thuộc nhóm khó H, 100 khung còn lại.
- Rút ngẫu nhiên từ khung dev, seed 20261203.

**Gán nhãn mù:**
- Người gán nhãn không thấy nhóm, điểm mô hình hay mã video thật.
- Thứ tự sắp theo mã nhiệm vụ.

## 3. Hướng dẫn cho người gán nhãn
Xem clip `<task_id>.mp4`, rồi điền vào dòng có `task_id` tương ứng:

| Cột | Giá trị | Ý nghĩa |
|---|---|---|
| `difficulty` | 1–5 | Mức khó để **đánh giá tình huống giao thông** ở khung viền đỏ: 1 rất dễ, 5 rất khó |
| `lighting` | good / low / very_low / glare | Ánh sáng |
| `small_objects` | none / some / many | Có xe / người nhỏ hoặc ở xa không |
| `occlusion` | none / partial / heavy | Bị che khuất |
| `motion_blur` | none / mild / severe | Ảnh nhoè |
| `notes` | tự do | Ghi chú |

**Quy tắc:**
- Hai người làm **độc lập**, không trao đổi.
- Không cần làm hết. Phân tích cần ít nhất 20 nhiệm vụ mà cả hai người cùng làm.
- Nên làm cả 200 để có đủ độ tin cậy.

## 4. Phân tích sau khi có kết quả
```
python -c "from safedrive_v4.n3_ext.k3_validation import analyse; import json; print(json.dumps(analyse('data/n3_k3/A.csv', 'data/n3_k3/B.csv', 'data/n3_k3/coordinator/coordinator_key.json'), indent=1))"
```

**Hàm phân tích trả về:**
- độ đồng thuận giữa hai người: kappa có trọng số bậc hai cho `difficulty`, tỉ lệ trùng cho các cột khác;
- AUROC của nhóm H (và của từng đại lượng K2) khi dự đoán "khó theo người" (điểm trung bình ≥ 4);
- mức khớp giữa K2 "đêm" và đánh giá ánh sáng của người, giữa K2 "vật nhỏ / ở xa" và `small_objects`.

**Cách đọc gợi ý:**
- Kappa ≥ 0,6: con người đồng thuận đủ tốt.
- AUROC của H ≥ 0,7: K2 là đại lượng thay thế dùng được.
- Thấp hơn: phải xem lại định nghĩa nhóm khó.
