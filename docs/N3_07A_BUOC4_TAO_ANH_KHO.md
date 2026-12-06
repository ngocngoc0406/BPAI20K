# N3-07A, bước 4: tự tạo ảnh khó và đo tác động

**Ngày:** 2026-12-04.

**Loại:** thăm dò, chỉ dữ liệu dev, mô hình v3 đóng băng chỉ đọc.

**Mã và kết quả:**
- `scripts/n3_step4_synthetic_hard.py`: script.
- `experiments/v4/n3_step4/summary.json` và `run.log`: kết quả.

## 1. Cách làm
- **Mẫu:** 20 video dev có sự kiện và 20 video dev bình thường, chọn cố định theo thứ tự sha1.
- **Ba biến thể mỗi video**, mỗi biến thể được ghi lại thành video rồi trích đặc trưng bằng đúng FeatureExtractor v3 của app:

| Biến thể | Cách tạo |
|---|---|
| `identity` | Chỉ ghi lại video. Dùng làm đối chứng cho việc nén lại |
| `dark` | Gamma 2,2, giảm sáng còn 35 %, thêm nhiễu cảm biến. Giả lập ban đêm |
| `blur` | Nhoè chuyển động ngang 15 px |

- **Chấm điểm:** v3 chấm các cửa sổ kết thúc lúc t_event − {0,5; 1,0; 1,5} s (video có sự kiện) và các mốc tương ứng trên video bình thường.

## 2. Kết quả
| Biến thể | Đối tượng / khung | Độ tin cậy phát hiện | Khung thuộc nhóm khó | p trung bình (sự kiện) | p trung bình (bình thường) | ROC-AUC sự kiện vs bình thường |
|---|---|---|---|---|---|---|
| Đối chứng | 2,86 | 0,551 | 40 % | 0,74 | 0,26 | 0,975 |
| **Tối** | **1,45 (−49 %)** | 0,484 | **57 %** | **0,38** | 0,13 | **0,846** |
| Nhoè | 1,72 (−40 %) | 0,527 | 39 % | 0,68 | 0,24 | 0,938 |

Nhóm khó ở đây là vật nhỏ / ở xa ∪ không thấy vật nào.

## 3. Đọc kết quả
1. **Làm tối mất khoảng một nửa số đối tượng phát hiện được.**
   - Tỉ lệ khung thuộc nhóm khó tăng từ 40 % lên 57 %.
   - p trên các khung sự kiện giảm một nửa (0,74 → 0,38).
   - Khả năng phân biệt giảm từ 0,975 xuống 0,846.
2. **Nhoè** cũng mất khoảng 40 % đối tượng, nhưng ảnh hưởng tới rủi ro nhẹ hơn (AUC 0,938).
3. Đây là bằng chứng **trực tiếp, có can thiệp** cho kết luận của bước 1 và E11:
   - Khi đầu vào xấu đi, detector mất đối tượng trước.
   - Mô hình rủi ro mất thông tin theo, và gán nhãn thêm không thể bù lại.
   - Muốn cải thiện ảnh khó, phải cải thiện **nhận thức**: detector cho ảnh tối và vật nhỏ, tăng sáng trước khi nhận diện, hoặc độ
     phân giải cao hơn.
4. **"Tạo dữ liệu" theo cách này có ích:**
   - để **kiểm tra độ bền**, đo xem mỗi loại suy giảm làm hại bao nhiêu;
   - để **đánh giá một detector mới**: lặp lại đúng bộ biến thể này sau khi đổi detector.

## 4. Giới hạn (quan trọng)
- **Mức tuyệt đối bị thổi phồng.** Các video dev nằm trong dữ liệu huấn luyện của v3, nên AUC 0,975 của nhóm đối chứng **không** phải
  hiệu năng thật (held-out v3 có ROC-AUC 0,82). Chỉ **mức giảm tương đối** giữa các biến thể mới có ý nghĩa.
- Mẫu nhỏ: 40 video, 120 cửa sổ.
- Ảnh tối nhân tạo khác ảnh đêm thật (đèn pha, đèn đường, chói).
