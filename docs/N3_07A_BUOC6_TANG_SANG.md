# N3-07A, bước 6: tăng sáng trước detector có gỡ được nút thắt nhận thức không?

**Ngày chạy:** 2026-12-04, xong lúc 17:21.

**Loại:** thăm dò, không đăng ký trước, chỉ dữ liệu dev. Detector và mô hình v3 đóng băng chỉ đọc.

**Mã và kết quả:**
- `safedrive_v4/n3_ext/enhance.py`: bộ tăng sáng.
- `tests/test_n3_enhance.py`: test.
- `scripts/n3_step6_perception_fix.py`: script.
- `experiments/v4/n3_step6/summary.json`: kết quả. `run.log` chỉ lưu trên máy.

## 1. Câu hỏi
Bước 4 cho thấy ảnh tối làm detector mất khoảng một nửa đối tượng, kéo theo mô hình rủi ro. Bước này hỏi: nếu **chỉ làm sáng ảnh trước khi
đưa vào detector**, giữ nguyên detector và mô hình, có lấy lại được phần đã mất không?

## 2. Cách làm
**Bộ tăng sáng:**
- Chỉ áp dụng cho khung có độ sáng trung bình (kênh L của Lab, thang 0–1) dưới 0,15. Các khung khác giữ nguyên từng bit.
- Gamma được chọn để đưa độ sáng về khoảng 0,45, giới hạn trong [0,3; 1]. Sau đó áp CLAHE lên kênh L (clip 2,0, lưới 8×8).

**Ngưỡng 0,15 được chọn chỉ từ phân bố độ sáng, trước khi xem kết quả:**

| Ngưỡng | Khung "Dark" bị tăng sáng | Khung "Twilight" | Khung "Normal" (ban ngày) |
|---|---|---|---|
| 0,15 | 77 % | 3 % | 15 % |

- Ngưỡng ban đầu là 0,30, nhưng ở ngưỡng đó một nửa số khung ban ngày cũng bị tăng sáng. Lý do: ảnh dashcam vốn tối, độ sáng trung vị
  0,27.
- Ảnh chạng vạng hầu như không bị động tới, nên bộ đêm thật chỉ dùng video "Dark".

**Ba bộ video**, chấm điểm giống hệt bước 4 (cửa sổ kết thúc lúc t_event − {0,5; 1,0; 1,5} s):

| Bộ | Video | So sánh |
|---|---|---|
| **N**, đêm thật | 18 video "Dark" có sự kiện, 20 bình thường | gốc (ghi lại) với tăng sáng |
| **S**, ảnh tối tự tạo | 40 video của bước 4 | tối với tối + tăng sáng |
| **D**, chủ yếu ban ngày | 40 video gốc của bước 4 | gốc (lấy lại kết quả "identity" của bước 4) với tăng sáng |

ΔAUC có khoảng tin cậy 95 % từ bootstrap 2.000 lần theo video, ghép cặp.

## 3. Kết quả
| Bộ | Biến thể | Đối tượng / khung | p trung bình (sự kiện) | p trung bình (bình thường) | ROC-AUC |
|---|---|---|---|---|---|
| N, đêm thật | gốc | 0,79 | 0,64 | 0,22 | 0,937 |
| | tăng sáng | 0,86 (+9 %) | 0,59 | **0,32** | **0,824** |
| S, ảnh tối tự tạo | tối | 1,45 | 0,38 | 0,13 | 0,846 |
| | tối + tăng sáng | 1,60 (+10 %) | 0,69 | **0,41** | 0,816 |
| D, ban ngày | gốc | 2,86 | 0,74 | 0,26 | 0,975 |
| | tăng sáng | 2,88 | 0,72 | 0,30 | 0,927 |

| Bộ | ΔAUC (tăng sáng − đối chứng) | CI 95 % | Đọc |
|---|---|---|---|
| **N, đêm thật** | **−0,113** | [−0,212; −0,034] | **Có hại** |
| S, ảnh tối tự tạo | −0,030 | [−0,166; +0,087] | Không rõ |
| D, ban ngày | −0,048 | [−0,137; −0,002] | Có hại nhẹ |

**Kiểm tra tái lập:** biến thể "tối" của bộ S cho đúng từng số của bước 4 (số đối tượng, độ tin cậy, tỉ lệ khung khó, p, AUC).

## 4. Đọc kết quả
1. **Tăng sáng giúp detector một chút:** thêm khoảng 10 % đối tượng. Nhưng so với phần bị mất thì rất ít: ảnh tối tự tạo vẫn chỉ có 1,60
   so với 2,86 đối tượng mỗi khung ở ảnh gốc.
2. **Tăng sáng làm hại mô hình rủi ro.** p trên video bình thường tăng mạnh, nghĩa là báo động giả nhiều hơn. Ở video đêm thật, AUC giảm
   0,11, và khoảng tin cậy không chứa 0.
3. **Nguyên nhân hợp lý: lệch phân phối.** Mô hình v3 học trên đặc trưng của ảnh đêm **chưa** tăng sáng. Ảnh sáng hơn làm đặc trưng
   chuyển động và mật độ đối tượng thay đổi theo kiểu mô hình chưa từng thấy. Cả bộ ban ngày cũng bị hại nhẹ, vì 15–19 % số khung (hầm,
   bóng râm) bị tăng sáng.
4. **Hệ quả cho đề tài:**
   - Không thể sửa nhận thức "từ bên ngoài" khi mô hình rủi ro đóng băng.
   - Bất kỳ thay đổi nào ở đầu vào hoặc detector đều đòi hỏi **trích lại đặc trưng và huấn luyện lại mô hình rủi ro**, tức không còn là
     V3 đóng băng. Đây là quyết định của chủ dự án.
   - **Không** đưa bộ tăng sáng vào sản phẩm.

## 5. Giới hạn
- Mẫu nhỏ: 38 video đêm thật, 114 cửa sổ.
- Mức AUC tuyệt đối bị thổi phồng, vì các video dev nằm trong dữ liệu huấn luyện của v3. Chỉ nên đọc mức chênh lệch.
- Chỉ thử một bộ tăng sáng cổ điển (gamma + CLAHE). Không thử tăng sáng học sâu hoặc detector chuyên cho ảnh đêm. Những hướng đó vẫn cần
  huấn luyện lại mô hình rủi ro.
- Thăm dò, không đăng ký trước. Ngưỡng được chọn trước khi xem kết quả, nhưng cấu hình gamma và CLAHE là lựa chọn duy nhất, không dò.
