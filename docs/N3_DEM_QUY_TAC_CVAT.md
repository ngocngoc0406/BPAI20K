# Quy tắc vẽ khung (box) trên CVAT: 50 ảnh ban đêm

Đọc hết trang này trước khi vẽ. Mất khoảng 5 phút để đọc và 1–1,5 giờ để vẽ 50 ảnh.

## 1. Việc cần làm

Với mỗi ảnh, bạn vẽ **một khung hình chữ nhật quanh từng xe và từng người nhìn thấy được**, rồi chọn đúng loại cho khung đó. Kết quả là đáp án chuẩn (GT) để kiểm tra detector có bỏ sót hay nhận nhầm không.

Quy tắc chung:
- Ảnh là **ảnh sạch**, không có khung gợi ý nào của mô hình. Bạn vẽ hoàn toàn từ đầu.
- Làm **một mình**. Không xem, không bàn khung của người khác cho đến khi cả 4 người nộp xong. Nếu trao đổi, phần so sánh giữa các người sẽ vô nghĩa.
- Mỗi người làm một task riêng, cùng 50 ảnh.

## 2. Sáu loại (label)

Chỉ dùng đúng 6 loại này, **viết đúng chữ hoa chữ thường** như trong bảng:

| Label | Vẽ khung cho | Không vẽ cho |
|---|---|---|
| `Pedestrian` | Người đi bộ, người đứng, người ngồi bên đường, người dắt xe. **Cả người đang lái xe máy hoặc xe đạp** (xem mục 4) | Hình người trên biển quảng cáo, tượng, ma-nơ-canh |
| `Bicycle` | Xe đạp (phần xe) | Xe đạp điện/xe máy điện (xếp vào `Motorcycle`) |
| `Car` | Ô tô con, taxi, SUV, xe bán tải, xe van nhỏ | Xe tải lớn, xe buýt |
| `Motorcycle` | Xe máy, xe máy điện, xe tay ga (phần xe) | Xe đạp |
| `Bus` | Xe buýt, xe khách, xe buýt trường học | Xe van nhỏ |
| `Truck` | Xe tải, xe container, xe thùng, xe chở hàng cỡ lớn, xe cứu hoả | Xe bán tải nhỏ |

Không có loại "khác". **Vật không thuộc 6 loại trên (xe lu, xe đẩy hàng, biển báo, đèn giao thông, thú vật) thì không vẽ.**

Khó chọn giữa hai loại thì chọn loại giống nhất rồi tick ô **uncertain** (xem mục 5). Ví dụ van lớn có thể là `Car` hoặc `Truck`.

## 3. Cái gì phải vẽ

Vẽ khung cho **mọi** xe và người thuộc 6 loại trên mà bạn **nhận ra được** là thứ gì khi mở ảnh vừa màn hình và zoom khi cần. Cụ thể:

| Tình huống | Cách làm |
|---|---|
| Xe/người rõ ràng | Vẽ |
| Xe/người ở xa nhưng **hộp ôm sát có diện tích từ khoảng 1000 điểm ảnh vuông trở lên** (cỡ 30 x 33 điểm ảnh trên ảnh 1280 x 720; ví dụ rộng 40, cao 25) và nhận ra được hình dạng | Vẽ. Dùng zoom của CVAT |
| Xe/người **nhỏ hơn mức đó** (chấm sáng, vệt đèn ở xa tít) | **Không vẽ**, kể cả khi nhận ra là xe. Vòng đầu 4 người lệch nhau chủ yếu ở các vật nhỏ này, nên cần một ngưỡng chung |
| Chỉ thấy **đèn hậu hoặc đèn pha** của xe, không thấy thân xe | Vẽ khung ôm các đèn và phần thân nhìn thấy, chọn loại gần nhất, tick `uncertain` |
| Bóng tối, **không chắc có xe/người hay không** | **Không vẽ.** Đừng đoán |
| Xe bị che một phần (sau xe khác, sau cột) | Vẽ, chỉ ôm **phần nhìn thấy** (xem mục 4) |
| Xe đỗ bên đường | Vẽ như xe bình thường |
| Xe/người chỉ lộ ra một phần nhỏ ở mép ảnh (< 1/4 thân) | Không vẽ |
| Phản chiếu của xe trên mặt đường ướt hoặc trên kính | Không vẽ |
| **Capo và táp-lô xe của chính mình** ở mép dưới ảnh | Không vẽ |
| Đám đông người đứng sát nhau, khó tách từng người | Vẽ từng người nhận ra được; người nào không tách được thì bỏ qua. **Không dùng khung "crowd"** |
| Ảnh không có xe hay người nào | Không vẽ gì, nhưng vẫn phải đánh dấu đã xem (xem mục 6) |

Nguyên tắc chốt: **chỉ vẽ cái bạn thấy rõ là có.** Thà bỏ sót một vật mơ hồ còn hơn vẽ một vật không có thật. Vật mơ hồ mà bạn muốn báo cho nhóm thì ghi chú ở mục 5.

## 4. Cách vẽ một khung cho chuẩn

1. **Khung ôm sát phần nhìn thấy của vật**: cạnh trên chạm đỉnh vật, cạnh dưới chạm điểm thấp nhất (bánh xe/chân), hai cạnh bên chạm hai mép vật. Không chừa lề rộng, không cắt vào vật.
2. **Chỉ ôm phần nhìn thấy.** Xe bị che nửa thân thì khung chỉ bao nửa nhìn thấy, **không đoán** nửa còn lại.
3. **Gương chiếu hậu, ăng-ten** có thể bỏ ra ngoài khung. Thân xe, bánh xe, đèn phải nằm trong khung.
4. **Người lái xe máy, xe đạp: vẽ hai khung riêng**: một khung `Pedestrian` ôm người, một khung `Motorcycle` hoặc `Bicycle` ôm xe. Hai khung được phép chồng lên nhau. Đây là cách detector tính, nên phải thống nhất.
5. **Hai xe sát nhau hoặc chồng nhau: mỗi xe một khung riêng**, không gộp.
6. **Khung phải nằm trong ảnh.** Vật bị cắt ở mép ảnh thì kéo cạnh khung **đúng vào mép ảnh**, không kéo ra ngoài. Khung vượt mép ảnh sẽ bị công cụ kiểm tra loại bỏ.
7. Mỗi vật **một khung duy nhất**. Không vẽ trùng.
8. Phóng to bằng con lăn chuột hoặc phím `+` để căn mép cho chính xác, đặc biệt với vật nhỏ.

## 5. Thuộc tính và ghi chú

Mỗi khung có một ô tick:

| Thuộc tính | Khi nào tick |
|---|---|
| `uncertain` | Bạn không chắc **loại** của vật (Car hay Truck), hoặc chỉ thấy đèn mà không thấy thân xe. **Vẫn phải chọn một loại.** |

Khung nào cần giải thích thêm (vật mơ hồ, ảnh lạ) thì nhờ người điều phối hỏi riêng; ghi vào mục mô tả của task hoặc nhắn riêng. **Không dùng khung "ignore" hay "crowd"**: công cụ kiểm tra sẽ từ chối cả file nếu có một khung như vậy.

## 6. Đánh dấu ảnh đã xem

Một ảnh không có khung có thể là ảnh bạn thấy trống, cũng có thể là ảnh bạn chưa làm. Công cụ so sánh không phân biệt được hai trường hợp này, nên điều phối viên chỉ tính những ảnh bạn **đã xem hết**. Vì vậy:

- Đi lần lượt từ ảnh 1 đến ảnh 50. Đừng bỏ qua ảnh nào, kể cả ảnh bạn thấy không có gì để vẽ.
- Xem xong một ảnh (kể cả ảnh trống) thì mới bấm sang ảnh tiếp theo. Làm xong cả 50 ảnh thì báo điều phối viên.
- Trước khi nộp, kéo thanh trượt hết 50 ảnh một lượt để chắc không sót.

## 7. Nộp bài

1. Mở task của bạn, kiểm tra lại ảnh 1 → 50.
2. Báo cho điều phối viên là bạn đã xong. **Điều phối viên sẽ xuất file** theo định dạng `COCO 1.0` (kèm ảnh hay không đều được). Bạn không cần tự xuất.
3. Không sửa task sau khi đã báo xong. Muốn sửa thì nói với điều phối viên trước.

---

## Phần dành cho điều phối viên (không gửi cho người vẽ)

**Thiết lập một lần:**
1. Tạo Project `N3-Night-Box`.
2. Ở phần **Labels** của project, chọn tab **Raw**, xoá nội dung có sẵn, dán toàn bộ file [cvat_labels_n3_night.json](cvat_labels_n3_night.json) rồi bấm **Done**. File tạo đúng 6 label (`Pedestrian`, `Bicycle`, `Car`, `Motorcycle`, `Bus`, `Truck`), kiểu `Rectangle`, mỗi label có thuộc tính `uncertain`. **Không gõ label bằng tay** để mọi người có cùng tên và cùng màu.
3. Tạo 4 task (Người gán 1, Người gán 2, Người gán 3, Người gán 4) cùng project, mỗi task upload cùng 50 ảnh trong `data/n3_night/goi_A1/images/` (ảnh sạch, tên N001–N050). Gán mỗi task cho đúng một người, **không cho họ thấy task của nhau**.
4. Không import bất kỳ annotation nào từ trước (đặc biệt là `predictions.json`).

**Khi thu bài:** mỗi task xuất `COCO 1.0`. Tên lớp phải khớp chính xác (`Pedestrian`, `Bicycle`, `Car`, `Motorcycle`, `Bus`, `Truck`).

**Cách so sánh:** dùng trang Studio, tab Đối chiếu & phân xử (phần kiểm tra khung), hoặc hàm `compare_boxes` trong `safedrive_v4/n3_ext/box_qc.py`. Điều phối viên khai báo danh sách ảnh đã xem hết khi so sánh. Hai khung khớp nhau khi IoU từ 0,5 trở lên, ghép một-một; sau khi ghép mới so loại. Ảnh nào hai người lệch nhau (thiếu khung, thừa khung, khác loại) thì đưa vào phân xử.

**Chỉ số cần theo dõi sau vòng này:** số khung thiếu/thừa giữa hai người, tỉ lệ khác loại, và IoU trung bình của các cặp khớp. Nếu tỉ lệ lệch cao thì quy tắc ở mục 3 chưa đủ rõ; sửa quy tắc rồi mới chạy vòng sau, không sửa kết quả.
