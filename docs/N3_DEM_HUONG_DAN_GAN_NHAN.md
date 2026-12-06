# Hướng dẫn gán nhãn 50 ảnh ban đêm

Đọc hết trang này trước khi bắt đầu. Bạn mất khoảng 5 phút để đọc và 40–60 phút để làm hết 50 ảnh.

## 1. Bạn đang làm gì

Bạn nhận 50 ảnh chụp từ camera hành trình lúc trời tối. Với mỗi ảnh, bạn đánh giá **cảnh đó khó nhìn đến mức nào** và **vì sao khó**.

Bạn không cần đoán có tai nạn hay không, cũng không cần vẽ khung quanh xe. Bốn người cùng làm 50 ảnh giống nhau, mỗi người theo một thứ tự khác. Sau đó nhóm so các câu trả lời để tìm những ảnh mà người với người cũng đánh giá khác nhau.

## 2. Quy tắc bắt buộc

1. **Làm một mình.** Không xem, không hỏi, không bàn câu trả lời với 3 người còn lại cho đến khi cả 4 đã nộp. Nếu trao đổi, kết quả so sánh sẽ vô nghĩa.
2. **Chỉ chấm theo những gì nhìn thấy trong ảnh.** Đừng đoán ảnh lấy từ video nào hay hệ thống đã chấm ra sao. Ảnh cố ý không kèm thông tin đó.
3. **Xem ảnh ở kích thước đầy đủ** (mở ảnh, phóng to vừa màn hình). Đừng chấm qua ảnh thu nhỏ trong thư mục.
4. **Không chắc thì vẫn chọn mức gần đúng nhất, rồi ghi lý do vào `notes`.** Đừng bỏ trống.
5. Làm theo thứ tự cột `order` trong phiếu của bạn.

## 3. Cách điền phiếu

**Cách dễ nhất:** mở file `gan_nhan_anh_dem.html`, chọn tên của bạn và bấm nút cho từng mục; công cụ tự điền đúng giá trị và cho tải phiếu CSV khi xong. Nếu điền tay thì làm theo phần dưới.

Mở `phieu_<tên bạn>.csv` bằng Excel hoặc Google Sheets. Mỗi dòng là một ảnh: cột `task_id` (ví dụ `N008`) trùng với tên ảnh `images/N008.jpg`.

**Chỉ gõ đúng các giá trị tiếng Anh viết thường trong bảng dưới.** Không gõ tiếng Việt, không thêm dấu cách. Phiếu được máy đọc, gõ sai một chữ là dòng đó bị loại.

| Cột | Giá trị được phép |
|---|---|
| `difficulty` | `1` `2` `3` `4` `5` |
| `lighting` | `good` `low` `very_low` `glare` |
| `small_objects` | `none` `some` `many` |
| `occlusion` | `none` `partial` `heavy` |
| `motion_blur` | `none` `mild` `severe` |
| `notes` | tuỳ ý, tiếng Việt cũng được, có thể bỏ trống |

Không sửa cột `order` và `task_id`, không xoá hay thêm dòng. Khi lưu, giữ định dạng **CSV**.

## 4. Định nghĩa từng cột

### `difficulty`: độ khó để hiểu tình huống giao thông

Tự hỏi: *"Nếu chỉ nhìn ảnh này, tôi có biết chắc phía trước có những ai (xe, người, xe máy) và họ đang ở đâu không?"*

| Mức | Nghĩa | Ví dụ |
|---|---|---|
| `1` | Rất dễ: thấy rõ mọi xe và người, không phải đoán | Đường có đèn đường sáng, xe phía trước rõ nét |
| `2` | Dễ: thấy rõ phần lớn, một vài chi tiết nhỏ hơi mờ | Đèn đường đủ sáng, một xe xa hơi tối |
| `3` | Trung bình: thấy các xe chính, nhưng phải nhìn kỹ mới chắc | Chỉ có đèn pha, lề đường tối, có bóng người khó xác định |
| `4` | Khó: có ít nhất một chỗ không chắc là xe/người hay không | Bị chói đèn xe ngược chiều, một vùng tối có thể có xe máy |
| `5` | Rất khó: không đoán được tình huống, gần như không nhìn thấy gì | Ảnh gần như đen, hoặc bị chói trắng gần hết |

`difficulty` là **mức khó nhìn**, không phải mức nguy hiểm. Một cảnh rất nguy hiểm nhưng nhìn rõ vẫn là `1` hoặc `2`.

### `lighting`: ánh sáng

| Giá trị | Khi nào chọn |
|---|---|
| `good` | Đèn đường hoặc ánh sáng đủ để thấy chi tiết (biển số, bánh xe, người đi bộ) ở khoảng cách gần và vừa |
| `low` | Tối, chỉ thấy rõ vùng được đèn pha chiếu; ngoài vùng đó mất chi tiết |
| `very_low` | Rất tối, kể cả vùng phía trước cũng khó thấy; phần lớn ảnh đen |
| `glare` | Có nguồn sáng chói (đèn pha ngược chiều, đèn đường chiếu thẳng, phản chiếu trên mặt đường ướt) làm mất một phần ảnh |

Nếu vừa tối vừa chói, chọn **`glare`** khi vùng chói che mất xe hoặc người; ngược lại chọn mức tối.

### `small_objects`: xe hoặc người nhỏ hay ở xa

Tính những xe, xe máy, xe đạp, người đi bộ mà trong ảnh **nhỏ hơn khoảng một đốt ngón tay** khi ảnh mở vừa màn hình.

| Giá trị | Khi nào chọn |
|---|---|
| `none` | Không có, hoặc mọi đối tượng đều đủ lớn để nhận ra |
| `some` | 1–3 đối tượng nhỏ |
| `many` | Từ 4 đối tượng nhỏ trở lên, hoặc cả một dòng xe xa phía trước |

Đèn hậu ở xa mà không thấy thân xe vẫn tính là một xe nhỏ.

### `occlusion`: bị che khuất

Một xe hoặc người bị che khi có vật khác chắn trước nó: xe khác, cột, cây, xe đỗ bên đường.

| Giá trị | Khi nào chọn |
|---|---|
| `none` | Không đối tượng nào bị che đáng kể |
| `partial` | Có đối tượng bị che dưới khoảng một nửa, vẫn nhận ra là gì |
| `heavy` | Có đối tượng bị che hơn một nửa, khó nhận ra là xe gì hay có phải người không |

**Tối không phải là che khuất.** Một xe nằm trong vùng tối nhưng không có vật nào chắn thì vẫn là `none`; cái tối đã được ghi ở `lighting`. Nắp capo hoặc táp-lô của chính xe mình ở mép dưới ảnh cũng không tính.

### `motion_blur`: ảnh nhoè

| Giá trị | Khi nào chọn |
|---|---|
| `none` | Cạnh xe, vạch kẻ đường, biển báo sắc nét |
| `mild` | Hơi nhoè, có vệt sáng ngắn sau đèn, nhưng vẫn nhận ra mọi thứ |
| `severe` | Nhoè mạnh, đèn thành vệt dài, không đọc được hình dạng xe |

Nhiễu hạt (ảnh "lấm tấm" khi tối) không phải là nhoè. Nếu nhiễu làm khó nhìn, hãy ghi vào `notes`.

## 5. Những trường hợp hay gặp

| Tình huống | Cách chấm |
|---|---|
| Ảnh **không có xe hay người nào** | Vẫn chấm đủ 5 cột. `small_objects=none`, `occlusion=none`; `difficulty` dựa trên việc bạn có chắc là đường trống thật không (chắc thì `1`–`2`, nghi có gì trong vùng tối thì `3`–`4`) |
| Có thể có người hoặc xe trong vùng tối nhưng không chắc | Chọn `difficulty` từ `4` trở lên, ghi `notes`: "nghi có người bên phải" |
| Mặt đường ướt phản chiếu đèn | `lighting=glare` nếu phản chiếu làm khó nhìn, ghi `notes`: "đường ướt" |
| Kính xe bị mờ, có giọt mưa hoặc vết bẩn | Ghi vào `notes`; chấm các cột khác như bình thường |
| Ảnh bị hỏng (đen hoàn toàn, sọc, lỗi) | `difficulty=5`, `lighting=very_low`, các cột còn lại `none`, ghi `notes`: "ảnh lỗi" |

## 6. Ví dụ một dòng đã điền

```
order,task_id,difficulty,lighting,small_objects,occlusion,motion_blur,notes
1,N008,3,low,some,partial,none,xe máy bên trái bị xe tải che một phần
2,N013,1,good,none,none,none,
3,N005,4,glare,many,none,mild,chói đèn xe ngược chiều
```

## 7. Nộp bài

1. Kiểm tra: đủ 50 dòng, không ô nào trong 5 cột đầu bị trống, chỉ dùng đúng giá trị ở mục 3.
2. Lưu file với tên giữ nguyên: `phieu_<tên bạn>.csv`.
3. Gửi riêng file CSV cho điều phối viên. Không gửi vào nhóm chung để người khác không thấy trước.

Có câu hỏi về **cách hiểu hướng dẫn** thì hỏi riêng điều phối viên, không hỏi nhau. Câu trả lời sẽ được gửi cho cả 4 người để ai cũng dùng cùng một cách hiểu.
