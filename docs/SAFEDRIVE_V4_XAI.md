# SafeDrive AI v4: Thiết kế AI giải thích được (XAI)

Mọi thành phần giải thích đều được tính từ dữ liệu của pipeline. Không có mô hình ngôn ngữ nào sinh ra nguyên nhân hay bằng
chứng. Nếu sau này có thêm phần diễn đạt bằng văn bản, nó chỉ được diễn đạt lại các trường đã lưu.

## 1. Mức đặc trưng: Tree SHAP chính xác
- **Phương pháp.** Tuỳ chọn có sẵn `pred_contrib=True` của LightGBM chính là thuật toán TreeSHAP (Lundberg và cộng sự 2020). Nó
  chính xác với ensemble cây và không cần thêm thư viện (gói `shap` không được cài).
- **Không gian.**
  - Log-odds của đầu ra thô từng thành viên.
  - Giải thích của ensemble là trung bình trên 5 thành viên.
  - Hiệu chỉnh Platt là hàm đơn điệu, nên dấu và thứ hạng của các đóng góp giữ nguyên khi chuyển sang xác suất.
- **Đầu ra.**
  - Cục bộ: các yếu tố hàng đầu, kèm giá trị, đóng góp và chiều.
  - Toàn cục: |SHAP| trung bình theo đặc trưng, và tỉ lệ theo nhóm (chuyển động v3, hiệu khung hình v3, tương tác v3, scene
    graph, knowledge graph).
- **Kiểm tra nhất quán** (tính trong `safedrive_v4/explainability/shap_tree.py`, báo cáo ở kế hoạch thí nghiệm §5.3):
  - *độ chính xác cục bộ:* Σφ + φ0 = logit, báo cáo sai số tối đa;
  - *độ ổn định phân bổ:* tương quan Spearman giữa thứ hạng |φ| của các thành viên ensemble;
  - *độ trung thực khi xoá:* đặt 10 đặc trưng dương cao nhất về trung vị dev phải làm logit giảm nhiều hơn khi làm vậy với 10
    đặc trưng ngẫu nhiên.

## 2. Mức đồ thị: chuỗi suy luận
Với một cảnh báo, `graph_explain.chains` liệt kê các phát hiện rủi ro mạnh nhất. Mỗi chuỗi gồm:
- id luật, kết luận và độ tin cậy của phát hiện;
- mẫu giải thích đã điền;
- đường đi KG, ví dụ `obj:12 → CUTTING_IN_FRONT_OF → ego → INVOLVES LateralIntrusion → INCREASES PotentialCollisionRisk`;
- với mỗi bước trong đồ thị: id nút, loại nút, quan hệ, đích, id cạnh, độ tin cậy cạnh, `observed_since_s`, `timestamp_s` và
  bằng chứng số của cạnh;
- các ngoại lệ đã áp dụng (rẽ, bị che, xung đột).

`validate_chain` kiểm tra mọi nút và cạnh được tham chiếu đều tồn tại trong snapshot tại thời điểm đó. Đây là chỉ số **tính hợp
lệ của bằng chứng đồ thị**.

## 3. Counterfactual: theo quỹ đạo, nhất quán vật lý
Các chỉnh sửa tác động lên **quỹ đạo quan sát của một người tham gia giao thông** trong 2 s gần nhất:

| Giả định "nếu" | Chỉnh sửa |
|---|---|
| Tốc độ tiến lại giảm một nửa | Tỉ lệ khung s(t) = s(t0) · (s_obs / s(t0))^0.5 |
| TTC trên ảnh tăng gấp đôi | Số mũ tăng trưởng 1/2 |
| Không cắt làn | Tâm theo chiều ngang giữ ở giá trị của 2 s trước |

Sau đó, **toàn bộ** đặc trưng được tính lại từ các track đã chỉnh sửa, bằng chính mã dùng cho dữ liệu thật: đặc trưng chuyển
động đối tượng và tương tác của v3, scene graph, luật, cửa sổ. Không bao giờ chỉnh từng đặc trưng riêng lẻ, nhờ vậy tránh được
những tổ hợp không thể xảy ra.

**Kiểm tra tính hợp lệ** (mỗi counterfactual):
- **Tái lập đồng nhất.**
  - Một chỉnh sửa rỗng phải cho đúng dự đoán thực tế, sai số < 1e-4.
  - Việc tính lại đặc trưng chuyển động v3 từ track tái lập cache **chính xác**: chênh lệch tối đa 0.0 trên các video đã kiểm
    tra (unit test).
- **Khung bao hợp lệ.** Khi đối tượng đã chỉnh rời khỏi khung nhìn, khung bao bị cắt theo khung hình, đúng như detector sẽ
  quan sát.
- **Thay đổi mỗi bước** không lớn hơn mức đã quan sát.

**Giới hạn đã nêu.** Kênh optical flow và hiệu khung hình được tính từ điểm ảnh, nên không thể tạo lại cho quỹ đạo đã chỉnh. Vì
vậy chúng được giữ như đã quan sát (`pixel_channels_kept = True`).

## 4. Vết bằng chứng (mỗi cảnh báo)
`safedrive_v4/event_memory/trace.py` lưu:
- id sự kiện, video, dấu thời gian, bước, tham chiếu khung hình và id track;
- các nút và cạnh đồ thị đã dùng, phát hiện của luật và đường đi KG;
- dự đoán và các yếu tố SHAP hàng đầu;
- bất định: mutual information, entropy, độ tin cậy nhận thức, sai số độ chính xác cục bộ của SHAP;
- quyết định cảnh báo kèm lý do;
- **những điều chưa biết**: những gì hệ thống không xác định được, ví dụ khoảng cách và TTC vật lý, đèn giao thông, làn đường,
  phần bị che, track chưa giải quyết;
- nguồn gốc: phiên bản, lược đồ đặc trưng, hash cấu hình.

Vết được niêm phong bằng SHA-256 trên JSON chuẩn tắc của nó. `verify()` kiểm tra lại hash và các tham chiếu (đã kiểm thử: phát
hiện được việc sửa đổi và tham chiếu treo).

## 5. Bất định tách riêng khỏi rủi ro
| Đại lượng | Nguồn |
|---|---|
| Xác suất rủi ro | Trung bình đã hiệu chỉnh của 5 thành viên |
| Bất định mô hình | Mutual information + entropy của ensemble |
| Độ tin cậy nhận thức | Trung bình nhân của: độ tin cậy KG, độ tin cậy detector, độ tin cậy track trong hành lang, độ ổn định track |
| Ngoài phân phối | Bách phân vị Mahalanobis bền vững so với cửa sổ dev |
| Mức độ cảnh báo | Chính sách cảnh báo |

**Quy tắc của chính sách.** Độ tin cậy thấp cho ra INSUFFICIENT_EVIDENCE, không bao giờ cho ra HIGH. Một rủi ro HIGH không bao
giờ bị giấu vì độ tin cậy thấp; độ tin cậy được hiển thị ngay bên cạnh.

## 6. Những gì chưa được đánh giá
Đánh giá của con người về mức hữu ích của giải thích **đang chờ**. Việc này cần người gán nhãn đã được đào tạo (mục 14 của
V3.4.4), và chưa có đánh giá nào được thu thập.

## 7. Bổ sung ở vòng sản phẩm
**Vết** giờ lưu thêm:
- opinion subjective logic của các cạnh đã dùng, của từng phát hiện, và của rủi ro KG theo bước và theo thời gian;
- lý do về chất lượng đầu vào;
- quyết định 5 trạng thái, gồm cả cờ thận trọng.

**Giả thuyết H3**, đánh giá ở kế hoạch thí nghiệm §6:
- bằng chứng đồ thị **kiểm chứng được** (100 % tham chiếu hợp lệ, vết được niêm phong);
- SHAP **trung thực** (bài kiểm tra xoá);
- chuỗi đồ thị **không** mô tả cách mô hình v3 tính toán, và chỉ có ở 47 % cảnh báo. Giao diện nói rõ khi không có luật nào kích
  hoạt.

## 8. Ba loại giải thích riêng biệt (vòng gán nhãn)
`safedrive_v4/explainability/views.py` và trang 4 hiển thị ba loại riêng, không bao giờ gộp:
1. **Giải thích mô hình:** TreeSHAP của v3, tức điều mô hình đã tính.
2. **Giải thích bằng chứng:** điều đã quan sát, gồm giá trị track đo được và khung hình bằng chứng của người (chỉ annotation đã
   phân xử).
3. **Diễn giải theo luật:** knowledge graph. Mô hình v3 **không** dùng các luật này.

Mỗi loại tự báo khi không có, thay vì bị lấp đầy.
