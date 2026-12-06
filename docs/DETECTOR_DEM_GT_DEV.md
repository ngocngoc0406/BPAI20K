# Detector đêm: trạng thái đo bằng nhãn thật (06/12/2026)

## Bước 1 — Chờ dữ liệu người
Đối chiếu key của gói hiện hữu bằng heldout_ids(): 50 ảnh thuộc 30 video dev, giao held-out bằng 0. Pool gốc có 2.815 khung từ 41 video đêm. Bốn gói đầu ra là cùng một bộ ảnh, không phải 200 quan sát. Thời điểm kiểm tra không có bốn bản trả COCO và danh sách ảnh mỗi người đã xem hết trong gói. Bộ K3 khác và box dự đoán không phải GT của bộ này.

Runner: từ gốc repo chạy `python -m scripts.night_detector_qc --returns data/n3_night/returns/index.json`. Index là mảng bốn object, ví dụ một phần tử: `{"id":"A","coco":"A.json","reviewed":"A-reviewed.txt"}`. Mỗi TXT một tên ảnh như N001.jpg mỗi dòng, do người gán xác nhận. Chỉ tính trên giao danh sách từng cặp. Dùng ghép một-một IoU ≥0,5; mẫu số tỉ lệ sai loại là số cặp box khớp, IoU lấy trung bình theo box. Không có cặp khớp thì hai chỉ số không xác định. Số box chỉ có bên trái/phải không phải FN/FP cho đến khi reviewer phân xử. Chưa tạo GT đồng thuận hoặc xác nhận schema trên CVAT thật.

## Bước 2–4 — Không có số trước/sau
| Đo trên dev | Baseline | Sau thay đổi | CI |
|---|---|---|---|
| Precision/recall detector đêm | Chưa có GT | Chưa chạy | Không tính được |
| Recall theo lớp/kích thước | Chưa có GT | Chưa chạy | Không tính được |
| Chỉ số va chạm OOF | Chưa chạy trong nhiệm vụ này | Không có detector mới | Không tính được |

Không có bằng chứng để hạ ngưỡng, đổi NMS hay fine-tune. Không vẽ đường PR giả. Khi có GT: bootstrap theo video, dùng so sánh ghép cặp; ghi riêng phần khôi phục được khi hạ ngưỡng và phần vẫn không khớp ở ngưỡng thấp nhất đã thử (không gọi là bỏ sót tuyệt đối). Bộ chỉ gồm ảnh đêm; muốn phân tầng theo che khuất và mức sáng cần reviewer bổ sung thuộc tính, không dùng uncertain thay cho occlusion. Không dùng kết quả held-out cũ làm baseline dev.

## Quyết định
- Chờ bốn COCO độc lập + danh sách đã xem; reviewer xác nhận tập cuối.
- Gói hiện tại phủ 30/41 video đêm. Nếu mở rộng, ưu tiên các video chưa góp ảnh trước khi tăng số khung/video; giữ tầng lấy ngẫu nhiên riêng với tầng bất đồng cao. Chưa tạo gói mới, chưa có CI về lợi ích mở rộng. Con số khoảng 12 ảnh bất đồng cao là mô tả do chủ dự án cung cấp, không phải số lỗi GT.
- Chưa xin mở held-out; chưa có ứng viên qua kiểm tra dev. Với 112 ca nguy hiểm, chênh dưới 2–3 điểm phần trăm recall chỉ khoảng 2–3 ca, không đủ để diễn giải chắc chắn nếu thiếu CI ghép cặp.
- Thu ≥10 giờ lái thật là quyết định đánh giá ngoài mẫu riêng, không thay cho gán box đêm.

## Kiểm thử
Hai test fixture QC đã đạt. Chúng không đóng góp nhãn hoặc số đo nghiên cứu. Không sửa lõi V3, N3-07A hay protocol cũ.
Bộ pytest đầy đủ: **699 passed, 3 warnings**, 1.991,12 giây (33 phút 11 giây). Không có test thất bại.
