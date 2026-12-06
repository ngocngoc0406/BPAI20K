# N3-07A · FINAL STATUS

| Nhánh | Trạng thái | Bằng chứng / phần chưa đạt |
|---|---|---|
| Technical | IN_PROGRESS | CLI pilot hai vòng, chọn mẫu, ràng buộc, import K3 và export ảnh đã có; chưa xác minh vòng huấn luyện detector bằng box thật. |
| Research | IN_PROGRESS | E11 và pilot có đối chứng; K3 HUMAN_VALIDATION_PENDING; chưa xác nhận thêm trên dữ liệu độc lập. |
| Product | IN_PROGRESS | Studio và phiếu mù tích hợp vào cùng SafeDrive V4; chưa nghiệm thu với hai annotator thực. |

Không mở held-out. Commit và push ngày 06/12/2026 theo yêu cầu của chủ dự án (dữ liệu K3, khoá điều phối và clip vẫn ở `data/`, không lên GitHub). Không tuyên bố hoàn thành 100%.

Bốn fold và kết quả box:
- Hồ sơ benchmark: 200 điểm đã đóng băng trước khi có nhãn người; tập 188 video K3 và tập nguồn tham chiếu không giao nhau.
- [Tệp điểm điều phối](../data/n3_k3/box_review/coordinator/frozen_scores.csv), [ảnh sạch cho annotator](../data/n3_k3/box_review/blind_images/), [box dự đoán chỉ cho reviewer](../data/n3_k3/box_review/coordinator/predictions.json).
- Bốn fold không xác nhận fusion thắng risk hoặc random. Chưa có cơ sở chọn một chiến lược thắng chung. Giữ baseline và xem KG là tùy chọn.

## Nghiệm thu ngày 06/12/2026
- Trình duyệt thật: từ trang tổng quan vào Studio, chọn đủ 48/48; tạo ZIP mù và khóa riêng; mở trang đánh giá độc lập hiển thị 0/200. Không nộp nhãn thử vào benchmark.
- Sửa lỗi import khi truy cập thẳng trang Streamlit. Hai preflight E10 trong fixture bị chặn vì trọng số YOLO mới vào Git chưa có quy tắc byte-preserving. Thêm đúng một dòng `models/yolov8n.pt -text` vào [.gitattributes](../.gitattributes); không sửa trọng số, gate hoặc lock.
- 12 test liên quan gồm hai preflight từng lỗi và các test N3 mới/hiện hữu đều PASS trong 30,01 giây. Không dùng kết quả này để chứng nhận toàn bộ repository.

## Rà soát ngày 06/12/2026 (lần 2)
**Kiểm tra:**
- Khoá E10 `check_official` vẫn trả về v7 READY_TO_RUN. Khoá E11 v2 kiểm tra đạt.
- Không tệp nào trong `frame_al/`, `n3_07a/` hay V3 bị sửa. Tệp đã theo dõi chỉ thay đổi ở `.gitattributes` (một dòng) và `Home.py`
  (điều hướng).
- Mã mới chỉ đọc video dev (`check_dev`, `pool_candidates`, tập nguồn K3 không giao held-out).
- Bảng 6 chiến lược ở 256 khung khớp với `experiments/v4/n3_studio/replication/results.csv`.
- **Toàn bộ 694 test đạt** (33 phút 59 giây).

**Bước 6 (tăng sáng trước detector) đã chạy xong:** có hại cho mô hình rủi ro đóng băng (video đêm thật ΔAUC −0,113, CI
[−0,21; −0,03]). Không đưa vào sản phẩm. Xem [N3_07A_BUOC6_TANG_SANG.md](N3_07A_BUOC6_TANG_SANG.md).

**Đã sửa:**
- Bỏ BOM UTF-8 ở 13 tệp mới (do PowerShell 5.1 ghi). Chuẩn hoá dòng kết thúc lẫn lộn ở hai trang mới.
- Trang Studio: biến `tasks` luôn được định nghĩa, nên không còn lỗi NameError ở phần phân xử khi thiếu gói K3.
- Phiếu mù: thêm ô `notes` (không bắt buộc), được lưu và khôi phục cùng phiếu.
- Điều hướng: hai trang N3-07A chuyển xuống nhóm "Chọn dữ liệu (N3-07A)" ở cuối, có biểu tượng. Trang Tổng quan đứng đầu như trước.

Sau khi sửa: 10 test N3 đạt. Smoke test headless (AppTest) cho Studio, phiếu mù và trang chủ không có lỗi; chọn 48/48 khung chạy được.

**Rủi ro còn lại:**
- Studio và phiếu mù nằm chung một app. Người gán nhãn mở được Studio thì thấy điểm mô hình. Khi gán nhãn thật, chỉ giao ZIP và phiếu,
  hoặc chạy phiên riêng.
- Các liên kết tới `data/n3_k3/...` chỉ mở được trên máy này (thư mục `data/` không lên git).

## Hoàn thiện giao diện ngày 06/12/2026
**Studio:**
- Viết lại thành 4 tab: chọn mẫu, kết quả thí nghiệm, gói mù, đối chiếu & phân xử.
- Tên chiến lược bằng tiếng Việt, thẻ số liệu, bảng có thanh rủi ro / proxy.
- Tab kết quả hiển thị **kết quả chính 6 chiến lược × 4 fold** (trung bình, độ lệch chuẩn, đường cong). Trước đây chỉ có một fold.
- Dữ liệu dev và khung có box được cache: chọn mẫu kèm xem khung khoảng 0,4 giây, tải lại 0,1 giây.
- Mọi chức năng cũ được giữ nguyên.

**Phiếu mù:**
- Hướng dẫn ngay trên trang, thanh tiến độ, dấu ✅ cho clip đã làm.
- Nút "clip chưa làm tiếp theo", tự chuyển clip sau khi lưu, nhãn tiếng Việt cho từng lựa chọn.
- Giá trị lưu vẫn là mã tiếng Anh như phiếu CSV.

**Tổng quan:** thêm hai trang mới vào bảng màn hình.

**Kiểm tra:**
- 161 test liên quan tới app đạt.
- 12 trang tải không lỗi (AppTest).
- Server thật trên 127.0.0.1 trả về health ok và cả hai trang mới HTTP 200.
