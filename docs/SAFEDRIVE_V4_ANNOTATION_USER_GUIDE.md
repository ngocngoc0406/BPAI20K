# SafeDrive V4 Annotation: Hướng dẫn sử dụng

## Mở trang
1. Mount ổ VeraCrypt `D:\SafeDriveVault.hc` thành **V:**. Nếu chưa mount, trang sẽ từ chối hoạt động, vì dữ liệu gán nhãn
   không bao giờ được ghi khi chưa mã hoá.
2. Mở app: `streamlit run safedrive_v4/app/Home.py --server.port 8502 --server.address localhost`.
3. Vào trang **🏷️ Annotation Intelligence**.

## Vai trò
**Người gán nhãn (Annotator)**
- Nhập bí danh, ví dụ `ANN-A`. Không có dấu cách, không dùng tên thật.
- Bạn thấy video, các bản ghi của chính mình và thứ tự hàng đợi.
- Bạn **không bao giờ** thấy:
  - dự đoán của mô hình, mức rủi ro hay SHAP;
  - nhãn của người gán nhãn khác.

**Điều phối viên (Coordinator)**
- Bí danh phải có trong mục `coordinators` của `data/campaign/access.json`.
- Điều phối viên thấy độ đồng thuận, chất lượng dữ liệu, phân xử, xuất dữ liệu, và lý do của thứ tự hàng đợi.
- Điều phối viên chỉ được xem bản ghi của người gán nhãn sau khi hai người đã nộp cùng video.

## Gán nhãn một video (người gán nhãn)
1. **Duyệt video.** Chọn video. Bộ lọc: tất cả · chưa bắt đầu · bản nháp của tôi · đã nộp.
2. **Dòng thời gian và ranh giới.**
   - Di chuyển bằng thanh trượt hoặc bước ±0.1 s.
   - Tại khung hình đúng, bấm **Set start / Set peak / Set end**, hoặc gõ thời điểm.
   - Chọn loại:
     - **uncertain** khi video không cho thấy đủ;
     - **normal** cho clip đã xem và không có sự kiện.
   - Viết lý do, tức điều nhìn thấy.
   - Điền các trường bất định. Cần ghi lý do khi chọn uncertain, độ tin cậy thấp hoặc tầm nhìn kém.
   - Tại mỗi khung hình hỗ trợ nhãn, bấm **📸 Capture this frame as evidence**, sau đó gắn các khung đó vào và lưu.
3. **Đối tượng (mục Actors).** Với mỗi người hoặc phương tiện tham gia giao thông:
   - đặt nhãn (A, B, …) và chọn loại;
   - ghi id theo vết nếu biết, nếu không thì ghi khung bao tại thời điểm hiện tại.
4. **Tương tác.**
   - Chọn chủ thể, quan hệ, đối tượng (ego, đối tượng khác, hoặc không có với BRAKING) và khoảng thời gian.
   - Chụp **ít nhất hai khung hình ở hai thời điểm khác nhau**. Một khung hình duy nhất sẽ bị từ chối.
5. **Bằng chứng.** Kiểm tra mọi khung hình đều có dấu ✔ verified.
6. **Lịch sử.** Mỗi lần lưu đều có phiên bản. *Retract* (rút lại) và *Restore* (khôi phục) cần lý do; không có gì bị xoá.
7. **Nộp.** Nộp sẽ khoá video. Mọi sửa sau đó cần lý do và vẫn hiển thị trong lịch sử.
8. **Counterfactual (nghiên cứu).** Không bắt buộc, chỉ dùng cho nghiên cứu.
   - Tách riêng ba phần:
     - **điều nhìn thấy**: liên kết tới các bản ghi có bằng chứng của bạn;
     - **diễn giải**;
     - **giả định "nếu …"**.
   - Đánh dấu xem video có trả lời được câu hỏi đó hay không.

## Điều phối viên
- **Agreement (đồng thuận).** Chọn người A và người B. Trang hiển thị chỉ số tổng hợp và các điểm bất đồng trên video này.
- **Dataset quality (chất lượng dữ liệu).** Hiển thị:
  - các lần nộp;
  - số nhãn uncertain / độ tin cậy thấp;
  - lỗi chuỗi hash hoặc hash bằng chứng.
- **Adjudication (phân xử).**
  - Xem hai lần nộp cạnh nhau.
  - Ghi quyết định accept_A, accept_B hoặc unresolved, kèm ghi chú.
  - Bản gốc không bao giờ bị sửa.
- **Export (xuất dữ liệu).**
  - Gồm:
    - bản ghi đã phân xử, nếu chưa có thì bản ghi đã nộp;
    - CSV tóm tắt;
    - danh sách bằng chứng (chỉ hash);
    - nguồn gốc dữ liệu;
    - tập chia.
  - Không gồm counterfactual.
  - Bị từ chối nếu chưa bật chia sẻ, hoặc có video không công khai và chưa được duyệt quyền riêng tư.
- **Active queue (hàng đợi ưu tiên).** Điều phối viên thấy lý do (hạng độ hiếm, bất đồng chưa giải quyết). Người gán nhãn chỉ
  thấy thứ tự.

## Không được làm
- Không chép mức rủi ro của mô hình vào nhãn. Trang cố ý không hiển thị nó.
- Không gán nhãn quan hệ từ một khung hình.
- Không ép kết luận khi video không rõ; khi đó chọn **uncertain** kèm lý do.
- Không trao đổi về video với người gán nhãn kia trước khi cả hai đã nộp.
