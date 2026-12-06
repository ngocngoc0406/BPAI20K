# N3-07A · METHODOLOGY

Pool → đặc trưng cache → ensemble bootstrap theo video → U-MI, risk, proxy lỗi → chọn lô có ràng buộc → oracle sự kiện hoặc export mù. Nhánh mô phỏng huấn luyện lại và đánh giá trên video khác. Nhánh người đo độ khó riêng, không nhập nhãn độ khó vào classifier sự kiện.

MI = H(mean p) − mean H(p), chuẩn hóa theo log 2. Risk = mean p. T = (track mới + track mất)/max(1,số object). Proxy E = trung bình thứ hạng phần trăm của T và (1 − confidence trung bình); khung không detection không có bằng chứng low-confidence nên thành phần confidence lấy 0. Fusion = trung bình thứ hạng MI và E. Điểm này không phải xác suất mắc lỗi hay giá trị học đã biết. Context thêm 1/(1+số lần gặp chữ ký); cost chia fusion cho 1+số object. Khi bằng điểm giữ thứ tự pool. Rarity là 1 − tần suất chữ ký.

Cấm chọn lại ID, đặt quota và khoảng cách theo video xuyên vòng. Cụm embedding không đồng nghĩa khung trùng; chưa chứng nhận lọc near-duplicate theo pixel. Tách rời dự báo sự kiện, đo hardness K3 và detection cần box GT.

## Đánh giá lỗi thật sau khi có GT
Runner `python -m scripts.n3_verified_errors scores.csv verified.csv --k 20` nhận điểm đã đóng băng trước khi xem nhãn và nhãn lỗi detector **đã phân xử**; không chuyển difficulty K3 thành detection error. Khóa endpoint "có ít nhất một lỗi detector đã xác minh", danh sách ứng viên và detector/version trước khi giao cho annotator. Endpoint chính dự kiến: chênh AUPRC proxy−MI, bootstrap ghép cặp theo video (1.000 lần); báo cáo số lần bootstrap có hai lớp. Mức tăng có ý nghĩa thực tế đề xuất 0,03; chỉ xác nhận nếu cận dưới vượt 0,03 trên tập độc lập, không điều chỉnh sau kết quả. Chỉ mô tả precision/recall@20, enrichment và AUROC. Chưa có ground truth hoặc sampling design cho suy rộng toàn pool; chưa tiến hành xác nhận. Dữ liệu cần có: scores(task_id,video_id,risk,mi,proxy), verified(task_id,verified_error 0/1).
