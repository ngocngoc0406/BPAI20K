# Dàn ý bài nghiên cứu: active learning cho dự báo va chạm từ dashcam (N3-07A)

**Tên dự kiến:** *Does uncertainty matter? A pre-registered evaluation of active frame selection for dashcam collision anticipation*

**Thể loại:** bài "careful evaluation / negative result". Hội thảo phù hợp: workshop của CVPR / ICCV / IV về dữ liệu cho xe tự hành, hoặc
track "Datasets & Benchmarks". Chưa chọn nơi nộp.

## 1. Mở đầu
- Gán nhãn video lái xe đắt. Active learning (AL) hứa hẹn chọn đúng khung cần gán, nhưng phần lớn kết quả AL được báo trên ảnh tĩnh,
  dựa trên một lần chạy, và chọn cấu hình sau khi đã nhìn kết quả.
- Câu hỏi:
  - (Q1) Chọn có định hướng có tốt hơn chọn ngẫu nhiên không?
  - (Q2) Độ bất định (entropy, MI) có tốt hơn chọn theo điểm rủi ro không?
  - (Q3) "Ảnh khó" có phải là chỗ nên gán nhãn không?
- Đóng góp:
  - Giao thức đăng ký trước, có khoá mã.
  - Hai thí nghiệm E10 và E11.
  - Bằng chứng can thiệp rằng nút thắt nằm ở nhận thức.
  - Kiểm chứng độ khó bằng người (K3).

## 2. Liên quan
- AL theo bất định (entropy, BALD/MI, ensemble).
- AL cho phát hiện vật thể và lái xe.
- Dự báo va chạm (DSTA, UString, BADAS) và bộ Nexar.
- Khủng hoảng tái lập trong AL: baseline ngẫu nhiên mạnh, ảnh hưởng của seed.

## 3. Bài toán và dữ liệu
- Nexar 1.500 video. Chia dev / held-out; held-out không bao giờ dùng để chọn.
- Mô hình rủi ro V3 đóng băng (LightGBM trên đặc trưng chuyển động / quan hệ). Metric: AUC-mAP và S dạng luồng (recall ở 5/10/20 FA/h).

## 4. Phương pháp
- Các chiến lược: Random, Top-p̄, U-H, U-MI, quota ảnh khó. Ngân sách và seed đều cố định trước.
- Thiết kế đăng ký trước: khoá v1–v7, kiểm tra hash, điều kiện diễn giải theo độ trùng.

## 5. Kết quả
- **Q1:** có. Định hướng − Random = +0,055 (E10) và +0,050 (E11) AUC-mAP.
- **Q2:** không có bằng chứng. U-H − Top-p̄ = −0,0005 (p = 0,74); U-MI − Top-p̄ = +0,003. Hai chiến lược chọn trùng phần lớn khung (J = 0,51).
- **Q3:** quota ảnh khó gấp 3 lần số khung khó nhưng không tăng recall nhóm khó (AUC-mAP −0,004).
- **Can thiệp:**
  - Làm tối ảnh: mất 49 % đối tượng, AUC 0,975 → 0,846.
  - Tăng sáng trước detector có hại: −0,113 AUC ở video đêm thật.
  - Detector lớn hơn (yolo11m + lật ảnh) tăng F1 ảnh đêm +0,245 trên nhãn đồng thuận của 4 người.
- **K3:** *(chờ nhãn của 2 người: `BLOCKED_BY_HUMAN_LABELS`)*.

## 6. Thảo luận
- Khi mô hình nhận thức là nút thắt, chọn dữ liệu cho mô hình rủi ro không vượt được giới hạn của đầu vào.
- Bài học về phương pháp: kiểm tra lồng chéo đã phát hiện Optuna overfit (S 0,122 so với 0,160), và S có độ nhiễu seed ±0,013.

## 7. Giới hạn
- Một bộ dữ liệu, một mô hình rủi ro, ngân sách nhỏ.
- K3 chưa có.
- Kết quả trên bộ test Nexar bên ngoài: *(điền sau khi chạy EXT-CONFIRM)*.

## Hình / bảng cần làm
1. Sơ đồ giao thức (khoá, fold, held-out).
2. Đường AUC-mAP theo ngân sách của các chiến lược.
3. Phân bố nhóm khó: các khung được chọn so với toàn kho.
4. Can thiệp làm tối / tăng sáng.
5. Bảng K3.
