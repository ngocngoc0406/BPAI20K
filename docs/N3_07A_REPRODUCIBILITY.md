# N3-07A · REPRODUCIBILITY

Từ gốc repo, dùng Python của môi trường dự án:
```powershell
.\.venv\Scripts\python.exe -m scripts.n3_studio_pilot
.\.venv\Scripts\python.exe -m scripts.n3_studio_ablation
.\.venv\Scripts\python.exe -m pytest -q tests/test_n3_studio.py tests/test_n3_k3_similar.py tests/test_n3_enhance.py
```
Thứ tự cần thiết: pilot tạo pool/manifest trước ablation. Cache V3 chỉ đọc, không tải dữ liệu. Manifest lưu hash pool, tập eval, protocol và ID tập đầu. Hai vòng dùng seed lựa chọn 72/73, model seed 71. Lệnh chỉ ghi lại artifact pilot, không chạy E9–E11. Không kỳ vọng số giây tái tạo bit-identical. Cần annotation Nexar, splits và feature cache local; gallery cần video nguồn và graph ablation cần graph cache.

## Mở rộng và tái lập
Runner đọc cấu hình `configs/n3_studio_pilot.json`; checkpoint theo nhánh kiểm tra digest đầu vào và hash từng CSV trước khi tái sử dụng. Nhánh bị gián đoạn được huấn luyện lại từ seed đã lưu; không nạp pickle bên ngoài. Chạy thêm `python -m scripts.n3_studio_cost` sau pilot để tái lập phép so sánh cùng trần chi phí.

## Kiểm tra độ ổn định sau pilot
Sau khi xem fold 1, chạy lại 6 nhánh (random, risk, MI, proxy, fusion, fusion_context) với đúng seed, ngân sách, cấu hình, và fold 1–4 trong cùng 100 video dev. Đây là mô tả phát triển sau pilot, không phải thử nghiệm xác nhận độc lập. Không thay hệ số sau khi xem kết quả. Cost và graph được đánh giá ở các ablation riêng. Lệnh: `python -m scripts.n3_studio_pilot --development-replication`.

### Các lệnh bổ trợ
```powershell
.\.venv\Scripts\python.exe -m scripts.n3_studio_temporal
.\.venv\Scripts\python.exe -m scripts.n3_k3_predictions
.\.venv\Scripts\python.exe -m scripts.n3_k3_freeze_scores
```
Điểm K3 xuất riêng cho điều phối viên; không dùng nhãn lỗi/difficulty người để tính điểm. Sau khi có GT mới chạy runner đánh giá lỗi như mô tả trong [phương pháp](N3_07A_METHODOLOGY.md).
