# SafeDrive V4: N3-07A, kết quả E10 (thí nghiệm xác nhận, theo đăng ký trước)

| | |
|---|---|
| Ngày chạy | 2026-12-02 23:16 → 2026-12-03 01:44 (40 đơn vị); phân tích chính thức xong 2026-12-03 |
| Khoá mã | v7, `lock_sha256` `80d029eb…`; artifact verify **PASS**, preflight `ready_to_run: true` ngay trước khi chạy |
| Uỷ quyền | `experiments/v4/e10_authorization.json`, do chủ dự án tạo (2026-12-02 23:15), gắn với khoá v7 |
| Kết quả | `experiments/v4/e10_main/`: `r_unit_k*_s*.json` (40), `analysis.json`, `orchestrator_journal.jsonl` (nhật ký nối chuỗi hash), `orchestrator_run_manifest.json`. Tệp dự đoán `*_preds.npz` chỉ có trên máy (không vào git) |
| Dữ liệu | Chỉ video **dev** của Nexar, nhãn Nexar làm "người gán nhãn" mô phỏng (oracle). **Held-out không được nạp** (`HeldOutAccess`) |
| Phạm vi | Mô phỏng xác nhận. **Không** nói gì về an toàn lái xe thực tế hay chi phí gán nhãn của con người. Không gộp với E9 |

## 1. Câu hỏi đã đăng ký
Với cùng ngân sách gán nhãn (100 → 3.200 khung), chọn khung theo **U-H** (bất định) có cho mô hình tốt hơn không, so với:
- **Top-p̄:** chọn khung có xác suất cao nhất;
- **Random:** chọn ngẫu nhiên.

**Chỉ số chính:** AUC-mAP, tức diện tích dưới đường mAP theo log₂(ngân sách), chuẩn hoá.

**Quyết định:**
- **"Được ủng hộ":** p Holm < 0.05 và cận dưới CI > 0.
- **"Có hại":** cận trên CI < 0.
- **Còn lại: "không có bằng chứng"**, không bao giờ được hiểu là "tương đương".

## 2. Tính hợp lệ
- **Số đơn vị:** đủ 40 / 40 (4 fold × 10 seed), mỗi đơn vị qua kiểm tra chính thức. 0 lỗi; mọi lần ghi đều kiểm tra lại khoá mã và uỷ quyền.
- **NA:** 1 đơn vị (`k4_s8`) là `NA_COMMON_SEED` theo quy tắc G1 đã đăng ký: tập khởi đầu chung 100 khung không có khung nguy hiểm nào,
  nên không nhánh nào huấn luyện được. Đơn vị này bị loại **đồng thời ở mọi nhánh**.
  - Số đơn vị hợp lệ mỗi fold: 10 / 10 / 10 / 9, tổng **39**.
  - Ngưỡng tối thiểu đã đăng ký (≥ 8 mỗi fold, ≥ 32 tổng): **đạt**.
- **Bootstrap:** 2 tầng (video đánh giá trong fold, rồi seed), 10.000 lần lặp, seed 20261201. Mọi so sánh đều hoàn tất đủ 10.000 lần.

## 3. Điều kiện độ trùng (đánh giá TRƯỚC mọi hiệu ứng)
- **Kết quả:** độ trùng Jaccard cộng dồn giữa tập khung U-H và Top-p̄ ở ngân sách lớn nhất có **J = 0.512** (trung vị của 40 đơn vị;
  trung bình các fold 0.48–0.60). Thấp hơn ngưỡng 0.90, nên **P1 quyết định được**.
- **Theo ngân sách:** J = 1.00 ở 100–200 khung, 0.93 ở 800, rồi 0.65 ở 1.600 và 0.51 ở 3.200. Hai phương pháp chỉ tách nhau ở ngân
  sách lớn.

## 4. Kết quả chính (AUC-mAP, 39 đơn vị hợp lệ)
| So sánh | Ước lượng | CI 95 % | p | p Holm | Quyết định |
|---|---|---|---|---|---|
| **P1: U-H − Top-p̄** | −0.0005 | [−0.0032, +0.0022] | 0.74 | 0.74 | **Không có bằng chứng** |
| **P2: U-H − Random** | **+0.0546** | [+0.0394, +0.0684] | < 0.001 | < 0.001 | **Được ủng hộ** |

**Độ bền:**
- **P2:** dương ở cả 4 fold; khi bỏ lần lượt từng fold, ước lượng nằm trong 0.052–0.057, mọi CI đều > 0.
- **P1:** theo fold dao động quanh 0 (−0.002 đến +0.0016), mọi CI chứa 0.

## 5. Kết quả phụ (Holm riêng)
| So sánh | Chỉ số | Ước lượng | CI 95 % | p Holm | Quyết định |
|---|---|---|---|---|---|
| S1: Top-p̄ − Random | AUC-mAP | +0.0551 | [+0.0398, +0.0688] | < 0.001 | Được ủng hộ |
| F1: U-H − Top-p̄ | mAP cuối (3.200) | −0.0048 | [−0.0145, +0.0049] | 0.32 | Không có bằng chứng |
| F2: U-H − Random | mAP cuối | +0.0309 | [+0.0087, +0.0521] | 0.012 | Được ủng hộ |
| F3: Top-p̄ − Random | mAP cuối | +0.0357 | [+0.0138, +0.0570] | 0.004 | Được ủng hộ |

**Mô tả (trung bình mAP theo ngân sách, 39–40 đơn vị):**
| Ngân sách | 100 | 200 | 400 | 800 | 1.600 | 3.200 |
|---|---|---|---|---|---|---|
| Random | 0.372 | 0.406 | 0.453 | 0.501 | 0.540 | 0.581 |
| Top-p̄ | 0.372 | 0.448 | 0.523 | 0.579 | 0.608 | 0.617 |
| U-H | 0.372 | 0.448 | 0.523 | 0.580 | 0.606 | 0.613 |

Ở 3.200 khung, tập huấn luyện của hai nhánh chủ động có khoảng 678–679 khung nguy hiểm, so với 162 của Random.

## 6. Kết luận
- **Chọn khung có định hướng có ích rõ rệt so với ngẫu nhiên.** Cả U-H lẫn Top-p̄ đều cho AUC-mAP cao hơn Random khoảng **0.055**, mAP
  cuối cao hơn khoảng 0.03–0.036, và hiệu ứng bền qua mọi fold. Phần lớn lợi ích đến từ việc đưa nhiều khung nguy hiểm hơn vào tập
  huấn luyện.
- **Không có bằng chứng U-H tốt hơn Top-p̄.** Dù hai phương pháp đã tách nhau đủ để so sánh (J = 0.51), chênh lệch gần như bằng 0.
  Điều này **không** chứng minh chúng tương đương.
- **Hệ quả cho quy trình gán nhãn N3-07A:** khi cần chọn khung để gán nhãn, nên dùng chọn có định hướng thay vì ngẫu nhiên. Giữa U-H
  và Top-p̄, chọn phương pháp đơn giản hơn (Top-p̄) là hợp lý, vì không có bằng chứng phương pháp bất định mang lại thêm gì.
- **Giới hạn:** mô phỏng với nhãn oracle của Nexar dev; không đo chi phí hay sai số của người gán nhãn thật; một đơn vị NA theo quy
  tắc đã đăng ký.

## 7. Quy trình (để kiểm toán)
1. `python scripts/e10_artifacts.py verify --allow-other-videos`: **PASS**.
2. `python -m safedrive_v4.frame_al.e10_prereg --preflight`: `ready_to_run: true`, không mục nào chặn.
3. Chủ dự án tạo tệp uỷ quyền.
4. `python -m safedrive_v4.frame_al.e10_orchestrator run --authorization experiments/v4/e10_authorization.json`: 40 / 40,
   `run_manifest_sha256` `fdc34a0b…`. Tiến trình giữ máy thức bằng `SetThreadExecutionState`, chỉ trong phạm vi tiến trình.
5. **Phân tích chính thức:** `e10_analysis.load_run(..., provenance=<provenance đã đăng ký trong khoá v3>, expect_mode="OFFICIAL")`,
   rồi `analyse`, rồi `write_analysis`.
   - Lần gọi đầu **thiếu tham số provenance** nên bị từ chối ở bước kiểm tra đầu vào, **trước khi tính bất kỳ chỉ số nào**.
   - Lần gọi thứ hai truyền đúng provenance đã đăng ký (hàm tự đối chiếu với bản đăng ký) và cho ra `analysis.json`.
