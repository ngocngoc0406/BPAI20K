# SafeDrive V4: N3-07A (E9): Báo cáo bộ chọn mẫu khung, pipeline đặc trưng và pilot tài nguyên

**Ngày:** 2026-11-29.
**Nhánh:** `v4-ai-core`.
**Protocol:** `SAFEDRIVE_V4_N3_07A_PROTOCOL_LOCK.md`.

Pilot **không** tính bất kỳ chỉ số hiệu quả nào (không mAP, không số khung dương theo chiến lược), và không được dùng để đánh giá
phương pháp.

## 1. Mã đã viết (`safedrive_v4/n3_07a/`)
| Module | Nội dung |
|---|---|
| `labels.py` | Quy tắc trạng thái nhãn của khung (§1 của khoá); unknown → `None`, không bao giờ thành 0 |
| `data.py` | `FrameStudy`: chỉ dev; nhãn held-out bị bỏ ngay khi đọc tệp nhãn; cache held-out không bao giờ được mở (`HeldOutAccess`). Fold giống V3 / E5 (đã kiểm thử bằng hash). Bảng ứng viên **không nhãn**; `Oracle` với `reveal()` có log; `source_frame_index` theo đúng quy tắc trích xuất |
| `features.py` | `frame_matrix`: gọi trực tiếp `video_window_matrix` của V3 (chỉ đọc), kèm assert điểm cuối cửa sổ = bước của khung. `Embedding` (chuẩn hoá + PCA 32, fit trên tập ứng viên). Đại lượng thay thế cho độ khó lấy từ cache (số track, diện tích khung bao, độ tin cậy detector, độ sáng) và từ giải mã khung (độ sáng, phương sai Laplacian, tỉ lệ cháy sáng) |
| `uncertainty.py` | 6 chỉ số U-H, U-MI, U-SD, U-MG, U-MGop, U-TV; τ vận hành |
| `model.py` | `FrameEnsemble`: 5 thành viên LightGBM, tham số V3, xử lý bootstrap thiếu lớp |
| `sampler.py` | `FrameSampler`: 6 chiến lược; khoảng cách 1 s; ≤ 4 khung / video / lô; ≤ 8 khung / video tích luỹ; khoá phá hoà ổn định; báo cạn ứng viên; `audit()` |
| `loop.py` | Một đơn vị (fold, seed): huấn luyện trên nhãn đã tiết lộ → chấm điểm mọi ứng viên → chọn → tiết lộ. Phần đánh giá **cố ý chưa bật** (`NotImplementedError`) |
| `decoded.py` | Tính trước các đại lượng cần giải mã cho mọi khung 2 Hz của dev (`data/processed/n3_07a/`, ngoài git) |
| `pilot.py` | Pilot tài nguyên |

## 2. Khớp đặc trưng với V3
| Kiểm tra | Kết quả |
|---|---|
| `bundle.json` của V3 đóng băng: groups, window_s, fps | `["motion", "diff", "rel_none"]`, 1.0, 10, khớp `V3_GROUPS` / `W` |
| Tên và thứ tự 528 đặc trưng: `channel_names(V3_GROUPS)` so với `feature_names` của bundle | Giống hệt |
| `frame_matrix` so với đường đặc trưng huấn luyện của V3 (`build_matrix` trên `WindowSample`), trên 6 video thuộc 2 fold, hơn 300 khung | **Giống từng bit** (`np.array_equal`) |
| Điểm cuối cửa sổ | Assert `window_indices(...)[-1] == step` cho mọi khung |
| Ánh xạ khung so với `sample_on_grid` | Trùng khớp ở fps 29.2 / 29.97 / 30 / 30.6 / 31 |
| `source_fps` trong cache so với fps của cv2 | Trùng (4 video) |
| Độ sáng giải mã so với kênh độ sáng trong cache | r > 0.95 (kiểm tra ánh xạ khung; có trong test) |

**Không sửa V3.** Pipeline mới gọi lại các hàm của V3 thay vì viết lại công thức, nên không có khác biệt nào cần báo cáo.

## 3. Test
Xem `SAFEDRIVE_V4_N3_07A_TEST_REPORT.md`.

## 4. Pilot tài nguyên
**Thiết lập:** fold đánh giá 1, seed 0, hướng S, 6 chiến lược, ngân sách 100 → 200 → 400. Tệp: `experiments/v4/n3_07a_pilot_report.json`.

| Hạng mục | Đo được |
|---|---|
| Tập ứng viên (fold 1) | 1.020 video, 77.305 khung 2 Hz |
| Trạng thái (2 Hz) | clip_weak_negative 36.718; interval_positive 1.646; unknown_pre_alert 17.202; unknown_post_event 19.699; ineligible 2.040 |
| Tỉ lệ ứng viên hợp lệ | Hướng S 49.6 %; hướng R 97.4 % |
| Ứng viên hướng S / khung trước đó (cho U-TV) | 38.364 / 37.854 |
| Tạo đặc trưng | 105 s cho 76.218 hàng (khoảng 720 hàng/s), mỗi fold |
| Embedding PCA / đại lượng thay thế + R | 1.1 s / 1.5 s |
| Giải mã khung | 0.45 s/video (25 video, chỉ khung hướng S). Ngoại suy 9.6 phút cho toàn dev; **đo thật 21.9 phút** (§5) |
| Cửa sổ đánh giá fold 1 (chỉ dựng đặc trưng) | 768 cửa sổ, 25 s |
| Huấn luyện mỗi vòng (5 thành viên) | 0.4–1.0 s |
| Tính bất định mỗi vòng (chấm điểm khoảng 76.000 hàng) | 1.6–2.3 s |
| Chọn mẫu: random / uncertainty / class-balanced | Dưới 0.1 s mỗi lô |
| Chọn mẫu: diversity / U+D / U+D+R (tham lam) | 2.6–6.3 s cho lô 100–200 (khoảng 0.03 s mỗi lần chọn) |
| RAM đỉnh | 0.85 GB |
| CPU | 358 s CPU / 205 s thời gian thực (trung bình khoảng 1.7 lõi; máy 12 luồng) |
| Kiểm tra ràng buộc (6 chiến lược) | 0 vi phạm khoảng cách, 0 vượt giới hạn tích luỹ, 0 trùng; ≤ 4 khung / video / lô |
| Cạn ứng viên | Không chiến lược nào (khoảng 38.000 ứng viên khả thi) |
| Mô hình suy biến / bootstrap phải rút lại | 0 / 0 |
| Thứ tự tiết lộ nhãn | 0 → 1 → 2 với mọi chiến lược |
| Ngoại suy thí nghiệm chính (40 đơn vị × 6 chiến lược tới 3.200) | Khoảng 452 s mỗi đơn vị, **khoảng 5.0 h** (bảo thủ: tính `prepare` cho từng đơn vị) |

**Sai lệch của pilot so với protocol** (chỉ ảnh hưởng thời gian, đã ghi lại):
- R chưa có độ nhoè giải mã (`blur_in_R = false`).
- U chính là U-H tạm thời, vì giai đoạn 0 chưa chạy.

**Giới hạn tài nguyên.** RAM đỉnh < 1 GB; thí nghiệm chính khoảng 5 h CPU cộng ablation; không cần GPU. Đều nằm trong khả năng của
máy (i5-11400H, RTX 3050 4 GB).

## 5. Giải mã toàn bộ khung dev
- **Kết quả.** `python -m safedrive_v4.n3_07a.decoded`: 1.276 video, **96.788 khung 2 Hz, 0 khung thiếu**, 21.9 phút.
  - Con số này **gấp khoảng 2.3 lần ngoại suy của pilot** (9.6 phút). Pilot đã đánh giá thấp chi phí giải mã, vì nó chỉ đo các khung
    của hướng S trong 25 video, còn lần chạy thật giải mã mọi khung 2 Hz.
- **Đầu ra.** `data/processed/n3_07a/decoded_proxies.npz` (ngoài git), sha256 `730e850a…`.
- **Độ phủ** của độ nhoè trên tập ứng viên hướng S: **100 %** ở cả 4 fold đánh giá (38.364 / 38.608 / 38.600 / 38.670 ứng viên).
- **Kiểm tra `prepare`** của protocol chính (fold 1, `require_blur=True`): `blur_in_R = true`, độ phủ 1.0, 87.7 s.
- Thiếu độ phủ sẽ gây lỗi; không có thành phần nào bị bỏ âm thầm.

## 6. Cổng READY TO RUN
| # | Điều kiện | Trạng thái | Bằng chứng |
|---|---|---|---|
| 1 | Protocol khoá đầy đủ | ✔ (với một điểm chưa quyết, có quy tắc đăng ký trước: U chính do giai đoạn 0 chọn) | `SAFEDRIVE_V4_N3_07A_PROTOCOL_LOCK.md`, `n3_07a_protocol_lock.json` (hash mã) |
| 2 | Bộ chọn mẫu đúng, mọi test đạt | ✔ | 28 test E9; toàn bộ bộ test 256/256 (xem báo cáo test) |
| 3 | Khớp đặc trưng với V3 | ✔ giống từng bit | §2 |
| 4 | Pilot cho thấy tài nguyên trong giới hạn | ✔ | §4 (RAM < 1 GB, khoảng 5 h CPU cho phần chính); giải mã 22 phút một lần |
| 5 | Không có lỗi rò rỉ | ✔ (đã kiểm tra những gì kiểm tra được); rò rỉ cấu trúc của hướng S đã công bố | Test held-out, fold, video, thứ tự tiết lộ nhãn, cột cấm |
| 6 | Mọi chiến lược cùng tập ứng viên, cùng ngân sách | ✔ | `test_unit_same_pool_seed_set_and_reveal_order`, pilot |

**Kết luận: cổng 1–6 cho pipeline chọn mẫu đều ĐẠT. Nhưng thí nghiệm chính E9 vẫn ở trạng thái NOT READY TO RUN**, vì còn các
blocker sau (mã chưa viết, nên không thể chạy đúng protocol):
- **B1. Giai đoạn 0:** script chia đôi fold 0, chấm 6 chỉ số, tính AUROC / AUPRC với hai định nghĩa lỗi, áp quy tắc quyết định và
  ghi vào JSON khoá. Chưa viết, chưa có test.
- **B2. Đánh giá trong vòng lặp:** mAP theo giao thức V3 trên `oof_ev[k]` ở mỗi mốc ngân sách, AUC-mAP theo log₂(ngân sách), báo
  cáo theo từng mốc. Hiện cố ý khoá (`NotImplementedError`).
- **B3. Bộ chạy chính:** 40 đơn vị, dùng lại `prepare` theo fold, ghi kết quả từng đơn vị, quy tắc loại mốc khi cạn ứng viên.
- **B4. Phân tích:** bootstrap hai tầng trong fold, Holm, Wilcoxon, bảng theo fold và theo mốc. Chưa viết, chưa có test.
- **(Hướng R)** cần FrameLabel (ann-v4.1) và hai người gán nhãn thật. Ngoài phạm vi trước mắt.

Khi B1–B4 được viết, có test (gồm test rằng fold 0 không xuất hiện trong kết quả, và test bootstrap trên dữ liệu tổng hợp), và chạy
thử nhỏ đạt, trạng thái mới chuyển thành **READY TO RUN (hướng S)**.
