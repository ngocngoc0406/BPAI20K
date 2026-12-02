# SafeDrive V4: N3-07A (E9): Kết quả thí nghiệm chính (hướng S)

**Ngày:** 2026-11-29.
**Nhánh:** `v4-ai-core`. Commit cục bộ `experiment: finalize N3-07A E9 main results`, **không push**.

**Trạng thái:**
- Thí nghiệm chính đã chạy đủ **40/40 đơn vị** và qua kiểm tra hợp lệ (0 vấn đề).
- Phân tích đã đăng ký đã chạy xong.
- Đã phát hiện **1 sai lệch** ở bootstrap **phụ** chỉ theo seed: chạy 2.000 lần lặp thay vì 10.000 như đã đăng ký.
- Sai lệch này đã được **khắc phục theo phương án (b)** do chủ dự án chọn: chạy lại riêng phân tích phụ với 10.000 lần lặp (§C.5).

> **Phạm vi.**
> - Đây là thí nghiệm **mô phỏng**: "người gán nhãn" là nhãn Nexar có sẵn (oracle).
> - Kết quả **không** chứng minh SafeDrive cải thiện an toàn lái xe thực tế.
> - Kết quả cũng **không** đo chi phí gán nhãn thật của con người.

## A. Thiết lập thí nghiệm

### A.1 Dữ liệu
- **Nguồn:** chỉ dùng video dev của Nexar. 224 video held-out (test + test_ext) **không** được nạp.
- **Khung:** khung chính lấy trên lưới 2 Hz, t ≥ 1 s. Nhãn của mỗi khung là nhãn của cửa sổ 1 s kết thúc tại khung đó.
- **Tập ứng viên hướng S:** chỉ gồm khung có trạng thái đã biết (interval_positive, clip_weak_negative). Khung `unknown_*` bị loại.
  Đây là rò rỉ cấu trúc đã công bố (khung unknown chỉ loại được nhờ biết nhãn), và mọi chiến lược chịu như nhau.
- **Cỡ tập ứng viên** theo fold 1 / 2 / 3 / 4: 38.364 / 38.608 / 38.600 / 38.670 khung.
- **Tập đánh giá** theo fold 1 / 2 / 3 / 4: 768 / 768 / 762 / 762 cửa sổ, trên 256 / 256 / 254 / 254 video của fold đánh giá.
  Mỗi fold có 3 mốc dự báo (0.5 / 1.0 / 1.5 s) và cửa sổ âm chỉ lấy từ clip normal.
  Video đánh giá **rời** hẳn tập ứng viên, và rời nhau giữa các fold.

### A.2 Cấu hình
| Thành phần | Giá trị |
|---|---|
| Fold đánh giá | 1, 2, 3, 4. Fold 0 chỉ dùng cho giai đoạn 0 và không có trong kết quả |
| Seed | 0–9. Seed_set = 11000 + 100k + s, selection = 12000 + 100k + s, model = 13000 + s |
| Ngân sách | 100 (tập khởi đầu chung, ngẫu nhiên) → 200 → 400 → 800 → 1.600 → 3.200 khung |
| Mô hình | `FrameEnsemble`: 5 thành viên LightGBM (tham số V3), bootstrap theo video. **Không** dùng hay sửa mô hình V3 đóng băng |
| Ràng buộc chọn mẫu | Cách nhau ≥ 1 s; ≤ 4 khung / video / lô; ≤ 8 khung / video tích luỹ; phá hoà bằng blake2b |

**Sáu chiến lược:**
- I1: ngẫu nhiên;
- I2: bất định U-H;
- I3: đa dạng k-center;
- I4: cân bằng lớp;
- I5: ⅔ bất định + ⅓ đa dạng;
- I6: ½ bất định + ¼ đa dạng + ¼ hiếm.

Trọng số không được tinh chỉnh.

**Chỉ số bất định:**
- U-H là entropy nhị phân của p̄.
- Được chọn ở giai đoạn 0, **chỉ trên fold 0**, theo quy tắc đã khoá: `SELECTED`, nhất quán ở cả hai chiều.

**Đại lượng chính:**
- AUC-mAP: hình thang theo log₂(ngân sách), chuẩn hoá.
- mAP cuối: tại 3.200 khung.
- mAP là trung bình AP của 3 mốc dự báo, tính bằng `nexar_map`.

### A.3 Protocol và hash
| Thành phần | Hash / trạng thái |
|---|---|
| File khoá `n3_07a_protocol_lock.json` | lock_sha256 2bd236bca09b…, toàn vẹn: đạt (kiểm lại sau khi chạy) |
| File sửa đổi | A1 (`spacing_only`, đã phê duyệt), A2–A7. Sha trùng manifest |
| Kết quả giai đoạn 0 | sha 88ce86aa8a6f…, trùng manifest |
| Mã `safedrive_v4/n3_07a/*.py` (15 tệp) | Hash lúc kết thúc **trùng** hash lúc bắt đầu, nên không có thay đổi mã trong khi chạy |
| `run_manifest.json` | mode MAIN, U-H, sha b27150d3…. Cả 40 đơn vị trỏ đúng sha này |

## B. Kết quả chính

### B.1 mAP trung bình (± SD trên 40 đơn vị) theo ngân sách
| Chiến lược | 100 | 200 | 400 | 800 | 1.600 | 3.200 | AUC-mAP |
|---|---|---|---|---|---|---|---|
| I1 ngẫu nhiên | 0.385 ± 0.060 | 0.422 ± 0.054 | 0.459 ± 0.061 | 0.500 ± 0.067 | 0.546 ± 0.054 | 0.587 ± 0.051 | 0.483 |
| **I2 bất định (U-H)** | 0.385 ± 0.060 | 0.439 ± 0.075 | **0.524** ± 0.060 | **0.581** ± 0.041 | **0.605** ± 0.051 | 0.612 ± 0.060 | **0.530** |
| I3 đa dạng | 0.385 ± 0.060 | 0.442 ± 0.051 | 0.493 ± 0.057 | 0.544 ± 0.049 | 0.585 ± 0.046 | 0.615 ± 0.062 | 0.513 |
| I4 cân bằng lớp | 0.385 ± 0.060 | 0.422 ± 0.067 | 0.483 ± 0.062 | 0.539 ± 0.052 | 0.578 ± 0.050 | 0.609 ± 0.054 | 0.504 |
| I5 bất định + đa dạng | 0.385 ± 0.060 | 0.439 ± 0.062 | 0.519 ± 0.055 | 0.572 ± 0.051 | 0.598 ± 0.043 | 0.612 ± 0.062 | 0.525 |
| I6 bất định + đa dạng + hiếm | 0.385 ± 0.060 | 0.429 ± 0.067 | 0.504 ± 0.061 | 0.556 ± 0.052 | 0.581 ± 0.061 | 0.607 ± 0.059 | 0.513 |

Ở ngân sách 100 mọi chiến lược giống hệt nhau, vì dùng chung tập khởi đầu.

### B.2 AP theo mốc dự báo (trung bình 40 đơn vị)
| Chiến lược | h0.5 @400 / @3.200 | h1.0 @400 / @3.200 | h1.5 @400 / @3.200 | Δ AUC-AP so với I1 (h0.5 / h1.0 / h1.5) |
|---|---|---|---|---|
| I1 | 0.527 / 0.678 | 0.458 / 0.586 | 0.392 / 0.498 | — |
| I2 | 0.616 / 0.704 | 0.523 / 0.612 | 0.433 / 0.520 | +0.061 / +0.049 / +0.030 |
| I3 | 0.574 / 0.701 | 0.495 / 0.615 | 0.410 / 0.528 | +0.039 / +0.030 / +0.021 |
| I4 | 0.555 / 0.706 | 0.482 / 0.613 | 0.411 / 0.508 | +0.027 / +0.022 / +0.014 |
| I5 | 0.611 / 0.693 | 0.515 / 0.614 | 0.433 / 0.530 | +0.055 / +0.043 / +0.030 |
| I6 | 0.606 / 0.689 | 0.497 / 0.609 | 0.410 / 0.522 | +0.047 / +0.030 / +0.015 |

Lợi thế giảm dần khi mốc dự báo xa hơn, và lớn nhất ở 0.5 s.

### B.3 Đường học
Đọc từ bảng B.1:
- I2 vượt I1 rõ nhất ở **400–800 khung**: +0.065 và +0.080 mAP.
- Sau 1.600 khung, I2 gần bão hoà: chỉ +0.007 từ 1.600 lên 3.200. Ở fold 1 và fold 2 còn giảm nhẹ (0.644 → 0.638 và 0.604 → 0.593).
- I1 thì vẫn tăng đều, nên **khoảng cách thu hẹp ở ngân sách lớn**.

**Số khung nguy hiểm được gán nhãn** (trung bình) ở 400 / 3.200 khung:

| Chiến lược | @400 | @3.200 |
|---|---|---|
| I1 | 17 | 163 (5 %) |
| I2 | 75 | 675 (21 %) |
| I3 | 35 | 454 |
| I4 | 25 | 344 |
| I5 | 60 | 615 |
| I6 | 50 | 600 |

### B.4 So sánh ghép cặp
Phương pháp:
- Bootstrap hai tầng trong fold (lấy lại seed + video đánh giá), fold là tầng cố định, 2.000 lần lặp, seed 20261130.
- Holm áp riêng cho họ chính và họ thăm dò.
- p = 0 trong bootstrap nghĩa là **p < 0.0005** (độ phân giải 1/2.000).

| So sánh | Δ AUC-mAP [CI 95 %] | p (Holm) | Δ mAP cuối [CI 95 %] | p | Kết luận theo quy tắc đã khoá |
|---|---|---|---|---|---|
| **Q1: I2 so với I1** | **+0.047 [+0.031, +0.060]** | < 0.001 (< 0.001) | +0.025 [+0.003, +0.045] | 0.033 | **supported** |
| **Q2: I6 so với I1** | **+0.031 [+0.013, +0.047]** | 0.001 (0.001) | +0.019 [−0.005, +0.044] | 0.101 | **supported** (không kém hơn: cận dưới −0.005 > −0.010) |
| I3 so với I1 (thăm dò) | +0.030 [+0.013, +0.044] | < 0.001 (< 0.001) | +0.027 [+0.003, +0.050] | 0.026 | Dương, chỉ thăm dò |
| I4 so với I1 (thăm dò) | +0.021 [+0.011, +0.030] | < 0.001 (< 0.001) | +0.022 [+0.007, +0.036] | 0.007 | Dương, chỉ thăm dò |
| I5 so với I1 (thăm dò) | +0.043 [+0.026, +0.056] | < 0.001 (< 0.001) | +0.025 [+0.003, +0.047] | 0.032 | Dương, chỉ thăm dò |
| I5 so với I2 (thăm dò) | −0.004 [−0.013, +0.005] | 0.351 (0.351) | +0.000 [−0.016, +0.016] | 0.949 | Không có bằng chứng khác biệt |
| I6 so với I2 (thăm dò) | **−0.016 [−0.029, −0.004]** | 0.004 (0.008) | −0.006 [−0.022, +0.012] | 0.559 | I6 **kém hơn** I2 ở AUC (thăm dò) |

**Kiểm định phụ** (Wilcoxon trên 40 cặp, **không độc lập**, chỉ tham khảo):
- Q1: p = 1.3e-10 (AUC), 6.4e-4 (mAP cuối).
- Q2: p = 4.3e-7 (AUC), 0.014 (mAP cuối).

Holm chỉ được áp cho AUC-mAP (đại lượng chính). Các p của mAP cuối là p thô.

## C. Độ vững

### C.1 Theo fold: Δ AUC-mAP [CI trong fold]
| Fold | Q1: I2 − I1 | Q2: I6 − I1 | Δ mAP cuối Q1 | Δ mAP cuối Q2 |
|---|---|---|---|---|
| 1 | +0.045 [+0.015, +0.072] | +0.012 [−0.028, +0.046] | +0.005 [−0.039, +0.047] | −0.013 [−0.063, +0.036] |
| 2 | +0.042 [+0.010, +0.072] | +0.020 [−0.011, +0.048] | +0.024 [−0.017, +0.068] | +0.017 [−0.026, +0.060] |
| 3 | +0.052 [+0.028, +0.077] | +0.033 [−0.001, +0.069] | +0.006 [−0.030, +0.046] | +0.007 [−0.029, +0.051] |
| 4 | +0.048 [+0.014, +0.079] | +0.058 [+0.025, +0.087] | +0.064 [+0.014, +0.107] | +0.066 [+0.009, +0.118] |

- **Q1 nhất quán:** cả 4 fold đều dương và CI trong fold đều > 0.
- **Q2 không đồng đều:** chỉ fold 4 có CI > 0.
- **mAP cuối:** ưu thế ở 3.200 khung chủ yếu đến từ **fold 4**. Ở fold 1–3, CI trong fold đều phủ 0.

### C.2 Theo seed (40 đơn vị)
| Chiến lược | AUC-mAP > I1 | mAP cuối > I1 | Theo fold (AUC, /10) | Khoảng Δ AUC |
|---|---|---|---|---|
| I2 | **37/40** | 30/40 | 9 / 9 / 10 / 9 | −0.017 … +0.121 |
| I3 | 35/40 | 27/40 | 8 / 8 / 9 / 10 | −0.026 … +0.100 |
| I4 | 31/40 | 32/40 | 9 / 9 / 7 / 6 | −0.014 … +0.071 |
| I5 | 38/40 | 27/40 | 9 / 9 / 10 / 10 | −0.006 … +0.107 |
| I6 | 33/40 | 25/40 | 7 / 7 / 9 / 10 | −0.084 … +0.143 |

**SD theo seed trong fold** của Δ AUC Q1: 0.029 / 0.034 / 0.023 / 0.037.

### C.3 Loại từng fold (Δ [CI])
| Fold bị bỏ | Q1 AUC | Q2 AUC | Q1 mAP cuối | Q2 mAP cuối |
|---|---|---|---|---|
| 1 | +0.047 [+0.029, +0.063] | +0.037 [+0.018, +0.054] | +0.031 [+0.006, +0.054] | +0.030 [+0.003, +0.057] |
| 2 | +0.049 [+0.030, +0.064] | +0.034 [+0.013, +0.053] | +0.025 [−0.000, +0.049] | +0.020 [−0.008, +0.048] |
| 3 | +0.045 [+0.026, +0.061] | +0.030 [+0.009, +0.047] | +0.031 [+0.004, +0.055] | +0.023 [−0.006, +0.051] |
| 4 | +0.046 [+0.029, +0.062] | +0.021 [+0.001, +0.041] | +0.012 [−0.011, +0.037] | +0.004 [−0.022, +0.030] |

- **AUC của Q1 và Q2 vẫn dương khi bỏ bất kỳ fold nào.**
- Lợi thế ở mAP cuối **không vững**: bỏ fold 4 thì CI của cả Q1 lẫn Q2 phủ 0.
- Q2 khi bỏ fold 4 có cận dưới AUC chỉ +0.001, tức sát ngưỡng.

### C.4 NA và cạn ứng viên
- 0 đánh giá NA, 0 mô hình suy biến, 0 lần cạn ứng viên.
- Không đơn vị nào bị loại; mọi so sánh dùng đủ 40 đơn vị.
- Mọi ràng buộc chọn mẫu đều được tuân thủ: vi phạm khoảng cách, giới hạn tích luỹ và trùng lặp đều bằng 0 ở cả 240 lượt chạy chiến lược.

### C.5 Sai lệch của bootstrap phụ và cách khắc phục
**Sai lệch.**
- Bản khoá (`statistics.secondary[0]`) ghi: "seed-only bootstrap 10000".
- Trong `Run.compare` (`safedrive_v4/n3_07a/analysis.py`), các lần lặp `seed_only` được tính **trong cùng vòng lặp** với bootstrap
  chính, nên dùng chung `n_boot` = 2.000.
- Sai lệch có sẵn trong mã từ trước khi chạy và không có trong file sửa đổi.
- Chỉ phân tích phụ này bị ảnh hưởng. Bootstrap chính, Holm, quyết định Q1 / Q2, Wilcoxon, kết quả theo fold, loại từng fold và
  theo mốc dự báo đều **không** liên quan.

**Phát hiện.** Sai lệch được phát hiện khi đối chiếu báo cáo với bản khoá, sau khi phân tích đã chạy xong.

**Khắc phục.** Chủ dự án chọn phương án (b) ngày 2026-11-29.
- Script riêng `safedrive_v4/evaluation/e9_seed_only_bootstrap.py` nằm **ngoài** package `n3_07a`, nên hash mã của lần chạy không
  đổi.
- Script **chỉ** tính lại bootstrap seed-only, với 10.000 lần lặp.
- Giữ đúng các yếu tố của quy trình gốc:
  - cùng dữ liệu: 40 đơn vị đã xong, đọc qua `analysis.Run` (kiểm tra `complete` và sha của manifest);
  - cùng đại lượng ước lượng, cùng đơn vị lấy mẫu lại (seed trong fold, video cố định);
  - cùng CI phân vị và cùng công thức p;
  - cùng seed `BOOT_SEED` = 20261130 và **cùng dòng số ngẫu nhiên** với `Run.compare`: mỗi lần lặp vẫn rút véc-tơ bội số video
    trước (rút nhưng không dùng), rồi mới rút seed.
- **Không** chạy lại đơn vị nào. **Không** ghi đè `analysis.json`; sha c061b8a5… được kiểm tra trước và sau khi chạy script.
- Kết quả lưu riêng tại `experiments/v4/e9_main/seed_only_bootstrap_10000.json`, sha 8e99f795…. Tệp gồm:
  - hash đầu vào: manifest, `analysis.json`, 80 tệp đơn vị, `analysis.py`, script;
  - CI 10.000 lần;
  - bản sao CI 2.000 lần cũ để đối chiếu.

**Kiểm tra tái lập.**
- 2.000 lần lặp đầu của dòng 10.000 tái tạo **đúng y hệt** CI và p seed-only trong `analysis.json` cũ, ở cả 14 / 14 phép (7 so sánh
  × 2 đại lượng). Script tự dừng nếu không khớp.
- Chạy script hai lần cho tệp JSON giống nhau từng byte.

**Kết quả bootstrap seed-only, 10.000 so với 2.000 lần** (mang tính phụ; quyết định vẫn dựa trên bootstrap hai tầng chính ở §B.4):

| So sánh | Đại lượng | Ước lượng | CI 95 % (10.000) | p (10.000) | CI 95 % (2.000, cũ) |
|---|---|---|---|---|---|
| Q1: I2 − I1 | AUC | +0.0468 | [+0.0377, +0.0559] | < 0.001 | [+0.0381, +0.0557] |
| Q1: I2 − I1 | mAP cuối | +0.0248 | [+0.0146, +0.0349] | < 0.001 | [+0.0146, +0.0345] |
| Q2: I6 − I1 | AUC | +0.0306 | [+0.0210, +0.0396] | < 0.001 | [+0.0211, +0.0390] |
| Q2: I6 − I1 | mAP cuối | +0.0192 | [+0.0104, +0.0286] | < 0.001 | [+0.0104, +0.0283] |
| I3 − I1 | AUC / mAP cuối | +0.0300 / +0.0274 | [+0.0228, +0.0373] / [+0.0187, +0.0366] | < 0.001 / < 0.001 | [+0.0229, +0.0370] / [+0.0184, +0.0366] |
| I4 − I1 | AUC / mAP cuối | +0.0210 / +0.0216 | [+0.0143, +0.0278] / [+0.0141, +0.0294] | < 0.001 / < 0.001 | [+0.0143, +0.0278] / [+0.0137, +0.0288] |
| I5 − I1 | AUC / mAP cuối | +0.0426 / +0.0251 | [+0.0363, +0.0490] / [+0.0174, +0.0332] | < 0.001 / < 0.001 | [+0.0363, +0.0491] / [+0.0173, +0.0332] |
| I5 − I2 | AUC / mAP cuối | −0.0042 / +0.0003 | [−0.0100, +0.0026] / [−0.0055, +0.0064] | 0.205 / 0.924 | [−0.0100, +0.0027] / [−0.0055, +0.0063] |
| I6 − I2 | AUC | −0.0162 | [−0.0224, −0.0102] | < 0.001 | [−0.0226, −0.0100] |
| I6 − I2 | mAP cuối | −0.0055 | **[−0.0111, +0.00002]** | 0.051 | [−0.0111, −0.0003] |

p < 0.001 nghĩa là p bootstrap = 0; độ phân giải là 1/10.000.

**Tác động của việc khắc phục:**
- Các cận thay đổi nhiều nhất 0.0006.
- **Chỉ một kết quả phụ đổi trạng thái:** I6 − I2 ở mAP cuối (họ thăm dò, bootstrap seed-only). CI 2.000 lần nằm hẳn dưới 0; CI
  10.000 lần chạm 0 ([−0.0111, +0.00002], p = 0.051).
  - Báo cáo trước đã lưu ý khả năng này.
  - Kết quả **không** được dùng cho kết luận nào. CI chính hai tầng của so sánh này vốn đã phủ 0 ([−0.022, +0.012]).
- Q1, Q2, Holm, các quyết định và mọi kết luận ở §E **không đổi**.

## D. Hiệu quả

### D.1 Thời gian chạy và tài nguyên
| Hạng mục | Giá trị |
|---|---|
| Runner (40 đơn vị) | **4 giờ 46 phút** (286,4 phút thực). Mỗi đơn vị 340–478 s, trung bình 427 s |
| `prepare` theo fold | 105 s (fold 1, nạp cache lần đầu), 5–6 s các fold sau |
| Phân tích (7 so sánh × 2.000 lần lặp) | 36 phút 22 s |
| RAM tiến trình runner | Cao nhất **0,88 GB**, thường 0,67–0,70 GB |
| CPU | Trung bình khoảng 262 % (≈ 2,6 luồng / 12) |

Số liệu tài nguyên lấy mẫu mỗi 15 s bằng một trình theo dõi chỉ đọc, 1.136 mẫu.

### D.2 Chi phí chọn mẫu (tổng trên 40 đơn vị × 5 vòng)
| Chiến lược | Huấn luyện (s) | Tính bất định (s) | Chọn (s) | Mỗi vòng (bất định + chọn) |
|---|---|---|---|---|
| I1 | 540 | 417 | 14 | 2,2 s |
| I2 | 727 | 493 | 15 | 2,5 s |
| I3 | 667 | 460 | 2.091 | 12,8 s |
| I4 | 651 | 456 | 16 | 2,4 s |
| I5 | 736 | 494 | 2.733 | 16,1 s |
| I6 | 704 | 481 | 2.929 | 17,1 s |

**I2 gần như không tốn thêm** so với ngẫu nhiên. Ngẫu nhiên vẫn phải chấm mô hình để đánh giá, nên có thời gian "tính bất định".
Các chiến lược có đa dạng (k-center) đắt hơn khoảng 6–7 lần mỗi vòng. Mọi con số đều rất nhỏ so với chi phí gán nhãn của con người.

### D.3 Chi phí gán nhãn
**Đo theo số khung.**
- Số khung I2 cần để đạt mAP mà I1 đạt ở 3.200 khung (0.587) là **khoảng 965 khung**, tức ít hơn khoảng 3,3 lần.
- Các chiến lược khác: I5 ≈ 1.202, I3 ≈ 1.691, I6 ≈ 1.884, I4 ≈ 1.981.
- Con số này được nội suy log-tuyến tính trên đường trung bình, chỉ **mang tính thăm dò** và không có CI.

**Không đo được thời gian người.**
- Thời gian người / khung chưa đo được (NOT EVALUATED, cần hướng R với người gán nhãn thật).
- I2 đưa cho người gán nhãn khoảng 4 lần nhiều khung nguy hiểm hơn (21 % so với 5 %). Các khung này có thể khó và lâu hơn để
  gán nhãn, nên tiết kiệm theo số khung **chưa chắc** là tiết kiệm theo thời gian.

## E. Diễn giải khoa học

### Câu 1: U-H có tốt hơn ngẫu nhiên không?
**Có, trong phạm vi mô phỏng này, và có ý nghĩa thống kê theo tiêu chí đã đăng ký.**
- Q1 (I2 so với I1, AUC-mAP): Δ = +0.047, CI 95 % [+0.031, +0.060], p Holm < 0.001, nên **supported**.
- Kết quả vững theo fold (4/4 fold có CI > 0), khi bỏ từng fold, và theo seed (37/40 đơn vị dương).
- Điều này **ngược với E5** ở mức video, nơi chọn theo độ bất định kém hơn ngẫu nhiên. Chọn ở mức khung với ràng buộc khoảng cách
  cho kết quả khác.

### Câu 2: U-H có cải thiện chất lượng mô hình với cùng ngân sách không?
**Có ở ngân sách thấp và trung bình. Ở ngân sách lớn nhất, bằng chứng yếu.**
- **400–800 khung:** I2 hơn I1 khoảng +0.065 đến +0.080 mAP. Đây là mức chênh lớn so với SD giữa các seed (khoảng 0.05–0.06).
- **3.200 khung:** Δ = +0.025, CI [+0.003, +0.045], p thô 0.033.
  - mAP cuối là đại lượng phụ, không thuộc họ Holm.
  - Ưu thế đến chủ yếu từ fold 4; bỏ fold 4 thì CI phủ 0.
  - Vì vậy kết quả ở 3.200 khung chỉ là **xu hướng, chưa vững**.
- **Chưa thấy mức trần.** I2 bão hoà sớm, trong khi I1 vẫn tăng. Với ngân sách lớn hơn 3.200, khoảng cách có thể tiếp tục thu hẹp.
  Điều này không được kiểm tra, vì nằm ngoài protocol.
- **Theo mốc dự báo:** lợi thế lớn nhất ở 0.5 s (+0.061 AUC-AP) và nhỏ nhất ở 1.5 s (+0.030).

### Câu 3: Hiệu quả có tương xứng với chi phí gán nhãn không?
**Theo số khung thì có vẻ có. Theo chi phí thật thì chưa trả lời được.**
- Chi phí tính toán của I2 gần như bằng ngẫu nhiên.
- Theo số khung, I2 đạt chất lượng của 3.200 khung ngẫu nhiên với khoảng 965 khung. Đây là con số thăm dò, không có CI.
- Thời gian gán nhãn thật / khung **chưa được đo**. I2 dồn nhiều khung nguy hiểm, có thể khó gán hơn. Vì vậy câu hỏi chi phí
  **NOT EVALUATED** cho tới khi chạy hướng R.

### Phân loại mức độ bằng chứng
| Loại | Kết quả |
|---|---|
| **Có ý nghĩa thống kê** (tiêu chí đã đăng ký) | Q1: I2 > I1 ở AUC-mAP. Q2: I6 > I1 ở AUC-mAP và không kém hơn ở mAP cuối |
| **Có ý nghĩa thực tiễn** (mô tả; bản khoá **không** đăng ký ngưỡng thực tiễn) | +0.06 đến +0.08 mAP ở 400–800 khung; khoảng 3,3 lần ít khung hơn để đạt mức của random @3.200 (thăm dò) |
| **Chỉ là xu hướng / thăm dò** | Ưu thế mAP cuối của I2, I3, I5, I6 (phụ thuộc fold 4). I3 / I4 / I5 > I1 (họ thăm dò, dù p Holm thăm dò < 0.05). I6 < I2 ở AUC (thăm dò). Ưu thế giảm theo mốc dự báo |
| **Không có bằng chứng** | I5 khác I2: thêm đa dạng **không** giúp thêm. Thêm tín hiệu "hiếm" (I6) không tốt hơn bất định đơn thuần, mà còn kém hơn I2 (thăm dò) |

### Cảnh báo khi diễn giải
1. **Rò rỉ cấu trúc của hướng S.**
   - Tập ứng viên đã loại khung unknown nhờ biết nhãn, nên mật độ khung nguy hiểm trong tập ứng viên cao hơn thực tế.
   - Mọi chiến lược chịu như nhau, nhưng lợi thế "đi tìm khung dương" của I2 có thể **lớn hơn** so với khi gán nhãn thật trên toàn
     bộ khung.
2. **Tập đánh giá cân bằng** (khoảng 50 % cửa sổ dương). mAP **không** phản ánh tần suất sự kiện khi triển khai.
3. **Khoảng tin cậy có điều kiện trên bộ dữ liệu.**
   - Chỉ có 4 fold, chồng lấp tập ứng viên.
   - CI không bao gồm biến thiên khi đổi sang bộ dữ liệu khác.
4. **Một phần lợi ích không riêng của bất định.**
   - I3 (chỉ đa dạng, không dùng mô hình) cũng hơn ngẫu nhiên (+0.030, thăm dò).
   - Lợi ích lớn liên quan tới việc chọn được nhiều khung nguy hiểm hơn (B.3). Đây là quan sát, chưa phải phân tích nhân quả.
5. **Không** suy ra hiệu quả an toàn lái xe ngoài đường. Mô hình E9 là mô hình thí nghiệm, **không** thay thế V3.

## F. Kiểm tra bảo toàn V3 (sau khi chạy)
| Kiểm tra | Kết quả |
|---|---|
| `configs/frozen_v3_hashes.json` | sha256 1d15d1cc…, không đổi |
| `provenance.check` cho `safedrive_v3` và `safedrive_v3_stabilized` | model_ok, features_ok, thresholds_ok = **True** cho cả hai; eligible = True |
| software_sha256 | 2032bf7b… = giá trị V3.4.4 đã ghi trong changelog. Khác giá trị đóng băng ban đầu 3cc98c39… là thay đổi **đã được ghi nhận từ trước**, không do E9 |
| `git diff a898dca -- src pages ui configs app.py` | 0 dòng |
| `src/data/` (bị gitignore do mẫu `data/`) | Tệp sửa lần cuối 2026-11-19, trước E9 |
| Mã `safedrive_v4/n3_07a/` | Không đổi so với HEAD; hash trùng manifest |
| Held-out | Không video held-out nào nằm trong tập đánh giá (40/40 tệp dự đoán) hay trong khung được chọn (240/240 lượt) |
| Rò rỉ | Video đánh giá ∩ khung được chọn = ∅ cho mọi đơn vị. Tập khởi đầu giống nhau giữa 6 chiến lược. Sha tập đánh giá duy nhất trong mỗi fold và khác nhau giữa các fold |

### F.1 Bảo toàn nguyên byte trong git (2026-11-29)
**Vấn đề.** Repo dùng `core.autocrlf=true`, nên git đổi ký tự xuống dòng (CRLF ↔ LF) khi lưu và khi checkout. Kết quả là byte trong
git hoặc trong bản clone khác với byte đã được hash. Bị ảnh hưởng:
- manifest, `analysis.json`, `stage0.json`, file khoá protocol, file sửa đổi;
- hash mã `n3_07a` và hash script bootstrap.

Hậu quả là các kiểm tra toàn vẹn thất bại trên bản clone. Đây là vấn đề có từ trước E9: `stage0.json` đã bị lưu như vậy từ commit
a943f78.

**Khắc phục** (được chủ dự án duyệt):
- Tạo `.gitattributes` với ba quy tắc `-text`: `experiments/v4/**`, `safedrive_v4/n3_07a/*.py`,
  `safedrive_v4/evaluation/e9_seed_only_bootstrap.py`.
- Chuẩn hoá lại (`git add --renormalize`) 45 artifact cũ trong `experiments/v4/` cùng `n3_07a/analysis.py` và `n3_07a/loop.py`.
  Thay đổi **chỉ là ký tự CR**: `git diff --cached --ignore-cr-at-eol` cho 0 dòng. Nội dung tệp trên đĩa không đổi.
- Thêm ngoại lệ `.gitignore` để đưa 40 tệp `*_preds.npz` vào git.

**Kiểm tra trước khi commit:**
- 131 / 131 tệp có quy tắc `-text` hoặc là nhị phân: byte trong git = byte trên đĩa.
- Hash mã trên đĩa = `code_sha256` của manifest (15 / 15).
- `lock_sha256` khớp.

**Kiểm tra bằng clone thử** từ một commit tạm, với hai cấu hình `core.autocrlf=true` (Windows) và `input` (LF):

| Hạng mục | Windows | LF |
|---|---|---|
| 142 tệp trong `experiments/v4/` khớp từng byte với bản gốc | ✔ | ✔ |
| 15 tệp mã `n3_07a` = `code_sha256` của manifest | ✔ | ✔ |
| Sha manifest b27150d3… và 40 / 40 tham chiếu `manifest_sha256` | ✔ | ✔ |
| Sha `stage0.json` = manifest; sha file sửa đổi = manifest; `lock_sha256` = manifest | ✔ | ✔ |
| Hash `analysis.py`, script bootstrap, manifest, `analysis.json` = phần `inputs` của tệp bootstrap phụ | ✔ | ✔ |
| 40 / 40 tệp npz khớp bảng sha256 đã kiểm kê | ✔ | ✔ |
| Chạy lại bootstrap phụ bằng mã và dữ liệu của bản clone cho JSON giống hệt từng byte | ✔ | ✔ |

Commit tạm và ref tạm đã được xoá sau khi kiểm tra.

**Sau khi khắc phục:**
- 41 / 41 test E9 đạt.
- `analysis.json` không đổi (sha c061b8a5…). Q1 / Q2 vẫn `supported`; CI và p Holm không đổi.
- V3 vẫn eligible.
- Không có thay đổi trong `src/ pages/ ui/ configs/ models/ app.py`.
- Tệp nhãn và tệp chia tập: lần sửa cuối là 2026-11-19.

## G. Artifact
- `experiments/v4/e9_main/run_manifest.json`
- `experiments/v4/e9_main/unit_k{1..4}_s{0..9}.json`: 40 tệp.
- `experiments/v4/e9_main/unit_k{1..4}_s{0..9}_preds.npz`: 40 tệp dự đoán trên cửa sổ đánh giá.
  Các tệp này **có trong git**, nhờ ngoại lệ `.gitignore` `!experiments/v4/e9_main/unit_k*_s*_preds.npz`; tổng 4,4 MB. Chúng cần thiết
  để tái lập bootstrap chính và phụ. `units_sha256` trong `seed_only_bootstrap_10000.json` đã bao gồm hash của chúng.
- `experiments/v4/e9_main/analysis.json`: phân tích đã đăng ký, sha c061b8a5…. **Giữ nguyên**, kể cả CI seed-only 2.000 lần cũ.
- `experiments/v4/e9_main/seed_only_bootstrap_10000.json`: bootstrap phụ 10.000 lần (§C.5), sha 8e99f795….
- `safedrive_v4/evaluation/e9_seed_only_bootstrap.py`: script chạy lại bootstrap phụ.
- `experiments/v4/e9_main.log`, `experiments/v4/e9_main_analysis.log`
- Báo cáo này: `docs/SAFEDRIVE_V4_N3_07A_E9_MAIN_RESULTS.md`
