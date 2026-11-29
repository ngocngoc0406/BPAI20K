# SafeDrive V4: Thiết kế lấy mẫu chủ động có ràng buộc đa dạng (DCUS) cho đề tài N3-07A

**Ngày:** 2026-11-29.
**Trạng thái:** **chỉ audit và thiết kế.** Chưa chạy thí nghiệm mới, chưa đổi AI Core, chưa đổi V3.
**Bản máy đọc được (đăng ký trước):** `experiments/v4/hybrid_sampling_design.json`.
**Dựa trên:**
- `SAFEDRIVE_V4_E5_REPORT.md`;
- audit hậu kiểm `experiments/v4/e5_audit.json` (script `safedrive_v4/evaluation/e5_audit.py`; không huấn luyện mô hình nào).

Kết quả sơ bộ của Hybrid trong E5 (+0.022 mAP ở 360 video) **không** được dùng làm bằng chứng. Nó chỉ là lý do để thiết kế thí
nghiệm này.

---

## Phase A: Audit kết quả E5

### A.0 Nguồn và độ tin
- **Nguồn:** 5 seed × 5 chiến lược của lần chạy chính `annotation_e5_declared_20261129_094015`.
- **Tái lập thành phần mẫu:** thành phần tập huấn luyện được tính lại bằng đúng `train_samples` và seed của E5. Số cửa sổ khớp
  E5 ở **225/225** điểm (assert).
- **Lưu ý:** mọi số dưới đây là **mô tả trên tập đánh giá fold 0**. Vì vậy fold 0 không được dùng làm tập đánh giá cho thí nghiệm
  mới (§C.2).

### A.1 Tỉ lệ sự kiện (tỉ lệ video có sự kiện trong tập đã gán nhãn)
| Ngân sách | 40 | 80 | 120 | 160 | 200 | 240 | 280 | 320 | 360 |
|---|---|---|---|---|---|---|---|---|---|
| random | 0.540 | 0.540 | 0.525 | 0.499 | 0.497 | 0.502 | 0.501 | 0.495 | 0.498 |
| uncertainty | 0.540 | 0.568 | 0.595 | 0.606 | 0.629 | 0.640 | 0.639 | 0.638 | 0.637 |
| disagreement | 0.540 | 0.570 | 0.588 | 0.601 | 0.620 | 0.624 | 0.628 | 0.632 | 0.632 |
| rarity | 0.540 | 0.573 | 0.545 | 0.515 | 0.522 | 0.528 | 0.545 | 0.551 | 0.561 |
| hybrid | 0.540 | 0.595 | 0.598 | 0.605 | 0.608 | 0.617 | 0.624 | 0.622 | 0.620 |

Tập ứng viên có đúng 0.500 video có sự kiện (510/1.020).

### A.2 Độ phủ cửa sổ bình thường (tỉ lệ cửa sổ âm trong tập huấn luyện)
Mỗi video bình thường cho 80 cửa sổ âm dày đặc (2 lần rút × 40). Mỗi video có sự kiện cho khoảng 16 cửa sổ dương. Nhãn L7 tắt
hard negative (`hard_negative_margin_s = null`), nên **video có sự kiện không đóng góp cửa sổ âm nào**.

| Ngân sách | 40 | 120 | 200 | 280 | 360 | Cửa sổ âm ở 360 (TB) |
|---|---|---|---|---|---|---|
| random | 0.806 | 0.818 | 0.835 | 0.832 | 0.834 | 14.464 |
| uncertainty | 0.806 | 0.770 | 0.746 | 0.737 | 0.740 | 10.464 (−28 %) |
| rarity | 0.806 | 0.806 | 0.821 | 0.807 | 0.797 | 12.656 |
| hybrid | 0.806 | 0.769 | 0.763 | 0.750 | 0.754 | 10.944 (−24 %) |

### A.3 Độ đa dạng cảnh (entropy Shannon của tổ hợp ánh sáng × thời tiết × bối cảnh; tập ứng viên: 2.363, 37 tổ hợp)
| Ngân sách | 40 | 120 | 200 | 280 | 360 | Số tổ hợp ở 360 |
|---|---|---|---|---|---|---|
| random | 1.997 | 2.249 | 2.327 | 2.334 | 2.337 | 28.4 |
| uncertainty | 1.997 | 2.067 | 2.079 | 2.066 | 2.055 | 25.2 |
| rarity | 1.997 | 2.701 | 2.685 | 2.729 | 2.715 | 33.2 |
| hybrid | 1.997 | 2.651 | 2.641 | 2.582 | 2.546 | 30.2 |

### A.4 Độ phủ ban đêm
Số video `Dark` đã gán nhãn. Tập ứng viên có 2.84 % video Dark, tức khoảng 10.2 trên 360.

| Ngân sách | 40 | 120 | 200 | 280 | 360 |
|---|---|---|---|---|---|
| random | 2.0 | 4.4 | 7.2 | 9.6 | 11.0 |
| uncertainty | 2.0 | 2.6 | 3.2 | 4.4 | **4.4** |
| rarity | 2.0 | 5.8 | 8.8 | 10.8 | 13.8 |
| hybrid | 2.0 | 5.2 | 6.6 | 7.2 | 7.4 |

Ngược lại, uncertainty chọn **nhiều video mưa** hơn: 33.8 so với 18.8 của random (tập ứng viên có 5.5 %).

### A.5 Đường học (mAP trung bình qua 5 seed)
| Ngân sách | 40 | 80 | 120 | 160 | 200 | 240 | 280 | 320 | 360 |
|---|---|---|---|---|---|---|---|---|---|
| random | 0.459 | 0.468 | 0.500 | 0.510 | 0.544 | 0.536 | 0.548 | 0.549 | 0.556 |
| uncertainty | 0.459 | 0.448 | 0.468 | 0.508 | 0.503 | 0.491 | 0.495 | 0.509 | 0.528 |
| disagreement | 0.459 | 0.437 | 0.490 | 0.487 | 0.493 | 0.507 | 0.520 | 0.519 | 0.526 |
| rarity | 0.459 | 0.483 | 0.497 | 0.517 | 0.532 | 0.518 | 0.534 | 0.555 | 0.561 |
| hybrid | 0.459 | 0.478 | 0.487 | 0.494 | 0.501 | 0.527 | 0.560 | 0.559 | 0.578 |

Hybrid chỉ vượt random từ 280 video trở đi. Ở 120–200 video nó thấp hơn random, nên AUC-mAP của nó không tốt hơn.

### A.6 Hành vi khởi đầu lạnh (mAP ở 80 trừ mAP ở 40)
| | Trung bình | Số seed bị giảm |
|---|---|---|
| random | +0.009 | **3/5** |
| uncertainty | −0.012 | 2/5 |
| disagreement | −0.022 | 4/5 |
| rarity | +0.024 | 1/5 |
| hybrid | +0.019 | 1/5 |

Random cũng giảm ở 3/5 seed, nên dao động ở 80 video chủ yếu là **nhiễu**. Báo cáo E5 (§8, ý 3) nói "khởi đầu lạnh" là nguyên
nhân; **bằng chứng cho ý đó là yếu**. Ở ngân sách nhỏ, các chiến lược có thành phần độ hiếm (rarity, hybrid) tăng nhanh hơn, nhưng
mới chỉ là quan sát.

### A.7 Liên hệ giữa thành phần tập và kết quả (25 lần chạy, Spearman; mô tả, có biến gây nhiễu)
| Biến (ở 360 / trung bình đường học) | ρ với mAP cuối | ρ với AUC-mAP |
|---|---|---|
| Tỉ lệ sự kiện | −0.42 / −0.31 | −0.63 / −0.62 |
| Tỉ lệ cửa sổ âm | +0.42 / +0.34 | +0.63 / +0.63 |
| Entropy tổ hợp điều kiện | **+0.69 / +0.72** | +0.70 / +0.70 |
| Số video Dark | +0.55 | +0.69 |

Các lần chạy của cùng một chiến lược không độc lập, và chiến lược là biến gây nhiễu. Bảng này **không** chứng minh quan hệ nhân quả.

### A.8 Phân loại kết luận
| Loại | Nội dung |
|---|---|
| **Quan sát** (có số liệu) | Uncertainty / disagreement chọn 63–64 % video có sự kiện, ít đa dạng, ít video ban đêm, nhiều video mưa, và có AUC-mAP thấp hơn random ở 5/5 seed. Hybrid có tỉ lệ sự kiện ≈ uncertainty (0.62) nhưng đa dạng hơn (entropy 2.55 so với 2.06) và mAP cuối 0.578 so với 0.528. Rarity đa dạng nhất (2.72) nhưng chỉ ngang random |
| **Giả thuyết hậu kiểm** (sinh ra sau khi xem kết quả, cần kiểm định) | H-a: thiếu đa dạng cảnh làm hại mô hình. H-b: lệch tỉ lệ sự kiện / thiếu cửa sổ âm làm hại mô hình. H-c: uncertainty có ích khi đi cùng đa dạng (hybrid), và chủ yếu ở ngân sách lớn. H-d: ở ngân sách nhỏ, đa dạng tốt hơn bất định |
| **Tuyên bố nhân quả chưa kiểm chứng** | "Uncertainty kém vì lệch tỉ lệ sự kiện". **Bị làm yếu** vì hybrid có cùng tỉ lệ sự kiện nhưng kết quả tốt hơn. "Kém vì khởi đầu lạnh". **Yếu** (A.6). "Hybrid tốt hơn random". **Chưa có bằng chứng** (CI chứa 0, AUC không tốt hơn, là so sánh phụ) |

### A.9 Các nguồn sai lệch có thể có
1. **Một tập đánh giá duy nhất** (fold 0, 256 video), và mọi giả thuyết ở trên được sinh ra từ chính tập đó. Đây là rủi ro tối ưu
   thích nghi; cần dùng fold khác cho thí nghiệm mới.
2. **Lỗi rút mẫu** (2 lần rút trùng nhau). Ảnh hưởng đều mọi chiến lược; lần chạy độ nhạy cho cùng kết luận.
3. **Biến gây nhiễu kích thước tập.** Chọn video có sự kiện vừa đổi tỉ lệ lớp, vừa **giảm tổng số cửa sổ** (18 %), nên không tách
   được hai hiệu ứng.
4. **So sánh bội.** Có 4 chiến lược so với random, chưa hiệu chỉnh.
5. **Ít seed** (5). p hoán vị dấu nhỏ nhất là 0.0625.
6. **Mô hình nghiên cứu 3 thành viên**, không phải v3 5 thành viên.
7. **Oracle là nhãn clip**: giả định chi phí mỗi video bằng nhau và nhãn không nhiễu.
8. **Siêu dữ liệu điều kiện của Nexar** có thể nhiễu (có giá trị `nan`), và cùng được dùng làm đặc trưng chọn mẫu lẫn thước đo đa
   dạng. Đây là vòng lặp; thí nghiệm mới phải có thước đo đa dạng độc lập với đặc trưng chọn mẫu (§C.4).
9. **Tập khởi đầu** có tỉ lệ sự kiện 0.54, không phải 0.50.

---

## Phase B: Phương pháp

### B.1 Đơn vị chọn mẫu và ngân sách
- **Thí nghiệm chính E7: đơn vị là video** (giống E5), để so sánh công bằng với E5. Ngân sách: khởi đầu 40, lô 40, tới 360.
- **Đơn vị đoạn 1 s: tách thành thí nghiệm riêng E8**, không so với E5 (§C.6).

### B.2 Tín hiệu (đều không dùng nhãn của tập chưa gán nhãn)
| Ký hiệu | Định nghĩa | Ghi chú |
|---|---|---|
| U(v) | Trung bình 10 entropy cửa sổ cao nhất của ensemble hiện tại, chấm điểm cứ 1 s (như E5) | Mô hình chỉ huấn luyện trên tập đã gán nhãn |
| q(v) | Xu hướng có sự kiện = max theo cửa sổ của p trung bình ensemble | Ước lượng không dùng nhãn |
| z(v) | Embedding video: trung bình và bách phân vị 90 của 528 đặc trưng cửa sổ v3 (1 s stride), chuẩn hoá theo tập ứng viên, PCA xuống 32 chiều (fit **chỉ trên đặc trưng của tập ứng viên**, không nhãn) | Không dùng siêu dữ liệu, để thước đo đa dạng siêu dữ liệu (§C.4) là thước đo độc lập |
| D(v \| S) | min ‖z(v) − z(u)‖ với u ∈ tập đã gán nhãn ∪ lô hiện tại | k-center greedy (Sener & Savarese 2018) |
| R(v) | Độ hiếm như E5: nghịch đảo tần suất tổ hợp ánh sáng × thời tiết × bối cảnh, cộng tần suất luật R01 / R04 / R05 | Dùng siêu dữ liệu |
| rk(·) | Hạng phần trăm trong các ứng viên còn lại (0..1) | Đưa các thang về cùng đơn vị |

### B.3 DCUS: Diversity-Constrained Uncertainty Sampling (phương pháp đề xuất)
Lô B = 40 được chọn **tham lam từng phần tử**. Với mỗi vị trí trong lô:

```
score(v) = w_U · rk(U(v)) + w_D · rk(D(v | L ∪ S)) + w_R · rk(R(v))
chọn v* = argmax score(v) với ràng buộc cân bằng:
  hạn mức: ⌈B/2⌉ vị trí cho ứng viên có q(v) ≥ median_q, ⌊B/2⌋ cho q(v) < median_q
  (median_q tính trên ứng viên còn lại ở đầu vòng; không dùng nhãn và không giả định tỉ lệ lớp của tập)
cập nhật S ← S ∪ {v*}; tính lại D cho các ứng viên còn lại
```

- **Trọng số cố định trước:** w_U = w_D = w_R = 1/3. Không tinh chỉnh; lưới độ nhạy chỉ để báo cáo (§C.5).
- **Khởi đầu lạnh:**
  - khi |L| < 120 (2 vòng chọn đầu), w_U = 0 và w_D = w_R = 1/2;
  - sau đó dùng đủ 3 thành phần.
- **Lý do của quy tắc khởi đầu lạnh:** dựa trên tài liệu về chế độ ngân sách thấp (Hacohen và cộng sự 2022†), **không** dựa trên
  việc tối ưu trên E5. Audit A.6 cho thấy bằng chứng khởi đầu lạnh trong E5 là yếu; vì vậy quy tắc này được kiểm tra bằng
  ablation, không được mặc định là có ích.
- **Hoà điểm:** phá bằng nhiễu 1e-9 có seed (như E5).

### B.4 Các baseline (≥ 5) và ablation
| ID | Chiến lược | Định nghĩa |
|---|---|---|
| S1 | Random | Như E5 |
| S2 | Uncertainty-only | Top-B theo U (như E5) |
| S3 | Diversity-only | k-center greedy trên z (D), không ràng buộc |
| S4 | Class-balanced | Ngẫu nhiên trong hai tầng q ≥ / < median_q, mỗi tầng B/2 |
| S5 | Hybrid-E5 | Hạng trung bình của U và R, top-B (đúng định nghĩa E5; dùng để tái kiểm tra dấu hiệu E5 trên fold mới) |
| S6 | **DCUS** | §B.3 |
| A1 | DCUS − U | w_U = 0 suốt |
| A2 | DCUS − D | w_D = 0 (trọng số còn lại chia đều) |
| A3 | DCUS − R | w_R = 0 |
| A4 | DCUS − cân bằng | Bỏ hạn mức q |
| A5 | DCUS − khởi đầu lạnh | Dùng w_U = 1/3 ngay từ đầu |

### B.5 Không thiết kế để vừa với E5
- **Chọn công thức trước.** Công thức được chọn trước, từ các họ phương pháp đã có (k-center, cân bằng tầng, BADGE /
  Cluster-Margin là kết hợp bất định–đa dạng). Trọng số cố định bằng nhau.
- **Tập đánh giá mới.** Fold 0 (tập đánh giá của E5) bị loại khỏi vai trò tập đánh giá.
- **Không thay sau khi chạy.** Kết quả trên fold mới sẽ được báo cáo dù tốt hay xấu, không thay công thức sau khi chạy.

---

## Phase C: Thiết kế thí nghiệm E7 (đăng ký trước)

### C.1 Câu hỏi và giả thuyết chính
- **P1:** AUC-mAP(DCUS) > AUC-mAP(Random).
- **P2:** AUC-mAP(DCUS) > AUC-mAP(Uncertainty-only).

Mọi so sánh khác là **thăm dò**.

### C.2 Dữ liệu và chia tập
- **Chỉ dev** (1.276 video). Held-out (224) không được đọc.
- **Tập đánh giá xoay vòng:** fold 1, 2, 3, 4. Với fold đánh giá k, tập ứng viên là 4 fold còn lại, kể cả fold 0.
- **Fold 0 không bao giờ là tập đánh giá** vì nó đã sinh ra các giả thuyết ở Phase A.
- **Cửa sổ đánh giá:** `oof_ev[k]` theo giao thức v3, giống E5.

### C.3 Quy trình (giống nhau cho mọi chiến lược)
- **Seed:** 10 seed × 4 fold = **40 đơn vị ghép cặp**.
- **Tập khởi đầu 40 video:** ngẫu nhiên, **giống nhau cho mọi chiến lược** trong cùng (fold, seed).
- **Huấn luyện:**
  - rút mẫu đúng công thức v3: 3 lần rút từ một bộ sinh dùng chung (sửa lỗi của E5);
  - LightGBM 3 thành viên, tham số v3, nhãn L7.
- **Seed của các bước:**

  | Bước | Seed |
  |---|---|
  | Tập khởi đầu | 7000 + 100·k + s |
  | Chọn mẫu | 8000 + 100·k + s |
  | Rút mẫu | 9000 + 100·k + s |
  | Mô hình | 300 + s |

  Các seed này khác với seed của E5.
- **Ngân sách:** 40 → 360, lô 40, tức 9 điểm đo.

### C.4 Chỉ số
- **Chính:** AUC-mAP, tức diện tích dưới đường mAP theo ngân sách, chuẩn hoá theo độ dài khoảng.
- **Phụ:** mAP ở 360.
- **Mô tả:**
  - tỉ lệ sự kiện;
  - tỉ lệ cửa sổ âm;
  - entropy tổ hợp điều kiện (siêu dữ liệu: **độc lập với z**);
  - số video Dark / Rain;
  - thời gian chọn mẫu.

### C.5 Thống kê
- **Đơn vị:** cặp (fold, seed), n = 40, đều ghép cặp với cùng tập khởi đầu.
- **Ước lượng:**
  - trung bình ± SD theo chiến lược;
  - Δ ghép cặp;
  - CI 95 % bằng bootstrap phân cụm: lấy mẫu lại seed trong từng fold, 10.000 lần;
  - kiểm định dấu hạng Wilcoxon.
- **Bội số so sánh:** Holm trên {P1, P2}. Ablation A1–A5 và S3–S5 là thăm dò; hiệu chỉnh Holm riêng trong nhóm ablation.
- **Hiệu ứng nhỏ nhất đáng quan tâm:** ΔAUC = 0.010.
  - SD của ΔAUC trong E5 là 0.010 với uncertainty và 0.021 với hybrid.
  - Với n = 40, SE ≈ 0.021/√40 ≈ 0.0033, nên hiệu ứng phát hiện được ở độ mạnh 80 % là khoảng 0.009.
  - Đây là ước lượng gần đúng, vì các cặp cùng fold không hoàn toàn độc lập.
- **Độ nhạy của trọng số** (chỉ báo cáo, không chọn):
  - (w_U, w_D, w_R) ∈ {(½, ¼, ¼), (¼, ½, ¼), (¼, ¼, ½)};
  - chạy trên 2 fold × 10 seed.

### C.6 E8: đơn vị đoạn 1 s (thí nghiệm riêng, chưa chạy)
- **Nhãn có tồn tại không:** đã kiểm tra ngày 2026-11-29.
  - Cả 638 video dev có sự kiện đều có `time_of_event` và `time_of_alert` (khoảng cách trung vị 1.42 s, IQR 0.98–2.10).
  - Video bình thường có mọi đoạn đều âm.
  - **Nhưng:** các đoạn trong video có sự kiện, nằm ngoài khoảng 0.3–2.0 s trước sự kiện, **chưa được xác nhận là bình thường**.
    L7 cũng không dùng chúng làm mẫu âm.
- **Quy tắc oracle của E8:**
  - đoạn kết thúc 0.3–2.0 s trước sự kiện → dương;
  - đoạn trong video bình thường → âm;
  - đoạn khác trong video có sự kiện → **"không xác định"**, không được chọn, không bị tính như âm.
- **Chi phí khác E5.** Một đoạn cần xem bối cảnh (giả định 5 s video mỗi đoạn), còn một video là 40 s. Ngân sách của E8 tính bằng
  **giây video phải xem**. Huấn luyện chỉ dùng các đoạn đã chọn, không có 40 mẫu âm dày đặc mỗi video, nên giao thức huấn luyện
  khác.
- **Không so sánh** E8 với E5 / E7. Chỉ so sánh các chiến lược trong nội bộ E8.

### C.7 Tiêu chí thành công / thất bại (đăng ký trước)
| Kết luận | Điều kiện |
|---|---|
| **Thành công** | P1 và P2 đều có cận dưới CI 95 % của ΔAUC > 0 sau Holm, **và** ΔmAP cuối so với Random không kém hơn (cận dưới CI > −0.010) |
| **Thành công một phần** | Chỉ P1 hoặc chỉ P2 đạt |
| **Không có bằng chứng** | CI chứa 0. Báo cáo là "DCUS không được chứng minh tốt hơn" |
| **Có hại** | Cận trên CI của ΔAUC so với Random < 0 |
| **Thành phần có ích** | Bỏ thành phần đó làm ΔAUC < 0 với CI loại 0 (sau Holm trong nhóm ablation) |

### C.8 Ước lượng tài nguyên
| Hạng mục | Số lần chạy | Thời gian ước tính (CPU i5-11400H, 4 luồng) |
|---|---|---|
| E7 chính: 6 chiến lược × 10 seed × 4 fold | 240 | ≈ 8 h (≈ 120 s mỗi lần, ngoại suy từ E5: random 80 s, uncertainty 112 s) |
| Ablation: 5 × 10 seed × 2 fold | 100 | ≈ 3.3 h |
| Độ nhạy trọng số: 3 × 10 × 2 | 60 | ≈ 2 h |
| Embedding z (một lần mỗi fold) | 4 | < 10 phút |
| **Tổng** | 404 | **≈ 13–14 h CPU**; ổ đĩa < 20 MB; GPU không cần |

---

## Phase D: Kiểm chứng với người gán nhãn thật
Xem `SAFEDRIVE_V4_ANNOTATION_HUMAN_VALIDATION_PROTOCOL.md`.

## Phase E: Bảo toàn
- Thiết kế này không đổi:
  - V3: LightGBM ×5, trọng số, đặc trưng, ngưỡng, hiệu chỉnh, `frozen_v3_hashes.json`;
  - tập held-out;
  - các tệp kết quả của E5.
- Phần mới duy nhất trong giai đoạn này là script audit chỉ đọc `e5_audit.py`, cùng kết quả của nó.

---

## Báo cáo cuối giai đoạn
| Mục | Nội dung |
|---|---|
| **Đóng góp nghiên cứu dự kiến** | Một nghiên cứu thực nghiệm **đăng ký trước**, nhiều fold và nhiều seed, về lấy mẫu chủ động cho **dự báo va chạm từ dashcam ở ngân sách thấp**. Trọng tâm là cơ chế riêng của bài toán: chọn theo video với giao thức mẫu âm dày đặc làm tỉ lệ lớp và kích thước tập huấn luyện thay đổi cùng nhau. Kèm ablation cho từng thành phần và báo cáo cả kết quả âm. **Không phải** một thuật toán mới |
| **Khác biệt so với Active Learning hiện có** | DCUS thuộc họ đã có (BADGE, Cluster-Margin, core-set, TypiClust; tầng theo xu hướng lớp). Khác biệt nằm ở **bối cảnh và giao thức**: dự báo va chạm theo cửa sổ thời gian, đơn vị video với nhãn dày đặc suy ra từ mốc thời gian, siêu dữ liệu điều kiện làm thước đo độc lập, đánh giá theo giao thức Nexar. Xem `SAFEDRIVE_V4_N3_07A_RESEARCH_GAP.md` |
| **Công thức** | §B.3: score = ⅓·rk(U) + ⅓·rk(D) + ⅓·rk(R), chọn tham lam, hạn mức 50/50 theo median của q, w_U = 0 khi \|L\| < 120 |
| **Baseline** | Random, Uncertainty-only, Diversity-only (k-center), Class-balanced (tầng theo q), Hybrid-E5, kèm 5 ablation |
| **Rủi ro thực nghiệm** | (1) Hiệu ứng thật có thể < 0.01, khi đó kết quả là "không có bằng chứng". (2) Biến gây nhiễu kích thước tập vẫn còn: ràng buộc cân bằng cũng đổi số cửa sổ âm. Đề xuất báo cáo kèm mô hình có trọng số lớp như phân tích phụ. (3) Embedding z có thể không phản ánh đa dạng có ích. (4) 4 fold dùng chung tập ứng viên, nên các cặp không độc lập hoàn toàn. (5) Kết quả mô phỏng với nhãn clip có thể không chuyển sang gán nhãn thật |
| **Tiêu chí thành công / thất bại** | §C.7 |
| **Tài nguyên** | ≈ 13–14 h CPU cho E7 + ablation + độ nhạy (§C.8). Phase D: ≈ 30–35 giờ người (ước tính, sẽ đo lại) |
