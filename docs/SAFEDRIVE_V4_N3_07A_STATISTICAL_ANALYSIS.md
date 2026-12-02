# SafeDrive V4: N3-07A (E9): B4: Phân tích thống kê

**Ngày:** 2026-11-29.
**Mã:** `safedrive_v4/n3_07a/analysis.py`.

## 1. Đại lượng ước lượng
**Đơn vị ghép cặp** là (fold đánh giá k, seed s). Hiệu của đơn vị là d(k, s) = giá trị của chiến lược A − giá trị của chiến lược B,
cho hai đại lượng:
- **AUC-mAP:** hình thang theo log₂(ngân sách), chuẩn hoá theo khoảng log₂;
- **mAP cuối:** ở ngân sách lớn nhất.

**Ước lượng:** Δ = trung bình theo fold của (trung bình theo seed của d), có điều kiện trên bộ dữ liệu.

**Họ so sánh:**

| Họ | So sánh |
|---|---|
| Chính | Q1: I2 so với I1; Q2: I6 so với I1 |
| Thăm dò | I3 / I4 / I5 so với I1; I5 / I6 so với I2 |

## 2. Phụ thuộc và cấu trúc bootstrap
| Nguồn phụ thuộc | Cách xử lý |
|---|---|
| Các seed trong cùng fold dùng chung tập ứng viên và tập đánh giá | Tầng thứ nhất lấy mẫu lại **seed** trong fold; tầng thứ hai lấy mẫu lại **video đánh giá** trong fold. Mỗi lần lặp dùng **một** véc-tơ bội số video, áp cho mọi seed và mọi chiến lược, nên phần tương quan do tập đánh giá chung được giữ nguyên |
| Các fold dùng chung video của tập ứng viên | Fold là **tầng cố định**, không bị lấy mẫu lại, không bị coi là bản lặp. Có điều kiện trên bộ dữ liệu, các ước lượng theo fold độc lập với nhau (video đánh giá rời nhau, khoá seed khác nhau), nên lấy mẫu phân tầng là hợp lệ cho đại lượng ước lượng có điều kiện này |
| 40 cặp không độc lập | **Không** giả định độc lập cho suy luận chính. Wilcoxon trên 40 cặp chỉ là phụ, có ghi chú |

**Giới hạn được nêu rõ.** CI không bao gồm biến thiên khi đổi sang bộ dữ liệu hoặc tập ứng viên khác. Với chỉ 4 fold chồng lấp,
không có cách nào ước lượng biến thiên đó một cách đáng tin. Vì vậy cấu trúc hiện tại **phù hợp** với đại lượng ước lượng đã khoá,
và không cần dừng.

**Cách tính:**
- mAP trên các lần lấy mẫu lại được tính lại từ dự đoán đã lưu, bằng **weighted AP**. Đã kiểm thử bằng `average_precision_score`
  với trọng số, bằng AP trên dữ liệu nhân bản, và bằng `nexar_map`.
- 2.000 lần lặp, seed 20261130. CI phân vị 95 %.
- p = min(1, 2 · min(P*(Δ ≤ 0), P*(Δ ≥ 0))).

## 3. Kết quả được báo cáo cho mỗi so sánh
- Ước lượng, CI 95 %, p thô, **p hiệu chỉnh Holm** (họ chính {Q1, Q2}; họ thăm dò riêng).
- **Theo từng fold:** ước lượng, CI bootstrap trong fold, SD theo seed.
- **Loại từng fold:** ước lượng và CI khi bỏ lần lượt mỗi fold.
- **Theo từng mốc** 0.5 / 1.0 / 1.5 s: AUC-AP.
- **Phụ:** bootstrap chỉ theo seed (video cố định); Wilcoxon (ghi chú phụ thuộc).
- **Đơn vị bị loại:** NA (A4) và cạn ứng viên (A5), có liệt kê.

**Quyết định (bản khoá §6):**
- **Q1 "supported"** khi p Holm < 0.05 và cận dưới CI > 0.
- **Q2** cần thêm điều kiện không kém hơn ở mAP cuối (cận dưới CI > −0.010).
- **"harm"** khi cận trên CI < 0.
- Còn lại là **"no evidence"**.

## 4. Đường học và chi phí
- **Đường học:** mAP trung bình ± SD theo ngân sách, cho từng chiến lược, từng fold và từng mốc dự báo.
- **Số khung dương trong tập huấn luyện** theo ngân sách: hiệu quả khai thác ca khó (Q4).
- **Chi phí so với chất lượng:** số khung (nội suy log-tuyến tính trên đường trung bình) mà mỗi chiến lược cần để đạt mAP trung bình
  của random ở ngân sách lớn nhất. Mang tính thăm dò.
- Chi phí người tính theo khung. Thời gian thật mỗi khung chỉ đo được ở hướng R.

## 5. Kiểm chứng bằng dữ liệu giả lập (kết quả biết trước)
| Kịch bản | Kỳ vọng | Kết quả |
|---|---|---|
| I2 có tín hiệu mạnh hơn I1 (hiệu ứng thật) | Δ > 0, CI > 0, p < 0.01, "supported" | Đạt |
| I6 có dự đoán giống hệt I1 | Δ = 0, CI = [0, 0], p = 1, "no evidence" | Đạt |
| Giả thuyết rỗng (cùng phân phối, nhiễu độc lập), 10 bộ dữ liệu | CI phủ 0 ở ≥ 8/10 | Đạt |
| Holm | p = (0.01, 0.04) → (0.02, 0.04); p = (0.03, 0.04) → (0.06, 0.06); cận ở 1 | Đạt |
| Tái lập | Cùng seed cho cùng CI | Đạt |
| NA và cạn ứng viên | Đơn vị NA bị loại và liệt kê; mốc bị cạn bị bỏ với mọi chiến lược; mAP cuối = NA | Đạt |
| Weighted AP | Bằng sklearn (có hoà, có trọng số) và bằng `nexar_map` | Đạt (sai số < 1e-12) |

Test: `tests/test_n3_07a_b1_b4.py`.

## 6. Chi phí tính toán dự kiến
Mỗi so sánh: 2.000 lần lặp × 40 đơn vị × 2 chiến lược × 6 mốc × 3 AP có trọng số, tức khoảng 2–3 phút. Toàn bộ 7 so sánh khoảng
20 phút.
