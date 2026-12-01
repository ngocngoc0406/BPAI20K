# SafeDrive AI V4: Độ bất định

**Bốn đại lượng được giữ riêng biệt và không bao giờ gộp thành "rủi ro":**
- nguy cơ va chạm;
- bất định của mô hình;
- độ tin cậy của nhận thức;
- chất lượng đầu vào.

## 1. Các đại lượng
| Đại lượng | Cách tính | Dùng cho |
|---|---|---|
| Nguy cơ va chạm p | Trung bình đã hiệu chỉnh của 5 thành viên LightGBM v3 (mô hình đóng băng) | Ngưỡng cảnh báo |
| Bất định mô hình | Mutual information + entropy của ensemble | INSUFFICIENT_EVIDENCE / HIGH thận trọng (ngưỡng tuỳ chọn) |
| Độ tin cậy nhận thức | Opinion subjective logic "quan sát về người tham gia giao thông trên đường đi là đúng" (§2) | **Chỉ hiển thị và phân tích**, không phải cổng quyết định (audit C1: AUROC phát hiện lỗi 0.52, ngưỡng 0.45 chưa kiểm chứng). Cờ `perception_reliability_below_display_threshold` khi < 0.45 |
| Bằng chứng rủi ro KG | Opinion subjective logic theo thời gian của các phát hiện rủi ro (§3) | Giải thích, loại sự kiện, cổng bằng chứng tuỳ chọn (H4-P1) |
| Chất lượng đầu vào | `InputQualityMonitor`: đứng hình, đen, cháy sáng, đóng băng, mờ (ngưỡng kỹ thuật cố định) | DEGRADED_INPUT |
| Bách phân vị OOD | Khoảng cách Mahalanobis bền vững (đường chéo) của đặc trưng cửa sổ tới các cửa sổ dev (`OODScorer`) | **Chưa nối vào quyết định** (pipeline truyền `ood=None`). **Không đạt kiểm chứng trên dev** (audit H1, `experiments/v4/ai_core_benchmark/h1_ood_dev.json`): AUROC phát hiện lỗi mô hình 0.53, Brier của P(lỗi) không tốt hơn tỉ lệ cơ sở, ngưỡng 0.99 và các ngưỡng cross-fit gắn cờ không khác ngẫu nhiên; ensemble entropy đạt 0.71. Thiết kế ban đầu (≥ 0.99 → INSUFFICIENT_EVIDENCE) **không được dùng**. Kết quả chỉ áp dụng cho bộ chấm hiện tại trên tập dev Nexar, không chứng minh mọi phương pháp OOD đều vô dụng (chưa kiểm tra lệch phân phối thật, ví dụ camera khác) |

**Lưu ý (AI core audit, C1).** Độ tin cậy subjective logic hầu như không phân biệt được (AUROC 0.52). Xem
`SAFEDRIVE_V4_AI_CORE_AUDIT.md`.

## 2. Knowledge graph có xét bất định: subjective logic
Tài liệu tham khảo: Jøsang, *Subjective Logic* (Springer, 2016).

**Opinion nhị thức.** Một opinion là w = (b, d, u, a) với b + d + u = 1. Nó tương đương với phân phối Beta có r bằng chứng ủng
hộ, s bằng chứng phản đối và trọng số tiên nghiệm W = 2:
- b = r / (r + s + 2), d = s / (r + s + 2), u = 2 / (r + s + 2);
- xác suất kỳ vọng E = b + a·u.

**Vì sao không nhân các độ tin cậy với nhau.**
- Tích các độ tin cậy chỉ là xác suất khi các xác suất độc lập.
- Nó không phân biệt được "khó xảy ra" (d cao) với "không có bằng chứng" (u cao).
- Nó không tích luỹ các quan sát lặp lại.

**Opinion đến từ đâu:**
- **Opinion của cạnh.**
  - Với mỗi bộ (nguồn, đích, quan hệ), lấy 10 bước gần nhất của điều kiện (đúng / không đúng).
  - Mỗi bước được gán trọng số theo độ tin cậy của các quan sát liên quan, và suy giảm 0.9 mỗi bước.
  - Một quan sát không đáng tin được coi một phần là bằng chứng *bị thiếu*, nên nó làm tăng u chứ không làm tăng d.
  - Tỉ lệ cơ sở a = 0.1 (tiên nghiệm rằng quan hệ đúng; cố định, không tinh chỉnh).
- **Opinion độ tin cậy của nút.**
  - Độ tin cậy của detector trong 10 bước gần nhất được dùng làm bằng chứng cho "phát hiện này đúng": conf là bằng chứng ủng
    hộ, 1 − conf là bằng chứng phản đối.
  - Bị chiết khấu khi chuyển động không ổn định (1 / (1 + 5·σ_speed)), và chiết khấu 0.7 khi bị che một phần hoặc bị cắt.

## 3. Suy luận với opinion (`reasoning/uncertain_engine.py`)
- **Phát hiện.** finding = discount(discount(edge ∧ node_reliability, m_exceptions), trust(rule)).
  - ∧ là phép hội nhị thức, với E[x ∧ y] = E[x]·E[y] (đã kiểm chứng tới 3e-16).
  - Các ngoại lệ (xe mình rẽ, bị che, đối tượng ở xa) và độ tin cậy cơ sở của luật được áp dụng dưới dạng **chiết khấu tin
    cậy**: bằng chứng kém thông tin hơn, và bất định tăng lên.
- **Opinion rủi ro theo bước.**
  - Với mỗi người tham gia giao thông, giữ lại phát hiện mạnh nhất. Các luật về cùng một đối tượng dùng chung bằng chứng, nên
    không được hợp nhất.
  - Giữa các đối tượng khác nhau dùng hợp nhất tích luỹ, vì bằng chứng độc lập thì cộng dồn.
- **Opinion rủi ro theo thời gian.** R_t = R_step ⊕ discount(R_{t−1}, 0.8). Bằng chứng tích luỹ khi tình huống kéo dài, và suy
  giảm thành bất định sau đó (đã kiểm thử).
- **Độ tin cậy quan sát.** Opinion độ tin cậy của các nút trên đường đi được hợp nhất với các phát hiện về độ tin cậy (bị che,
  nhận thức suy giảm), coi như bằng chứng phản đối.
- **Thiếu bằng chứng** khi có một trong hai điều kiện:
  - có đối tượng trên đường đi và opinion độ tin cậy có u > 0.5;
  - có phát hiện rủi ro và opinion rủi ro theo thời gian có u > 0.8.
- **Chi phí.** 0.9 ms mỗi bước, gồm cả đồ thị.

**Ghi chú diễn giải.** Độ tin cậy detector thấp được tính là bằng chứng *phản đối* phát hiện, nên nó làm tăng disbelief; nó
không phải là thiếu bằng chứng. Còn một track ngắn, không ổn định hoặc bị che thì cho ra **bất định** (test:
`test_v4_uncertainty_events.py`).

## 4. Chất lượng đầu vào (`uncertainty/input_quality.py`)
DEGRADED_INPUT được kích hoạt khi có bất kỳ điều kiện nào sau:
- khoảng cách khung trung vị > 0.25 s, hoặc không có khung nào trong > 1 s;
- độ sáng trung bình < 0.05 (đen);
- hơn 60 % điểm ảnh bị cháy sáng;
- chênh lệch tuyệt đối trung bình giữa hai khung < 0.5 mức xám trong ≥ 10 khung (đóng băng);
- phương sai Laplacian < 15 (mờ).

"Tối" (< 0.12) được báo cáo nhưng tự nó không làm đầu vào bị coi là suy giảm. Ở chế độ phát lại, dùng các kênh độ sáng và hiệu
khung hình trong cache.

## 5. Giả thuyết
- H2 (suy luận có xét bất định hạn chế ảnh hưởng của lỗi nhận thức) và H4 (cảnh báo thích ứng) được kiểm định trong
  [SAFEDRIVE_V4_EXPERIMENT_PLAN.md](SAFEDRIVE_V4_EXPERIMENT_PLAN.md).
- **Mô hình lỗi nhận thức dùng cho H2** (mức track, tất định theo từng video):
  - mất phát hiện 15 %;
  - rung khung bao 3 % kích thước khung;
  - đổi id 2 % mỗi bước;
  - phát hiện ma 5 % mỗi bước.
  - Đặc trưng chuyển động đối tượng của v3 được tính lại từ các track nhiễu; các kênh điểm ảnh giữ nguyên.
