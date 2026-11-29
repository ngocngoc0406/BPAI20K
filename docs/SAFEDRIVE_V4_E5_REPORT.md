# SafeDrive V4: Báo cáo thí nghiệm E5: Gán nhãn chủ động so với chọn ngẫu nhiên (đề tài N3-07A)

**Ngày chạy:** 2026-11-29.
**Kết luận ngắn:** chọn video theo độ bất định của mô hình **không tốt hơn** chọn ngẫu nhiên ở cùng ngân sách gán nhãn. Trên
diện tích dưới đường học (AUC-mAP), nó **kém hơn ở cả 5/5 seed** trong cả hai cách rút mẫu. Ở ngân sách cuối (360 video),
mức chênh không có ý nghĩa thống kê.

## 1. Câu hỏi và giả thuyết
- **Câu hỏi.** Với cùng số video được gán nhãn, chọn video theo độ bất định của mô hình có cho mô hình rủi ro tốt hơn chọn ngẫu
  nhiên không?
- **Câu hỏi được ghi trong thiết kế** (`SAFEDRIVE_V4_ANNOTATION_DESIGN.md` §7, `SAFEDRIVE_V4_ANNOTATION_EXPERIMENTS.md` E5) trước
  khi chạy, kèm chỉ số và cách so sánh. Không giả định trước chiều của kết quả. Gọi tắt giả thuyết cần kiểm định là **H-E5**:
  "uncertainty sampling tốt hơn random".
- **Chỉ số chính:**
  - diện tích dưới đường mAP theo ngân sách (40 → 360 video), chuẩn hoá theo độ dài khoảng;
  - chỉ số phụ: mAP ở ngân sách cuối.

## 2. Thiết lập (kiểm tra lại trước khi chạy)
| Mục | Giá trị | Nguồn |
|---|---|---|
| Dữ liệu | Nexar dashcam collision prediction, nhãn clip có sẵn do con người gán (oracle mô phỏng). Không tạo nhãn mới, không có nhãn do AI gán | `config.json` |
| Tập ứng viên | Dev fold 1–4: **1.020 video** (510 dương tính) | `pool_videos`, `pool_positives` |
| Tập đánh giá | Dev fold 0: **256 video**, 768 cửa sổ theo giao thức v3 (384 dương tính); không bao giờ được chọn | `eval_videos`, `eval_windows` |
| Held-out | 224 video **bị loại hoàn toàn** | `held_out_videos_excluded` |
| Ngân sách | Bắt đầu 40 video ngẫu nhiên (**giống nhau cho mọi chiến lược**), mỗi vòng +40, tới 360 (9 điểm đo) | `budgets` |
| Mô hình nghiên cứu | LightGBM 3 thành viên bagging (tham số `GBM_PARAMS["lgbm"]` của v3), nhóm đặc trưng v3, nhãn L7. **Không phải v3, không triển khai** | `model` |
| Chỉ số | Nexar mAP (AP ở 0.5 / 1.0 / 1.5 s) trên cửa sổ fold 0 | `eval_horizons_s` |
| Seed | 0–4. Tập khởi đầu `1000+seed`, chọn `2000+seed`, rút mẫu `600+seed`, mô hình `300+seed` | `seed_*.json` |
| Chiến lược chính | `random`; `uncertainty`: trung bình 10 entropy cửa sổ cao nhất của mô hình hiện tại, chấm điểm cứ 10 bước (1 s) | `active.py` |
| Chiến lược phụ (đã công bố) | `disagreement`, `rarity`, `hybrid` | `active.py` |

**Kiểm tra rò rỉ dữ liệu.** Đều là assert trong script và đều đạt:
- tập ứng viên ∩ tập đánh giá = ∅;
- (ứng viên ∪ đánh giá) ∩ held-out = ∅;
- mỗi lô được chọn không trùng video đã gán nhãn và có đúng 40 video.

**Lựa chọn không dùng nhãn.** Độ bất định đến từ mô hình huấn luyện trên những video đã gán nhãn. Độ hiếm dùng siêu dữ liệu và
tần suất luật KG. Nhãn của tập ứng viên chỉ được "tiết lộ" sau khi video đã được chọn.

**Không tinh chỉnh.** Không tham số nào được đổi sau khi thấy kết quả. Seed 0 của lần chạy trước (log cũ) được dùng để kiểm tra
tái lập, không để chọn gì.

## 3. Lỗi tìm thấy khi kiểm tra
| Lỗi | Ảnh hưởng | Xử lý |
|---|---|---|
| `np.trapz` không còn trong numpy 2.5.4 | Lần chạy trước (2026-11-27) đã chạy xong cả 5 seed nhưng lỗi ở bước tổng hợp, nên không lưu được JSON; chỉ còn mAP cuối trong log | Đổi sang `np.trapezoid` (cùng công thức). Không ảnh hưởng tới huấn luyện hay chọn mẫu |
| Rút mẫu huấn luyện: mỗi lần rút tạo bộ sinh số mới với cùng seed, nên **2 lần rút giống hệt nhau**. Giao thức v3 là 3 lần rút từ một bộ sinh dùng chung | Áp dụng như nhau cho mọi chiến lược, nên so sánh vẫn công bằng; nhưng mô hình nghiên cứu không đúng công thức v3 | **Giữ nguyên** ở lần chạy chính (giao thức đã công bố, để tái lập). Thêm **lần chạy độ nhạy** `--sampler v3` (random + uncertainty), công bố trước khi xem kết quả |

**Tái lập.** Lần chạy chính cho kết quả mAP cuối, tỉ lệ dương tính và số tổ hợp điều kiện **trùng 100 %** với log của lần chạy
trước, ở cả 25 tổ hợp seed × chiến lược.

## 4. Kết quả: random so với uncertainty (lần chạy chính, giao thức đã công bố)
| Seed | mAP cuối random | mAP cuối uncertainty | Δ cuối | AUC-mAP random | AUC-mAP uncertainty | Δ AUC |
|---|---|---|---|---|---|---|
| 0 | 0.5717 | 0.5294 | −0.0423 | 0.5154 | 0.4723 | −0.0431 |
| 1 | 0.5827 | 0.5179 | −0.0648 | 0.5154 | 0.4951 | −0.0203 |
| 2 | 0.5400 | 0.5347 | −0.0052 | 0.5450 | 0.5050 | −0.0400 |
| 3 | 0.5470 | 0.5417 | −0.0053 | 0.5150 | 0.4880 | −0.0270 |
| 4 | 0.5384 | 0.5141 | −0.0243 | 0.5115 | 0.4865 | −0.0250 |
| **Trung bình ± SD** | **0.5560 ± 0.0200** | **0.5276 ± 0.0115** | **−0.0284 ± 0.0255** | **0.5205 ± 0.0138** | **0.4894 ± 0.0120** | **−0.0311** |

**Kiểm định ghép cặp theo seed (n = 5):**

| So sánh với random | Trung bình Δ | t-CI 95 % (df = 4) | Số seed tốt hơn random | p hoán vị dấu (hai phía) | Bootstrap video, Δ mAP cuối (CI 95 %) |
|---|---|---|---|---|---|
| uncertainty, mAP cuối | −0.0284 | [−0.0600, +0.0033] | 0/5 | 0.0625 | [−0.0704, +0.0116] |
| uncertainty, AUC-mAP | −0.0311 | **[−0.0434, −0.0187]** | 0/5 | 0.0625 | — |

**Cách đọc:**
- Với 5 seed, p hoán vị dấu nhỏ nhất có thể là 0.0625 (= 2/32). Vì vậy kiểm định này không thể đạt p < 0.05; 0.0625 nghĩa là
  "cả 5 seed cùng một chiều".
- t-CI của Δ AUC không chứa 0. Kiểm định t với n = 5 giả định phân phối chuẩn của Δ, nên coi đây là bằng chứng có điều kiện.
- Bootstrap theo video của Δ mAP cuối chứa 0, nên ở ngân sách 360 **không có ý nghĩa**.

**Đường học (mAP trung bình qua 5 seed theo ngân sách 40, 80, …, 360):**
- random: 0.459, 0.468, 0.500, 0.510, 0.544, 0.536, 0.548, 0.549, 0.556
- uncertainty: 0.459, 0.448, 0.468, 0.508, 0.503, 0.491, 0.495, 0.509, 0.528

Uncertainty nằm dưới random ở mọi ngân sách từ 80 trở đi.

## 5. Lần chạy độ nhạy (rút mẫu đúng công thức v3)
`experiments/v4/annotation_e5_v3sampler_20261129_094015/`

| | mAP cuối (trung bình ± SD) | AUC-mAP | Δ cuối, t-CI 95 % | Δ AUC, t-CI 95 % | Seed tốt hơn random |
|---|---|---|---|---|---|
| random | 0.5508 ± 0.0165 | 0.5084 | — | — | — |
| uncertainty | 0.5350 ± 0.0161 | 0.4843 | −0.0158 [−0.0391, +0.0076] | **−0.0241 [−0.0438, −0.0043]** | mAP cuối 1/5; AUC 0/5 |

Bootstrap video của Δ mAP cuối: [−0.0535, +0.0225]. **Kết luận giống lần chạy chính:** uncertainty kém hơn trên đường học,
còn ở ngân sách cuối không khác có ý nghĩa. Lỗi rút mẫu không làm thay đổi kết luận.

## 6. Chiến lược phụ (đã công bố trong thiết kế; mang tính thăm dò)
| Chiến lược | mAP cuối | Δ cuối so với random [t-CI 95 %] | Δ AUC [t-CI 95 %] | Seed > random (cuối / AUC) |
|---|---|---|---|---|
| disagreement | 0.5256 ± 0.0151 | −0.0303 [−0.0715, +0.0109] | −0.0272 [−0.0414, −0.0131] | 1/5 / 0/5 |
| rarity | 0.5608 ± 0.0116 | +0.0049 [−0.0172, +0.0269] | −0.0022 [−0.0132, +0.0089] | 3/5 / 3/5 |
| hybrid (uncertainty + rarity) | 0.5777 ± 0.0144 | +0.0218 [−0.0013, +0.0448] | −0.0048 [−0.0311, +0.0214] | 5/5 / 1/5 |

**Hybrid** cao hơn random ở ngân sách cuối trong cả 5/5 seed. Tuy vậy:
- t-CI vẫn chứa 0;
- bootstrap video [−0.0170, +0.0668] chứa 0;
- AUC-mAP không tốt hơn;
- đây là 1 trong 4 so sánh phụ, chưa hiệu chỉnh cho so sánh bội.

→ **Chỉ là giả thuyết cho thí nghiệm sau, không phải kết luận.** Muốn khẳng định cần một thí nghiệm mới, công bố trước, với
nhiều seed hơn.

## 7. Chi phí
| | random | uncertainty |
|---|---|---|
| Video gán nhãn (ngân sách) | 360 | 360 (bằng nhau theo thiết kế) |
| Tổng thời lượng video phải xem (trung bình) | 13.584 s (3.8 giờ) | 14.278 s (4.0 giờ, +5 %) |
| Thời gian gán nhãn của người | **Không đo được** (mô phỏng; chưa có người gán nhãn) | — |
| Thời gian tính điểm chọn mẫu (CPU, 8 vòng) | 0 s | ≈ 40 s mỗi seed |
| Thời gian chạy mỗi seed (huấn luyện + đánh giá + chọn) | ≈ 80 s | ≈ 112 s |
| Toàn bộ lần chạy chính / độ nhạy | 40.2 phút / 18.5 phút | |

## 8. Vì sao uncertainty kém hơn random (phân tích, không phải kết luận nhân quả)
1. **Lệch phân bố nhãn.** Uncertainty chọn 64 % video có sự kiện (229/360), so với 50 % của random và 50 % của tập ứng viên.
   - Trong giao thức v3, mỗi video bình thường cho 40 cửa sổ âm dày đặc. Vì vậy chọn nhiều video có sự kiện làm **giảm 18 % số
     cửa sổ huấn luyện** (14.131 so với 17.331) và giảm mạnh mẫu âm của lái xe bình thường.
   - Tập đánh giá cân bằng 50/50, nên mô hình học được ít về "bình thường" hơn.
2. **Kém đa dạng.**
   - Uncertainty phủ 25.2 tổ hợp điều kiện, so với 28.4 của random.
   - Nó chọn ít video ban đêm hơn: Dark 1.2 % so với 3.1 % (tỉ lệ trong dev là 3.2 %).
   - Chọn top-40 không có điều kiện đa dạng nên các video trong một lô dễ giống nhau.
   - Ngược lại, `rarity` (33.2 tổ hợp) không kém random, còn `hybrid` thêm độ hiếm vào thì hồi phục được mAP cuối.
3. **Khởi đầu lạnh.** Ở 40–120 video, độ bất định của mô hình yếu chưa đáng tin. Đường học của uncertainty **giảm** ở 80 video
   (0.448 so với 0.459 lúc đầu).
4. **Bất định bao gồm cả nhiễu không học được.** Entropy chứa cả phần aleatoric (video mơ hồ, nhiễu nhận thức). Tuy nhiên,
   `disagreement` (chỉ phần epistemic) cũng kém tương tự, nên đây không phải nguyên nhân duy nhất.
5. **Đơn vị chọn thô.** Chọn theo video 40 s dựa trên 10 cửa sổ có entropy cao nhất, trong khi tín hiệu rủi ro chỉ nằm trong khoảng
   1 s cuối (AI core audit A3).

Các nguyên nhân 1–2 khớp với hiện tượng đã biết trong nghiên cứu học chủ động: chọn theo bất định thuần tuý dễ bị lệch và thiếu
đa dạng. Chưa có thí nghiệm ablation tách riêng từng nguyên nhân.

**Bổ sung sau audit (2026-11-29, `experiments/v4/e5_audit.json`, `SAFEDRIVE_V4_HYBRID_SAMPLING_DESIGN.md` Phase A):**
- **Ý 1 (lệch tỉ lệ sự kiện) bị làm yếu.** Hybrid có tỉ lệ sự kiện gần bằng uncertainty (0.62 so với 0.64) và tỉ lệ cửa sổ âm gần
  bằng (0.754 so với 0.740), nhưng mAP cuối cao hơn (0.578 so với 0.528). Lệch tỉ lệ sự kiện một mình không giải thích được kết
  quả.
- **Ý 3 (khởi đầu lạnh) yếu.** Random cũng giảm mAP từ 40 lên 80 video ở 3/5 seed, so với 2/5 seed của uncertainty.
- **Đa dạng có liên hệ mạnh nhất với kết quả.** Entropy tổ hợp điều kiện có ρ = +0.69 với mAP cuối trên 25 lần chạy. Đây là mô tả,
  có biến gây nhiễu, không phải quan hệ nhân quả.
- **Các ý trên là giả thuyết hậu kiểm.** Chúng sẽ được kiểm định bằng E7 (đăng ký trước, fold đánh giá mới).

## 9. Hạn chế
- Chỉ 5 seed, một tập đánh giá (fold 0, 256 video). Kiểm định có độ nhạy thấp.
- Oracle là nhãn clip Nexar, tức mô phỏng. Chưa đo thời gian hay chất lượng gán nhãn thật.
- Mô hình nghiên cứu 3 thành viên, không phải v3 (5 thành viên).
- Chọn theo video, chưa theo khung hình hay đoạn. Đề tài N3-07A nói "ảnh", nên cần một thí nghiệm riêng.
- Lỗi rút mẫu ở giao thức chính (§3) đã được kiểm tra độ nhạy; kết luận không đổi.

## 10. Kết luận
- **H-E5 (uncertainty sampling tốt hơn random): không được ủng hộ.**
  - Đường học của uncertainty thấp hơn random: Δ AUC −0.031, t-CI 95 % [−0.043, −0.019], 0/5 seed tốt hơn. Kết quả được xác
    nhận lại khi rút mẫu đúng v3: −0.024 [−0.044, −0.004].
  - Ở ngân sách 360, chênh −0.028 không có ý nghĩa (bootstrap [−0.070, +0.012]).
- **Lợi ích thật của uncertainty sampling** là tìm được nhiều video có sự kiện hơn (+28 %). Điều đó có ích nếu mục tiêu là
  **thu thập sự kiện hiếm để người xem lại**, nhưng không giúp mô hình tốt hơn ở cùng ngân sách.
- **Khuyến nghị cho sản phẩm.** Không dùng uncertainty thuần tuý làm thứ tự mặc định. Hàng đợi trên trang 8 hiện dùng độ hiếm,
  không dùng uncertainty, và giữ nguyên như vậy. Hybrid là ứng viên cho một thí nghiệm mới, công bố trước.

## 11. Tệp kết quả (tái lập được)
| Đường dẫn | Nội dung |
|---|---|
| `experiments/v4/annotation_e5_declared_20261129_094015/` | Lần chạy chính: `config.json`, `seed_0..4.json` (đường học, id video được chọn mỗi vòng, thời gian), `preds_seed_*.npz` (dự đoán ở ngân sách cuối), `summary.json`, `analysis.json` |
| `experiments/v4/annotation_e5_declared_20261129_094015.log` | Log lần chạy chính |
| `experiments/v4/annotation_e5_v3sampler_20261129_094015/` (+ `.log`) | Lần chạy độ nhạy |
| `experiments/v4/annotation_e5.log` | Log lần chạy trước (2026-11-27; giữ lại, dùng để kiểm tra tái lập) |
| `safedrive_v4/evaluation/annotation_e5.py`, `annotation_e5_analyze.py` | Script thí nghiệm và phân tích |

Lệnh tái lập:
```
python -m safedrive_v4.evaluation.annotation_e5 --seeds 5 --sampler declared
python -m safedrive_v4.evaluation.annotation_e5 --seeds 5 --sampler v3 --strategies random,uncertainty
python -m safedrive_v4.evaluation.annotation_e5_analyze <thư mục kết quả> --boot 2000
```
