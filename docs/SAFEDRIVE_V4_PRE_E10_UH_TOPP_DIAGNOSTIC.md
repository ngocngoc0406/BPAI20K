# SafeDrive V4: PRE-E10: Chẩn đoán U-H so với Top-p̄

**Ngày:** 2026-11-30.
**Nhánh:** `v4-ai-core`. Chưa commit.
**Loại:** **chẩn đoán THĂM DÒ trước E10**:
- **không phải** E10;
- **không phải** bằng chứng;
- không đổi preregistration nào;
- không sửa mã đã khoá, V3 hay artifact E9;
- chỉ dùng dữ liệu dev, không đọc held-out.

**Kết quả máy đọc được:** `experiments/v4/pre_e10_diagnostic/`, gồm `config.json`, `units/diag_k*_s*.json` (12 tệp),
`trace_p_above_0_5.json` và `summary.json`.

**Mã:** `safedrive_v4/frame_al/pre_e10_diagnostic.py`, là tệp mới; không sửa tệp cũ nào.

## Tóm tắt
- Hai phương pháp **gần như trùng nhau**: ở 48 vòng U_H có ghép cặp, độ trùng Jaccard của lô có trung vị **0.988**. Chỉ **360 /
  14.400** khung (2,5 %) là khác nhau.
- Khi khác nhau, sự khác biệt có cấu trúc rõ:
  - **Top-p̄** chọn các khung có p̄ ∈ [0.7, 1.0]: 200 trong 214 khung khả thi của vùng này. **U-H** chỉ chọn 65.
  - **U-H** chọn thêm các khung ở vùng [0.1, 0.5).
- **Nguyên nhân là toán học, không phải lỗi:**
  - dưới 0.5, U-H là hàm **tăng nghiêm ngặt** của p̄ (0 vi phạm thứ tự);
  - hai thứ tự chỉ có thể khác nhau qua các khung có p̄ > 0.5, và qua nhóm p̄ < 1e-6 có U-H bằng nhau do bị kẹp (nhóm này nằm cuối bảng
    xếp hạng, không ảnh hưởng lô chọn).
- **27 khung p̄ > 0.5** của cấu hình readiness: **cả 27 đều đã nằm trong tập huấn luyện** và đều là interval_positive. Không có khung
  nào chưa gán nhãn.
- **R-S như đã thiết kế khó phân biệt được hai nhánh** (§6). Đề xuất xem lại thiết kế E10 trước khi khoá (§7).

## 1. Cấu hình và dữ liệu
| Mục | Giá trị |
|---|---|
| Tập ứng viên | Hướng S của fold đánh giá 1–4 (`dev_pool`, giống E9), khoảng 38.300 khung mỗi fold. Nhãn Nexar `nexar-interval-v1` chỉ do oracle giữ |
| Seed | 3 seed chẩn đoán mỗi fold, khoá **riêng**: seed_set 95000 + 100k + s, selection 96000 + 100k + s, model 97000 + s (khác E9; E10 phải dùng khoá khác nữa) |
| Ngân sách | 100 → 200 → 400 → 800 (3 vòng chọn) |
| Nhánh | Random, Top-p̄, U-H (`r_runner`, chế độ READINESS); cùng tập ứng viên, seed set, ràng buộc, cấu hình mô hình |
| Phân tích có ghép cặp | Ở **cùng trạng thái và cùng mô hình**, lần lượt trên quỹ đạo của nhánh U-H và của nhánh Top-p̄: xếp hạng các ứng viên khả thi theo U-H và theo p̄ đúng như sampler (giảm dần, phá hoà bằng blake2b); lô có ràng buộc của cả hai quy tắc |
| Kiểm tra tái lập | Mô hình huấn luyện lại phải có **cùng `model_version`** với mô hình đã ghi; lô tính lại phải **trùng** lô thật của nhánh (assert). Đạt ở mọi vòng |
| Chi phí | 1.134 s cho 12 đơn vị cùng phần truy vết |

Nhãn oracle chỉ được đọc để **mô tả** khung sau khi đã chọn (§4), không bao giờ tác động lên xếp hạng hay lựa chọn.

## 2. Độ trùng theo fold / seed / vòng / ngân sách
**Vòng 1 (100 → 200):** cả 24 vòng có ghép cặp đều là COLD_START. Hai nhánh **giống hệt** (cùng tập, cùng thứ tự), đúng như thiết kế,
vì U-H dùng p̄ khi còn < 10 nhãn dương.

**Các vòng U_H có ghép cặp** (vòng 2–3, 12 đơn vị × 2 vòng × 2 quỹ đạo = 48):

| Phân loại | Số vòng |
|---|---|
| Cùng thứ tự (lô giống hệt, kể cả thứ tự) | 4 |
| Thứ tự khác, nhưng **cùng tập** khung được chọn | 14 |
| Khác tập | 30. Jaccard thấp nhất 0.688 (fold 4, seed 0, vòng 2); trung vị của cả 48 vòng là 0.988 |

**Xếp hạng trên toàn bộ ứng viên khả thi:**
- Spearman: 0.909–0.999 (trung vị 0.976).
- Kendall: 0.798–0.991.
- Số ứng viên khác hạng: 3.584–18.867 mỗi vòng. Phần lớn nằm ở cuối bảng, do nhóm p̄ < 1e-6 có U-H bằng nhau.

**Top-K chưa áp ràng buộc:**
- overlap@10 thường bằng 0 khi có khung p̄ cao: Top-p̄ lấy p̄ ≈ 1, còn U-H lấy p̄ ≈ 0.5.
- overlap@100 nằm trong khoảng 0–100.

**Lô có ràng buộc** (khoảng cách, giới hạn mỗi video) làm hai lô **xích lại gần nhau**, vì cả hai đều lấy hết vùng p̄ trung bình.

**Quỹ đạo thật** (hai nhánh tự đi theo lựa chọn của mình):

| Đơn vị | Vòng 2: chung / 200 | Vòng 3: chung / 400 | Jaccard tích luỹ (800) |
|---|---|---|---|
| k1 s0 / s1 / s2 | 200 / 200 / 194 | 398 / 400 / 313 | 0.995 / 1.000 / 0.792 |
| k2 s0 / s1 / s2 | 200 / 200 / 200 | 393 / 397 / 399 | 0.983 / 0.993 / 0.998 |
| k3 s0 / s1 / s2 | 186 / 200 / 183 | 229 / 394 / 242 | 0.631 / 0.985 / 0.644 |
| k4 s0 / s1 / s2 | 163 / 194 / 200 | 174 / 312 / 400 | 0.522 / 0.790 / 1.000 |

- Khác biệt **cộng dồn** theo thời gian: một vài khung khác nhau làm mô hình khác đi, rồi các vòng sau khác nhau nhiều hơn.
- Mức khác biệt rất **không đồng đều** giữa các đơn vị: 2 / 12 đơn vị giống hệt; Jaccard tích luỹ thấp nhất là 0.52.

## 3. Theo vùng p̄
Gộp các vòng U_H trên quỹ đạo U-H (24 vòng). "Chọn" nghĩa là lô có ràng buộc tại cùng trạng thái.

| Vùng p̄ | Ứng viên khả thi (cộng dồn) | Top-p̄ chọn | U-H chọn | Cả hai chọn |
|---|---|---|---|---|
| [0.0, 0.1) | 897.671 | 3.283 | 3.280 | 3.273 |
| [0.1, 0.3) | 5.258 | 2.331 | 2.393 | 2.322 |
| [0.3, 0.5) | 1.214 | 994 | 1.064 | 993 |
| [0.5, 0.7) | 439 | 392 | 398 | 358 |
| [0.7, 1.0] | 214 | **200** | **65** | 62 |

- Phân bố U-H, thứ hạng trung bình và độ lệch chuẩn thứ hạng theo từng vùng, từng vòng nằm ở `units/*.json`, trường `bins`.
- Toàn bộ khác biệt gói gọn trong việc **chọn khung p̄ ≈ 1** (Top-p̄) hay **khung gần biên quyết định** (U-H).
- Theo yêu cầu, tập ứng viên chính **không** bị giới hạn vào p̄ > 0.5.

## 4. Truy vết 27 ứng viên p̄ > 0.5 (cấu hình readiness của milestone 4)
| Câu hỏi | Kết quả |
|---|---|
| Thiết lập | Fold 1, seed 0, 400 video, khoá 91001 / 92001 / 93001; mô hình sau 400 nhãn (stage U_H, 32 nhãn dương); 13.017 ứng viên |
| Đã có nhãn trong tập huấn luyện hiện tại | **27 / 27** |
| Chưa gán nhãn | **0** |
| Chưa gán nhãn và thuộc video đã có khung được chọn | 0 |
| Số video khác nhau | 24 |
| Nhãn oracle Nexar | 27 / 27 là `interval_positive` |

**Diễn giải (thận trọng):**
- Mô hình cho p̄ > 0.5 **chỉ** ở các khung dương mà nó đã được học. Trên các khung chưa gán nhãn, không khung nào vượt 0.5. Vì vậy
  ở cấu hình này U-H và Top-p̄ chọn trùng nhau 400 / 400.
- Điều này tương thích với việc mô hình dự đoán trong mẫu rất tự tin và ngoài mẫu thận trọng (mất cân bằng 1 : 22). Tuy nhiên, theo
  yêu cầu, **không** kết luận overfitting chỉ từ con số này.
- Trên tập ứng viên đầy đủ (§2), có 46 / 48 vòng U_H có khung **khả thi** (chưa gán nhãn) với p̄ > 0.5, tối đa 174 khung. Tức là cấu
  hình readiness 400 video là trường hợp cực đoan, không đại diện.

## 5. Quan hệ toán học giữa U-H và p̄
- **Giải tích:**
  - U-H(p) = H(p) / ln 2, với H(p) = −p ln p − (1 − p) ln(1 − p);
  - **tăng nghiêm ngặt** trên (0, 0.5), **giảm nghiêm ngặt** trên (0.5, 1), đối xứng quanh 0.5;
  - p bị kẹp vào [1e-6, 1 − 1e-6] (định nghĩa đã khoá).
- **Kiểm tra trên bảng điểm thật** (cấu hình readiness, 13.017 ứng viên):
  - dưới 0.5: **0** vi phạm thứ tự;
  - **3.564** cặp có p̄ khác nhau nhưng U-H bằng nhau. Toàn bộ đến từ **3.565** ứng viên có p̄ < 1e-6 bị kẹp về cùng một giá trị U-H;
  - không có điểm bão hoà nào ở U-H = 1.0;
  - 13.017 giá trị p̄ khác nhau, nhưng chỉ 9.453 giá trị U-H khác nhau.
- **Hệ quả:**
  - Khi mọi ứng viên khả thi có p̄ < 0.5, thứ tự U-H **trùng** thứ tự p̄, trừ nhóm hoà ở cuối bảng.
  - Hai phương pháp chỉ khác nhau khi có ứng viên **chưa gán nhãn** với p̄ > 0.5. Khi đó U-H xếp các khung này **thấp dần** theo p̄,
    còn Top-p̄ xếp chúng lên đầu.
  - U-H **phân biệt được** hai khung có p̄ gần nhau (trừ nhóm bị kẹp), nhưng theo đúng thứ tự của p̄ khi p̄ < 0.5.
- **Ổn định qua fold và seed:** quy luật này đúng ở mọi đơn vị. Mức độ khác biệt thì phụ thuộc mạnh vào số khung chưa gán nhãn có
  p̄ > 0.5, và con số này dao động 0–203 giữa các vòng.

**Bốn trường hợp, như yêu cầu phân biệt:**

| Trường hợp | Quan sát |
|---|---|
| Cùng thứ tự | Mọi vòng COLD_START; 4 / 48 vòng U_H |
| Thứ tự khác nhưng cùng top-K (cùng lô) | 14 / 48 vòng U_H |
| Khác khung, metric không khác | Ở ngân sách 400 và 800: 33 / 48 cặp (đơn vị, ngân sách) có mAP giống hệt. Trong đó 24 cặp là giống theo thiết kế (ngân sách 100 / 200), 9 cặp còn lại nằm ở 400 / 800 |
| Khác khung, metric khác | 15 / 48 cặp. Chênh lệch mAP (Top-p̄ − U-H) ở 800: trung bình −0.004, khoảng [−0.029, +0.020]; ở 400: +0.004, khoảng [0, +0.019]. **Chỉ mô tả, không kiểm định, không phải bằng chứng** |

## 6. Khả năng phân biệt hai nhánh của R-S
- **Tỉ lệ khung khác nhau rất nhỏ:** 2,5 % khung trong các lô có ghép cặp; ở quỹ đạo thật, Jaccard tích luỹ có trung vị 0.98. Mọi khác
  biệt về chất lượng mô hình phải đến từ phần nhỏ này.
- **Lực thống kê (ước lượng thô, thăm dò):**
  - SD của chênh lệch mAP ghép cặp (Top-p̄ − U-H) ở 800 là 0.0147 trên 12 đơn vị.
  - Để phát hiện chênh lệch 0.005 với lực 80 % (α = 0.05, ghép cặp, coi các đơn vị độc lập, điều này lạc quan) cần khoảng **69 đơn
    vị**. Chênh lệch 0.01 cần khoảng 18 đơn vị.
  - E9 chỉ có 40 đơn vị, và các đơn vị không độc lập.
- **Kết luận chẩn đoán:** R-S như đang thiết kế (so sánh trực tiếp U-H với Top-p̄ trên toàn tập ứng viên, ngân sách tới 800) **có
  nguy cơ cao không phân biệt được hai nhánh**:
  - kết quả "không có khác biệt" sẽ không cho biết U-H có giá trị bổ sung hay không, chỉ phản ánh rằng hai quy tắc gần như là một;
  - với ngân sách lớn hơn (3.200 như E9), số khung p̄ cao có thể tăng; chẩn đoán này không kiểm tra điều đó.

## 7. Đề xuất cho thiết kế E10 (CHƯA thực hiện; cần duyệt)
1. **Giữ so sánh chính** (Random / Top-p̄ / U-H trên toàn tập ứng viên), nhưng đăng ký trước:
   - (a) **kiểm tra thao tác (manipulation check):** Jaccard tích luỹ giữa Top-p̄ và U-H, và số khung chưa gán nhãn có p̄ > 0.5 ở mỗi
     vòng;
   - (b) **quy tắc không xác định được:** nếu Jaccard tích luỹ trung vị > 0.9, kết luận Q (U-H so với Top-p̄) được ghi là "không xác
     định được", không phải "không có khác biệt";
   - (c) ngân sách tới 3.200 để tăng khả năng có khác biệt.
2. **Estimand mới, thăm dò, đăng ký riêng: giá trị của các khung bất đồng.** Tại cùng trạng thái, lấy hai tập khung chỉ một nhánh
   chọn (only-Top-p̄ và only-U-H, cùng kích thước). Thêm từng tập vào cùng một tập nền, huấn luyện lại, rồi so sánh mAP.
   - Cách này nhắm thẳng vào câu hỏi "khung p̄ ≈ 1 hay khung gần biên có ích hơn", với lực thống kê cao hơn vì loại bỏ phần chung.
3. **So sánh khớp rủi ro (risk-matched), thăm dò.** So sánh trong cùng vùng p̄. Lưu ý: dưới 0.5 thứ tự là một, nên chỉ có nghĩa ở vùng
   p̄ > 0.5. Phải ghi rõ đây là estimand có điều kiện, không thay kết quả chính.
4. **Cân nhắc chỉ số dựa trên bất đồng giữa thành viên** (U-SD, U-MI, đã có trong 6 chỉ số đã khoá). Các chỉ số này không phải hàm đơn
   điệu của p̄, nên có thể khác Top-p̄ thật sự. Tuy nhiên, giai đoạn 0 đã chọn U-H; dùng chỉ số khác là một **giả thuyết mới**, phải
   đăng ký riêng và không được trình bày như thay thế U-H.
5. Mọi phân tích có điều kiện ở trên là **thăm dò hoặc estimand mới**, và không thay thế kết quả chính đã đăng ký.

## 8. Giới hạn và nguy cơ selection bias
- **Vườn rẽ nhánh (garden of forking paths).** Chẩn đoán này dùng **cùng dữ liệu dev và cùng tập đánh giá** mà E10 sẽ dùng. Thiết kế
  E10 được chọn **sau** khi xem kết quả này.
  - Biện pháp: E10 dùng khoá seed mới; công bố chẩn đoán này trong preregistration của E10; **không** dùng chênh lệch mAP thăm dò ở
    §5 để chọn hướng giả thuyết.
- **mAP ở đây chỉ để mô tả:** 12 đơn vị, ngân sách tới 800, không bootstrap, không kiểm định.
- **Chỉ có hướng S:** tập ứng viên đã loại khung unknown, nên phân bố p̄ có thể khác khi chạy hướng R với người gán nhãn.
- **Lô có ràng buộc** (khoảng cách và giới hạn mỗi video) che bớt khác biệt giữa hai thứ tự. Overlap@K chưa áp ràng buộc cho thấy thứ
  tự khác nhiều hơn so với lô chọn thật.
- **Truy vết 27 khung** dựa trên một cấu hình nhỏ (400 video), không đại diện cho tập đầy đủ (§4).
- **Phép tính lực thống kê** giả định các đơn vị độc lập, nên lạc quan.

## 9. Hồi quy và Git
Xem phần báo cáo kèm theo trong phiên làm việc: test liên quan, hash `n3_07a`, file khoá, manifest E9 và V3. Không commit, không push.
