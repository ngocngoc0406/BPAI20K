# SafeDrive V4: E10: Bản đăng ký trước (preregistration)

**Ngày đóng băng:** 2026-11-30.
**Nhánh:** `v4-ai-core`.
**Trạng thái khoá:** **`FROZEN_PENDING_APPROVAL`**: protocol đã khoá, nhưng **chưa được phép chạy**. E10 **chưa chạy**.

**Artifact máy đọc được** (`experiments/v4/e10_preregistration/`):
- `e10_protocol_lock.json`: khoá có hash; chứa protocol, sha của seed manifest, provenance và sha của tài liệu này;
- `protocol.json`, `seed_manifest.json`, `provenance.json`.

**Mã:**
- `safedrive_v4/frame_al/e10_prereg.py`: tạo khoá (`--build`) và kiểm tra (`--verify`).
- Runner: `safedrive_v4/frame_al/r_runner.py`, chế độ OFFICIAL, hiện **bị chặn**.

> **Phạm vi:**
> - E10 là thí nghiệm **mô phỏng xác nhận** (confirmatory) với nhãn Nexar dev. Mọi phân tích có điều kiện đều là thăm dò.
> - E10 **không** nói gì về an toàn lái xe thực tế hay chi phí gán nhãn của con người.
> - E10 **không** được gộp với E9.

## 1. Câu hỏi nghiên cứu
**Câu hỏi chính:** với cùng ngân sách gán nhãn, U-H có cải thiện hiệu quả chọn khung so với Top-p̄ và so với Random không?

| Nhánh | Định nghĩa (đều đi qua `FrameSampler` đã khoá, cùng ràng buộc) |
|---|---|
| Random | I1 ở mọi vòng |
| Top-p̄ | Đường I2, xếp theo p̄ ở mọi vòng có mô hình không suy biến. Đây là đối chứng của hướng R, **không** phải nhánh E9 |
| U-H | I2 như E9: dùng p̄ khi tập huấn luyện có < 10 nhãn dương (cold start), sau đó dùng U-H |

**Bằng chứng thăm dò trước đó.** Chẩn đoán PRE-E10 (`docs/SAFEDRIVE_V4_PRE_E10_UH_TOPP_DIAGNOSTIC.md`) cho thấy U-H và Top-p̄ trùng
nhau **rất cao**: trung vị Jaccard của lô có ghép cặp là 0.988. Đây là kết quả **thăm dò**; nó **không xác nhận và không bác bỏ**
giả thuyết nào. Vì thế E10 đăng ký trước một **điều kiện diễn giải dựa trên độ trùng** (§5).

## 2. Dữ liệu (giữ nguyên mọi thứ đã khoá)
- **Tập ứng viên:** `dev_pool.pool_candidates(study, k, "S")`, đúng bằng `FrameStudy.candidate_pool` hướng S đã khoá.
  - Lưới 2 Hz, t ≥ 1 s, cửa sổ 1 s kết thúc tại khung.
  - Đặc trưng V3 giống từng bit với E9 (kiểm tra khi tạo khoá; digest từng fold nằm trong `provenance.json`).
- **Fold đánh giá:** 1–4. Fold 0 không dùng (đã dùng cho giai đoạn 0 của E9).
- **Chia tập:** theo **video** (fold V3, rng 13). Video đánh giá rời tập ứng viên.
- **Tập đánh giá:** `EvalSet(study, k)`, các cửa sổ theo protocol V3, mốc dự báo 0.5 / 1.0 / 1.5 s. Sha từng fold trùng với E9.
- **Held-out:** không bao giờ được nạp (`HeldOutAccess`); có thêm sổ hash nội dung.
- **Nhãn:**
  - chỉ `nexar-interval-v1`, do oracle giữ;
  - `frame-anticipation-v1` bị từ chối, không trộn hai ngữ nghĩa nhãn;
  - unknown không bao giờ thành 0.
- **Mô hình:** `FrameEnsemble` 5 thành viên, tham số LightGBM của V3, huấn luyện theo thứ tự tiết lộ nhãn.

## 3. Seed (đã khoá, sinh mới, độc lập)
- **Quy tắc:** seed = 1e6 + int(sha256("SafeDrive-E10|‹vai trò›|k‹k›|s‹s›")[:8], 16) mod (2³¹ − 1e6), với ba vai trò seed_set,
  selection, model.
  - Seed được **suy ra từ quy tắc**, không được chọn, và không phụ thuộc kết quả nào.
  - Giá trị cụ thể của 40 đơn vị × 3 vai trò nằm trong `seed_manifest.json`; sha của manifest có trong file khoá.
- **Kiểm tra tự động:** 120 seed khác nhau; **không trùng** với khoá của E9 (11000 / 12000 / 13000, giai đoạn 0, bootstrap 20261130,
  đánh giá), của PRE-E10 (95000 / 96000 / 97000) và của các cấu hình readiness / test.
- **Không** dùng chênh lệch mAP của PRE-E10 để chọn seed, ngân sách, nhánh hay chiều giả thuyết.

## 4. Thiết kế
| Mục | Giá trị |
|---|---|
| Đơn vị | (fold k, seed s), 4 fold × 10 seed = **40** đơn vị, ghép cặp giữa ba nhánh (chung tập ứng viên, seed set, tập đánh giá) |
| Ngân sách | **100, 200, 400, 800, 1.600, 3.200** (100 là seed set ngẫu nhiên chung); **không được đổi sau khi xem kết quả** |
| Cạn ứng viên | Ghi shortfall, **không nới** ràng buộc. Phân tích bỏ mức ngân sách đó và mọi mức sau, với **cả ba nhánh** của đơn vị (như E9 A5); báo cáo số lượng. Theo giới hạn 8 khung / video, mỗi fold chọn được tối đa ≥ 8.000 khung, lớn hơn 3.200 (kiểm tra khi tạo khoá) |
| Ràng buộc | Khoảng cách ≥ 1 s; ≤ 4 khung / video / lô; ≤ 8 khung / video / lần chạy |

## 5. Quy tắc độ trùng (điều kiện diễn giải, đăng ký trước)
**Định nghĩa** (cho Top-p̄ và U-H):
- **Theo vòng:** Jaccard của hai lô ở mỗi vòng.
- **Tích luỹ theo ngân sách:** Jaccard của hai tập đã gán nhãn tại mỗi ngân sách.
- **Tiêu chí chính:** J_u = Jaccard tích luỹ của đơn vị u tại ngân sách lớn nhất mà **cả hai** nhánh đạt được (3.200 nếu không cạn).
- **Tổng hợp chính:** **J = trung vị của 40 giá trị J_u.**
- **Báo cáo thêm:** trung bình theo fold của trung bình J_u trong từng fold; J_u theo từng fold, từng seed, từng ngân sách; Jaccard
  theo vòng.

**Ngưỡng: 0.90.**
- **Nếu J > 0.90:** P1 (U-H so với Top-p̄) được ghi là **"KHÔNG XÁC ĐỊNH ĐƯỢC trong cấu hình này"**.
  - **Không** kết luận tương đương.
  - **Không** kết luận U-H không có giá trị.
  - CI và p vẫn được báo cáo, nhưng chỉ để mô tả.
  - **Không** dùng mAP để biện minh hậu nghiệm cho việc đổi protocol.
- **Nếu J ≤ 0.90:** P1 được quyết định theo quy tắc thống kê ở §6.
- Quy tắc này chỉ áp cho P1. P2 và S1 được quyết định như bình thường; độ trùng của chúng vẫn được báo cáo.
- J được tính **sau khi đủ 40 đơn vị và trước khi đọc hiệu ứng của P1**.

## 6. Chỉ số và kế hoạch phân tích thống kê
**Chỉ số chính:** AUC-mAP, tức diện tích hình thang theo log₂(ngân sách) của mAP (trung bình AP ba mốc, `nexar_map`), chuẩn hoá theo
khoảng log₂.

**Chỉ số phụ:**
- mAP cuối (ngân sách 3.200);
- AP theo từng mốc 0.5 / 1.0 / 1.5 s, cả AUC lẫn giá trị cuối;
- số khung nguy hiểm được chọn (khung dương được tiết lộ) theo ngân sách;
- độ bao phủ video (số video khác nhau trong tập đã gán nhãn) theo ngân sách;
- độ trùng (§5).

**Họ so sánh:**

| Họ | So sánh |
|---|---|
| Chính (Holm) | **P1:** U-H − Top-p̄ (AUC-mAP), có điều kiện theo §5. **P2:** U-H − Random (AUC-mAP) |
| Phụ (Holm riêng) | S1: Top-p̄ − Random (AUC-mAP); ba cặp trên mAP cuối |

**Thống kê:**
- **Đơn vị thống kê:** đơn vị (fold, seed), ghép cặp giữa các nhánh. Khung và video **không bao giờ** được coi là quan sát độc lập.
- **Đại lượng ước lượng:** trung bình theo fold của (trung bình theo seed của hiệu ghép cặp), có điều kiện trên bộ dữ liệu.
- **CI:** bootstrap hai tầng trong fold.
  - Tầng một lấy lại seed; tầng hai lấy lại video đánh giá.
  - Mỗi fold dùng **một** véc-tơ bội số video, chung cho mọi nhánh và mọi seed.
  - Fold là tầng cố định.
  - **10.000** lần lặp, seed **20261201**, CI phân vị 95 %.
- **p:** 2 · min(P*(d ≤ 0), P*(d ≥ 0)).
- **Quyết định:**
  - "supported" khi p Holm < 0.05 **và** cận dưới CI > 0;
  - "harm" khi cận trên CI < 0;
  - còn lại là "no evidence", và **không bao giờ** được đọc là tương đương.
- **Phân tích độ nhạy:**
  - theo từng fold (CI trong fold);
  - loại từng fold;
  - bootstrap chỉ theo seed (10.000 lần lặp; mã phân tích phải kiểm tra số lần lặp, đây là bài học từ sai lệch của E9);
  - Wilcoxon trên 40 cặp (phụ, có ghi chú về phụ thuộc).

**Lực thống kê (không khẳng định đủ):**
- PRE-E10 (thăm dò, 12 đơn vị, ngân sách 800) cho SD của hiệu mAP cuối ghép cặp (Top-p̄ − U-H) là 0.0147.
- Nếu coi các đơn vị độc lập (lạc quan), cần khoảng 69 đơn vị để có lực 80 % ở mức chênh 0.005. E10 có 40 đơn vị phụ thuộc nhau.
- **P2** nhiều khả năng đủ lực: E9 có U-H − Random = +0.047 với CI [+0.031, +0.060].
- **P1** nhiều khả năng **không đủ lực** cho chênh lệch nhỏ. Đây là lý do có quy tắc độ trùng.
- Tăng số đơn vị là một quyết định của chủ dự án **trước** khi chạy, không phải sau.

## 7. Provenance dữ liệu và mã
`provenance.json` (cũng nằm trong file khoá) ghi:
- sha của `splits_full.json`;
- sha của `frozen_v3_hashes.json`;
- trạng thái eligible và cấu hình đặc trưng của V3;
- hash 15 tệp mã `n3_07a`, và xác nhận chúng **bằng** manifest E9;
- sha của manifest và file khoá E9;
- hash mã `frame_al` tại thời điểm đóng băng;
- sha tập đánh giá từng fold;
- digest, số ứng viên và số video của tập ứng viên từng fold;
- sha sổ hash held-out;
- sha `summary.json` của PRE-E10.

## 8. Cổng trước khi chạy (chưa qua)
1. Chủ dự án **phê duyệt** bản đăng ký này.
2. **Mã phân tích E10** được viết, có test trên dữ liệu giả lập và readiness. Sau đó tạo **phiên bản khoá mới** có
   `status = READY_TO_RUN` và `code_lock` (hash mã `frame_al`).
   - `r_runner` từ chối chạy OFFICIAL nếu thiếu một trong hai điều kiện này. Hiện tại thì bị chặn.
3. Chạy hồi quy và kiểm tra hash V3 / N3-07A / E9 đạt.
4. Đầu ra ghi vào `experiments/v4/e10_main/`, **không bao giờ** ghi vào `e9_main`.

## 9. Ngoài phạm vi E10 (hướng nghiên cứu sau, chưa triển khai)
- **E11:** thí nghiệm "khung bất đồng". Tại cùng trạng thái, so giá trị huấn luyện của các khung chỉ Top-p̄ chọn với các khung chỉ
  U-H chọn, khi thêm vào cùng một tập nền.
- **E12:** chỉ số dựa trên bất đồng giữa các thành viên (U-SD, U-MI) so với Top-p̄. Đây là giả thuyết mới, đăng ký riêng, không thay
  U-H.

Cả hai **không** thuộc E10 và không được cài đặt trong milestone này.

## 10. Vườn rẽ nhánh và giới hạn
- **Vườn rẽ nhánh.** E10 được thiết kế **sau** chẩn đoán PRE-E10 trên cùng dữ liệu dev và cùng tập đánh giá. Biện pháp:
  - seed mới, được suy ra từ quy tắc;
  - công bố chẩn đoán trong bản đăng ký này;
  - không dùng mAP của PRE-E10 để chọn cấu hình.
- **Chỉ hướng S** (khung đã biết nhãn). Rò rỉ cấu trúc đã được công bố, giống E9.
- **CI có điều kiện trên bộ dữ liệu.** Chỉ có 4 fold, và các fold chồng lấp tập ứng viên.

## 11. Tái lập
```
python -m safedrive_v4.frame_al.e10_prereg --verify      # kiểm tra khoá, seed, protocol và provenance
python -m pytest tests/test_frame_al_e10_prereg.py tests/test_frame_al_pre_e10.py
```
Khi đã qua các cổng ở §8 (và chỉ khi đó): chạy `r_runner.run_unit(study, k, s, seed_manifest["units"][f"k{k}_s{s}"], budgets,
mode="OFFICIAL")` cho 40 đơn vị, rồi chạy mã phân tích E10 đã khoá.
