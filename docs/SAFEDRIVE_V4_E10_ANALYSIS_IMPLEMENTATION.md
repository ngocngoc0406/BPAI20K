# SafeDrive V4: E10: Triển khai mã phân tích và preflight cuối

**Ngày:** 2026-11-30.
**Nhánh:** `v4-ai-core`. **Chưa commit, chưa push.**

> **Cập nhật sau sửa đổi 1 (2026-11-30):** G1 / G2 đã được giải quyết bằng sửa đổi 1 (khoá v2 = protocol đã sửa đổi, xem `SAFEDRIVE_V4_E10_AMENDMENT_1.md` và `SAFEDRIVE_V4_E10_AMENDMENT_1_REPORT.md`). Code lock trong báo cáo này nay là **khoá v3**.

> **Cập nhật sau sửa đổi 2 (2026-11-30):** đã thêm ngưỡng tối thiểu số đơn vị hợp lệ (8 / fold, 32 / 40), xem `SAFEDRIVE_V4_E10_AMENDMENT_2.md` (khoá v3) và `SAFEDRIVE_V4_E10_AMENDMENT_2_REPORT.md`. Code lock nay là **khoá v4**.

**Trạng thái: E10 CHƯA CHẠY. KHÔNG có khoá READY_TO_RUN.**
- Thư mục `experiments/v4/e10_main/` không tồn tại.
- Có **một điểm protocol chưa quy định** (G1, §7). Theo chỉ dẫn, tôi dừng ở đó và không tự suy diễn.
- Vì G1 còn mở, khoá v2 (code lock) **chưa được tạo**. Công cụ tạo khoá v2 đã viết xong và đã kiểm thử trên bản sao tạm.

## 1. Tệp tạo và sửa
| Tệp | Loại | Nội dung |
|---|---|---|
| `safedrive_v4/frame_al/e10_analysis.py` | mới | Mã phân tích E10 theo protocol đã khoá |
| `tests/test_frame_al_e10_analysis.py` | mới | 14 test trên dữ liệu giả lập có đáp án biết trước |
| `docs/SAFEDRIVE_V4_E10_ANALYSIS_IMPLEMENTATION.md` | mới | Báo cáo này |
| `safedrive_v4/frame_al/e10_prereg.py` | sửa (thêm) | `code_lock_files`, `build_code_lock` (khoá v2), `verify_code_lock`, `preflight`, lệnh `--preflight [--with-tests]`. Phần tạo khoá v1 và `protocol()` **không đổi** |
| `safedrive_v4/frame_al/r_runner.py` | sửa | (a) **Lưu dự đoán trên tập đánh giá** (`r_unit_k{k}_s{s}_preds.npz` + sha256), vì bootstrap đã đăng ký phải lấy lại video đánh giá nên cần dự đoán từng cửa sổ (§7, G2). (b) Chế độ OFFICIAL đọc **khoá v2**, kiểm tra khoá v1 được tham chiếu chưa bị sửa, yêu cầu `READY_TO_RUN` và code lock khớp |
| `tests/test_frame_al_r_runner.py` | sửa | Bỏ mảng dự đoán khỏi so sánh JSON; kiểm tra tệp npz và sha của nó |
| `tests/test_frame_al_e10_prereg.py` | sửa (thêm) | 5 test cho code lock và preflight; test "chặn chạy" cập nhật cho khoá v2 |

**Không sửa:**
- `docs/SAFEDRIVE_V4_E10_PREREGISTRATION.md`;
- `protocol.json`, `seed_manifest.json`, `provenance.json`, `e10_protocol_lock.json`. `verify` xác nhận cả bốn tệp, `provenance.json`
  trùng với provenance trong khoá;
- kết quả PRE-E10, artifact E9, `n3_07a`, V3.

## 2. Chỉ số và thủ tục thống kê đã triển khai (theo `protocol.json`)
| Mục | Cài đặt |
|---|---|
| Đơn vị | (fold, seed), ghép cặp giữa ba nhánh. Phải có **đủ 40 đơn vị** của seed manifest; thiếu hoặc thừa thì báo `E10InputError`. Seed key, chế độ, ngân sách, nhánh, định nghĩa nhãn, sha tập đánh giá và digest tập ứng viên (so với provenance) đều được kiểm tra |
| AUC-mAP | `n3_07a.analysis.auc_log2`: hình thang theo log₂(ngân sách), chuẩn hoá theo khoảng log₂ |
| mAP cuối | Giá trị tại 3.200; NA nếu đơn vị bị cạn trước 3.200 (đơn vị bị loại khỏi so sánh đó và được liệt kê) |
| AP theo mốc | AUC-AP và giá trị cuối theo từng mốc 0.5 / 1.0 / 1.5 s: **chỉ mô tả** (protocol không có suy luận cho các đại lượng này) |
| Khung nguy hiểm, độ bao phủ video | Trung bình ± SD theo nhánh × ngân sách: mô tả |
| Cạn ứng viên | Mức ngân sách không đạt và mọi mức sau bị bỏ với **cả ba nhánh** của đơn vị (E9 A5) |
| Độ trùng | J_u = Jaccard tích luỹ của Top-p̄ / U-H tại ngân sách lớn nhất cả hai nhánh đạt được; J = trung vị của 40 giá trị. Có thêm trung bình theo fold, theo đơn vị, tích luỹ theo ngân sách, theo vòng. **Được tính trước mọi hiệu ứng** |
| Quy tắc độ trùng | J > 0.90 (ngặt) → `P1 = NOT_IDENTIFIABLE`. Kèm ghi chú không kết luận tương đương, không kết luận U-H vô giá trị; CI / p chỉ để mô tả |
| Hiệu ghép cặp | Đại lượng ước lượng = trung bình theo fold của trung bình theo seed |
| Bootstrap | Hai tầng trong fold. Mỗi lần lặp: một véc-tơ bội số trên **video** đánh giá của mỗi fold (chung cho mọi nhánh và seed), rồi lấy lại seed của fold. Fold là tầng cố định. **10.000** lần lặp, seed **20261201**. CI phân vị 95 %, p = 2 min(P*(d ≤ 0), P*(d ≥ 0)) |
| Bootstrap phụ theo seed | 10.000 lần lặp, cùng dòng số ngẫu nhiên, video cố định |
| Kiểm tra số lần lặp | Số lần lặp **thực sự hoàn tất** phải bằng 10.000, ở cả CI chính, theo seed và theo từng fold. Nếu một giá trị của đơn vị không tính được bên trong một lần lặp thì báo `E10ProtocolGap`, không lặng lẽ bỏ qua |
| Holm | Họ chính {P1, P2}; họ phụ {S1, F1, F2, F3} có Holm riêng |
| Quyết định | supported: p Holm < 0.05 và cận dưới CI > 0; harm: cận trên CI < 0; còn lại là "no evidence" |
| Độ nhạy | Theo fold, loại từng fold, bootstrap theo seed, Wilcoxon (phụ, có ghi chú phụ thuộc) |
| Bảo vệ | Từ chối nếu có video held-out trong dự đoán hoặc trong khung được chọn; từ chối nếu sha của tệp npz sai; không ghi vào `e9_main`, `pre_e10_diagnostic`, `e10_preregistration` |

**Chi phí dự kiến:** khoảng 195 ms mỗi lần lặp với 384 cửa sổ mỗi fold (đo trên 40 đơn vị giả lập). Với tập đánh giá thật (768 cửa
sổ), ước tính khoảng **45–60 phút** cho 10.000 lần lặp.

## 3. Kết quả test trên dữ liệu giả lập (`tests/test_frame_al_e10_analysis.py`, 14 / 14 đạt)
| Test | Đáp án biết trước | Kết quả |
|---|---|---|
| AUC / mAP cuối | Bằng hình thang tính tay; mAP có trọng số (trọng số 1) = `nexar_map` đã lưu | Đạt (sai số ≤ 1e-12) |
| Hiệu ghép cặp | Đại lượng ước lượng = trung bình theo fold của trung bình theo seed, tính tay | Đạt |
| 10.000 lần lặp | `n_boot_completed` = 10.000 ở mọi khoá (CI chính, theo seed, theo fold); số giá trị bị mất = 0 | Đạt |
| Tái lập | Cùng seed cho JSON giống hệt; seed khác cho CI khác | Đạt |
| Đáp án biết trước + Holm | U-H trùng Top-p̄: P1 = 0, CI [0, 0], p = 1, "no evidence". U-H mạnh hơn Random: P2 "supported". p Holm bằng `holm()`; Holm chỉ trong {P1, P2} | Đạt |
| Quy tắc độ trùng | J = 38 / 42 = 0.905 → `NOT_IDENTIFIABLE` **dù hiệu ứng lớn** (kết luận thống kê chỉ mô tả là "supported"); P2 không bị ảnh hưởng; J = 10 / 70 → `DECIDABLE`; J đúng bằng trung vị | Đạt |
| Cạn ứng viên | Đơn vị cạn ở vòng 2: ngân sách chung (10, 20) cho mọi nhánh; mAP cuối bị loại và liệt kê; J tại ngân sách 20 | Đạt |
| Thiếu / thừa đơn vị | Xoá 1 tệp, hoặc manifest thiếu 1 đơn vị → `E10InputError` | Đạt |
| NA | Một điểm NA → `E10ProtocolGap`, kể cả khi truyền một chính sách NA chưa đăng ký | Đạt |
| Giá trị mất bên trong lần lặp | Tập đánh giá rất nhỏ (3 video sự kiện) → `E10ProtocolGap` | Đạt |
| Đơn vị lấy mẫu là video | Nhân đôi mọi cửa sổ trong video cho ước lượng và CI giống hệt. Nếu lấy mẫu theo khung thì CI sẽ đổi | Đạt |
| Held-out / sai đầu vào | Video held-out, sai chế độ, sai seed key, sha npz sai → từ chối | Đạt |
| Thư mục được bảo vệ | Ghi vào e9_main / pre_e10_diagnostic / e10_preregistration → từ chối | Đạt |

**Lỗi gặp khi viết test (đã sửa, đều ở dữ liệu giả lập, không ở mã phân tích):**
- Tập đánh giá giả lập ban đầu quá nhỏ (6 video sự kiện), nên một số lần lấy mẫu lại không còn video sự kiện. Bước kiểm tra mới đã bắt
  đúng trường hợp này. Fixture được tăng lên 30 + 30 video, và trường hợp tập nhỏ được giữ thành test riêng.
- Một bản vá test lúc đầu không được ghi (đoạn mốc không khớp). Đã phát hiện và áp lại.

## 4. Hồi quy
- Toàn bộ bộ test: **374 / 374 đạt** (355 trước đó + 14 test phân tích + 5 test code lock / preflight), 15 phút 46 giây.
- Test frame_al và E10 liên quan: đều đạt.
- V3 eligible; hash `n3_07a`, file khoá, file sửa đổi và manifest E9 khớp; artifact E9 không đổi so với git.

## 5. Hash và provenance
| Thành phần | sha256 (16 ký tự đầu) |
|---|---|
| Khoá v1 `e10_protocol_lock.json` (lock_sha256) | 41c96f8b0bcf0c35 |
| Tệp khoá v1 | ebbdd8786ab440e1 |
| `protocol.json` / `seed_manifest.json` / `provenance.json` | 5e2b61d5f2b26447 / 0c3e6206ba898fdb / c13530bebd17ed71 |
| `SAFEDRIVE_V4_E10_PREREGISTRATION.md` | 43895da517de6faf (trùng sha trong khoá v1) |
| `e10_analysis.py` / `e10_prereg.py` / `r_runner.py` (hiện tại) | 64d4c94c9787e868 / 4dad7b05346b2016 / 339174c3190e44fc |
| Thư viện | python 3.12.10, numpy 2.5.4, lightgbm 4.7.0, sklearn 1.9.1 (sẽ được ghi trong code lock) |

Code lock (khi được tạo) sẽ ghi **29 tệp**, gồm toàn bộ `safedrive_v4/frame_al/*.py` và `safedrive_v4/n3_07a/*.py`, cùng digest và
phiên bản thư viện; tham chiếu sha của khoá v1; không chứa hash của chính nó.

## 6. Trạng thái khoá
| Khoá | Trạng thái |
|---|---|
| v1 `e10_protocol_lock.json` | `FROZEN_PENDING_APPROVAL`, **giữ nguyên**, `verify` đạt. `verify` báo 3 tệp `frame_al` đã đổi sau khi đóng băng (`e10_analysis.py` mới; `e10_prereg.py`, `r_runner.py` đã sửa). Đây chỉ là thông tin; code lock v2 sẽ ghi lại trạng thái mã |
| v2 `e10_protocol_lock_v2.json` | **Chưa tạo**, vì G1 còn mở. `build_code_lock` chỉ cho `READY_TO_RUN` khi mọi kiểm tra đạt **và** không còn điểm protocol nào mở; nếu không thì ghi `CODE_LOCKED_NOT_READY`. Không bao giờ ghi đè. Đã test trên bản sao tạm: khoá v2 READY tham chiếu đúng v1; phát hiện mọi thay đổi mã sau khi khoá; v1 bị sửa thì v2 bị vô hiệu |
| `r_runner` OFFICIAL | Bị chặn: khoá v2 không tồn tại; khoá v1 một mình không chạy được |
| Preflight (`python -m safedrive_v4.frame_al.e10_prereg --preflight [--with-tests]`) | `ready_to_run = false`. Lý do chặn: "G1: open protocol gap", "no code lock (v2)". Các kiểm tra khác đạt: v1 OK; e10_main vắng mặt; E9 không đổi so với git; `summary.json` của PRE-E10 tạo lại giống từng byte |

## 7. Điểm chưa xác định (cần quyết định trước khi tạo khoá v2)
**G1: NA khi mô hình chỉ học một lớp. Protocol KHÔNG quy định.**
- Nếu seed set 100 khung không có khung dương nào, mô hình suy biến và `evaluate` trả về mAP = NA. Lúc đó cả ba nhánh cùng NA ở ngân
  sách 100, vì dùng chung seed set.
- Protocol E10 có quy tắc cạn ứng viên (E9 A5), nhưng **không** có quy tắc NA (E9 A4 không được nhắc tới).
- Ước lượng thô: tỉ lệ dương trong tập ứng viên hướng S khoảng 4 %, nên P(0 khung dương trong 100) ≈ 1,7 % mỗi đơn vị, tức khoảng 50 %
  khả năng có ít nhất một đơn vị NA trong 40 đơn vị.
- Hiện tại mã báo `E10ProtocolGap`, **không** bỏ đơn vị nào.
- Các lựa chọn cho chủ dự án (cần sửa đổi protocol thành phiên bản khoá mới **trước** khi chạy; tôi không chọn thay):
  - **(a)** Như E9 A4: đơn vị có NA ở bất kỳ ngân sách nào bị loại khỏi so sánh liên quan và được liệt kê. AUC-mAP chỉ tính trên đơn
    vị đủ dữ liệu.
  - **(b)** AUC-mAP tính từ ngân sách đầu tiên mà mọi nhánh đều có giá trị. Cách này đổi estimand cho đơn vị đó.
  - **(c)** Đổi seed set của đơn vị đó. Cách này **không** nên dùng, vì vi phạm seed manifest đã khoá.

**G2: dự đoán trên tập đánh giá (đã xử lý, cần ghi nhận).**
- `protocol.outputs` chỉ ghi "r_unit json + analysis.json". Nhưng CI đã đăng ký phải lấy lại video đánh giá, nên cần dự đoán từng
  cửa sổ.
- `r_runner` nay lưu thêm tệp `_preds.npz` kèm sha. Đây là chi tiết triển khai để thực hiện đúng thủ tục đã đăng ký, không đổi
  estimand. Nên ghi nhận trong phiên bản khoá mới cùng với G1.

**Giới hạn khác:**
- AP theo mốc, số khung nguy hiểm và độ bao phủ video chỉ được mô tả, đúng như protocol (protocol không có suy luận cho chúng).
- Lực thống kê cho P1 không được khẳng định.
- Bootstrap mất khoảng 45–60 phút.

## 8. Xác nhận
- **E10 chưa chạy.** `experiments/v4/e10_main/` không tồn tại.
- Không truy cập held-out.
- Không commit, không push.
- Các bước tiếp theo đều cần phê duyệt:
  1. Quyết định G1 (và ghi nhận G2) trong một sửa đổi protocol (khoá phiên bản mới).
  2. Cập nhật `e10_analysis` theo quyết định đó, kèm test.
  3. Tạo khoá v2 bằng `build_code_lock` với các kiểm tra đạt.
  4. Chạy `--preflight --with-tests`.
  5. Phê duyệt cuối, rồi mới chạy.
