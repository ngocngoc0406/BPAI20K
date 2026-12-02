# SafeDrive V4: N3-07A: Audit repository và AI core (trước khi tích hợp Active Learning)

**Ngày:** 2026-11-30.
**Nhánh:** `v4-ai-core`, HEAD 1613a04.
**Phạm vi:** chỉ audit. **Không** sửa mã, protocol, kết quả E9 hay V3. **Không** chạy lại E9.

## 1. Bước 1: audit repository
| Kiểm tra | Kết quả |
|---|---|
| Branch / HEAD | `v4-ai-core` / 1613a04 `experiment: finalize N3-07A E9 main results` |
| `git status` | Sạch: 0 tệp staged, 0 unstaged, 0 untracked. Không còn ref tạm (`refs/tmp`) |
| Line-ending | `.gitattributes` có `-text` cho `experiments/v4/**`, `safedrive_v4/n3_07a/*.py` và script bootstrap. `git check-attr` xác nhận `text: unset` |
| Clone mới từ nhánh thật (không dùng commit tạm), cấu hình Windows `autocrlf=true` và LF `autocrlf=input` | Cả hai: 142 tệp `experiments/v4/` khớp từng byte; 15 / 15 tệp mã = `code_sha256` của manifest |
| Hash trên bản clone | Manifest b27150d3…, 40 / 40 `manifest_sha256`, `stage0`, file sửa đổi, `lock_sha256`, script bootstrap, 40 / 40 NPZ: đều khớp |
| Tái lập | Bootstrap phụ tạo lại trên mỗi bản clone (mã và dữ liệu của clone) giống hệt tệp đã commit từng byte. `git status` của clone sạch sau khi chạy |

**Kết luận:** đạt toàn bộ. Không cần sửa lưu trữ, không có commit mới cho bước 1.

## 2. Bước 2: audit AI core `safedrive_v4/n3_07a/` (1.759 dòng, 15 tệp)

### 2.1 Sáu chỉ số bất định (`uncertainty.py`)
| Chỉ số | Định nghĩa đã cài đặt | Nhận xét |
|---|---|---|
| U-H | H(p̄) / ln 2, p kẹp [1e-6, 1 − 1e-6] | Chỉ số chính, được chọn ở giai đoạn 0 |
| U-MI | (H(p̄) − trung bình H(p_m)) / ln 2, ≥ 0 | BALD |
| U-SD | 2 · std của các thành viên | Bất đồng giữa các thành viên |
| U-MG | 1 − \|2p̄ − 1\| | Cùng thứ hạng với U-H trong vùng không kẹp (A7) |
| U-MGop | 1 − \|p̄ − τ\| / max(τ, 1 − τ); τ = q99 của p̄ trên các khung âm **đã tiết lộ** (0.5 khi < 50) | Chỉ dùng nhãn đã tiết lộ |
| U-TV | \|p̄(t) − p̄(t − 0.5 s)\|; bằng 0 khi t − 0.5 < 1.0 s | Khung trước được chấm bằng cùng mô hình |

Cài đặt khớp bản khoá §4 và có test phạm vi [0, 1] cùng các quan hệ dư thừa (`test_uncertainty_metrics_ranges_and_redundancy`).

**Phát hiện A1: U-H về bản chất gần như là "chọn khung có p̄ cao nhất".**
- Với đầu ra nhị phân, U-H tăng đơn điệu theo p̄ khi p̄ < 0.5. Vì vậy thứ hạng của U-H trùng với thứ hạng theo p̄ trên mọi ứng viên
  có p̄ < 0.5. Chỉ có ứng viên p̄ > 0.5 bị xếp ngược.
- Với dữ liệu hiếm (khoảng 2–5 % khung nguy hiểm), đa số ứng viên có p̄ < 0.5. Do đó I2 gần với chiến lược "khai thác khung có xác
  suất nguy hiểm cao".
- E9 **không có** chiến lược đối chứng "top-p̄" đã đăng ký. Vì vậy E9 **không tách được** phần lợi ích do "bất định" với phần do
  "tìm khung dương".
- Bằng chứng gián tiếp: I2 gán nhãn 21 % khung nguy hiểm, so với 5 % của random.
- E9 không ghi p̄ của các khung đã chọn, nên không đo được tỉ lệ khung chọn có p̄ > 0.5. τ của I2 dao động 0.0001–0.54 (trung vị
  0.26).
- **Hệ quả cho diễn giải:** nên viết "U-H (ở dữ liệu hiếm, gần với top-p̄)", không viết "nhờ bất định thuần tuý". Kết quả E9 không đổi.

**Phát hiện A2: khởi đầu lạnh.**
- Khi có < 10 khung dương đã tiết lộ, I2, I5 và I6 dùng q (= p̄) thay cho U-H. Đây là quy tắc đã đăng ký.
- Trong E9, vòng 1 (100 → 200 khung) dùng q ở 39 / 40 đơn vị; vòng 2 ở 5 / 40 (I2). Từ vòng 3, U-H được dùng thật.
- Trong ứng dụng, lý do chọn ở giai đoạn này phải hiển thị là "xác suất nguy hiểm (khởi đầu lạnh)", **không** phải "bất định".

### 2.2 Sáu chiến lược (`sampler.py`)
| Chiến lược | Cài đặt | Trạng thái |
|---|---|---|
| I1 random | Thứ tự theo khoá blake2b(seed, round, frame_id) | ✔ |
| I2 uncertainty | Sắp giảm theo U (khởi đầu lạnh dùng q), phá hoà bằng blake2b | ✔ |
| I3 diversity | k-center tham lam trên embedding PCA-32, khoảng cách tới tập đã gán nhãn | ✔ |
| I4 class-balanced | Nửa lô từ tầng q ≥ q90 (tính một lần mỗi lô trên các ứng viên khả thi), nửa còn lại ngẫu nhiên. Thiếu tầng thì bù từ tầng kia | ✔ |
| I5 | ⅔ rk(U) + ⅓ rk(khoảng cách), tham lam | ✔ |
| I6 | ½ rk(U) + ¼ rk(khoảng cách) + ¼ rk(R) | ✔. R dùng siêu dữ liệu clip Nexar (ánh sáng / thời tiết / cảnh); **không** có sẵn cho video người dùng |

Trọng số không được tinh chỉnh. Bảng ứng viên bị từ chối nếu chứa cột nhãn (`FORBIDDEN_COLUMNS`). Mọi điểm đều phải theo từng khung.

### 2.3 Khung, cửa sổ thời gian, giới hạn và chống rò rỉ
| Hạng mục | Cài đặt | Trạng thái |
|---|---|---|
| Lưới khung | 2 Hz (mỗi 5 bước cache), t ≥ 1.0 s; chỉ số khung nguồn = ceil((s/10 − 1e-6) · fps nguồn) | ✔ Test khớp bộ lấy mẫu V3 |
| Cửa sổ | 1 s kết thúc tại khung (`video_window_matrix` của V3, chỉ đọc); kiểm tra cửa sổ kết thúc đúng tại bước | ✔ Giống từng bit với `build_matrix` của V3 |
| Nhãn | Trạng thái theo thời điểm kết thúc cửa sổ; unknown **không bao giờ** thành 0 | ✔ |
| Khoảng cách ≥ 1 s, ≤ 4 khung / video / lô, ≤ 8 khung / video tích luỹ | `feasible` và `_block_after_pick`; `audit` kiểm lại | ✔ E9: 0 vi phạm ở 240 / 240 lượt chạy |
| Thời điểm tiết lộ nhãn | Huấn luyện chỉ trên nhãn đã tiết lộ → chấm → chọn → tiết lộ. Oracle từ chối tiết lộ hai lần và ghi log | ✔ Test đảo nhãn của khung chưa chọn |
| Cô lập fold / held-out | Tập ứng viên ∩ video đánh giá = ∅; `HeldOutAccess`; fold 0 chỉ dùng cho giai đoạn 0 | ✔ Kiểm lại trên 40 đơn vị |
| Rò rỉ cấu trúc hướng S | Tập ứng viên chỉ gồm khung có nhãn đã biết (loại khung unknown nhờ biết nhãn) | ⚠ Đã công bố. Với hướng S, mọi khung của clip sự kiện trong tập ứng viên đều dương |

### 2.4 Kết quả E9 (đã chốt, không thay đổi)
- Q1 (I2 vs I1, AUC-mAP): +0.047 [+0.031, +0.060], p Holm < 0.001, kết luận **supported**.
- Q2 (I6 vs I1): +0.031 [+0.013, +0.047], p Holm 0.001, kết luận **supported**.
- mAP cuối là xu hướng, phụ thuộc fold 4.
- Bootstrap phụ đã chạy đủ 10.000 lần theo đăng ký.
- Chi tiết: `SAFEDRIVE_V4_N3_07A_E9_MAIN_RESULTS.md`.
- Bổ sung từ audit:
  - phát hiện A1 và A2 ở trên;
  - số video khác nhau trong 3.200 khung cuối: I1 658, I2 899, I3 821, I4 788, I5 885, I6 868. U-H **phân tán** khung ra nhiều
    video hơn random, do giới hạn 8 khung / video.

### 2.5 Đã hoàn thiện / còn thiếu cho tích hợp sản phẩm
| Thành phần | Trạng thái | Ghi chú |
|---|---|---|
| Chỉ số bất định, bộ chọn mẫu có ràng buộc, quy tắc nhãn, ensemble nghiên cứu, vòng học chủ động **mô phỏng**, đánh giá, thống kê | ✔ Hoàn thiện, có test (41) | Chỉ chạy trên video **dev Nexar** có cache đặc trưng, qua `FrameStudy` |
| Trích đặc trưng cho video mới | ✔ Có sẵn trong V3 (`src/features/extractor.py`, chỉ đọc) | Chưa được nối với n3_07a |
| Sinh khung ứng viên cho video **không có nhãn** | ✘ | `FrameStudy.frames` gắn với bản ghi dev. Cần hàm "video → lưới khung" độc lập, dùng lại `source_frame_index` |
| Mô hình để chấm U-H trong ứng dụng | ✘ **Cần quyết định** | E9 huấn luyện `FrameEnsemble` trong bộ nhớ và không lưu. Xem §3 |
| Lý do chọn từng khung | ✘ | `select` chỉ trả về id. Cần thêm: giá trị U / p̄, hạng, khởi đầu lạnh hay không, ràng buộc nào đã loại khung lân cận |
| Lưu nhãn khung do người gán (FrameLabel, ann-v4.1) | ✘ Chưa cài đặt | Kho hiện tại (ann-v4.0) gán nhãn theo **video / sự kiện**, có mã hoá và hash chain. Cần mở rộng, không thay thế |
| Oracle là người: unknown, bỏ qua, không chắc, thời gian gán nhãn | ✘ | Cần cho hướng R |
| Xuất dữ liệu mức khung (nguồn gốc: chiến lược, vòng, hash mô hình, người gán) | ✘ | `export.py` hiện ở mức video, có cổng quyền riêng tư |
| Độ hiếm R cho video người dùng | ✘ | Phụ thuộc siêu dữ liệu Nexar. Chỉ ảnh hưởng I6, không ảnh hưởng U-H |
| Giao diện | ✘ | Trang 8 hiện là học chủ động mức video (`annotation/active.py`). Ưu tiên AI core trước |

## 3. Các quyết định cần chủ dự án duyệt trước khi tích hợp
1. **Mô hình chấm U-H trong ứng dụng.**
   - **(a) Khuyến nghị:** `FrameEnsemble` 5 thành viên, cấu hình y như E9, huấn luyện lại sau mỗi lô trên các nhãn đã có
     (khởi đầu: nhãn hướng S của dev). Đúng với cái đã được kiểm chứng trong E9. Là mô hình nghiên cứu riêng, không đụng V3.
   - (b) Dùng 5 thành viên của V3 đóng băng (chỉ đọc). Không cần huấn luyện, nhưng **khác** với cái E9 đã kiểm chứng: V3 có Platt
     và đã học trên toàn bộ dev. Kết quả E9 không áp dụng trực tiếp.
2. **Chiến lược mặc định trong ứng dụng:** U-H (I2), khớp Q1. Random luôn có sẵn làm đối chứng cho hướng R.
   I6 không nên làm mặc định: R không có cho video người dùng, và I6 kém I2 ở so sánh thăm dò.
3. **Cách trình bày:**
   - ghi rõ khi nào lý do là "khởi đầu lạnh / xác suất";
   - gọi U-H là "độ không chắc chắn của mô hình nghiên cứu", không phải "độ nguy hiểm";
   - không tuyên bố tiết kiệm chi phí trước khi có kết quả hướng R.
4. **Đối chứng top-p̄ cho hướng R (phát hiện A1):** cân nhắc thêm một nhánh thăm dò "top-p̄" để tách bất định khỏi khai thác khung
   dương. Đây sẽ là thiết kế **mới** cho hướng R, không sửa E9.

## 4. Tệp, test, hash
- **Tệp mới:** chỉ báo cáo này. Không sửa mã.
- **Test:** không chạy lại ở bước này; lần chạy gần nhất 41 / 41 đạt, cùng HEAD.
- **Hash:** như §1.
- **V3:** không bị chạm tới. Bước này chỉ đọc mã.
