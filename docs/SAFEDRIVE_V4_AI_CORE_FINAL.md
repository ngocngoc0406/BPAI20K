# SafeDrive V4: Tổng kết lõi AI (chốt)

| | |
|---|---|
| Ngày chốt | 2026-12-02 |
| Nhánh | `v4-ai-core` (local, chưa push / merge) |
| Phạm vi | Toàn bộ đợt "AI core completion" sau khoá E10 v7 (`7c78a42`): audit, sửa lỗi, kiểm chứng và các vòng thí nghiệm đăng ký trước. **Chỉ dữ liệu dev; held-out chưa bao giờ được đọc.** E10 (mô phỏng trên dev) đã chạy ngày 2026-12-03 |
| Nguyên tắc đã giữ | V3 đóng băng không đổi (bộ dự đoán và cảnh báo của sản phẩm). Kết quả âm tính được commit như kết quả. Mọi thí nghiệm so sánh đều đăng ký trước, có hộp khoá và kiểm tra tái lập |

## 1. Kết quả theo hạng mục
| Hạng mục | Kết quả | Trạng thái trong sản phẩm | Tài liệu / commit |
|---|---|---|---|
| Benchmark hồi quy (baseline A0) | v3 trên dev được tái lập chính xác; là mốc cho mọi so sánh | — | `3050134` |
| **C1** cổng độ tin cậy SL | Lỗi logic: một cổng không có cơ sở (AUROC 0.52) chặn 38.728 bước | **Đã sửa** (SL chỉ hiển thị) | `26228ac`, `docs/SAFEDRIVE_V4_UNCERTAINTY.md` |
| **H1** OOD | Không phân biệt được lỗi mô hình (AUROC 0.53; entropy 0.71) | **Không nối** vào quyết định; ghi trong tài liệu | `5d98d8d` |
| **C2** động học causal_lsq | Âm tính (nhấp nháy, độ trễ, mất bằng chứng R02) | `two_point` giữ mặc định; causal_lsq chỉ là tuỳ chọn EXPERIMENTAL | `1f85da6` |
| **M3** kiểm toán tracker | Nguyên nhân nhấp nháy: hở track, nhiễu bbox. Đổi ID ảnh hưởng nhỏ. Phép bù camera làm lệch g −0.19 | Chẩn đoán | `26af5a4`, `docs/M3_TRACKER_AUDIT.md` |
| **P6** detector so với ByteTrack | Khoảng hở chủ yếu do detector (bỏ sót 38 %, điểm thấp bị lọc 31 %) | Detection điểm thấp **không** vào mặc định | `9839fc0` |
| **P2 / P2b** ngữ nghĩa chuyển động | g obj→ego và POTENTIAL_CONFLICT cần đại lượng thô (so với camera). Không một phép bù nào đúng cho mọi quan hệ | Chưa đổi builder (chờ quyết định, §3) | `e06f96f`, `3fb39ae` |
| **Vòng 1**: P1 bắc cầu dự đoán, P2c điểm tiếp đất, P3 ngưỡng theo nhiễu | **Cả ba âm tính** theo đăng ký trước | Không dùng | `26c891c`…`3d1c7e8` |
| Phân rã nhấp nháy | g dao động quanh ngưỡng là nguyên nhân chính của APPROACHING / MOVING_AWAY (59–64 %) | Chẩn đoán | `044395d` |
| **Vòng 2** ổn định nhấp nháy (đăng ký trước, hộp khoá 256 video) | **APPROACHING: ĐẠT mọi tiêu chí** (nhấp nháy −7.5 điểm %, recall +3.4 điểm %, quan hệ trái tham chiếu trên video âm tính −51 %, không trễ bằng chứng). MOVING_AWAY bác bỏ (trễ khi biến mất). POTENTIAL_CONFLICT không kết luận được. CUT / CROSS / INT bác bỏ. FOLLOWING âm tính | APPROACHING: module **tuỳ chọn, mặc định tắt** (`scene_graph/approaching_stabilizer.py`) | `03a05dc` + commit chốt; `docs/AI_CORE_ROUND2_RESULTS.md` |

## 2. Trạng thái lõi AI khi chốt
- **Dự đoán và cảnh báo:** V3 đóng băng, không đổi. Chỉ sửa C1 (cổng logic sai), không đổi khả năng dự đoán.
- **Scene graph và giải thích:** builder mặc định không đổi (`two_point`, phép bù hiện tại). Cạnh **APPROACHING** trong sản phẩm được thay bằng phương án **đã kiểm chứng ở vòng 2** (g thô + trung vị 5 bước), qua `V4Pipeline`. Các quan hệ khác giữ như builder.
- **Độ bất định:** SL chỉ để hiển thị; OOD không dùng; entropy ensemble là tín hiệu có cơ sở nhất (AUROC 0.71) nhưng chưa nối vào quyết định.
- **Tái lập:** mọi kết quả có JSON kèm hash và provenance. Mọi lần chạy lại đều trùng khớp. Toàn bộ test suite đạt (xem commit chốt).

## 3. Còn lại sau khi chốt (không chặn việc chốt)
| # | Việc | Cần gì |
|---|---|---|
| 1 | ~~Bật bộ ổn định APPROACHING trong sản phẩm~~ | **Đã làm** trong `v4.0-final`: nối vào `V4Pipeline` (mặc định bật với model v3 đóng băng) và vào trang xem lại scene graph; có test hồi quy |
| 2 | MOVING_AWAY, POTENTIAL_CONFLICT | Vòng sau (nếu cần): thêm ràng buộc độ trễ biến mất vào quy tắc chọn; mở rộng lưới q dưới 0.25. Cần đăng ký mới; không dùng lại LB này |
| 3 | Độ chính xác thật của CUTTING_IN / CROSSING_PATH | Tập gán nhãn từ dev (khoảng 100 sự kiện; quy trình ở đăng ký vòng 2, §7) |
| 4 | H3 (hiệu chỉnh độ tin cậy luật, bất định theo thời gian) | Hoãn sang bản sau. Nên làm sau mục 1, trên scene graph đã ổn định |
| 5 | ~~E10~~ | **Đã chạy** (2026-12-03) theo uỷ quyền của chủ dự án; E10 là mô phỏng trên **dev**, không dùng held-out. P2 (U-H so với Random) được ủng hộ; P1 (U-H so với Top-p̄) không có bằng chứng. `docs/SAFEDRIVE_V4_E10_RESULTS.md` |

## 4. Giới hạn đã biết
- **Không có nhãn thật** cho box, danh tính hay quan hệ. Mọi kết luận về scene graph dựa trên tham chiếu không nhân quả, tiêm lỗi hoặc dữ liệu tổng hợp.
- **Ngữ nghĩa g hiện tại của builder** ("so với cảnh") khác với tên quan hệ obj→ego (P2).
- **Track v3 có khoảng hở thường xuyên** (98 / phút), chủ yếu do detector. Không sửa được mà không đổi đầu vào V3.
