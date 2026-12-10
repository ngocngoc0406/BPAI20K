# SafeDrive V4 — Final dev validation: khai báo trước (10/12/2026)

Viết **trước** khi có bất kỳ kết quả VideoMAE nào trên toàn bộ dev và trước khi chạy đánh giá 20 FA/h. Không sửa sau khi xem kết quả. Mọi số liệu là **đánh giá nội bộ OOF trên 1.276 video dev**; không mở held-out, không chạy lại EXT-CONFIRM, không dùng nhãn TTC giả, không sửa protocol N3-07A / AI-only / PERF_PLAN, V3 frozen.

## A. VideoMAE trên toàn bộ dev

- Trích xuất: `scripts/extract_videomae.py --ids all`, **không đổi code** so với pilot (cùng checkpoint `MCG-NJU/videomae-small-finetuned-kinetics`, revision `1bf2b82c809609f5df1ea7648aee577e2e486b63`, 16 khung @10 Hz nhân quả, mỗi 0,5 s, 224×224 toàn khung, mean-pool 384-d, fp16). 400 file pilot được giữ nguyên.
- Kiểm tra: `scripts/vmae_verify.py` (schema, độ phủ lưới, giá trị hữu hạn, tính lại 3 video, sha256 từng file + trọng số + script) → `experiments/v4/video/vmae_manifest_{pilot,all}.json`. Pilot đã đạt: 400/400 file, 0 lỗi, 3/3 video tính lại trùng từng bit.
- Đánh giá: đúng lệnh pilot, chỉ đổi `--ids`:
  `python -m scripts.run_newinfo_study --ids all --sources vmae,rel2 --fusion early,late,residual --seeds 42,43,44,45,46 --tag all_vmae_bag5`
  (fold `st.fold`, mẫu huấn luyện rng 600+k ×3, PCA-16 fit trên khung train của fold, nhánh đối chứng `ctrl:late_v3seed`, bootstrap ghép cặp 1000 lần theo video, seed 0).
- **Ứng viên chính khai báo trước:** `vmae:late` và `all:late` (= rel2 + vmae). Các nhánh còn lại chỉ mô tả.
- So sánh: (i) với V3 5 seed cùng lần chạy; (ii) với `all:late` của lần chạy `all_rdd_bag5` (rel2 + depth + DINOv2, S = 0,192) bằng bootstrap ghép cặp trên cùng video. Kiểm tra trước: luồng V3 của lần chạy mới phải trùng luồng V3 của `all_rdd_bag5`.
- **Tiêu chí thay V3** (giữ nguyên PERF_PLAN): CI95 của ΔS so với V3 loại trừ 0 **và** Recall@10 không giảm **và** EDR@2s@10 không giảm **và** (late fusion) ΔS so với nhánh đối chứng > 0. Đạt trên dev chỉ là điều kiện để đề xuất xác nhận trên dữ liệu độc lập mới, không phải để thay V3 ngay.
- Nếu không đạt: giữ kết quả âm, không thử thêm biến thể VideoMAE.

## B. Đánh giá tại 20 FA/h (cùng video, cùng định nghĩa V3: k = 3, warm-up 1 s, ngưỡng thấp nhất có FA/h ≤ 20, MAX_LEAD 5 s)

Cho mỗi nhánh (V3; ctrl; rel2:early; all:late của full_bag5 = 0,181; all:late của rdd_bag5 = 0,192; các nhánh VideoMAE): Recall@20, FA/h thực tế tại ngưỡng, EDR@1/2/3 s, lead trung vị và trung bình khi trúng (anticipation time). Bootstrap ghép cặp theo video so với V3 (1000 lần, seed 0) cho: Recall@20, EDR@2s@20, và S. Script: `scripts/eval_budget20.py` (không sửa `safedrive_v4/temporal/evaluate.py`).

## C. Phân tích dữ liệu (V3 bag5 và rdd all:late, ở 10 và 20 FA/h)

Định nghĩa khai báo trước:
- **Trần nhãn EDR@2s** = tỷ lệ video dương có (time_of_event − time_of_alert) ≥ 2 s.
- **AUC(τ)** = AUC giữa điểm tại (sự kiện − τ) của video dương và mọi điểm của video âm, τ ∈ {0; 0,5; …; 5} s.
- **Bỏ sót** = không có báo động nào trong [sự kiện − 5 s; sự kiện). **Muộn** = có, nhưng lead < 2 s. **Sớm** = lead ≥ 2 s.
- **Thiếu tín hiệu quan sát được** = video dương có điểm lớn nhất trong 5 s trước sự kiện ≤ trung vị (theo video) của điểm lớn nhất trên video âm, tức mô hình không thấy gì khác một video bình thường. Báo cáo cho V3 và cho nhánh tốt nhất; tách theo ánh sáng, thời tiết, cảnh, nhóm lead người, và việc có track đối tượng ở trung tâm khung hình trong 2 s trước sự kiện hay không.

## D. Ghi chú về các con số cũ (sửa trình bày, không sửa kết quả)

- S = 0,181: `all:late` (rel2 + depth + DINOv2 + MobileNet) ở `all_full_bag5` — **ứng viên khai báo trước**.
- S = 0,192: `all:late` (rel2 + depth + DINOv2) ở `all_rdd_bag5` — MobileNet bị bỏ **sau khi** thấy nhánh mb âm, nên đây là **lựa chọn hậu kiểm**, không phải ứng viên khai báo trước.
