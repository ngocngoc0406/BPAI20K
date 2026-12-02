# SafeDrive V4: N3-07A (E9): Báo cáo kiểm thử (2026-11-29)

## 1. Toàn bộ bộ test
- **Lệnh:** `python -m pytest -q -p no:cacheprovider`
- **Kết quả:** **256 đạt, 0 lỗi**, 3 cảnh báo của thư viện, 163 s.
  - 228 test có từ trước (v1–v3.4.4, V4, annotation), đều đạt.
  - 28 test E9 mới.

## 2. Test E9
| Yêu cầu | Test |
|---|---|
| Rò rỉ theo video | `test_fold_isolation_and_video_level_leakage` (tập ứng viên ∩ video của fold đánh giá = ∅; cửa sổ đánh giá chỉ từ fold đánh giá); `test_eval_fold_videos_never_in_pool` |
| Chồng lấp thời gian | Theo video, đã cover ở trên. Trong cùng video: `test_spacing_is_checked_against_previous_batches` |
| Khoảng cách giữa các khung | `test_constraints_spacing_batch_and_cumulative_caps[*]` (6 chiến lược), `test_spacing_is_checked_against_previous_batches` |
| Giới hạn mỗi lô và giới hạn tích luỹ | `test_constraints_spacing_batch_and_cumulative_caps[*]`, `test_unit_same_pool_seed_set_and_reveal_order` |
| Cạn ứng viên | `test_candidate_exhaustion_is_reported_not_violated` (6 chiến lược: được báo cáo, không vi phạm ràng buộc) |
| Tái lập tất định | `test_deterministic_and_independent_of_row_order` (cùng seed cho cùng kết quả; không phụ thuộc thứ tự dòng); `test_random_differs_by_seed_and_uncertainty_takes_top_scores`; lặp `run_unit` cho kết quả giống hệt |
| Thời điểm tiết lộ nhãn | `test_selection_does_not_depend_on_unrevealed_labels` (đảo nhãn của các ứng viên chưa được chọn thì lựa chọn không đổi); `test_oracle_refuses_double_reveal_and_unknown_frames`; log tiết lộ 0 → 1 → 2 |
| Cô lập fold | `test_fold_isolation_and_video_level_leakage` (fold 0 bị từ chối làm fold đánh giá E9); `test_folds_identical_to_v3_and_e5` (hash của fold khớp E5) |
| Truy cập held-out | `test_held_out_is_never_loaded` (không có nhãn held-out trong bộ nhớ; `feats(held-out)` báo `HeldOutAccess`; không cache held-out nào được mở) |
| Khớp đặc trưng | `test_feature_parity_with_v3_training_path_and_bundle` (giống từng bit với `build_matrix` của V3; tên khớp bundle đóng băng); `test_frame_scores_are_per_frame_not_per_video` |
| Ánh xạ khung | `test_source_frame_index_matches_v3_grid_sampler`; `test_frame_mapping_source_fps_and_decoded_brightness` (fps, chỉ số trong phạm vi, độ sáng giải mã có r > 0.95 với cache) |
| Quy tắc nhãn | `test_label_rules_boundaries_partial_overlap_and_unknown` (biên đóng, giao một phần, unknown không bao giờ thành 0) |
| Không dùng điểm theo video / cột nhãn | `test_sampler_rejects_label_columns_and_video_level_scores` |
| Khởi đầu lạnh và class-balanced | `test_cold_start_uses_propensity_and_class_balance_strata` |
| Chỉ số bất định | `test_uncertainty_metrics_ranges_and_redundancy` (phạm vi [0, 1]; U-H và U-MG có thứ hạng giống hệt; U-MGop = U-MG khi τ = 0.5; MI = SD = 0 khi các thành viên trùng nhau; τ dự phòng) |
| Độ nhoè bắt buộc | `test_blur_is_required_for_the_main_protocol` |
| Đánh giá vẫn khoá | `test_evaluation_is_locked` |

Các tệp test: `tests/test_n3_07a_sampler.py` (17, tổng hợp), `tests/test_n3_07a_data.py` (7, dữ liệu thật),
`tests/test_n3_07a_loop.py` (4, tập con thật).

## 3. Hồi quy V3
- `configs/frozen_v3_hashes.json` = 1d15d1cc… (không đổi).
- `git diff` trên `src/ pages/ ui/ configs/ app.py` = không thay đổi.
- V3 chỉ được gọi ở chế độ chỉ đọc: `video_window_matrix`, `build_matrix`, `window_indices`, `make_model`, `eval_samples`, `bundle.json`.

## 4. Một lỗi tìm thấy khi viết test
`test_constraints_*` ban đầu thất bại, nhưng lỗi nằm ở **test**, không phải ở bộ chọn mẫu:
- Test dùng 30 video × giới hạn tích luỹ 8 = 240 < ngân sách 300.
- Bộ chọn mẫu đã báo cạn ứng viên đúng thiết kế.
- Đã sửa test (80 video). Mã của bộ chọn mẫu không đổi.

## 5. Bổ sung B1–B4 (2026-11-29)
- **Toàn bộ bộ test:** **269 đạt, 0 lỗi** (260 s).
- **Test mới** trong `tests/test_n3_07a_b1_b4.py` (13 test), cùng một test cập nhật trong `test_n3_07a_loop.py`:
  - `test_evaluation_is_locked` được thay bằng `test_evaluation_needs_the_eval_set`.

| Yêu cầu | Test |
|---|---|
| Tái lập tất định | `test_stage0_fold0_only_deterministic_and_complete` (JSON giống hệt); runner chạy lại cho cùng id khung và cùng mAP; `test_bootstrap_known_answers_and_reproducibility` |
| Chọn chỉ số đúng quy tắc | `test_stage0_decision_rule` |
| Cô lập fold | Giai đoạn 0 chỉ nạp fold 0; runner và `EvalSet` từ chối fold 0 |
| Không truy cập held-out | Runner test (không cache held-out nào được nạp) |
| Không rò rỉ nhãn | `test_runner_stops_on_leakage`; `validate_unit` |
| Tập đánh giá nhất quán | Sha của tập đánh giá theo đơn vị; phân tích kiểm tra giống nhau trong fold |
| Checkpoint / chạy tiếp / không chạy trùng | `test_runner_checkpoint_resume_no_duplicates_and_guards` |
| Bootstrap: tái lập, kết quả biết trước, độ phủ khi rỗng | `test_bootstrap_known_answers_and_reproducibility`, `test_null_effect_ci_coverage` |
| Holm | `test_holm_and_auc_log2` |
| Xử lý NA và cạn ứng viên | `test_na_and_exhaustion_handling`, `test_eval_set_labels_and_video_disjointness` |
| Nhất quán hash protocol | `test_protocol_hash_consistency` |
| Weighted AP | `test_weighted_ap_equals_sklearn_and_nexar_map` |
| Nhãn PILOT | `test_pilot_decisions_are_labelled` |

**Hai test ban đầu thất bại, cả hai đều do cách dựng test:**
- Dữ liệu "rỗng" giả lập lúc đầu cho I2 yếu hơn I1, tức không thực sự rỗng. Đã sửa thành cùng phân phối và kiểm tra độ phủ trên 10
  bộ dữ liệu.
- Kết luận của pilot nay được gắn nhãn, nên test kết luận dùng chế độ "SYNTHETIC".

Mã phân tích không thay đổi vì các lỗi này.
