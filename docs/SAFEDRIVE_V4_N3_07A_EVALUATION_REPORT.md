# SafeDrive V4: N3-07A (E9): B2: Đánh giá

**Ngày:** 2026-11-29.
**Mã:** `safedrive_v4/n3_07a/evaluation.py`, `loop.run_unit(evaluate=True)`.

## 1. Tập đánh giá (protocol lock §1, không đổi)
- **Cách dựng:** `EvalSet(study, k)` = `oof_ev[k]` theo giao thức V3 (`eval_samples`, seed 5000 + k), chỉ dùng video của fold k.
  - Fold 0 bị từ chối.
  - Mọi video đều qua `check_dev`, nên held-out bị chặn.
- **Mẫu dương:** cửa sổ kết thúc 0.5 / 1.0 / 1.5 s trước `time_of_event` của clip có sự kiện (nhóm `h0.5` / `h1.0` / `h1.5`).
- **Mẫu âm:** chỉ từ clip **bình thường** (nhóm `neg`). Có assert khi dựng. Khung unknown **không bao giờ** là mẫu âm.
- **Cùng một tập cho mọi chiến lược:**
  - tập được dựng **một lần mỗi fold** và có hash;
  - mỗi đơn vị ghi `eval_set_sha256`;
  - runner dừng nếu hash thay đổi;
  - phần phân tích kiểm tra hash giống nhau giữa các seed của một fold.
- **Đặc trưng:** dùng `build_matrix` của V3. Khung huấn luyện dùng `frame_matrix`, giống V3 từng bit.

## 2. Chỉ số
- **Ở mỗi mốc ngân sách** đã đăng ký (100 … 3.200), sau khi huấn luyện trên nhãn đã tiết lộ của b khung đã gán nhãn:
  - `nexar_map` của V3, gồm AP từng mốc `ap_h0.5`, `ap_h1.0`, `ap_h1.5` và mAP;
  - n_train, số khung dương khi huấn luyện, cờ mô hình suy biến.
- **Mốc cuối:** mô hình được huấn luyện **sau** lần tiết lộ cuối, để mốc 3.200 cũng được đánh giá.
- **Dự đoán** trên tập đánh giá được lưu cho từng chiến lược và từng mốc (`unit_*_preds.npz`) để dùng cho bootstrap.

## 3. NA (sửa đổi A4)
| Trường hợp | Kết quả |
|---|---|
| Tập huấn luyện chỉ có một lớp (mô hình suy biến) | mAP và mọi AP = NA, `na_reason = "degenerate model: single-class training set"` |
| Một mốc dự báo không có đủ hai lớp trong tập đánh giá | mAP = NA, kèm lý do (không xảy ra với `oof_ev`: mỗi clip có sự kiện đều có đủ 3 mốc) |
| Đơn vị cần một điểm NA để tính AUC-mAP | Bị loại khỏi so sánh đó, có liệt kê (`excluded_units`) |

**Không thay đổi protocol.** Đây là cách xử lý do người dùng yêu cầu (B2.9), đã được ghi vào bảng sửa đổi.

## 4. Kiểm thử
| Kiểm tra | Test |
|---|---|
| Nhãn đánh giá: âm ⇒ clip bình thường và nhóm `neg`; dương ⇒ clip có sự kiện và t = event − mốc | `test_eval_set_labels_and_video_disjointness` |
| Video huấn luyện (tập ứng viên) và video đánh giá rời nhau | Như trên; cộng `validate_unit` của runner |
| Fold 0 bị từ chối | Như trên |
| NA khi mô hình suy biến | Như trên |
| Nhãn khung: weak-negative, positive, unknown, biên | `test_label_rules_boundaries_partial_overlap_and_unknown` (đã có) |
| Weighted AP = `average_precision_score` (có hoà, có trọng số) = AP trên dữ liệu nhân bản; weighted mAP = `nexar_map` | `test_weighted_ap_equals_sklearn_and_nexar_map` |

## 5. Lưu ý đã biết (từ bản khoá)
- Khoảng alert → event có trung vị 1.42 s, nên một phần mẫu dương ở mốc 1.5 s nằm trước alert, tức thuộc "unknown" theo quy tắc
  nhãn huấn luyện.
- Giao thức đánh giá V3 được giữ nguyên để so sánh được với các thí nghiệm trước, và kết quả được báo cáo riêng theo từng mốc.
- Mẫu âm của tập huấn luyện là nhãn **yếu** suy từ clip.
