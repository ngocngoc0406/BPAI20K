"""Independent K3 rater session. Never reads the coordinator key, the sampler or any model score: only the blank sheet and clips."""
from __future__ import annotations

import io
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from safedrive_v4.app.ui import intro, page  # noqa: E402
from safedrive_v4.n3_ext.k3_validation import ANSWER_FIELDS  # noqa: E402

FOLDER = Path(__file__).resolve().parents[3] / "data/n3_k3"
LABEL_VI = {"difficulty": "Độ khó đánh giá tình huống (1 rất dễ · 5 rất khó)", "lighting": "Ánh sáng",
            "small_objects": "Xe / người nhỏ hoặc ở xa", "occlusion": "Bị che khuất", "motion_blur": "Ảnh nhoè"}
VALUE_VI = {"good": "tốt", "low": "yếu", "very_low": "rất yếu", "glare": "chói", "none": "không", "some": "vài", "many": "nhiều",
            "partial": "một phần", "heavy": "nặng", "mild": "nhẹ", "severe": "nặng"}

page("Phiếu đánh giá mù")
intro("Đề tài N3-07A · phiếu mù", "Đánh giá độ khó của từng cảnh",
      "Bạn xem các clip ngắn (≈ 3,5 giây) và chấm độ khó của khung có <b>viền đỏ</b>. Bạn <b>không</b> thấy điểm của mô hình hay "
      "nguồn video, để đánh giá hoàn toàn độc lập.",
      [("Đọc hướng dẫn", "mục bên dưới"), ("Xem clip", "chú ý khung viền đỏ"), ("Chấm 5 câu", "độ khó, ánh sáng, vật nhỏ…"),
       ("Tải phiếu", "gửi lại cho điều phối viên")], kind="n3")

sheet_path = FOLDER / "annotator_sheet.csv"
if not sheet_path.exists():
    st.error("Chưa có gói đánh giá trên máy này. Hãy xin điều phối viên bộ clip và phiếu.")
    st.stop()
sheet = pd.read_csv(sheet_path, dtype=str, keep_default_na=False)
answers = st.session_state.setdefault("k3_answers", {})
history = st.session_state.setdefault("k3_history", [])
ids = list(sheet.task_id)

with st.expander("Hướng dẫn (đọc trước khi bắt đầu)"):
    st.markdown("""
- Mỗi clip dài khoảng 3,5 giây; **khung cần đánh giá có viền đỏ**.
- **Độ khó** là mức khó để *đánh giá tình huống giao thông* ở khung đó (1 rất dễ, 5 rất khó), không phải mức nguy hiểm.
- Điền ánh sáng, vật nhỏ / ở xa, che khuất, nhoè theo những gì bạn thấy. Không suy ra lỗi detector từ bóng tối hay che khuất.
- Làm **độc lập**, không trao đổi với người gán nhãn khác. Không cần làm hết; nên làm cả 200 nếu được.
- Đánh giá chỉ lưu trong phiên trình duyệt: **tải phiếu về trước khi đóng trang**, lần sau dùng ô *Khôi phục* để làm tiếp.
""")

with st.expander("Khôi phục phiếu đã tải trước đó"):
    resume = st.file_uploader("Phiếu của chính bạn (k3_answers.csv)", type=["csv"])
    if resume and st.button("Nạp các dòng đã làm"):
        try:
            previous = pd.read_csv(io.BytesIO(resume.getvalue()), dtype=str, keep_default_na=False)
            if previous.task_id.duplicated().any() or not set(previous.task_id) <= set(ids):
                raise ValueError("Mã nhiệm vụ không hợp lệ")
            restored = {}
            for record in previous.to_dict("records"):
                if not any(record[k] for k in ANSWER_FIELDS):
                    continue
                if any(record[k] not in options for k, options in ANSWER_FIELDS.items()):
                    raise ValueError("Dòng thiếu hoặc sai nhãn")
                fields = {k: record[k] for k in ANSWER_FIELDS}
                fields["notes"] = record.get("notes", "")
                fields["revision"] = int(float(record.get("revision") or 1))
                fields["annotation_seconds"] = float(record.get("annotation_seconds") or 0)
                restored[record["task_id"]] = fields
            added = 0
            for tid, fields in restored.items():
                if tid not in answers:
                    answers[tid] = fields
                    added += 1
            st.success(f"Đã nạp {added} nhiệm vụ; không ghi đè đánh giá đã có trong phiên.")
        except (KeyError, ValueError) as exc:
            st.error(str(exc))

done = len(answers)
st.progress(done / len(ids), text=f"Đã đánh giá {done}/{len(ids)} clip trong phiên này")


def next_undone(after: str | None = None) -> str | None:
    start = ids.index(after) + 1 if after in ids else 0
    for tid in ids[start:] + ids[:start]:
        if tid not in answers:
            return tid
    return None


if "k3_select" not in st.session_state:
    st.session_state.k3_select = next_undone() or ids[0]
if st.session_state.pop("k3_advance", False):
    st.session_state.k3_select = next_undone(st.session_state.k3_select) or st.session_state.k3_select

left, right = st.columns([3, 1])
task = left.selectbox("Clip", ids, key="k3_select", format_func=lambda t: f"{t} (đã làm)" if t in answers else t)
if right.button("Clip chưa làm tiếp theo", use_container_width=True):
    st.session_state.k3_advance = True
    st.rerun()
if st.session_state.get("k3_task") != task:
    st.session_state.update(k3_task=task, k3_start=time.monotonic())

clip = FOLDER / "clips" / f"{task}.mp4"
if not clip.exists():
    st.error("Thiếu clip; không gán nhãn nhiệm vụ này.")
    st.stop()
video_col, form_col = st.columns([3, 2])
video_col.video(str(clip))
with form_col.form("k3_" + task):
    fields = {}
    for key, values in ANSWER_FIELDS.items():
        old = answers.get(task, {}).get(key)
        fields[key] = st.selectbox(LABEL_VI.get(key, key), values, index=values.index(old) if old else None,
                                   format_func=lambda v: VALUE_VI.get(v, v))
    fields["notes"] = st.text_input("Ghi chú (không bắt buộc)", value=answers.get(task, {}).get("notes", ""))
    advance = st.checkbox("Sau khi lưu, chuyển sang clip chưa làm", value=True)
    if st.form_submit_button("Lưu đánh giá", type="primary", use_container_width=True):
        if all(fields[k] for k in ANSWER_FIELDS):
            previous = answers.get(task, {})
            fields["annotation_seconds"] = round(time.monotonic() - st.session_state.k3_start, 2)
            fields["revision"] = int(previous.get("revision", 0)) + 1
            answers[task] = fields
            history.append(dict(task_id=task, **fields))
            st.session_state.k3_start = time.monotonic()
            if advance and next_undone(task):
                st.session_state.k3_advance = True
                st.rerun()
            st.success("Đã ghi vào phiên. Nhớ tải phiếu trước khi đóng trang.")
        else:
            st.error("Cần điền đủ năm trường có nhãn (ghi chú không bắt buộc).")

if answers:
    out = sheet.copy()
    for tid, values in answers.items():
        for key, value in values.items():
            out.loc[out.task_id == tid, key] = value
    d1, d2 = st.columns(2)
    d1.download_button("Tải phiếu đã làm", out.to_csv(index=False), "k3_answers.csv", type="primary", use_container_width=True)
    d2.download_button("Tải lịch sử sửa", pd.DataFrame(history).to_csv(index=False), "k3_history.csv", use_container_width=True)
