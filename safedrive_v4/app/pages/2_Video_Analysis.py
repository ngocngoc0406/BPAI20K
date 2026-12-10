from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from safedrive_v4.app.ui import (CATEGORY_TEXT, KIND_TEXT, LEVEL_STYLE, STATUS_TEXT, header, page, pipeline,  # noqa: E402
                                 stores, video_picker)

page("Phân tích video")
header("Phân tích video", "Chọn một video bất kỳ: AI xem toàn bộ, đánh dấu những lúc nguy hiểm và giải thích vì sao.")
ev, ts = stores()
with st.container(border=True):
    pk = video_picker("analysis")
    if pk["mode"] == "library":
        st.caption("Video có sẵn chạy nhanh: phần nhận diện vật thể đã được tính trước. Video của bạn chạy đầy đủ (YOLO + ByteTrack), "
                   "mất khoảng bằng độ dài video hoặc lâu hơn nếu máy không có GPU.")
    _, bcol = st.columns([3, 1])
    go_ = bcol.button("Phân tích", type="primary", use_container_width=True, disabled=not pk["path"])
if go_:
    from safedrive_v4.frame_al.heldout_guard import HeldOutVideo
    try:
        if pk["mode"] == "library":
            from safedrive_v4.app.core import analyze_cached
            with st.spinner(f"Đang phân tích video {pk['video_id']}…"):
                r = analyze_cached(pk["video_id"], ev, pipeline())
        else:
            if not Path(pk["path"]).exists():
                st.error("Không tìm thấy file.")
                st.stop()
            from safedrive_v4.app.core import analyze_video
            bar = st.progress(0.0, "đang bắt đầu")
            r = analyze_video(pk["path"], ev, pk["kind"], pipeline(), lambda f, m: bar.progress(min(max(f, 0.0), 1.0), m))
            bar.progress(1.0, "xong")
        st.session_state["trip_id"] = r["trip_id"]
    except HeldOutVideo:
        st.error("Video này được giữ riêng để chấm điểm cuối, không dùng trong app. Hãy chọn video khác.")
        st.stop()
    except FileNotFoundError:
        st.error("Không tìm thấy dữ liệu cho video này.")
        st.stop()

tid = st.session_state.get("trip_id")
if tid:
    meta, tl = ts.meta(tid), pd.DataFrame(ts.timeline(tid))
    st.success(f"Chuyến đi {tid}: {meta['n_events'] if 'n_events' in meta else 0} sự kiện · phân tích mất {meta.get('analysis_wall_s', 0):.1f} s "
               f"cho {meta.get('duration_s', 0):.0f} s video · loại dữ liệu: {KIND_TEXT.get(meta.get('data_kind'), meta.get('data_kind'))}")
    st.subheader("Diễn biến rủi ro theo thời gian")
    chart = tl.set_index("t")[["p", "reliability", "kg_risk_expectation"]].rename(
        columns={"p": "xác suất rủi ro", "reliability": "độ tin cậy nhận thức", "kg_risk_expectation": "bằng chứng rủi ro (KG)"})
    st.line_chart(chart, height=240)
    st.caption("Xác suất rủi ro: từ mô hình v3 đóng băng · độ tin cậy nhận thức: kỳ vọng subjective logic (chỉ để hiển thị) · "
               "bằng chứng rủi ro (KG): ý kiến theo thời gian của đồ thị tri thức")
    counts = tl["level"].value_counts()
    cols = st.columns(max(1, sum(k in LEVEL_STYLE for k in counts.index)))
    for c, (k, v) in zip(cols, [(k, v) for k, v in counts.items() if k in LEVEL_STYLE]):
        c.metric(LEVEL_STYLE[k][1], f"{100 * v / len(tl):.1f} %", f"{v} bước", delta_color="off")
    evs = ev.all(tid)
    if evs:
        st.subheader("Sự kiện")
        st.dataframe(pd.DataFrame([{"sự kiện": e.event_id, "từ (s)": round(e.t_onset, 1), "đến (s)": round(e.t_end, 1),
                                    "loại": CATEGORY_TEXT.get(e.category, e.category), "mức cao nhất": LEVEL_STYLE.get(e.level_peak, ("", e.level_peak))[1],
                                    "p": round(e.p_peak, 2), "bằng chứng KG": round(e.kg_evidence_peak, 2), "thận trọng": e.cautious,
                                    "trạng thái": STATUS_TEXT.get(e.status, e.status), "clip": e.clip_status} for e in evs]),
                     hide_index=True, use_container_width=True)
        st.caption("Mở một sự kiện ở trang Giải thích rủi ro hoặc Bộ nhớ suýt va chạm.")
