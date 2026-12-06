from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from safedrive_v4.app.ui import (CATEGORY_TEXT, DEMO_CLIP, KIND_TEXT, LEVEL_STYLE, STATUS_TEXT, header, page, pipeline,  # noqa: E402
                                 store_banner, stores)

page("Phân tích video")
header("Phân tích video", "Phân tích trọn một video: đồ thị cảnh, suy luận, rủi ro và giải thích cho từng bước 0,1 giây.")
ev, ts = stores()
store_banner(ev)
NEXAR, FILE, UPLOAD = ("Clip demo Nexar (nhanh: phần nhận thức đã có sẵn trong cache)",
                       "File video trên máy này (chạy đầy đủ nhận thức: YOLO + ByteTrack)", "Tải video lên")
src = st.radio("Đầu vào", [NEXAR, FILE, UPLOAD], horizontal=False)
if src == NEXAR:
    vid = st.text_input("Mã clip Nexar", DEMO_CLIP, help="Gõ mã 5 chữ số của một video dev, ví dụ 00071. Có 1.276 video dev trong khoảng 00000–02137; 224 video held-out bị chặn.")
    if st.button("Phân tích", type="primary"):
        from safedrive_v4.app.core import analyze_cached
        from safedrive_v4.frame_al.heldout_guard import HeldOutVideo
        try:
            with st.spinner("Đồ thị cảnh · suy luận · rủi ro · giải thích…"):
                r = analyze_cached(vid.strip(), ev, pipeline())
            st.session_state["trip_id"] = r["trip_id"]
        except HeldOutVideo:
            st.error("Mã này là video held-out (chỉ dùng để chấm điểm cuối), không dùng làm demo. Hãy chọn một video dev khác, ví dụ 00071.")
        except FileNotFoundError:
            st.error(f"Không có clip {vid.strip()}: mã gồm 5 chữ số trong khoảng 00000–02137.")
else:
    path = None
    if src == FILE:
        path = st.text_input("Đường dẫn tới file video", "")
    else:
        up = st.file_uploader("Video dashcam", type=["mp4", "avi", "mov", "mkv"])
        if up is not None:
            tmp = ev.root / "uploads"
            tmp.mkdir(parents=True, exist_ok=True)
            path = str(tmp / up.name)
            Path(path).write_bytes(up.getbuffer())
    kind = st.selectbox("Loại dữ liệu", ["demo_video", "controlled_test", "real_driving"], format_func=lambda k: KIND_TEXT.get(k, k),
                        help="'Lái xe thực tế' chỉ dùng cho video thu thập đã có đồng ý; loại khác không bao giờ được tính là lái xe thực tế")
    if st.button("Phân tích", type="primary", disabled=not path):
        if not Path(path).exists():
            st.error("Không tìm thấy file.")
            st.stop()
        from safedrive_v4.app.core import analyze_video
        bar = st.progress(0.0, "đang bắt đầu")
        from safedrive_v4.frame_al.heldout_guard import HeldOutVideo
        try:
            r = analyze_video(path, ev, kind, pipeline(), lambda f, m: bar.progress(min(max(f, 0.0), 1.0), m))
        except HeldOutVideo:
            st.error("Mã này là video held-out (chỉ dùng để chấm điểm cuối), không dùng làm demo. Hãy chọn một video dev khác, ví dụ 00071.")
            st.stop()
        bar.progress(1.0, "xong")
        st.session_state["trip_id"] = r["trip_id"]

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
