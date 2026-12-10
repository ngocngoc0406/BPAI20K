from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from safedrive_v4.app.ui import (CATEGORY_TEXT, KIND_TEXT, LEVEL_COLOR, LEVEL_STYLE, STATUS_TEXT, intro, link, page,  # noqa: E402
                                 pipeline, risk_chart, stores, tiles, video_picker)

page("Phân tích video")
intro("Phân tích video", "Cho AI xem lại cả một đoạn video",
      "Chọn video có sẵn hoặc tải video của bạn lên (mọi định dạng thông dụng). AI xem từng 0,1 giây, đánh dấu những lúc có nguy "
      "cơ va chạm và lưu lại thành một <b>chuyến đi</b> để bạn xem giải thích, xem lại và xuất báo cáo.",
      [("Chọn video", "Có sẵn, tải lên, hoặc dán đường dẫn"), ("Bấm Phân tích", "Video có sẵn: vài giây · video của bạn: ≈ độ dài video"),
       ("Đọc kết quả", "Đường nguy cơ, các lúc bị cảnh báo"), ("Đi sâu hơn", "Giải thích · xem lại · báo cáo")])
ev, ts = stores()
with st.container(border=True):
    pk = video_picker("analysis")
    if pk["mode"] == "library":
        st.caption("Video có sẵn chạy nhanh vì phần nhận diện xe / người đã được tính trước. Video của bạn được xử lý đầy đủ "
                   "(nhận diện + bám vết), mất khoảng bằng độ dài video, lâu hơn nếu máy không có GPU. Tối đa 10 phút đầu.")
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
    except Exception as e:  # noqa: BLE001  (decoder / perception failure on an unusual file: tell the user instead of a traceback)
        st.error(f"Phân tích không thành công: {e}. Hãy thử video khác hoặc chuyển video sang mp4 (H.264).")
        st.stop()

tid = st.session_state.get("trip_id")
if not tid or not (ts.root / tid / "meta.json").exists():
    st.stop()
meta, tl = ts.meta(tid), pd.DataFrame(ts.timeline(tid))
evs = sorted(ev.all(tid), key=lambda e: e.t_onset)
st.markdown("### Kết quả")
st.caption(f"Chuyến đi `{tid}` · loại dữ liệu: {KIND_TEXT.get(meta.get('data_kind'), meta.get('data_kind'))} · "
           f"phân tích mất {meta.get('analysis_wall_s', 0):.1f} s")
share = tl["level"].value_counts(normalize=True)
warn_share = share.get("MODERATE", 0) + share.get("HIGH", 0)
tiles([(f"{meta.get('duration_s', 0):.0f} s", "Độ dài đã xem", f"{len(tl)} lần đánh giá (mỗi 0,1 s)", "sys"),
       (str(len(evs)), "Lần bị cảnh báo", "mỗi lần là một sự kiện được lưu để xem lại", "warn" if evs else "sys"),
       (f"{100 * warn_share:.0f} %", "Thời gian ở mức cảnh báo", "vừa + cao", "warn" if warn_share else "sys"),
       (f"{tl['p'].max():.2f}", "Điểm nguy cơ cao nhất", f"lúc {tl.loc[tl['p'].idxmax(), 't']:.1f} s", "sys")])
if not evs:
    st.success("Không có lúc nào điểm nguy cơ vượt ngưỡng đủ lâu để cảnh báo. Lưu ý: mô hình bỏ sót phần lớn tình huống nguy hiểm, "
               "nên “không cảnh báo” không có nghĩa là chắc chắn an toàn.")

st.markdown("### Điểm nguy cơ theo thời gian")
st.plotly_chart(risk_chart(tl["t"], tl["p"], 260, [(e.t_onset, e.t_end) for e in evs]), use_container_width=True)
st.caption("Đường xanh = điểm nguy cơ (0 = an toàn, 1 = rất nguy hiểm). Vượt **ngưỡng vừa** / **ngưỡng cao** liên tục 0,3 s thì "
           "hệ thống cảnh báo. Vùng đỏ nhạt = các lúc đã cảnh báo.")
# coloured strip of levels
strip = "".join(f'<div title="{r.t:.1f} s" style="flex:1;background:{LEVEL_COLOR.get(r.level, "#475569")}"></div>' for r in tl.itertuples())
st.markdown(f'<div style="display:flex;height:14px;border-radius:6px;overflow:hidden;border:1px solid #24304d">{strip}</div>',
            unsafe_allow_html=True)
st.caption("Dải màu = mức của từng thời điểm: " + " · ".join(f"{LEVEL_STYLE[k][1]} ({100 * share.get(k, 0):.0f} %)"
                                                              for k in LEVEL_STYLE if share.get(k, 0) > 0))

if evs:
    st.markdown("### Các lần bị cảnh báo")
    for e in evs:
        with st.container(border=True):
            a, b, c = st.columns([1.2, 3, 1.3])
            a.markdown(f'<span class="sd-badge" style="background:{LEVEL_COLOR.get(e.level_peak, "#64748b")}">'
                       f'{LEVEL_STYLE.get(e.level_peak, ("", e.level_peak))[1]}</span>', unsafe_allow_html=True)
            a.caption(f"{e.t_onset:.1f} – {e.t_end:.1f} s")
            b.markdown(f"**{CATEGORY_TEXT.get(e.category, e.category)}** · điểm cao nhất {e.p_peak:.2f}"
                       + (" · *độ tin cậy thấp*" if e.cautious else ""))
            b.caption(e.explanation[0] if e.explanation else "Không có luật suy luận nào kích hoạt; chỉ có mô hình chấm điểm cao.")
            c.caption(f"Trạng thái: {STATUS_TEXT.get(e.status, e.status)}")
    st.markdown("**Bước tiếp theo**")
    l1, l2, l3 = st.columns(3)
    with l1:
        link("views/4_Risk_Explanation.py", "Vì sao bị cảnh báo?", ":material/psychology:")
    with l2:
        link("views/5_Near_Miss_Memory.py", "Xem lại & xác nhận sự kiện", ":material/history:")
    with l3:
        link("views/6_Trip_Report.py", "Báo cáo chuyến đi", ":material/description:")

with st.expander("Chi tiết kỹ thuật (độ tin cậy nhận thức, bằng chứng đồ thị tri thức)"):
    chart = tl.set_index("t")[["p", "reliability", "kg_risk_expectation"]].rename(
        columns={"p": "xác suất rủi ro (v3)", "reliability": "độ tin cậy nhận thức", "kg_risk_expectation": "bằng chứng rủi ro (KG)"})
    st.line_chart(chart, height=220)
    st.caption("Xác suất rủi ro: mô hình v3 đóng băng · độ tin cậy nhận thức: kỳ vọng subjective logic (chỉ để hiển thị) · "
               "bằng chứng rủi ro (KG): ý kiến theo thời gian của đồ thị tri thức")
    if evs:
        st.dataframe(pd.DataFrame([{"sự kiện": e.event_id, "từ (s)": round(e.t_onset, 1), "đến (s)": round(e.t_end, 1),
                                    "loại": CATEGORY_TEXT.get(e.category, e.category), "p": round(e.p_peak, 2),
                                    "bằng chứng KG": round(e.kg_evidence_peak, 2), "thận trọng": e.cautious, "clip": e.clip_status}
                                   for e in evs]), hide_index=True, use_container_width=True)
