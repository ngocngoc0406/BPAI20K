"""Live driving assistant: pick a source, press start, watch the road view and a plain-language risk panel."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import cv2  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from safedrive_v4.app.ui import LEVEL_COLOR, LEVEL_STYLE, PUBLIC_DEMO, head, open_page, page, path_vi, stores, video_picker  # noqa: E402

page("Giám sát trực tiếp")
head("Giám sát trực tiếp")
ev, ts = stores()

MEANING = {"LOW": "Không có gì đáng lo lúc này.", "MODERATE": "Có phương tiện cần để ý.",
           "HIGH": "Tình huống có thể dẫn đến va chạm. Hãy chú ý phía trước.",
           "INSUFFICIENT_EVIDENCE": "Có dấu hiệu nhưng AI chưa đủ chắc chắn.",
           "DEGRADED_INPUT": "Hình ảnh tối, mờ hoặc rung: không nên tin kết quả lúc này."}
CSS = """<style>
.lv-card {border-radius: 14px; padding: 18px 20px; color: #fff; margin-bottom: 12px;}
.lv-card .t {font-size: 1.7rem; font-weight: 800; line-height: 1.2;}
.lv-card .d {font-size: 1rem; opacity: .95; margin-top: 4px;}
.gauge {position: relative; height: 18px; border-radius: 9px; margin: 34px 0 34px 0;
  background: linear-gradient(90deg, #22c55e 0%, #22c55e var(--m), #f59e0b var(--m), #f59e0b var(--h), #ef4444 var(--h), #ef4444 100%);}
.gauge .mark {position: absolute; top: -6px; width: 4px; height: 30px; background: #f8fafc; border-radius: 2px; box-shadow: 0 0 6px #000;}
.gauge .mark .lbl {position: absolute; top: -24px; left: 50%; transform: translateX(-50%); white-space: nowrap; font-weight: 700;
  font-size: .95rem; color: #0f172a;}
.gauge .tick {position: absolute; top: 22px; font-size: .78rem; color: #334155; transform: translateX(-50%); white-space: nowrap;}
.mini {background: #ffffff; border: 1px solid #d6dde8; border-radius: 10px; padding: 10px 12px; text-align: center;}
.mini .v {font-size: 1.35rem; font-weight: 700;} .mini .k {font-size: .82rem; color: #334155;}
</style>"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource
def controller():
    from safedrive_v4.app.live import V4LiveController
    return V4LiveController(ev)


ctl = controller()

# ---- 1. source --------------------------------------------------------------------------------------------------------
with st.container(border=True):
    pk = video_picker("live", disabled=ctl.running, camera=True)
    _, pcol, bcol = st.columns([2, 1, 1])
    if not ctl.running:
        ready = pk["mode"] == "camera" or bool(pk["path"])
        if bcol.button("Bắt đầu", icon=":material/play_arrow:", type="primary", use_container_width=True, disabled=not ready):
            from src.live.sources import CameraSource, VideoFileSource
            if pk["mode"] == "camera":
                src = CameraSource(pk["camera_idx"])
            else:
                if not Path(pk["path"]).exists():
                    st.error("Không tìm thấy video.")
                    st.stop()
                src = VideoFileSource(pk["path"], realtime=True, loop=False)
            ctl.start(src, trip_name=pk["label"] or "live", data_kind=pk["kind"])
            st.rerun()
    else:
        if ctl.paused:
            if pcol.button("Tiếp tục", icon=":material/play_arrow:", use_container_width=True):
                ctl.resume()
                st.rerun()
        elif pcol.button("Tạm dừng", icon=":material/pause:", use_container_width=True, disabled=pk["mode"] == "camera",
                         help="Chỉ với video. Camera: dùng Kết thúc & lưu."):
            ctl.pause()
            st.rerun()
        if bcol.button("Kết thúc & lưu", icon=":material/stop:", use_container_width=True):
            s = ctl.stop()
            st.session_state["trip_id"] = s.get("trip_id")
            st.rerun()


# ---- 2. view + panel --------------------------------------------------------------------------------------------------
def live_image():
    """Localhost-only MJPEG stream of the source frames (native fps) with the last step's boxes drawn on them."""
    import streamlit.components.v1 as components
    if ctl.running and PUBLIC_DEMO:     # online demo: the MJPEG server is bound to the server's localhost, so push frames instead
        live_frames()
    elif ctl.running:
        fr = ctl.display_frame()
        portrait = fr is not None and fr.shape[0] > fr.shape[1]
        if portrait:      # phone video held upright: fit the height instead of the width so the whole frame stays visible
            components.html(f'<div style="text-align:center"><img src="{ctl.stream_url()}" style="height:620px;max-width:100%;'
                            f'border-radius:12px" alt="hình trực tiếp"></div>', height=630)
        else:
            components.html(f'<img src="{ctl.stream_url()}" style="width:100%;border-radius:12px" alt="hình trực tiếp">', height=430)
    else:
        s, fr = ctl.snapshot()
        if fr is not None:
            portrait = fr.shape[0] > fr.shape[1]
            st.image(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), caption=f"Khung hình cuối · giây {s.get('t', 0):.1f}",
                     width=340 if portrait else None, use_container_width=not portrait)
        else:
            st.markdown('<div class="sd-problem" style="text-align:center;padding:70px 20px"><div class="t">Chưa chạy</div>'
                        '<div class="d">Chọn nguồn hình ảnh ở trên rồi bấm <b>Bắt đầu</b>.</div></div>', unsafe_allow_html=True)


@st.fragment(run_every=0.25)
def live_frames():
    fr = ctl.display_frame()
    if fr is not None:
        portrait = fr.shape[0] > fr.shape[1]
        st.image(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), width=340 if portrait else None, use_container_width=not portrait)


def gauge(p: float, mod: float, high: float) -> str:
    pct = lambda x: f"{100 * min(max(x, 0), 1):.1f}%"  # noqa: E731
    return (f'<div class="gauge" style="--m:{pct(mod)};--h:{pct(high)}">'
            f'<div class="mark" style="left:calc({pct(p)} - 2px)"><span class="lbl">{p:.2f}</span></div>'
            f'<span class="tick" style="left:{pct(mod)};transform:translateX(-100%)">vừa từ {mod:.2f} ▸</span>'
            f'<span class="tick" style="left:{pct(high)};transform:translateX(4px)">◂ cao từ {high:.2f}</span></div>')


def history_chart(hist, mod, high):
    fig = go.Figure()
    if hist:
        t0 = hist[-1][0]
        fig.add_trace(go.Scatter(x=[t - t0 for t, _ in hist], y=[p for _, p in hist], mode="lines", line=dict(color="#0284c7", width=3),
                                 hoverinfo="skip", showlegend=False))
    for y, col, lab, pos in ((mod, "#f59e0b", "ngưỡng vừa", "bottom left"), (high, "#ef4444", "ngưỡng cao", "top left")):
        fig.add_hline(y=y, line=dict(color=col, dash="dash", width=1.5), annotation_text=lab, annotation_position=pos,
                      annotation_font_color=col)
    fig.update_xaxes(range=[-30, 0], title="giây trước", ticksuffix=" s")
    fig.update_yaxes(range=[0, 1], title="điểm nguy cơ")
    fig.update_layout(height=200, margin=dict(l=0, r=0, t=6, b=0), template="plotly_white", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(size=12))
    return fig


@st.fragment(run_every=0.5)      # 2 Hz is enough for the text panel and keeps the page light
def live_panel():
    s, _ = ctl.snapshot()
    status = s.get("status")
    if status == "running":
        lvl = s.get("level", "LOW")
        txt = LEVEL_STYLE.get(lvl, ("", lvl))[1]
        st.markdown(f'<div class="lv-card" style="background:{LEVEL_COLOR.get(lvl, "#475569")}"><div class="t">{txt}</div>'
                    f'<div class="d">{MEANING.get(lvl, "")}{" AI chưa thật chắc chắn." if s.get("cautious") else ""}</div></div>',
                    unsafe_allow_html=True)
        p, mod, high = s.get("p", 0.0), s.get("thr_moderate", 0.5), s.get("thr_high", 0.7)
        st.markdown("**Điểm nguy cơ lúc này**")
        st.markdown(gauge(p, mod, high), unsafe_allow_html=True)
        st.plotly_chart(history_chart(s.get("history", []), mod, high), use_container_width=True, config={"displayModeBar": False})
        rel = s.get("reliability", 0.0)
        rel_txt = "Tốt" if rel >= 0.7 else ("Trung bình" if rel >= 0.45 else "Kém")
        m = st.columns(4)
        for col, v, k in zip(m, [s.get("n_objects", 0), f"{p:.2f}", f"{s.get('mi', 0.0):.3f}", rel_txt],
                             ["vật thể đang theo dõi", "xác suất dự đoán (V3)", "độ bất định (MI)", "chất lượng hình ảnh"]):
            col.markdown(f'<div class="mini"><div class="v">{v}</div><div class="k">{k}</div></div>', unsafe_allow_html=True)
        if s.get("input_reasons"):
            st.warning("Hình ảnh chưa tốt: " + "; ".join(s["input_reasons"]))
        if s.get("explanation"):
            st.markdown("**Vì sao cảnh báo:** " + "; ".join(dict.fromkeys(path_vi(x) for x in s["explanation"])))
        with st.expander("Thông số kỹ thuật"):
            st.write({"điểm mô hình V3 (p)": round(p, 3), "ngưỡng vừa (20 báo động giả/giờ trên dev)": round(mod, 3),
                      "ngưỡng cao (10 báo động giả/giờ trên dev)": round(high, 3), "độ tin cậy nhận thức": round(rel, 3),
                      "bằng chứng đồ thị tri thức": round(s.get("kg_evidence", 0.0), 3), "tốc độ xử lý (khung/giây)": round(s.get("fps", 0.0), 1),
                      "giây trong video": round(s.get("t", 0.0), 1)})
            st.json(s.get("latency_ms", {}))
    elif status == "paused":
        st.markdown('<div class="lv-card" style="background:#475569"><div class="t">Đã tạm dừng</div>'
                    '<div class="d">Không phân tích khung hình nào trong lúc tạm dừng. Bấm Tiếp tục để chạy lại '
                    '(lịch sử bám vết được khởi động lại).</div></div>', unsafe_allow_html=True)
    elif status == "error":
        st.error(s.get("error"))
        with st.expander("Chi tiết lỗi"):
            st.code(s.get("trace", ""))
    elif status == "starting":
        st.info("Đang khởi động mô hình và nguồn hình ảnh…")
    elif s.get("trip_id"):
        st.markdown('<div class="lv-card" style="background:#14532d"><div class="t">Đã lưu phiên</div>'
                    f'<div class="d">{s.get("events", 0)} lần cảnh báo trong phiên này. Xem lại từng khoảnh khắc hoặc tải báo cáo.</div></div>',
                    unsafe_allow_html=True)
        a, b = st.columns(2)
        if a.button("Xem sự kiện của phiên", use_container_width=True):
            open_page("views/events.py", _tab_em="Sự kiện")
        if b.button("Mở trong Phân tích video", use_container_width=True):
            open_page("views/analysis.py", trip_id=s["trip_id"], _tab_va="Dòng thời gian")
        st.caption(f"Mã chuyến đi: {s['trip_id']}")
    else:
        pass


col_img, col_panel = st.columns([3, 2], gap="large")
with col_img:
    live_image()
with col_panel:
    live_panel()
