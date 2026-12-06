from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import cv2  # noqa: E402
import streamlit as st  # noqa: E402

from safedrive_v4.app.ui import DEMO_CLIP, KIND_TEXT, header, level_pill, page, store_banner, stores  # noqa: E402

page("Trợ lý lái xe trực tiếp")
header("Trợ lý lái xe trực tiếp",
       "Chỉ thiết lập khi xe ĐÃ ĐỖ. Camera chỉ mở khi bạn bấm Bắt đầu. Không thao tác màn hình khi đang lái.")
ev, ts = stores()
store_banner(ev)


@st.cache_resource
def controller():
    from safedrive_v4.app.live import V4LiveController
    return V4LiveController(ev)


ctl = controller()
DEMO = "Video demo (clip đã quay, phát theo thời gian thực)"
c1, c2, c3 = st.columns([2, 2, 1])
mode = c1.radio("Nguồn", [DEMO, "Camera"], horizontal=False)
if mode == DEMO:
    from safedrive_v4.app.core import _video_of, check_not_heldout
    from safedrive_v4.frame_al.heldout_guard import HeldOutVideo
    vid = c2.text_input("Mã clip Nexar hoặc đường dẫn video", DEMO_CLIP, help="Gõ mã 5 chữ số của một video dev, ví dụ 00071. Có 1.276 video dev trong khoảng 00000–02137; 224 video held-out bị chặn.").strip()
    try:
        check_not_heldout(Path(vid).stem)
        path = vid if Path(vid).exists() else _video_of(vid)
    except HeldOutVideo:
        c2.error("Mã này là video held-out (chỉ dùng để chấm điểm cuối), không dùng làm demo. Hãy chọn một video dev khác, ví dụ 00071.")
        path = None
    kind = "demo_video"
else:
    idx = c2.number_input("Số thứ tự camera", 0, 9, 0)
    kind = c2.selectbox("Loại dữ liệu", ["live_camera_test", "real_driving"], format_func=lambda k: KIND_TEXT.get(k, k),
                        help="'Lái xe thực tế' chỉ dùng cho phiên thu thập đã có đồng ý")
c3.write("")
if not ctl.running:
    if c3.button("▶ Bắt đầu", type="primary", use_container_width=True):
        from src.live.sources import CameraSource, VideoFileSource
        if mode == DEMO:
            if not path or not Path(path).exists():
                st.error("Không tìm thấy video.")
                st.stop()
            src = VideoFileSource(path, realtime=True, loop=False)
        else:
            src = CameraSource(int(idx))
        ctl.start(src, trip_name="live" if mode != DEMO else f"demo_{Path(path).stem}", data_kind=kind)
        st.rerun()
else:
    if c3.button("■ Dừng", use_container_width=True):
        s = ctl.stop()
        st.session_state["trip_id"] = s.get("trip_id")
        st.rerun()


def live_image():
    """Smooth view: a localhost-only MJPEG stream of the source frames (native fps) with the last step's boxes drawn on them."""
    import streamlit.components.v1 as components
    if ctl.running:
        components.html(f'<img src="{ctl.stream_url()}" style="width:100%;border-radius:10px" alt="hình trực tiếp">', height=420)
    else:
        s, fr = ctl.snapshot()
        if fr is not None:
            st.image(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), caption=f"khung cuối · t = {s.get('t', 0):.1f} s", use_container_width=True)
        else:
            st.info({"stopped": "Đang dừng. Chọn nguồn rồi bấm ▶ Bắt đầu.", "starting": "Đang khởi động…"}.get(s.get("status"), f"Trạng thái: {s.get('status')}")
                    + (f" · {s.get('error')}" if s.get("error") else ""))


@st.fragment(run_every=0.5)      # text panel: 2 Hz is enough and keeps the page light
def live_panel():
    s, _ = ctl.snapshot()
    b = st.container()
    b.markdown(level_pill(s.get("level", "LOW"), s.get("cautious", False)), unsafe_allow_html=True)
    b.write("")
    if s.get("status") == "running":
        m1, m2 = b.columns(2)
        m1.metric("Xác suất rủi ro (mô hình v3)", f"{s.get('p', 0):.2f}")
        m2.metric("Độ tin cậy nhận thức", f"{s.get('reliability', 0):.2f}")
        m3, m4 = b.columns(2)
        m3.metric("Bằng chứng rủi ro (đồ thị tri thức)", f"{s.get('kg_evidence', 0):.2f}")
        m4.metric("Tốc độ xử lý", f"{s.get('fps', 0):.1f} fps")
        b.caption(f"Vật thể: {s.get('n_objects', 0)} · sự kiện: {s.get('events', 0)} · t = {s.get('t', 0):.1f} s")
        if s.get("input_reasons"):
            b.warning("Chất lượng đầu vào: " + "; ".join(s["input_reasons"]))
        if s.get("explanation"):
            b.markdown("**Vì sao (bằng chứng):** " + " | ".join(s["explanation"]))
        with b.expander("Độ trễ (ms)"):
            st.json(s.get("latency_ms", {}))
    elif s.get("status") == "error":
        b.error(s.get("error"))
        with b.expander("chi tiết"):
            st.code(s.get("trace", ""))
    elif s.get("trip_id"):
        b.success(f"Đã lưu phiên thành chuyến đi {s['trip_id']}: xem ở Bộ nhớ suýt va chạm và Báo cáo chuyến đi.")


col_img, col_panel = st.columns([3, 2])
with col_img:
    live_image()
with col_panel:
    live_panel()
