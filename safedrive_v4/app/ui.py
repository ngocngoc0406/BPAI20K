"""Shared UI helpers of the single SafeDrive AI V4 app (state, drawing, scene-graph figure, wording)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from safedrive_v4.app.core import TripStore
from safedrive_v4.event_memory.store import EventStore

# Vietnamese UI. Stored data, PDF / JSON exports and internal values stay in English (stable keys; the PDF font has no
# Vietnamese glyphs).
LEVEL_STYLE = {"LOW": ("", "Rủi ro thấp"), "MODERATE": ("", "Rủi ro vừa"), "HIGH": ("", "Rủi ro cao"),
               "INSUFFICIENT_EVIDENCE": ("", "Thiếu bằng chứng"), "DEGRADED_INPUT": ("", "Đầu vào kém")}
LEVEL_COLOR = {"LOW": "#22c55e", "MODERATE": "#f59e0b", "HIGH": "#ef4444", "INSUFFICIENT_EVIDENCE": "#94a3b8",
               "DEGRADED_INPUT": "#475569"}
CATEGORY_TEXT = {"potential_near_miss": "Có thể suýt va chạm (cần xem lại)", "risk_event": "Sự kiện rủi ro", "uncertain": "Không chắc chắn",
                 "near_miss": "Suýt va chạm (đã xác nhận)", "collision": "Va chạm (đã xác nhận có bằng chứng)",
                 "normal": "Bình thường (báo động giả)"}
STATUS_TEXT = {"unreviewed": "chưa xem", "confirmed": "đã xác nhận", "rejected": "đã bác bỏ", "relabelled": "đã gán lại nhãn"}
KIND_TEXT = {"demo_video": "video demo", "controlled_test": "thử nghiệm có kiểm soát", "real_driving": "lái xe thực tế",
             "live_camera_test": "thử camera trực tiếp"}
DISCLAIMER_VI = ("SafeDrive AI là nguyên mẫu nghiên cứu giúp người lái nhận biết và xem lại rủi ro. Hệ thống không phanh, không đánh "
                 "lái, không điều khiển xe, không phải ADAS được chứng nhận và không thể ngăn tai nạn. Sự kiện là đầu ra của mô hình "
                 "trên tín hiệu ảnh, chưa phải sự cố đã kiểm chứng nếu chưa có người xác nhận. Khoảng cách, tốc độ và TTC là ước "
                 "lượng trên ảnh, không phải đo vật lý.")
DEMO_CLIP = "00071"      # DEV video (held-out clips such as 00063 are not used as the default demo)

CSS = """
<style>
html, body, [class*="st-"] {font-size: 16px;}
.block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1280px;}
.stMarkdown p, .stMarkdown li {line-height: 1.65;}
h1 {font-size: 2rem !important; font-weight: 700; letter-spacing: -0.3px; margin-bottom: 0.2rem;}
h2 {font-size: 1.45rem !important;}
h3 {font-size: 1.2rem !important; font-weight: 600; margin-top: 1.6rem; padding-bottom: 6px; border-bottom: 1px solid #1f2a44;}
div[data-testid="stCaptionContainer"] p {color: #b4c0da; font-size: 0.9rem; line-height: 1.55;}
div[data-testid="stMetric"] {background: #121a2e; border: 1px solid #24304d; border-radius: 10px; padding: 12px 16px;}
div[data-testid="stMetricLabel"] p {font-size: 0.88rem; color: #b4c0da;}
div[data-testid="stMetricValue"] {font-size: 1.6rem; font-weight: 600;}
section[data-testid="stSidebar"] {background: #0e1528; border-right: 1px solid #1f2a44;}
section[data-testid="stSidebar"] a span {font-size: 0.95rem;}
div[data-testid="stDataFrame"] {border: 1px solid #24304d; border-radius: 8px;}
div[data-testid="stExpander"] details {border: 1px solid #24304d; border-radius: 8px;}
button[data-baseweb="tab"] p {font-size: 1rem; font-weight: 600;}
.stButton button, .stDownloadButton button, .stFormSubmitButton button {border-radius: 8px; font-weight: 600;}
div[data-testid="stAlert"] p {line-height: 1.55;}
.sd-badge {display: inline-block; padding: 5px 14px; border-radius: 6px; font-weight: 700; font-size: 1.05rem; color: #fff;}
.sd-card {background: #121a2e; border: 1px solid #24304d; border-radius: 10px; padding: 14px 18px; margin-bottom: 10px;}
.sd-sub {color: #b4c0da; font-size: 1rem; line-height: 1.55; margin-top: -0.2rem; margin-bottom: 1.4rem;}
</style>
"""


def page(title: str, icon: str = ":material/shield:") -> None:
    try:
        st.set_page_config(page_title=f"SafeDrive AI V4 · {title}", page_icon=icon, layout="wide")
    except st.errors.StreamlitAPIException:      # already set by the navigation entry point
        pass
    st.markdown(CSS, unsafe_allow_html=True)
    st.sidebar.markdown("### SafeDrive AI V4")
    st.sidebar.caption("Trợ lý an toàn lái xe (nguyên mẫu nghiên cứu)")
    with st.sidebar.expander("Lưu ý quan trọng"):
        st.caption(DISCLAIMER_VI)


def header(title: str, subtitle: str = "") -> None:
    st.title(title)
    if subtitle:
        st.markdown(f'<div class="sd-sub">{subtitle}</div>', unsafe_allow_html=True)


def level_pill(level: str, cautious: bool = False) -> str:
    """Coloured HTML badge for a warning level (use with unsafe_allow_html=True)."""
    icon, txt = LEVEL_STYLE.get(level, ("", level))
    extra = " · độ tin cậy thấp" if cautious else ""
    return f'<span class="sd-badge" style="background:{LEVEL_COLOR.get(level, "#64748b")}">{txt}{extra}</span>'


@st.cache_resource
def stores() -> tuple[EventStore, TripStore]:
    ev = EventStore()
    return ev, TripStore(ev)


@st.cache_resource
def pipeline():
    from safedrive_v4.pipeline import V3ReadOnlyModel, V4Pipeline
    return V4Pipeline(V3ReadOnlyModel())


def store_banner(ev: EventStore) -> None:
    if not ev.encrypted:
        st.caption(f"Dữ liệu lưu tại `{ev.root}` (thư mục thường, không mã hoá). Clip từ video demo / video tải lên được lưu; "
                   "clip từ camera trực tiếp chỉ được lưu khi có ổ mã hoá.")


def level_badge(level: str, cautious: bool = False) -> str:
    icon, txt = LEVEL_STYLE.get(level, ("", level))
    return f"**{txt}**" + (" · *độ tin cậy thấp (nhận thức không chắc chắn)*" if cautious else "")


def pick_trip(ts: TripStore, key: str = "trip") -> str | None:
    trips = ts.list()
    if not trips:
        st.info("Chưa có chuyến đi nào: hãy phân tích một video (Phân tích video) hoặc chạy Trợ lý lái xe trực tiếp.")
        return None
    labels = {t["trip_id"]: f"{t.get('name')} · {t.get('created', '')[:16]} · {KIND_TEXT.get(t.get('data_kind'), t.get('data_kind'))} · "
                            f"{t.get('n_events', 0)} sự kiện" for t in trips}
    default = st.session_state.get("trip_id")
    ids = list(labels)
    return st.selectbox("Chuyến đi", ids, index=ids.index(default) if default in ids else 0, format_func=labels.get, key=key)


def frame_at(video: str | None, t: float, width: int = 640):
    if not video or not Path(video).exists():
        return None
    from src.preprocessing.frame_extractor import resize_width
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, fr = cap.read()
    cap.release()
    return resize_width(fr, width) if ok else None


def draw(img, snap, highlight: set[str]):
    h, w = img.shape[:2]
    out = img.copy()
    cv2.rectangle(out, (int(0.3 * w), int(0.35 * h)), (int(0.7 * w), h - 1), (255, 160, 80), 1)
    for n in snap.nodes.values():
        if n.bounding_box is None:
            continue
        a, b, c, d = n.bounding_box
        col = (60, 60, 255) if n.node_id in highlight else ((0, 200, 255) if n.visibility_status != "visible" else (60, 220, 60))
        cv2.rectangle(out, (int(a * w), int(b * h)), (int(c * w), int(d * h)), col, 2)
        cv2.putText(out, f"{n.node_type} #{n.object_id}", (int(a * w), max(12, int(b * h) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def graph_figure(snap, highlight: set[str]):
    import plotly.graph_objects as go
    pos = {"ego": (0.5, 1.05)}
    for n in snap.nodes.values():
        if n.center_point is not None:
            pos[n.node_id] = tuple(n.center_point)
    fig = go.Figure()
    for e in snap.edges:
        if e.relation_type == "LOCATED_IN" or e.source_node not in pos or e.target_node not in pos:
            continue
        (xa, ya), (xb, yb) = pos[e.source_node], pos[e.target_node]
        hot = e.source_node in highlight or e.target_node in highlight
        op = e.opinion or {}
        fig.add_trace(go.Scatter(x=[xa, xb], y=[ya, yb], mode="lines", line=dict(width=1 + 4 * e.confidence, color="crimson" if hot else "gray"),
                                 hoverinfo="text", showlegend=False,
                                 text=f"{e.relation_type} · từ {e.temporal_validity.get('first_seen', 0):.1f}s · niềm tin {op.get('belief', 0):.2f} "
                                      f"bất định {op.get('uncertainty', 1):.2f} · {e.evidence_features}"))
        fig.add_annotation(x=(xa + xb) / 2, y=(ya + yb) / 2, text=e.relation_type, showarrow=False, font=dict(size=9))
    xs, ys, tx, cs = [], [], [], []
    for nid, (x, y) in pos.items():
        n = snap.nodes.get(nid)
        xs.append(x), ys.append(y)
        tx.append("Xe mình" if nid == "ego" else f"{n.node_type} #{n.object_id}")
        cs.append("crimson" if nid in highlight else ("royalblue" if nid == "ego" else "seagreen"))
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers+text", text=tx, textposition="top center", marker=dict(size=12, color=cs), showlegend=False))
    fig.update_yaxes(autorange="reversed", visible=False)
    fig.update_xaxes(visible=False, range=[-0.05, 1.05])
    fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0))
    return fig


@st.cache_data(show_spinner=False)
def replay_graph(trip_id: str, step: int, _ts_key: str = ""):
    """Rebuild the scene graph of a stored trip up to `step` (tracks + cache-free replay: camera transforms not stored -> identity
    when no cache exists; for Nexar trips the v3 cache is used so the replay is identical to the analysis)."""
    from safedrive_v4.config import load_config
    from safedrive_v4.reasoning.uncertain_engine import UncertainReasoningEngine
    from safedrive_v4.scene_graph.builder import SceneGraphBuilder, video_steps
    ev, ts = stores()
    meta = ts.meta(trip_id)
    cfg = load_config()
    from safedrive_v4.scene_graph.approaching_stabilizer import ApproachingEdgeReplacer
    b, e = SceneGraphBuilder(cfg), UncertainReasoningEngine(cfg)
    stab = ApproachingEdgeReplacer(cfg)          # same stabilised APPROACHING edges as the analysis pipeline (V3ReadOnlyModel)
    feat = ts.features(trip_id)
    if feat is not None:
        gen = video_steps(feat)        # identical to the analysis
    else:                              # live trips: tracks + per-step camera transform + scene channels (replay.npz)
        tr = ts.tracks(trip_id)
        rp = ts.root / trip_id / "replay.npz"
        if tr is None or not rp.exists():
            return None, None
        z = np.load(rp)
        H, S, cols = z["H"], z["scene"], [str(c) for c in z["scene_cols"]]
        gen = ((s, float(z["times"][s]), tr[tr[:, 0] == s][:, 1:8], H[s].reshape(3, 3), dict(zip(cols, map(float, S[s]))))
               for s in range(len(H)))
    snap = res = None
    for s, t, d, M, sc in gen:
        snap = b.update(s, t, d, M, sc)
        stab.apply(snap)
        res = e.evaluate(snap)
        if s >= step:
            break
    return snap, res
