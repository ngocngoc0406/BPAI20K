"""Shared UI helpers of the single SafeDrive AI V4 app (state, drawing, scene-graph figure, wording)."""
from __future__ import annotations

import os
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
LEVEL_COLOR = {"LOW": "#22c55e", "MODERATE": "#f59e0b", "HIGH": "#ef4444", "INSUFFICIENT_EVIDENCE": "#64748b",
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
DEMO_CLIP = "00019"      # DEV video (held-out clips such as 00063 are not used as the default demo)

CSS = """
<style>
html, body, [class*="st-"] {font-size: 18px;}
.stApp {color: #0f172a;}
.block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1200px;}
.stMarkdown p, .stMarkdown li {line-height: 1.7; color: #0f172a;}
h1 {font-size: 2rem !important; font-weight: 700; letter-spacing: -0.3px; margin-bottom: 0.2rem;}
h2 {font-size: 1.45rem !important;}
h3 {font-size: 1.35rem !important; font-weight: 600; margin-top: 1.6rem; padding-bottom: 6px; border-bottom: 1px solid #e2e8f0;}
div[data-testid="stCaptionContainer"] p {color: #334155; font-size: 0.95rem; line-height: 1.55;}
div[data-testid="stMetric"] {background: #ffffff; border: 1px solid #d6dde8; border-radius: 10px; padding: 12px 16px;}
div[data-testid="stMetricLabel"] p {font-size: 0.88rem; color: #334155;}
div[data-testid="stMetricValue"] {font-size: 1.9rem; font-weight: 700;}
section[data-testid="stSidebar"] {background: #f8fafc; border-right: 1px solid #e2e8f0;}
section[data-testid="stSidebar"] a span {font-size: 1.02rem; color: #0f172a;}
div[data-testid="stDataFrame"] {border: 1px solid #d6dde8; border-radius: 8px;}
div[data-testid="stExpander"] details {border: 1px solid #d6dde8; border-radius: 8px;}
button[data-baseweb="tab"] p {font-size: 1rem; font-weight: 600;}
.stButton button, .stDownloadButton button, .stFormSubmitButton button {border-radius: 8px; font-weight: 600;}
div[data-testid="stAlert"] p {line-height: 1.55;}
.sd-badge {display: inline-block; padding: 5px 14px; border-radius: 6px; font-weight: 700; font-size: 1.05rem; color: #fff;}
.sd-card {background: #ffffff; border: 1px solid #d6dde8; border-radius: 10px; padding: 14px 18px; margin-bottom: 10px;}
.sd-sub {color: #334155; font-size: 1rem; line-height: 1.55; margin-top: -0.2rem; margin-bottom: 1.4rem;}
.sd-hero {padding: 26px 32px; border-radius: 16px; border: 1px solid #d6dde8; margin-bottom: 18px;
  background: radial-gradient(900px 260px at 0% 0%, rgba(56,189,248,.12), transparent),
              radial-gradient(700px 240px at 100% 100%, rgba(168,85,247,.08), transparent), #f8fafc;}
.sd-hero .eyebrow {color: #0369a1; font-size: .8rem; font-weight: 700; letter-spacing: 1.6px; text-transform: uppercase;}
.sd-hero h1 {margin: 6px 0 4px 0; font-size: 2.2rem !important; line-height: 1.2;}
.sd-hero p {color: #1e293b; font-size: 1.15rem; line-height: 1.6; margin: 6px 0 0 0; max-width: 900px;}
.sd-tag {display: inline-block; margin: 12px 8px 0 0; padding: 4px 12px; border-radius: 999px; font-size: .82rem;
  font-weight: 600; border: 1px solid #cbd5e1; color: #1e293b; background: #ffffff;}
.sd-pillar {border-radius: 14px; border: 1px solid #d6dde8; padding: 20px 22px; background: #ffffff; height: 100%;}
.sd-pillar.sys {border-top: 3px solid #0284c7;}
.sd-pillar.n3 {border-top: 3px solid #a855f7;}
.sd-pillar .kicker {font-size: .78rem; font-weight: 700; letter-spacing: 1.2px; text-transform: uppercase;}
.sd-pillar.sys .kicker {color: #0284c7;}
.sd-pillar.n3 .kicker {color: #9333ea;}
.sd-pillar h3 {border: none !important; margin: 4px 0 6px 0 !important; padding: 0 !important; font-size: 1.3rem !important;}
.sd-pillar p {color: #334155; margin: 0 0 12px 0; line-height: 1.55;}
.sd-kpis {display: flex; gap: 10px; flex-wrap: wrap;}
.sd-kpi {flex: 1 1 140px; background: #f8fafc; border: 1px solid #d6dde8; border-radius: 10px; padding: 10px 14px;}
.sd-kpi .v {font-size: 1.45rem; font-weight: 700; color: #0f172a;}
.sd-kpi .k {font-size: .82rem; color: #334155; line-height: 1.35;}
.sd-kpi .s {font-size: .75rem; color: #475569; margin-top: 2px;}
.sd-kpi.good .v {color: #16a34a;}
.sd-kpi.neutral .v {color: #d97706;}
.sd-step {display: flex; gap: 14px; align-items: flex-start; padding: 10px 0; border-bottom: 1px dashed #d6dde8;}
.sd-step .n {flex: 0 0 30px; height: 30px; border-radius: 50%; background: #eef2f7; border: 1px solid #a855f7;
  color: #6b21a8; font-weight: 700; display: flex; align-items: center; justify-content: center;}
.sd-step .t {font-weight: 700;}
.sd-step .d {color: #334155; font-size: .93rem; line-height: 1.5;}
.sd-verdict {border-radius: 12px; padding: 14px 18px; border: 1px solid #d6dde8; background: #ffffff; margin-bottom: 10px;}
.sd-verdict.ok {border-left: 4px solid #22c55e;}
.sd-verdict.na {border-left: 4px solid #f59e0b;}
.sd-verdict.neg {border-left: 4px solid #ef4444;}
.sd-verdict .h {font-weight: 700; font-size: 1.02rem;}
.sd-verdict .b {color: #334155; font-size: .93rem; line-height: 1.5; margin-top: 4px;}
.sd-flow {display: flex; align-items: stretch; gap: 0; margin: 8px 0 20px 0; flex-wrap: wrap;}
.sd-flow .card {flex: 1 1 0; min-width: 150px; background: #ffffff; border: 1px solid #d6dde8; border-radius: 12px;
  padding: 16px 16px 14px 16px; text-align: center;}
.sd-flow .arrow {flex: 0 0 34px; display: flex; align-items: center; justify-content: center; color: #64748b; font-size: 1.6rem;}
.sd-flow .num {width: 38px; height: 38px; border-radius: 50%; margin: 0 auto 8px auto; display: flex; align-items: center;
  justify-content: center; font-weight: 800; font-size: 1.1rem; color: #ffffff;}
.sd-flow.sys .num {background: #0284c7;}
.sd-flow.n3 .num {background: #9333ea;}
.sd-flow .t {font-weight: 700; font-size: 1.05rem; color: #0f172a;}
.sd-flow .d {color: #334155; font-size: .95rem; line-height: 1.45; margin-top: 4px;}
.sd-section {display: flex; align-items: center; gap: 12px; margin: 34px 0 6px 0;}
.sd-section .badge {padding: 3px 12px; border-radius: 999px; font-size: .78rem; font-weight: 800; letter-spacing: 1px;
  text-transform: uppercase;}
.sd-section .badge.sys {background: rgba(56,189,248,.15); color: #0369a1; border: 1px solid #0284c7;}
.sd-section .badge.n3 {background: rgba(168,85,247,.15); color: #7e22ce; border: 1px solid #a855f7;}
.sd-section .badge.neu {background: rgba(148,163,184,.12); color: #334155; border: 1px solid #64748b;}
.sd-section .title {font-size: 1.5rem; font-weight: 750; color: #0f172a;}
.sd-lead {color: #1e293b; font-size: 1.05rem; line-height: 1.6; margin: 0 0 12px 0; max-width: 920px;}
.sd-big {background: #ffffff; border: 1px solid #d6dde8; border-radius: 14px; padding: 20px 22px; height: 100%;}
.sd-big .v {font-size: 2.6rem; font-weight: 800; line-height: 1.1;}
.sd-big .v.sys {color: #0284c7;} .sd-big .v.n3 {color: #9333ea;} .sd-big .v.warn {color: #d97706;}
.sd-big .k {font-size: 1rem; font-weight: 600; color: #0f172a; margin-top: 6px;}
.sd-big .s {font-size: .95rem; color: #334155; line-height: 1.5; margin-top: 4px;}
.sd-bar {margin: 10px 0;}
.sd-bar .lbl {display: flex; justify-content: space-between; font-size: .95rem; color: #0f172a; margin-bottom: 4px;}
.sd-bar .track {background: #f8fafc; border: 1px solid #d6dde8; border-radius: 8px; height: 26px; overflow: hidden;}
.sd-bar .fill {height: 100%; border-radius: 7px;}
.sd-problem {background: #ffffff; border: 1px solid #d6dde8; border-radius: 12px; padding: 16px 18px; height: 100%;}
.sd-problem .t {font-weight: 700; font-size: 1.05rem; color: #0f172a;}
.sd-problem .d {color: #334155; font-size: .93rem; line-height: 1.55; margin-top: 6px;}
.sd-pillar, .sd-verdict, .sd-flow .card, .sd-big, .sd-problem, .sd-kpi, div[data-testid="stMetric"] {box-shadow: 0 1px 3px rgba(15,23,42,.08);}
.sd-sub {font-size: 1.1rem !important;}
/* ---- product theme: navy / white / grey ---- */
html, body, [class*="st-"] {font-size: 16px;}
.block-container {padding-top: 3.4rem; max-width: 1280px;}
section[data-testid="stSidebar"] div[data-testid="stCaptionContainer"] p {color: #94a3b8 !important; font-size: .8rem;}
section[data-testid="stSidebar"] {background: #0b1f44; border-right: none;}
section[data-testid="stSidebar"] * {color: #e2e8f0;}
section[data-testid="stSidebar"] a {border-radius: 8px; padding: 2px 6px;}
section[data-testid="stSidebar"] a:hover {background: rgba(255,255,255,.08);}
section[data-testid="stSidebar"] a[aria-current="page"], section[data-testid="stSidebar"] a.active {background: rgba(255,255,255,.14);}
section[data-testid="stSidebar"] a span {color: #f8fafc !important; font-size: .98rem;}
section[data-testid="stSidebar"] hr {border-color: rgba(255,255,255,.18);}
.sd-brand {font-weight: 800; font-size: 1.15rem; color: #fff !important; letter-spacing: .2px;}
.sd-brand small {display: block; font-weight: 500; font-size: .78rem; color: #94a3b8 !important; margin-top: 2px;}
.sd-head {margin: 0 0 14px 0;}
.sd-head h1 {font-size: 1.7rem !important; margin: 0 !important; padding: 0 !important; color: #0b1f44;}
.sd-head p {color: #475569; margin: 4px 0 0 0; font-size: 1rem;}
h3 {font-size: 1.15rem !important; border-bottom: none; margin-top: 1.1rem; padding-bottom: 0;}
.sd-big {padding: 14px 16px; border-radius: 10px;}
.sd-big .v {font-size: 1.9rem;}
.sd-big .v.sys {color: #1e3a8a;} .sd-big .v.n3 {color: #4338ca;}
.sd-big .k {font-size: .95rem;} .sd-big .s {font-size: .85rem; color: #64748b;}
.sd-status {display: flex; gap: 10px; flex-wrap: wrap; margin: 0 0 14px 0;}
.sd-status span {border: 1px solid #d6dde8; background: #fff; border-radius: 999px; padding: 4px 12px; font-size: .88rem; color: #0f172a;}
.sd-status i {display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 6px; vertical-align: middle;}
.sd-note {color: #64748b; font-size: .85rem;}
.sd-reason {color: #334155; font-size: .88rem; line-height: 1.45;}
div[class*="st-key-tabbar_"] {border-bottom: 1px solid #d6dde8; margin-bottom: 10px;}
div[class*="st-key-tabbar_"] div[role="radiogroup"] {gap: 4px; flex-wrap: wrap;}
div[class*="st-key-tabbar_"] div[role="radiogroup"] > label {margin: 0; padding: 8px 16px; border-radius: 8px 8px 0 0;
  border-bottom: 3px solid transparent; cursor: pointer;}
div[class*="st-key-tabbar_"] div[role="radiogroup"] > label > div:first-child {display: none;}
div[class*="st-key-tabbar_"] div[role="radiogroup"] > label p {font-weight: 600; color: #475569;}
div[class*="st-key-tabbar_"] div[role="radiogroup"] > label:has(input:checked) {border-bottom-color: #1e3a8a; background: #eef2ff;}
div[class*="st-key-tabbar_"] div[role="radiogroup"] > label:has(input:checked) p {color: #1e3a8a;}
div[class*="st-key-tabbar_"] div[role="radiogroup"] > label:hover {background: #f1f5f9;}
@media (max-width: 640px) { .sd-head h1 {font-size: 1.35rem !important;} .sd-big .v {font-size: 1.5rem;} }
</style>
"""


def page(title: str, icon: str = ":material/shield:") -> None:
    try:
        st.set_page_config(page_title=f"SafeDrive AI · {title}", page_icon=icon, layout="wide")
    except st.errors.StreamlitAPIException:      # already set by the navigation entry point
        pass
    st.markdown(CSS, unsafe_allow_html=True)


def head(title: str, subtitle: str = "") -> None:
    """Compact page title used by every page (no hero / decoration)."""
    st.markdown(f'<div class="sd-head"><h1>{title}</h1>' + (f"<p>{subtitle}</p>" if subtitle else "") + "</div>",
                unsafe_allow_html=True)


def tabbar(options: list[str], key: str, default: str | None = None) -> str:
    """Lazy tabs: only the chosen section is computed (st.tabs runs every tab on every rerun). The choice survives page changes
    in st.session_state['_tab_' + key]; other pages may set that key to open a given tab."""
    mem = "_tab_" + key
    prev = st.session_state.get(mem) or default or options[0]
    qp = st.query_params.get(key)                       # deep link, e.g. /analysis?va=Giải thích AI (used once per value)
    if qp in options and st.session_state.get("_qp_" + key) != qp:
        st.session_state["_qp_" + key] = prev = qp
    if prev not in options:
        prev = options[0]
    v = st.radio("Mục", options, index=options.index(prev), horizontal=True, label_visibility="collapsed",
                 key=f"tabbar_{key}__{options.index(prev)}")
    st.session_state[mem] = v
    return v


def paginate(items: list, key: str, per_page: int = 10) -> list:
    """Slice of a long list + a small pager; keeps the page number in session state."""
    n = max(1, -(-len(items) // per_page))
    mem = "_page_" + key
    cur = min(max(1, int(st.session_state.get(mem, 1))), n)
    if n > 1:
        a, b, c = st.columns([1, 2, 1])
        if a.button("‹ Trang trước", key=f"{key}_prev", disabled=cur <= 1, use_container_width=True):
            cur -= 1
        if c.button("Trang sau ›", key=f"{key}_next", disabled=cur >= n, use_container_width=True):
            cur += 1
        b.markdown(f'<div style="text-align:center;padding-top:6px" class="sd-note">Trang {cur}/{n} · {len(items)} mục</div>',
                   unsafe_allow_html=True)
    st.session_state[mem] = cur
    return items[(cur - 1) * per_page: cur * per_page]


def status_row(items: list[tuple[str, str]]) -> None:
    """Row of status chips: (colour, text)."""
    st.markdown('<div class="sd-status">' + "".join(f'<span><i style="background:{c}"></i>{t}</span>' for c, t in items) + "</div>",
                unsafe_allow_html=True)


def open_page(path: str, **state) -> None:
    """Set shared state (e.g. trip_id, focus time, tab) and switch page."""
    for k, v in state.items():
        st.session_state[k] = v
    st.switch_page(path)


def header(title: str, subtitle: str = "") -> None:
    st.title(title)
    if subtitle:
        st.markdown(f'<div class="sd-sub">{subtitle}</div>', unsafe_allow_html=True)


def hero(eyebrow: str, title: str, text: str, tags: list[str] = ()) -> None:
    t = "".join(f'<span class="sd-tag">{x}</span>' for x in tags)
    st.markdown(f'<div class="sd-hero"><div class="eyebrow">{eyebrow}</div><h1>{title}</h1><p>{text}</p>{t}</div>',
                unsafe_allow_html=True)


def kpis(items: list[tuple]) -> str:
    """HTML row of KPI tiles; items = (value, label, sub, tone) with tone in {'', 'good', 'neutral'}."""
    cells = "".join(f'<div class="sd-kpi {tone}"><div class="v">{v}</div><div class="k">{k}</div><div class="s">{s}</div></div>'
                    for v, k, s, tone in items)
    return f'<div class="sd-kpis">{cells}</div>'


def steps(items: list[tuple[str, str]]) -> None:
    st.markdown("".join(f'<div class="sd-step"><div class="n">{i}</div><div><div class="t">{t}</div><div class="d">{d}</div></div></div>'
                        for i, (t, d) in enumerate(items, 1)), unsafe_allow_html=True)


def flow(kind: str, items: list[tuple[str, str]]) -> None:
    """Numbered left-to-right steps with arrows; kind = 'sys' (blue) or 'n3' (purple)."""
    parts = []
    for i, (t, d) in enumerate(items, 1):
        if i > 1:
            parts.append('<div class="arrow">&#8594;</div>')
        parts.append(f'<div class="card"><div class="num">{i}</div><div class="t">{t}</div><div class="d">{d}</div></div>')
    st.markdown(f'<div class="sd-flow {kind}">{"".join(parts)}</div>', unsafe_allow_html=True)


def section(kind: str, badge: str, title: str, lead: str = "") -> None:
    st.markdown(f'<div class="sd-section"><span class="badge {kind}">{badge}</span><span class="title">{title}</span></div>'
                + (f'<div class="sd-lead">{lead}</div>' if lead else ""), unsafe_allow_html=True)


def big(value: str, label: str, sub: str = "", tone: str = "sys") -> str:
    return f'<div class="sd-big"><div class="v {tone}">{value}</div><div class="k">{label}</div><div class="s">{sub}</div></div>'


def bars(rows: list[tuple[str, float, str, str]], vmax: float) -> str:
    """Horizontal comparison bars: rows = (label, value, value_text, colour)."""
    return "".join(f'<div class="sd-bar"><div class="lbl"><span>{lab}</span><b>{txt}</b></div><div class="track">'
                   f'<div class="fill" style="width:{max(2.0, 100 * v / vmax):.1f}%;background:{col}"></div></div></div>'
                   for lab, v, txt, col in rows)


def problem(title: str, text: str) -> str:
    return f'<div class="sd-problem"><div class="t">{title}</div><div class="d">{text}</div></div>'


def intro(eyebrow: str, title: str, text: str, how: list[tuple[str, str]] = (), kind: str = "sys") -> None:
    """Page opening used everywhere: what this page is for (hero) + how to use it (numbered flow)."""
    hero(eyebrow, title, text)
    if how:                                   # one compact line instead of big cards: fewer words on screen
        col = "#0284c7" if kind == "sys" else "#9333ea"
        st.markdown('<div style="display:flex;flex-wrap:wrap;gap:8px 18px;margin:-4px 0 18px 2px;font-size:1rem">'
                    + "".join(f'<span><b style="display:inline-flex;width:24px;height:24px;border-radius:50%;background:{col};'
                              f'color:#fff;align-items:center;justify-content:center;font-size:.85rem;margin-right:6px">{i}</b>'
                              f'{t}</span>' for i, (t, _) in enumerate(how, 1)) + "</div>", unsafe_allow_html=True)


def tiles(items: list[tuple[str, str, str, str]]) -> None:
    """Row of big number cards: (value, label, sub, tone) with tone in {'sys', 'n3', 'warn'}."""
    cols = st.columns(len(items))
    for c, (v, k, s, tone) in zip(cols, items):
        c.markdown(big(v, k, s, tone), unsafe_allow_html=True)


def legend(items: list[tuple[str, str]]) -> None:
    """Coloured dots with a short meaning: (colour, text)."""
    st.markdown(" &nbsp;&nbsp; ".join(f'<span style="display:inline-block;width:11px;height:11px;border-radius:50%;background:{c};'
                                      f'margin-right:6px;vertical-align:middle"></span><span style="color:#1e293b">{t}</span>'
                                      for c, t in items), unsafe_allow_html=True)


RELATION_VI = {"APPROACHING": "đang tiến lại gần", "CROSSING_PATH": "cắt ngang đường đi", "CUTTING_IN_FRONT_OF": "chen vào phía trước",
               "FOLLOWING": "đi phía sau", "INTERACTING_WITH": "đang tương tác", "MOVING_AWAY": "đang ra xa",
               "OPPOSITE_DIRECTION": "đi ngược chiều", "POTENTIAL_CONFLICT": "có thể xung đột", "SAME_DIRECTION": "đi cùng chiều",
               "LOCATED_IN": "nằm trong vùng"}
RULE_VI = {"R01": "Xe khác chen vào phía trước", "R02": "Đối tượng tiến lại gần nhanh (thời gian chạm ước tính ngắn)",
           "R03": "Rất gần và đang lao tới nhanh", "R04": "Người đi bộ / xe đạp cắt ngang đường đi",
           "R05": "Xe phía trước có dấu hiệu giảm tốc", "R06": "Quỹ đạo có thể giao nhau", "R07": "Có vật che khuất gần đường đi",
           "R08": "Hình ảnh kém (tối, nhận diện không chắc)", "R09": "Chưa đủ bằng chứng", "R10": "Các xe phía trước đang tương tác"}
TYPE_VI = {"car": "ô tô", "truck": "xe tải", "bus": "xe buýt", "motorcycle": "xe máy", "bicycle": "xe đạp", "person": "người đi bộ",
           "pedestrian": "người đi bộ", "vehicle": "phương tiện", "ego": "xe mình"}
TYPE_VI.update({k.capitalize(): v for k, v in list(TYPE_VI.items())})     # scene-graph nodes use 'Car', 'Pedestrian', …


CUE_VI = {"LowTTC": "thời gian chạm ước tính ngắn", "HighClosingSpeed": "đang lao tới nhanh", "LeadDeceleration": "xe phía trước giảm tốc",
          "CutIn": "chen vào phía trước", "Crossing": "cắt ngang đường đi", "Occlusion": "bị che khuất"}


def path_vi(path: str | list[str]) -> str:
    """Plain Vietnamese reading of one reasoning chain such as 'obj:140 -> APPROACHING -> ego -> tau=1.77s -> LowTTC INDICATES …'.
    Unknown tokens are kept as they are (never invented)."""
    parts = path if isinstance(path, list) else [p.strip() for p in path.split("->")]
    if len(parts) < 3:
        return " → ".join(parts)
    who = lambda x: "xe mình" if x == "ego" else (f"đối tượng #{x[4:]}" if x.startswith("obj:") else x)  # noqa: E731
    txt = f"{who(parts[0]).capitalize()} {RELATION_VI.get(parts[1], parts[1].lower())} {who(parts[2])}"
    rest = " ".join(parts[3:])
    extra = []
    import re
    m = re.search(r"tau=([0-9.]+)s", rest)
    if m:
        extra.append(f"chạm sau ≈ {float(m.group(1)):.1f} s (ước lượng trên ảnh)")
    extra += [v for k, v in CUE_VI.items() if k in rest and not (k == "LowTTC" and m)]
    return txt + (": " + ", ".join(extra) if extra else "")


def thresholds() -> tuple[float, float]:
    """Moderate / high warning thresholds of the frozen v3 policy (dev out-of-fold, @20 and @10 false alarms per hour)."""
    pol = pipeline().policy
    return float(pol.mod), float(pol.high)


def risk_chart(t, p, height: int = 240, events: list[tuple[float, float]] = (), mark: float | None = None, xtitle: str = "giây"):
    """Plain risk-score chart: line + the two warning thresholds + shaded warning events + optional time marker."""
    import plotly.graph_objects as go
    mod, high = thresholds()
    fig = go.Figure()
    for a, b in events:
        fig.add_vrect(x0=a, x1=max(b, a + 0.2), fillcolor="#ef4444", opacity=0.16, line_width=0)
    fig.add_trace(go.Scatter(x=list(t), y=list(p), mode="lines", line=dict(color="#0284c7", width=2.5), name="điểm nguy cơ",
                             hovertemplate="%{x:.1f} s · điểm %{y:.2f}<extra></extra>"))
    fig.add_hline(y=mod, line=dict(color="#f59e0b", dash="dash", width=1.4), annotation_text="ngưỡng vừa",
                  annotation_position="bottom left", annotation_font_color="#f59e0b")
    fig.add_hline(y=high, line=dict(color="#ef4444", dash="dash", width=1.4), annotation_text="ngưỡng cao",
                  annotation_position="top left", annotation_font_color="#ef4444")
    if mark is not None:
        fig.add_vline(x=mark, line=dict(color="#0f172a", width=1.5))
    fig.update_xaxes(title=xtitle, ticksuffix=" s")
    fig.update_yaxes(range=[0, 1.02], title="điểm nguy cơ")
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=8, b=0), template="plotly_white", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", showlegend=False)
    return fig


def no_trip() -> None:
    st.info("Chưa có chuyến đi nào được lưu. Hãy phân tích một video hoặc chạy giám sát trực tiếp trước, rồi quay lại đây.")
    a, b = st.columns(2)
    with a:
        link("views/analysis.py", "Phân tích video", ":material/movie:")
    with b:
        link("views/live.py", "Giám sát trực tiếp", ":material/videocam:")


LIGHT_VI = {"Normal": "ban ngày", "Twilight": "chạng vạng", "Dark": "ban đêm", "Bright": "nắng gắt"}
WEATHER_VI = {"Clear": "trời quang", "Cloudy": "nhiều mây", "Rain": "mưa", "Snow": "tuyết"}
SCENE_VI = {"Urban": "nội đô", "Highway": "cao tốc", "Sub-urban": "ngoại ô", "Rural": "nông thôn", "Industrial": "khu công nghiệp",
            "Nature": "thiên nhiên", "Other": "khác"}
# Public online demo (e.g. Hugging Face Space): no server camera, no typed server paths, smaller uploads, sample clip library.
PUBLIC_DEMO = os.environ.get("SAFEDRIVE_PUBLIC_DEMO") == "1"
SRC_LIB, SRC_OWN, SRC_CAM = ("Video có sẵn (clip mẫu)" if PUBLIC_DEMO else "Video có sẵn (1.276 clip)"), "Video của bạn", "Camera"


@st.cache_data(show_spinner="Đang nạp danh sách video…")
def video_catalog() -> list[dict]:
    from safedrive_v4.app.core import dev_catalog
    return list(dev_catalog())


def describe_video(d: dict) -> str:
    kind = (f"có va chạm / suýt va chạm ở giây {d['event_s']:.0f}" if d["label"] == 1 and d["event_s"] else
            "có va chạm / suýt va chạm" if d["label"] == 1 else "lái xe bình thường")
    extra = " · ".join(x for x in (LIGHT_VI.get(d["light"], ""), WEATHER_VI.get(d["weather"], ""), SCENE_VI.get(d["scene"], "")) if x)
    return f"{d['id']} · {kind}" + (f" · {extra}" if extra else "")


@st.cache_data(show_spinner=False, max_entries=64)
def video_info(path: str, mtime: int = 0) -> dict | None:
    """Displayed size (after the file's rotation flag), fps and duration of a video file; None when it cannot be read."""
    cap = cv2.VideoCapture(str(path))
    try:
        ok, fr = cap.read()
        if not ok or fr is None:
            return None
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        h, w = fr.shape[:2]
        return {"w": int(w), "h": int(h), "fps": float(fps), "dur": float(n / fps) if fps else 0.0}
    finally:
        cap.release()


def show_video_info(path: str, cropped: bool = False) -> dict | None:
    """One line about the chosen file + plain warnings when it is far from the dashcam videos the model learnt from."""
    info = video_info(path, Path(path).stat().st_mtime_ns if Path(path).exists() else 0)
    if info is None:
        st.error("Không đọc được video này. Hãy thử chuyển sang mp4 (H.264) rồi tải lại.")
        return None
    st.caption(f"Video{' (đã cắt ngang từ video dọc)' if cropped else ''}: {info['w']}×{info['h']} · {info['fps']:.0f} khung/giây · "
               f"{info['dur']:.0f} giây")
    if info["h"] > info["w"]:
        st.warning("Đang giữ nguyên **khung dọc**: hệ thống vẫn chạy, nhưng mô hình học trên video camera hành trình **ngang**, nên điểm "
                   "nguy cơ kém tin cậy hơn. Chọn “Cắt khung ngang” ở trên để có kết quả sát hơn.")
    elif info["fps"] and info["fps"] < 15:
        st.warning("Tốc độ khung hình thấp (dưới 15 khung/giây): chuyển động bị giật nên điểm nguy cơ kém tin cậy.")
    if info["dur"] > 600:
        st.info("Video dài hơn 10 phút: chỉ 10 phút đầu được phân tích.")
    return info


def video_picker(key: str, disabled: bool = False, camera: bool = False, own_kinds: tuple[str, ...] = ("demo_video", "controlled_test",
                                                                                                         "real_driving")) -> dict:
    """One video source chooser for every page: any of the 1,276 dev clips (filters + random), an uploaded / local file, or a
    camera. Held-out clips are never listed and are refused by file name. Returns
    {mode: 'library'|'own'|'camera', path, video_id, label, kind, camera_idx}."""
    from safedrive_v4.app.core import check_not_heldout
    from safedrive_v4.frame_al.heldout_guard import HeldOutVideo
    camera = camera and not PUBLIC_DEMO
    modes = [SRC_LIB, SRC_OWN] + ([SRC_CAM] if camera else [])
    mode = st.radio("Nguồn video", modes, horizontal=True, disabled=disabled, key=f"{key}_mode", label_visibility="collapsed",
                    help="Video có sẵn: clip dashcam của bộ dữ liệu Nexar. Video của bạn: tải lên hoặc dán đường dẫn tới file."
                         + (" Camera: webcam hoặc camera hành trình nối vào máy." if camera else ""))
    out = {"mode": "library", "path": None, "video_id": None, "label": None, "kind": "demo_video", "camera_idx": 0}
    if mode == SRC_LIB:
        cat = video_catalog()
        f1 = f2 = f3 = st.popover("Lọc video", icon=":material/filter_list:")
        want = f1.selectbox("Loại tình huống", ["Tất cả", "Có va chạm / suýt va chạm", "Lái xe bình thường"], disabled=disabled,
                            key=f"{key}_want")
        light = f2.selectbox("Ánh sáng", ["Tất cả"] + [LIGHT_VI[k] for k in ("Normal", "Twilight", "Dark", "Bright")], disabled=disabled,
                             key=f"{key}_light")
        scene = f3.selectbox("Bối cảnh", ["Tất cả"] + [SCENE_VI[k] for k in ("Urban", "Highway", "Sub-urban", "Rural", "Industrial", "Other")],
                             disabled=disabled, key=f"{key}_scene")
        sel = [d for d in cat
               if (want == "Tất cả" or (d["label"] == 1) == want.startswith("Có"))
               and (light == "Tất cả" or LIGHT_VI.get(d["light"]) == light)
               and (scene == "Tất cả" or SCENE_VI.get(d["scene"]) == scene)]
        by_id = {d["id"]: d for d in sel}
        ids = list(by_id)
        cur = st.session_state.get(f"{key}_pick", DEMO_CLIP)
        if cur not in by_id and ids:
            cur = ids[0]
        v1, v2 = st.columns([5, 1], vertical_alignment="bottom")
        if v2.button("Ngẫu nhiên", use_container_width=True, disabled=disabled or not ids, key=f"{key}_rnd",
                     help="Chọn một video bất kỳ trong danh sách"):
            import random
            cur = random.choice(ids)
        if ids:
            pick = v1.selectbox("Chọn video", ids, label_visibility="collapsed", index=ids.index(cur), format_func=lambda i: describe_video(by_id[i]),
                                disabled=disabled)
            st.session_state[f"{key}_pick"] = pick
            out.update(path=by_id[pick]["path"], video_id=pick, label=f"demo_{pick}")
        else:
            st.info("Không có video nào khớp bộ lọc.")
    elif mode == SRC_OWN:
        out["mode"] = "own"
        u1, u2 = st.columns(2)
        from safedrive_v4.app.core import VIDEO_EXTS, VideoUnreadable, is_portrait, landscape_crop, prepare_video
        up = u1.file_uploader("Tải video lên", type=list(VIDEO_EXTS), disabled=disabled, key=f"{key}_up",
                              help="Nhận mọi định dạng video thông dụng (mp4, mov, avi, mkv, webm, wmv, 3gp, mpg, ts…), tối đa 2 GB. "
                                   "Định dạng lạ được tự chuyển sang mp4. File được lưu vào thư mục dữ liệu của app."
                                   + (" Bản demo trực tuyến: tối đa 200 MB, file có thể bị xoá khi máy chủ khởi động lại." if PUBLIC_DEMO else ""))
        typed = "" if PUBLIC_DEMO else u2.text_input("…hoặc dán đường dẫn tới file trên máy", "", disabled=disabled, key=f"{key}_path",
                                                      placeholder=r"ví dụ D:\Videos\chuyen_di.mp4").strip().strip('"')
        cand = None
        if up is not None:
            ev, _ = stores()
            tmp = ev.root / "uploads"
            tmp.mkdir(parents=True, exist_ok=True)
            cand = tmp / Path(up.name).name
            if not cand.exists() or cand.stat().st_size != up.size:
                cand.write_bytes(up.getbuffer())
        elif typed:
            cand = Path(typed)
            if not cand.is_file():
                st.error("Không tìm thấy file theo đường dẫn này.")
                cand = None
        if cand is not None:
            try:
                check_not_heldout(cand.stem)
                ev, _ = stores()
                with st.spinner("Đang kiểm tra / chuyển định dạng video… (video lạ hoặc dài có thể mất 1–2 phút)"):
                    use, converted = prepare_video(cand, ev.root / "uploads" / "converted")
                if converted:
                    st.caption("Định dạng này đã được tự chuyển sang mp4 (H.264) để hệ thống đọc được; nội dung hình giữ nguyên.")
                portrait_ok = False
                if is_portrait(use):
                    how = st.radio("Video quay dọc: xử lý thế nào?", ["crop", "keep"], horizontal=True, disabled=disabled,
                                   key=f"{key}_portrait", format_func={
                                       "crop": "Cắt khung ngang quanh mặt đường (khuyên dùng)",
                                       "keep": "Giữ nguyên khung dọc"}.get)
                    if how == "crop":
                        pos = st.slider("Vị trí khung cắt (0 = sát trên · 1 = sát dưới)", 0.0, 1.0, 0.55, 0.05, disabled=disabled,
                                        key=f"{key}_crop_pos", help="Kéo sao cho khung chứa mặt đường và xe phía trước, bỏ bớt trời và taplo.")
                        with st.spinner("Đang cắt khung ngang…"):
                            use = landscape_crop(use, ev.root / "uploads" / "converted", pos)
                        prev = frame_at(str(use), min(2.0, (video_info(str(use), use.stat().st_mtime_ns) or {}).get("dur", 0) / 2), 480)
                        if prev is not None:
                            st.image(prev[:, :, ::-1], caption="Khung AI sẽ xem (đã cắt ngang 16:9)", width=480)
                        portrait_ok = True
                out.update(path=str(use), label=f"video_{cand.stem}"[:40])
                if show_video_info(str(use), cropped=portrait_ok) is None:
                    out["path"] = None
            except HeldOutVideo:
                st.error("Video này được giữ riêng để chấm điểm cuối, không dùng trong app. Hãy chọn video khác.")
            except VideoUnreadable as e:
                st.error(f"Không mở được file này: {e}")
            except OSError as e:
                st.error(f"Không đọc được file: {e}")
        out["kind"] = st.selectbox("Loại video", list(own_kinds), format_func=lambda k: KIND_TEXT.get(k, k), disabled=disabled,
                                   key=f"{key}_kind", help="'Lái xe thực tế' chỉ dùng cho video thu thập đã có đồng ý")
    else:
        out["mode"] = "camera"
        a, b = st.columns(2)
        out["camera_idx"] = int(a.number_input("Số camera (0 = camera mặc định)", 0, 9, 0, disabled=disabled, key=f"{key}_cam"))
        out["kind"] = b.selectbox("Mục đích", ["live_camera_test", "real_driving"], format_func=lambda k: KIND_TEXT.get(k, k),
                                  disabled=disabled, key=f"{key}_ckind", help="'Lái xe thực tế' chỉ dùng cho phiên thu thập đã có đồng ý")
        out["label"] = "live"
    return out


def link(path: str, label: str, icon: str | None = None) -> None:
    """st.page_link that degrades to plain text when the page runs outside the navigation (e.g. tests)."""
    try:
        st.page_link(path, label=label, icon=icon)
    except Exception:  # noqa: BLE001
        st.markdown(f"**{label}**")


def verdict(tone: str, head: str, body: str) -> None:
    st.markdown(f'<div class="sd-verdict {tone}"><div class="h">{head}</div><div class="b">{body}</div></div>', unsafe_allow_html=True)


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
        no_trip()
        return None
    labels = {t["trip_id"]: f"{t.get('name')} · {t.get('created', '')[:16].replace('T', ' ')} · "
                            f"{(t.get('duration_s') or 0):.0f} s · {t.get('n_events', 0)} cảnh báo" for t in trips}
    default = st.session_state.get("trip_id")
    ids = list(labels)
    tid = st.selectbox("Chuyến đi đã phân tích", ids,
                       index=ids.index(default) if default in ids else 0, format_func=labels.get, key=key)
    st.session_state["trip_id"] = tid
    return tid


def frame_at(video: str | None, t: float, width: int = 640):
    if video and video.startswith("live:file:"):     # live session played from a video file
        video = video[len("live:file:"):]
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
        fig.add_annotation(x=(xa + xb) / 2, y=(ya + yb) / 2, text=RELATION_VI.get(e.relation_type, e.relation_type), showarrow=False, font=dict(size=10))
    xs, ys, tx, cs = [], [], [], []
    for nid, (x, y) in pos.items():
        n = snap.nodes.get(nid)
        xs.append(x), ys.append(y)
        tx.append("Xe mình" if nid == "ego" else f"{TYPE_VI.get(n.node_type, n.node_type)} #{n.object_id}")
        cs.append("crimson" if nid in highlight else ("royalblue" if nid == "ego" else "seagreen"))
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers+text", text=tx, textposition="top center", marker=dict(size=12, color=cs), showlegend=False))
    fig.update_yaxes(autorange="reversed", visible=False)
    fig.update_xaxes(visible=False, range=[-0.05, 1.05])
    fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0), template="plotly_white", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)")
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
