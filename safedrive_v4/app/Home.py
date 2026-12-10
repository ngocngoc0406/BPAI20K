"""SafeDrive AI V4: one driving-safety app (Vietnamese UI). Six main pages + settings at the bottom of the sidebar.
Run: streamlit run safedrive_v4/app/Home.py --server.port 8502 --server.address localhost
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="SafeDrive AI V4", page_icon=":material/shield:", layout="wide")
MAIN = [
    st.Page("overview.py", title="Tổng quan", icon=":material/space_dashboard:", default=True),
    st.Page("views/live.py", title="Giám sát trực tiếp", icon=":material/videocam:"),
    st.Page("views/analysis.py", title="Phân tích video", icon=":material/movie:"),
    st.Page("views/events.py", title="Quản lý sự kiện", icon=":material/event_note:"),
    st.Page("views/n3.py", title="Lựa chọn ảnh thông minh", icon=":material/auto_awesome:"),
    st.Page("views/labeling.py", title="Gán nhãn & kiểm duyệt", icon=":material/fact_check:"),
]
SETTINGS = st.Page("views/settings.py", title="Cài đặt hệ thống", icon=":material/settings:")
nav = st.navigation(MAIN + [SETTINGS], position="hidden")
with st.sidebar:
    st.markdown('<div class="sd-brand">SafeDrive AI V4<small>Nguyên mẫu nghiên cứu · hỗ trợ người lái</small></div>',
                unsafe_allow_html=True)
    st.write("")
    for pg in MAIN:
        st.page_link(pg)
    st.divider()
    st.page_link(SETTINGS)
    st.caption("Không phanh, không đánh lái, không thay thế người lái.")
nav.run()
