"""SafeDrive AI V4: one driving-safety copilot app (Vietnamese UI). Entry point = navigation with Vietnamese page titles.
Run: streamlit run safedrive_v4/app/Home.py --server.port 8502 --server.address localhost
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="SafeDrive AI V4", page_icon="🛡️", layout="wide")
nav = st.navigation({
    "SafeDrive AI V4": [st.Page("overview.py", title="Tổng quan", icon="🛡️", default=True)],
    "Lái xe & phân tích": [
        st.Page("pages/1_Live_Driving_Assistant.py", title="Trợ lý lái xe trực tiếp", icon="🚗"),
        st.Page("pages/2_Video_Analysis.py", title="Phân tích video", icon="🎞️"),
        st.Page("pages/3_Traffic_Scene_Graph.py", title="Đồ thị cảnh giao thông", icon="🕸️"),
        st.Page("pages/4_Risk_Explanation.py", title="Giải thích rủi ro", icon="🔍"),
    ],
    "Sự kiện & báo cáo": [
        st.Page("pages/5_Near_Miss_Memory.py", title="Bộ nhớ suýt va chạm", icon="🧠"),
        st.Page("pages/6_Trip_Report.py", title="Báo cáo chuyến đi", icon="📄"),
    ],
    "Hệ thống": [
        st.Page("pages/7_Diagnostics.py", title="Chẩn đoán mô hình & hệ thống", icon="🩺"),
        st.Page("pages/8_Annotation_Intelligence.py", title="Gán nhãn thông minh", icon="🏷️"),
    ],
    "Chọn dữ liệu (N3-07A)": [
        st.Page("pages/9_N3_Studio.py", title="Studio chọn mẫu", icon="🎯"),
        st.Page("pages/10_K3_Blind.py", title="Phiếu đánh giá mù", icon="📝"),
    ],
})
nav.run()
