"""SafeDrive AI V4: one driving-safety copilot app (Vietnamese UI). Entry point = navigation with Vietnamese page titles.
Run: streamlit run safedrive_v4/app/Home.py --server.port 8502 --server.address localhost
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="SafeDrive AI V4", page_icon=":material/shield:", layout="wide")
nav = st.navigation({
    "SafeDrive AI V4": [
        st.Page("overview.py", title="Tổng quan", icon=":material/home:", default=True),
        st.Page("system.py", title="Kiến trúc hệ thống", icon=":material/account_tree:"),
    ],
    "Đề tài N3-07A": [
        st.Page("n3_research.py", title="Kết quả nghiên cứu", icon=":material/science:"),
        st.Page("views/9_N3_Studio.py", title="Studio chọn mẫu", icon=":material/filter_center_focus:"),
        st.Page("views/10_K3_Blind.py", title="Phiếu đánh giá mù", icon=":material/edit_note:"),
    ],
    "Lái xe & phân tích": [
        st.Page("views/1_Live_Driving_Assistant.py", title="Trợ lý lái xe trực tiếp", icon=":material/directions_car:"),
        st.Page("views/2_Video_Analysis.py", title="Phân tích video", icon=":material/movie:"),
        st.Page("views/3_Traffic_Scene_Graph.py", title="Đồ thị cảnh giao thông", icon=":material/hub:"),
        st.Page("views/4_Risk_Explanation.py", title="Giải thích rủi ro", icon=":material/search:"),
    ],
    "Sự kiện & báo cáo": [
        st.Page("views/5_Near_Miss_Memory.py", title="Bộ nhớ suýt va chạm", icon=":material/history:"),
        st.Page("views/6_Trip_Report.py", title="Báo cáo chuyến đi", icon=":material/description:"),
    ],
    "Hệ thống": [
        st.Page("views/7_Diagnostics.py", title="Chẩn đoán mô hình & hệ thống", icon=":material/monitor_heart:"),
        st.Page("views/8_Annotation_Intelligence.py", title="Gán nhãn thông minh", icon=":material/label:"),
    ],
})
nav.run()
