from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from safedrive_v4.app.core import trip_report, trip_report_pdf  # noqa: E402
from safedrive_v4.app.ui import (CATEGORY_TEXT, DISCLAIMER_VI, KIND_TEXT, LEVEL_STYLE, STATUS_TEXT, header, page,  # noqa: E402
                                 pick_trip, stores)

LIMITS_VI = [
    "Không tạo ra 'điểm an toàn' tổng hợp nào (chưa có điểm nào được kiểm chứng).",
    "Ước lượng rủi ro đến từ mô hình v3 đóng băng (trên held-out bắt được khoảng 12 % ở mức khoảng 9 báo động giả mỗi giờ); "
    "phần lớn tình huống nguy hiểm KHÔNG được phát hiện, và dưới 5 % được báo trước 2 giây.",
    "Giải thích: khoảng một nửa số cảnh báo có chuỗi suy luận của đồ thị tri thức; số còn lại chỉ được giải thích bằng đóng góp đặc trưng.",
    "Hình học dựa trên ảnh; không có làn đường, đèn tín hiệu hay khoảng cách vật lý.",
]

page("Báo cáo chuyến đi", "📄")
header("📄 Báo cáo chuyến đi", "Chỉ mô tả. Không tạo 'điểm an toàn' tổng hợp nào vì chưa có điểm nào được kiểm chứng.")
ev, ts = stores()
tid = pick_trip(ts)
if not tid:
    st.stop()
rep = trip_report(tid, ev)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Sự kiện", rep["events_total"])
c2.metric("Chờ xem lại", rep["events_to_review"])
c3.metric("Suýt va chạm đã xác nhận", rep["confirmed_near_miss"])
c4.metric("Đã bác bỏ (báo động giả)", rep["rejected_false_alarms"])
kind = rep.get("data_kind")
st.write(f"Nguồn **{rep.get('source')}** · {(rep.get('duration_s') or 0) / 60:.1f} phút · loại dữ liệu **{KIND_TEXT.get(kind, kind)}**"
         + (" (không tính là lái xe thực tế)" if not rep.get("counts_as_real_driving") else ""))
st.write("Tỷ lệ thời gian theo mức: " + ", ".join(f"{LEVEL_STYLE.get(k, ('', k))[1]} {100 * v:.1f} %" for k, v in rep["time_share_by_level"].items()))
if rep["frequent_risk_factors"]:
    st.write("Yếu tố rủi ro thường gặp (phát hiện của luật lúc khởi phát cảnh báo): " + ", ".join(f"{k} ({v})" for k, v in rep["frequent_risk_factors"]))
st.subheader("Dòng thời gian sự kiện")
if rep["events"]:
    st.dataframe(pd.DataFrame([{"sự kiện": e["event_id"], "từ (s)": round(e["t_onset"], 1), "đến (s)": round(e["t_end"], 1),
                                "loại": CATEGORY_TEXT.get(e["category"], e["category"]), "trạng thái": STATUS_TEXT.get(e["status"], e["status"]),
                                "mức": LEVEL_STYLE.get(e["level"], ("", e["level"]))[1], "p cao nhất": round(e["p_peak"], 2),
                                "bằng chứng KG": round(e["kg_evidence"], 2), "thận trọng": e["cautious"], "clip": e["clip_status"],
                                "giải thích": "; ".join(e["explanation"])} for e in rep["events"]]),
                 hide_index=True, use_container_width=True)
else:
    st.write("Không có sự kiện cảnh báo nào.")
st.subheader("Giới hạn")
for x in LIMITS_VI:
    st.write("• " + x)
st.write(f"• Loại dữ liệu: {KIND_TEXT.get(kind, kind)}" + (" (không tính là lái xe thực tế)" if kind != "real_driving" else ""))
st.caption(DISCLAIMER_VI)
st.caption("File PDF / JSON tải về giữ nội dung tiếng Anh (font PDF hiện tại không hỗ trợ dấu tiếng Việt).")
d1, d2 = st.columns(2)
d1.download_button("⬇ PDF", trip_report_pdf(rep), f"safedrive_trip_{tid}.pdf", "application/pdf")
d2.download_button("⬇ JSON", json.dumps(rep, indent=1, default=float), f"safedrive_trip_{tid}.json", "application/json")
