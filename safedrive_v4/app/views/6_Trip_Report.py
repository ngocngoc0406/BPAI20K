from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from safedrive_v4.app.core import trip_report, trip_report_pdf  # noqa: E402
from safedrive_v4.app.ui import (CATEGORY_TEXT, DISCLAIMER_VI, KIND_TEXT, LEVEL_COLOR, LEVEL_STYLE, RULE_VI, STATUS_TEXT,  # noqa: E402
                                 intro, page, pick_trip, risk_chart, stores, tiles)

LIMITS_VI = [
    "Không có “điểm an toàn” tổng hợp: chưa có cách chấm điểm nào được kiểm chứng, nên hệ thống không đưa ra.",
    "Điểm nguy cơ đến từ mô hình v3 đóng băng. Trên bộ chấm điểm cuối, mô hình bắt được khoảng 12 % tình huống nguy hiểm, kèm khoảng "
    "9 báo động giả mỗi giờ; phần lớn tình huống nguy hiểm KHÔNG được phát hiện, và dưới 5 % được báo trước 2 giây.",
    "Khoảng một nửa số cảnh báo có chuỗi suy luận của luật; số còn lại chỉ được giải thích bằng mức đóng góp của tín hiệu.",
    "Mọi hình học đều ước lượng trên ảnh: không có làn đường, đèn tín hiệu hay khoảng cách đo thật.",
]

page("Báo cáo chuyến đi")
intro("Báo cáo chuyến đi", "Tóm tắt một chuyến đi",
      "Chuyến đi có bao nhiêu lần bị cảnh báo, bao nhiêu phần trăm thời gian ở mỗi mức, những tình huống nào hay gặp, và người xem "
      "lại đã xác nhận / bác bỏ bao nhiêu. Báo cáo chỉ <b>mô tả</b>, không chấm điểm tay lái.",
      [("Chọn chuyến đi", "video đã phân tích hoặc lần chạy trực tiếp"), ("Đọc tóm tắt", "số liệu + diễn biến"),
       ("Tải về", "PDF hoặc JSON")])
ev, ts = stores()
tid = pick_trip(ts)
if not tid:
    st.stop()
rep = trip_report(tid, ev)
kind = rep.get("data_kind")
st.caption(f"Nguồn: `{rep.get('source')}` · loại dữ liệu: **{KIND_TEXT.get(kind, kind)}**"
           + (" (không tính là lái xe thực tế)" if not rep.get("counts_as_real_driving") else ""))
tiles([(f"{(rep.get('duration_s') or 0) / 60:.1f} phút", "Thời lượng", "", "sys"),
       (str(rep["events_total"]), "Lần bị cảnh báo", "", "warn" if rep["events_total"] else "sys"),
       (str(rep["events_to_review"]), "Chờ xem lại", "chưa có người xác nhận", "warn" if rep["events_to_review"] else "sys"),
       (f'{rep["confirmed_near_miss"]} / {rep["rejected_false_alarms"]}', "Xác nhận suýt va chạm / báo động giả", "do người xem lại", "sys")])

st.markdown("### Thời gian ở mỗi mức")
share = rep["time_share_by_level"]
order = [k for k in LEVEL_STYLE if share.get(k, 0) > 0]
st.markdown('<div style="display:flex;height:34px;border-radius:8px;overflow:hidden;border:1px solid #24304d">'
            + "".join(f'<div style="width:{100 * share[k]:.2f}%;background:{LEVEL_COLOR[k]}" title="{LEVEL_STYLE[k][1]}"></div>' for k in order)
            + "</div>", unsafe_allow_html=True)
st.markdown(" &nbsp; ".join(f'<span style="color:{LEVEL_COLOR[k]}">●</span> {LEVEL_STYLE[k][1]} <b>{100 * share[k]:.1f} %</b>' for k in order),
            unsafe_allow_html=True)
tl = pd.DataFrame(ts.timeline(tid))
if len(tl):
    st.plotly_chart(risk_chart(tl["t"], tl["p"], 220, [(e["t_onset"], e["t_end"]) for e in rep["events"]]), use_container_width=True)

if rep["frequent_risk_factors"]:
    st.markdown("### Tình huống hay gặp lúc bị cảnh báo")
    for k, v in rep["frequent_risk_factors"]:
        st.markdown(f"- **{RULE_VI.get(k.split()[0], k)}** · {v} lần")

st.markdown("### Từng lần bị cảnh báo")
if rep["events"]:
    st.dataframe(pd.DataFrame([{"từ (s)": round(e["t_onset"], 1), "đến (s)": round(e["t_end"], 1),
                                "mức": LEVEL_STYLE.get(e["level"], ("", e["level"]))[1], "điểm cao nhất": round(e["p_peak"], 2),
                                "loại": CATEGORY_TEXT.get(e["category"], e["category"]), "trạng thái": STATUS_TEXT.get(e["status"], e["status"]),
                                "thận trọng": "có" if e["cautious"] else "", "luật nhận ra": "; ".join(e["explanation"]) or "—"}
                               for e in rep["events"]]), hide_index=True, use_container_width=True)
else:
    st.success("Không có lần cảnh báo nào trong chuyến đi này.")

st.markdown("### Tải báo cáo")
d1, d2, _ = st.columns([1, 1, 2])
d1.download_button("Tải PDF", trip_report_pdf(rep), f"safedrive_trip_{tid}.pdf", "application/pdf", type="primary", use_container_width=True)
d2.download_button("Tải JSON", json.dumps(rep, indent=1, default=float), f"safedrive_trip_{tid}.json", "application/json",
                   use_container_width=True)
st.caption("File PDF / JSON giữ nội dung tiếng Anh (font PDF hiện tại không hỗ trợ dấu tiếng Việt).")
with st.expander("Giới hạn của báo cáo (nên đọc)"):
    for x in LIMITS_VI:
        st.markdown("- " + x)
    st.caption(DISCLAIMER_VI)
