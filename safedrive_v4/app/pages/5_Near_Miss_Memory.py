from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from safedrive_v4.app.ui import CATEGORY_TEXT, LEVEL_STYLE, STATUS_TEXT, header, page, store_banner, stores  # noqa: E402
from safedrive_v4.event_memory.store import HUMAN_CATEGORIES  # noqa: E402

page("Bộ nhớ suýt va chạm", "🧠")
header("🧠 Bộ nhớ suýt va chạm",
       "Loại sự kiện tự động chỉ là đề xuất. Va chạm không bao giờ được ghi tự động: chỉ người xem lại kèm bằng chứng mới ghi được.")
ev, ts = stores()
store_banner(ev)
evs = ev.all()
if not evs:
    st.info("Chưa có sự kiện nào.")
    st.stop()
f1, f2 = st.columns(2)
cats = sorted({e.category for e in evs})
cat = f1.multiselect("Loại", cats, default=cats, format_func=lambda k: CATEGORY_TEXT.get(k, k))
stat = f2.multiselect("Trạng thái xem lại", ["unreviewed", "confirmed", "rejected", "relabelled"],
                      default=["unreviewed", "confirmed", "relabelled"], format_func=lambda k: STATUS_TEXT.get(k, k))
sel = [e for e in evs if e.category in cat and e.status in stat]
st.dataframe(pd.DataFrame([{"sự kiện": e.event_id, "chuyến đi": e.trip_id, "thời gian (s)": f"{e.t_onset:.1f}–{e.t_end:.1f}",
                            "loại": CATEGORY_TEXT.get(e.category, e.category), "trạng thái": STATUS_TEXT.get(e.status, e.status),
                            "mức cao nhất": LEVEL_STYLE.get(e.level_peak, ("", e.level_peak))[1], "p": round(e.p_peak, 2),
                            "bằng chứng KG": round(e.kg_evidence_peak, 2), "thận trọng": e.cautious, "clip": e.clip_status} for e in sel]),
             hide_index=True, use_container_width=True)
if not sel:
    st.stop()
eid = st.selectbox("Mở sự kiện", [e.event_id for e in sel],
                   format_func=lambda k: f"{k} · {CATEGORY_TEXT.get(next(e for e in sel if e.event_id == k).category, '')}")
e = ev.get(eid)
a, b = st.columns([3, 2])
if e.clip and Path(e.clip).exists():
    a.video(e.clip)
    o = e.clip_offsets
    a.caption(f"Clip: trước sự kiện đến {o.get('onset', 0):.1f} s · sự kiện {o.get('onset', 0):.1f}–{o.get('end', o.get('onset', 0)):.1f} s · "
              f"sau sự kiện đến {o.get('post_end', 0):.1f} s (thời gian trong clip)")
else:
    a.info(f"Không có clip: {e.clip_status}")
with b:
    st.markdown(f"**{CATEGORY_TEXT.get(e.category, e.category)}** · trạng thái **{STATUS_TEXT.get(e.status, e.status)}**")
    st.write(f"Cao nhất: {LEVEL_STYLE.get(e.level_peak, ('', e.level_peak))[1]}, p={e.p_peak:.2f} lúc {e.t_peak:.1f} s · "
             f"bằng chứng rủi ro KG {e.kg_evidence_peak:.2f} · độ tin cậy nhận thức thấp nhất {e.reliability_min:.2f}"
             f"{' · thận trọng' if e.cautious else ''}")
    for x in e.explanation[:3]:
        st.code(x, language=None)
    if not e.explanation:
        st.write("Không có luật đồ thị tri thức nào kích hoạt (chỉ có đóng góp đặc trưng).")
if e.risk_timeline:
    rt = pd.DataFrame(e.risk_timeline, columns=["t", "p", "level", "kg_evidence", "reliability"])
    st.line_chart(rt.set_index("t")[["p", "kg_evidence", "reliability"]].rename(
        columns={"p": "xác suất rủi ro", "kg_evidence": "bằng chứng KG", "reliability": "độ tin cậy nhận thức"}), height=180)
st.caption(f"Lịch sử track: {len(e.track_history)} lần quan sát của các phương tiện {e.track_ids}")
st.subheader("Xem lại")
with st.form("review"):
    who = st.text_input("Bí danh người xem lại")
    dec = st.radio("Quyết định", ["confirm", "reject", "relabel"], horizontal=True,
                   format_func={"confirm": "Xác nhận loại", "reject": "Bác bỏ (báo động giả)", "relabel": "Gán lại nhãn"}.get)
    newcat = st.selectbox("Loại (khi gán lại nhãn)", HUMAN_CATEGORIES, format_func=lambda k: CATEGORY_TEXT.get(k, k))
    notes = st.text_input("Ghi chú")
    evidence = st.text_area("Bằng chứng (bắt buộc với va chạm: thấy gì, hư hại, biên bản)")
    if st.form_submit_button("Lưu kết quả xem lại"):
        try:
            ev.review(eid, dec, who, newcat if dec == "relabel" else None, notes, evidence)
            st.success("Đã lưu.")
            st.rerun()
        except ValueError as ex:
            st.error(str(ex))
if e.review_log:
    st.dataframe(pd.DataFrame(e.review_log), hide_index=True, use_container_width=True)
st.download_button("⬇ Xuất sự kiện này (JSON)", json.dumps(asdict(e), indent=1, default=float), f"event_{eid}.json", "application/json")
