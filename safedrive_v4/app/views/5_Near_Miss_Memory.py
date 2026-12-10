from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from safedrive_v4.app.ui import (CATEGORY_TEXT, LEVEL_COLOR, LEVEL_STYLE, STATUS_TEXT, intro, link, page, store_banner,  # noqa: E402
                                 stores, tiles)
from safedrive_v4.event_memory.store import HUMAN_CATEGORIES  # noqa: E402

ERR_VI = {"reviewer name": "Hãy nhập bí danh người xem lại.", "a collision": "Muốn ghi “va chạm” phải viết bằng chứng (thấy gì, hư hại, "
          "biên bản), ít nhất 10 ký tự.", "category must": "Hãy chọn loại hợp lệ."}

page("Bộ nhớ suýt va chạm")
intro("Bộ nhớ sự kiện", "Xem lại các lần bị cảnh báo",
      "Mỗi lần AI cảnh báo được lưu thành một <b>sự kiện</b> kèm đoạn clip ngắn. Loại AI gán chỉ là <b>đề xuất</b>: con người xem "
      "clip rồi xác nhận, bác bỏ (báo động giả) hoặc gán lại. Va chạm không bao giờ được ghi tự động.",
      [("Lọc danh sách", "theo loại / trạng thái"), ("Mở một sự kiện", "xem clip trước – trong – sau"),
       ("Quyết định", "xác nhận · bác bỏ · gán lại"), ("Lưu & xuất", "có nhật ký ai xem, lúc nào")])
ev, ts = stores()
evs = ev.all()
if not evs:
    st.info("Chưa có sự kiện nào. Sự kiện xuất hiện khi AI cảnh báo trong lúc phân tích video hoặc chạy trực tiếp.")
    link("views/2_Video_Analysis.py", "Phân tích một video", ":material/movie:")
    st.stop()
n_un = sum(e.status == "unreviewed" for e in evs)
tiles([(str(len(evs)), "Tổng số sự kiện", f"từ {len({e.trip_id for e in evs})} chuyến đi", "sys"),
       (str(n_un), "Chờ xem lại", "chưa có người xem", "warn" if n_un else "sys"),
       (str(sum(e.status in ("confirmed", "relabelled") and e.category != "normal" for e in evs)), "Đã xác nhận có nguy cơ", "do người xem", "sys"),
       (str(sum(e.status == "rejected" for e in evs)), "Báo động giả", "đã bị bác bỏ", "sys")])
st.markdown("### Danh sách")
f1, f2, f3 = st.columns([2, 2, 1])
cats = sorted({e.category for e in evs})
cat = f1.multiselect("Loại", cats, default=cats, format_func=lambda k: CATEGORY_TEXT.get(k, k))
stat = f2.multiselect("Trạng thái", ["unreviewed", "confirmed", "rejected", "relabelled"],
                      default=["unreviewed", "confirmed", "relabelled"], format_func=lambda k: STATUS_TEXT.get(k, k))
only_trip = f3.toggle("Chỉ chuyến đi đang chọn", value=False, disabled=not st.session_state.get("trip_id"))
sel = [e for e in evs if e.category in cat and e.status in stat and (not only_trip or e.trip_id == st.session_state.get("trip_id"))]
if not sel:
    st.info("Không có sự kiện nào khớp bộ lọc.")
    st.stop()
st.dataframe(pd.DataFrame([{"sự kiện": e.event_id, "chuyến đi": e.trip_id, "thời gian (s)": f"{e.t_onset:.1f}–{e.t_end:.1f}",
                            "loại": CATEGORY_TEXT.get(e.category, e.category), "trạng thái": STATUS_TEXT.get(e.status, e.status),
                            "mức cao nhất": LEVEL_STYLE.get(e.level_peak, ("", e.level_peak))[1], "điểm": round(e.p_peak, 2),
                            "có clip": "có" if e.clip and Path(e.clip).exists() else "không"} for e in sel]),
             hide_index=True, use_container_width=True, height=min(320, 38 + 35 * len(sel)))
eid = st.selectbox("Mở sự kiện", [e.event_id for e in sel],
                   format_func=lambda k: (lambda e: f"{k} · {CATEGORY_TEXT.get(e.category, '')} · {STATUS_TEXT.get(e.status, '')} · "
                                                    f"giây {e.t_onset:.1f}")(next(x for x in sel if x.event_id == k)))
e = ev.get(eid)
st.markdown("### Chi tiết sự kiện")
a, b = st.columns([3, 2])
with a:
    if e.clip and Path(e.clip).exists():
        st.video(e.clip)
        o = e.clip_offsets
        st.caption(f"Trong clip: trước sự kiện 0–{o.get('onset', 0):.1f} s · sự kiện {o.get('onset', 0):.1f}–"
                   f"{o.get('end', o.get('onset', 0)):.1f} s · sau sự kiện đến {o.get('post_end', 0):.1f} s")
    else:
        st.info("Sự kiện này không có clip (clip từ camera trực tiếp chỉ được lưu khi có ổ mã hoá).")
with b:
    st.markdown(f'<span class="sd-badge" style="background:{LEVEL_COLOR.get(e.level_peak, "#64748b")}">'
                f'{LEVEL_STYLE.get(e.level_peak, ("", e.level_peak))[1]}</span>', unsafe_allow_html=True)
    st.markdown(f"**{CATEGORY_TEXT.get(e.category, e.category)}** · {STATUS_TEXT.get(e.status, e.status)}")
    st.markdown(f"- Điểm nguy cơ cao nhất **{e.p_peak:.2f}** lúc giây {e.t_peak:.1f}\n"
                f"- Độ tin cậy hình ảnh thấp nhất {e.reliability_min:.2f}" + (" · *thận trọng*" if e.cautious else "") +
                f"\n- Đối tượng liên quan: {', '.join('#' + str(i) for i in e.track_ids) or 'không có'}")
    if e.explanation:
        st.markdown("**Luật suy luận nhận ra:**")
        for x in e.explanation[:3]:
            st.caption(x)
    else:
        st.caption("Không có luật suy luận nào kích hoạt (chỉ có điểm của mô hình).")
    link("views/4_Risk_Explanation.py", "Xem giải thích đầy đủ", ":material/psychology:")
if e.risk_timeline:
    rt = pd.DataFrame(e.risk_timeline, columns=["t", "p", "level", "kg_evidence", "reliability"])
    from safedrive_v4.app.ui import risk_chart
    st.plotly_chart(risk_chart(rt["t"], rt["p"], 170, [(e.t_onset, e.t_end)]), use_container_width=True)

st.markdown("### Bạn đánh giá thế nào?")
with st.form("review"):
    c1, c2 = st.columns(2)
    who = c1.text_input("Bí danh người xem lại (không dùng tên thật)")
    dec = c2.radio("Quyết định", ["confirm", "reject", "relabel"], horizontal=True,
                   format_func={"confirm": "Đúng là nguy hiểm", "reject": "Báo động giả", "relabel": "Gán loại khác"}.get)
    newcat = st.selectbox("Loại (khi chọn “Gán loại khác”)", HUMAN_CATEGORIES, format_func=lambda k: CATEGORY_TEXT.get(k, k))
    notes = st.text_input("Ghi chú")
    evidence = st.text_area("Bằng chứng (bắt buộc nếu ghi va chạm: thấy gì, hư hại, biên bản)")
    if st.form_submit_button("Lưu đánh giá", type="primary"):
        try:
            ev.review(eid, dec, who, newcat if dec == "relabel" else None, notes, evidence)
            st.success("Đã lưu.")
            st.rerun()
        except ValueError as ex:
            st.error(next((v for k, v in ERR_VI.items() if str(ex).startswith(k)), str(ex)))
if e.review_log:
    st.markdown("**Nhật ký xem lại**")
    st.dataframe(pd.DataFrame(e.review_log), hide_index=True, use_container_width=True)
st.download_button("Xuất sự kiện này (JSON)", json.dumps(asdict(e), indent=1, default=float), f"event_{eid}.json", "application/json")
store_banner(ev)
