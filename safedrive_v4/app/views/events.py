"""Page 4 · Event management: warning events (search, filters, evidence clip, human review, JSON export) and trips (history,
statistics, PDF / JSON report). Storage, clips and review log are the existing EventStore / TripStore mechanisms."""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from safedrive_v4.app.core import trip_report, trip_report_pdf  # noqa: E402
from safedrive_v4.app.ui import (CATEGORY_TEXT, DISCLAIMER_VI, KIND_TEXT, LEVEL_COLOR, LEVEL_STYLE, RULE_VI, STATUS_TEXT,  # noqa: E402
                                 head, no_trip, open_page, page, paginate, path_vi, risk_chart, store_banner, stores, tabbar, tiles)
from safedrive_v4.event_memory.store import HUMAN_CATEGORIES  # noqa: E402

ERR_VI = {"reviewer name": "Hãy nhập bí danh người xem lại.", "a collision": "Muốn ghi “va chạm” phải viết bằng chứng (thấy gì, hư hại, "
          "biên bản), ít nhất 10 ký tự.", "category must": "Hãy chọn loại hợp lệ."}
LIMITS_VI = [
    "Không có “điểm an toàn” tổng hợp: chưa có cách chấm nào được kiểm chứng.",
    "Điểm nguy cơ đến từ mô hình V3 đóng băng. Trên bộ chấm điểm cuối, mô hình bắt được khoảng 12 % tình huống nguy hiểm kèm khoảng "
    "9 báo động giả mỗi giờ; dưới 5 % được báo trước 2 giây.",
    "Mọi hình học đều ước lượng trên ảnh: không có làn đường, đèn tín hiệu hay khoảng cách đo thật.",
]


def date_range(key: str, dates: list[date]):
    lo, hi = min(dates), max(dates)
    v = st.date_input("Khoảng ngày", (lo, hi), min_value=lo, max_value=hi, key=key, format="DD/MM/YYYY")
    return (v[0], v[1]) if isinstance(v, (tuple, list)) and len(v) == 2 else (lo, hi)


page("Quản lý sự kiện")
head("Quản lý sự kiện")
ev, ts = stores()
tab = tabbar(["Sự kiện", "Chuyến đi"], "em")

# ============================================================== events
if tab == "Sự kiện":
    evs = ev.all()
    if not evs:
        st.info("Chưa có sự kiện nào. Sự kiện được tạo khi AI cảnh báo trong lúc phân tích video hoặc giám sát trực tiếp.")
        no_trip() if not ts.list() else None
        st.stop()
    with st.container(border=True):
        a, b, c, d = st.columns([2, 1.4, 1.6, 1.6])
        q = a.text_input("Tìm kiếm", placeholder="mã sự kiện, mã chuyến đi, lời giải thích…", key="em_q").strip().lower()
        lv_ = b.selectbox("Mức nguy cơ", ["all", "HIGH", "MODERATE"], key="em_lv",
                          format_func=lambda k: "Tất cả" if k == "all" else LEVEL_STYLE.get(k, ("", k))[1])
        st_ = c.selectbox("Trạng thái", ["all"] + list(STATUS_TEXT), key="em_st",
                          format_func=lambda k: "Tất cả" if k == "all" else STATUS_TEXT[k])
        lv = ["HIGH", "MODERATE"] if lv_ == "all" else [lv_]
        stt = list(STATUS_TEXT) if st_ == "all" else [st_]
        with d:
            d0, d1 = date_range("em_date", [date.fromisoformat(e.created[:10]) for e in evs])
        only_trip = st.toggle("Chỉ chuyến đi đang mở", value=False, disabled=not st.session_state.get("trip_id"), key="em_trip")
    sel = [e for e in evs if e.level_peak in lv and e.status in stt and d0 <= date.fromisoformat(e.created[:10]) <= d1
           and (not only_trip or e.trip_id == st.session_state.get("trip_id"))
           and (not q or q in e.event_id.lower() or q in e.trip_id.lower() or q in " ".join(e.explanation).lower())]
    sel.sort(key=lambda e: e.created, reverse=True)
    if not sel:
        st.info("Không có sự kiện nào khớp bộ lọc.")
        st.stop()
    page_items = paginate(sel, "em_events", 10)
    df = pd.DataFrame([{"Thời điểm tạo": e.created[:16].replace("T", " "), "Mức": LEVEL_STYLE.get(e.level_peak, ("", e.level_peak))[1],
                        "Điểm": round(e.p_peak, 2), "Trong video (s)": f"{e.t_onset:.1f}–{e.t_end:.1f}",
                        "Loại": CATEGORY_TEXT.get(e.category, e.category), "Trạng thái": STATUS_TEXT.get(e.status, e.status),
                        "Clip": "có" if e.clip and Path(e.clip).exists() else "—", "Mã": e.event_id} for e in page_items])
    pick = st.dataframe(df, hide_index=True, use_container_width=True, on_select="rerun", selection_mode="single-row", key="em_table")
    rows_sel = pick.selection.rows if pick and hasattr(pick, "selection") else []
    e = ev.get(page_items[rows_sel[0]].event_id if rows_sel else page_items[0].event_id)

    st.markdown(f"### Sự kiện `{e.event_id}`")
    a, b = st.columns([3, 2], gap="large")
    with a:
        if e.clip and Path(e.clip).exists():
            st.video(e.clip)
            o = e.clip_offsets
            st.caption(f"Trong clip: trước sự kiện 0–{o.get('onset', 0):.1f} s · sự kiện từ {o.get('onset', 0):.1f} s · "
                       f"sau sự kiện đến {o.get('post_end', 0):.1f} s")
        else:
            st.info("Sự kiện này không có clip bằng chứng (clip từ camera trực tiếp chỉ được lưu khi có ổ mã hoá).")
        if e.risk_timeline:
            rt = pd.DataFrame(e.risk_timeline, columns=["t", "p", "level", "kg_evidence", "reliability"])
            st.plotly_chart(risk_chart(rt["t"], rt["p"], 170, [(e.t_onset, e.t_end)]), use_container_width=True)
    with b:
        st.markdown(f'<span class="sd-badge" style="background:{LEVEL_COLOR.get(e.level_peak, "#64748b")}">'
                    f'{LEVEL_STYLE.get(e.level_peak, ("", e.level_peak))[1]}</span> &nbsp; **{CATEGORY_TEXT.get(e.category, e.category)}**',
                    unsafe_allow_html=True)
        st.markdown(f"- Trạng thái: **{STATUS_TEXT.get(e.status, e.status)}**\n- Điểm cao nhất **{e.p_peak:.2f}** lúc {e.t_peak:.1f} s\n"
                    f"- Độ tin cậy hình ảnh thấp nhất {e.reliability_min:.2f}" + (" · *thận trọng*" if e.cautious else "")
                    + f"\n- Đối tượng liên quan: {', '.join('#' + str(i) for i in e.track_ids) or 'không có'}")
        if e.explanation:
            st.markdown("**Vì sao cảnh báo:** " + "; ".join(dict.fromkeys(path_vi(x) for x in e.explanation[:3])))
        else:
            st.caption("Không có luật suy luận nào kích hoạt (chỉ có điểm của mô hình).")
        if (ts.root / e.trip_id / "meta.json").exists() and st.button("Xem giải thích AI trong Phân tích video", icon=":material/psychology:"):
            open_page("views/analysis.py", trip_id=e.trip_id, va_trip=e.trip_id, va_focus=round(e.t_peak, 1), _tab_va="Giải thích AI")
        st.download_button("Xuất sự kiện (JSON)", json.dumps(asdict(e), indent=1, default=float), f"event_{e.event_id}.json",
                           "application/json")

    st.markdown("### Xác nhận của con người")
    with st.form(f"review_{e.event_id}"):
        c1, c2 = st.columns(2)
        who = c1.text_input("Bí danh người xem lại (không dùng tên thật)")
        dec = c2.radio("Quyết định", ["confirm", "reject", "relabel"], horizontal=True,
                       format_func={"confirm": "Nguy hiểm thật", "reject": "Báo động giả", "relabel": "Chưa xác định / loại khác"}.get)
        cats = list(HUMAN_CATEGORIES)
        newcat = st.selectbox("Loại (khi chọn “Chưa xác định / loại khác”)", cats, index=cats.index("uncertain") if "uncertain" in cats else 0,
                              format_func=lambda k: CATEGORY_TEXT.get(k, k))
        notes = st.text_input("Ghi chú")
        evidence = st.text_area("Bằng chứng (bắt buộc nếu ghi va chạm: thấy gì, hư hại, biên bản)")
        if st.form_submit_button("Lưu đánh giá", type="primary"):
            try:
                ev.review(e.event_id, dec, who, newcat if dec == "relabel" else None, notes, evidence)
                st.success("Đã lưu vào nhật ký xem lại.")
                st.rerun()
            except ValueError as ex:
                st.error(next((v for k, v in ERR_VI.items() if str(ex).startswith(k)), str(ex)))
    if e.review_log:
        with st.expander(f"Nhật ký xem lại ({len(e.review_log)})"):
            st.dataframe(pd.DataFrame(e.review_log), hide_index=True, use_container_width=True)

# ============================================================== trips
else:
    trips = ts.list()
    if not trips:
        no_trip()
        st.stop()
    with st.container(border=True):
        a, b, c = st.columns([2, 2, 2])
        q = a.text_input("Tìm theo tên / mã", key="tr_q").strip().lower()
        kinds = sorted({t.get("data_kind") for t in trips if t.get("data_kind")})
        kd = b.multiselect("Loại dữ liệu", kinds, default=kinds, format_func=lambda k: KIND_TEXT.get(k, k), key="tr_kind")
        with c:
            d0, d1 = date_range("tr_date", [date.fromisoformat((t.get("created") or "1970-01-01")[:10]) for t in trips])
    sel = [t for t in trips if (t.get("data_kind") in kd or not t.get("data_kind"))
           and d0 <= date.fromisoformat((t.get("created") or "1970-01-01")[:10]) <= d1
           and (not q or q in str(t.get("name", "")).lower() or q in t["trip_id"].lower())]
    if not sel:
        st.info("Không có chuyến đi nào khớp bộ lọc.")
        st.stop()
    page_items = paginate(sel, "em_trips", 10)
    df = pd.DataFrame([{"Thời điểm": (t.get("created") or "")[:16].replace("T", " "), "Tên": t.get("name"),
                        "Loại": KIND_TEXT.get(t.get("data_kind"), t.get("data_kind")), "Thời lượng (s)": round(t.get("duration_s") or 0),
                        "Cảnh báo": t.get("n_events", 0), "Mã": t["trip_id"]} for t in page_items])
    pick = st.dataframe(df, hide_index=True, use_container_width=True, on_select="rerun", selection_mode="single-row", key="tr_table")
    rows_sel = pick.selection.rows if pick and hasattr(pick, "selection") else []
    cur = st.session_state.get("trip_id")
    tid = page_items[rows_sel[0]]["trip_id"] if rows_sel else (cur if cur in {t["trip_id"] for t in page_items} else page_items[0]["trip_id"])
    st.session_state["trip_id"] = tid
    rep = trip_report(tid, ev)

    st.markdown(f"### Báo cáo chuyến đi `{tid}`")
    tiles([(f"{(rep.get('duration_s') or 0) / 60:.1f} phút", "Thời lượng", "", "sys"),
           (str(rep["events_total"]), "Lần cảnh báo", "", "warn" if rep["events_total"] else "sys"),
           (str(rep["events_to_review"]), "Chờ xem lại", "chưa có người xác nhận", "warn" if rep["events_to_review"] else "sys"),
           (f'{rep["confirmed_near_miss"]} / {rep["rejected_false_alarms"]}', "Suýt va chạm / báo động giả", "do người xác nhận", "sys")])
    tl = pd.DataFrame(ts.timeline(tid))
    if len(tl):
        st.plotly_chart(risk_chart(tl["t"], tl["p"], 200, [(x["t_onset"], x["t_end"]) for x in rep["events"]]), use_container_width=True)
    d1_, d2_, d3_ = st.columns(3)
    d1_.download_button("Tải báo cáo PDF", trip_report_pdf(rep), f"safedrive_trip_{tid}.pdf", "application/pdf", type="primary",
                        use_container_width=True)
    d2_.download_button("Tải báo cáo JSON", json.dumps(rep, indent=1, default=float), f"safedrive_trip_{tid}.json", "application/json",
                        use_container_width=True)
    if d3_.button("Mở trong Phân tích video", use_container_width=True):
        open_page("views/analysis.py", trip_id=tid, va_trip=None, _tab_va="Dòng thời gian")
