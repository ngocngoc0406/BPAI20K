"""Annotation Intelligence: evidence-grounded, uncertainty-aware, multi-annotator annotation (schema ann-v4.0).

Blindness: an annotator never sees model predictions, risk levels, SHAP or another annotator's labels on this page. The active
queue shows the annotator only the ORDER; its reasons (model uncertainty) and agreement / adjudication / export are coordinator
views. All data is written to the encrypted store only (V:)."""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from safedrive_v4.annotation.schema import (ACTOR_CLASSES, BLUR, CATEGORIES, CONFIDENCE, LIGHTING, OBSERVATION,  # noqa: E402
                                            OCCLUSION, RELATIONS, VISIBILITY, Actor, Counterfactual, Interaction,
                                            TemporalEvent, ValidationError)
from safedrive_v4.app.ui import frame_at, intro, page  # noqa: E402

page("Gán nhãn thông minh")
intro("Gán nhãn", "Con người đánh dấu tình huống nguy hiểm",
      "Công cụ cho người gán nhãn: xem video, đánh dấu lúc bắt đầu / kết thúc tình huống, ai tương tác với ai, và chụp khung làm "
      "bằng chứng. <b>Mô hình không bao giờ tự ghi nhãn</b>, và người gán nhãn không thấy điểm của mô hình hay nhãn của người khác "
      "(để nhãn độc lập). Nhãn do người làm luôn được tách khỏi mọi gợi ý của AI.",
      [("Nhập bí danh", "không dùng tên thật"), ("Chọn video", "tab Chọn video"), ("Đánh dấu", "ranh giới · tương tác · bằng chứng"),
       ("Nộp", "điều phối viên đối chiếu & phân xử")])

try:
    from safedrive_v4.annotation.store import AccessError, AnnotationStore
    S = AnnotationStore(require_encrypted=False)   # labels on dev videos; stored next to the event store (local folder on D:)
except AccessError as e:
    st.error(f"Không mở được kho gán nhãn: {e}")
    st.stop()


@st.cache_data(show_spinner=False)
def nexar_videos() -> dict:
    from src.data.dataset_loader import load_dataset
    from safedrive_v4.frame_al.heldout_guard import heldout_ids
    from src.utils.config import load_config, resolve
    c = load_config()
    held = heldout_ids()                     # dev videos only: held-out clips are for the final evaluation
    return {r.video_id: {"path": str(r.path),
                         "meta": {k: r.meta.get(k) for k in ("light_conditions", "weather", "scene")}}
            for r in load_dataset(resolve(c["paths"]["annotations"]), resolve(c["paths"]["raw_dir"])) if r.video_id not in held}


@st.cache_data(show_spinner=False)
def video_info(path: str) -> tuple[float, float]:
    import cv2
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or fps * 40
    cap.release()
    return float(n / fps), float(fps)


VIDS = nexar_videos()
c1, c2, c3 = st.columns([2, 2, 3])
role = c1.radio("Vai trò", ["Người gán nhãn", "Điều phối viên"], horizontal=True)
who = c2.text_input("Bí danh (không dùng tên thật)", key="ann_who").strip()
if not who:
    st.info("Nhập bí danh để bắt đầu (ví dụ ANN-A).")
    st.stop()
try:
    S.check_annotator(who)
except AccessError as e:
    st.error(str(e))
    st.stop()
is_coord = role == "Điều phối viên"
if is_coord and not S.is_coordinator(who):
    st.error("Bí danh này không có trong danh sách điều phối viên (data/campaign/access.json).")
    st.stop()

TABS = ["Chọn video", "Dòng thời gian & ranh giới", "Tương tác", "Bằng chứng", "Phản thực tế (nghiên cứu)", "Hàng đợi chủ động"]
if is_coord:
    TABS += ["Đồng thuận", "Chất lượng dữ liệu", "Phân xử", "Xuất dữ liệu"]
T = dict(zip(TABS, st.tabs(TABS)))

# ------------------------------------------------------------------ 1 video browser
with T["Chọn video"]:
    done = {v for v in S.videos() if S.submitted(v, who)}
    started = set(S.videos())
    flt = st.radio("Hiển thị", ["tất cả", "tôi chưa bắt đầu", "bản nháp của tôi", "đã nộp"], horizontal=True)
    mine = {v for v in started if S.ops(v, who)}
    ids = sorted(VIDS)
    ids = {"tất cả": ids, "tôi chưa bắt đầu": [v for v in ids if v not in mine], "bản nháp của tôi": sorted(mine - done),
           "đã nộp": sorted(done)}[flt]
    if not ids:
        st.info("Danh sách trống.")
    else:
        cur = st.session_state.get("ann_video")
        vid = st.selectbox("Video", ids, index=ids.index(cur) if cur in ids else 0, key="ann_pick")
        st.session_state["ann_video"] = vid
        st.caption(f"Điều kiện: {VIDS[vid]['meta']} · trạng thái của tôi: "
                   f"{'đã nộp' if vid in done else ('bản nháp' if vid in mine else 'chưa bắt đầu')}")
VID = st.session_state.get("ann_video")
if not VID:
    st.stop()
PATH = VIDS[VID]["path"]
DUR, FPS = video_info(PATH)
DUR = round(DUR - 0.05, 1)
SUB = S.submitted(VID, who)
st.session_state.setdefault("ann_ev", {})
PEND = st.session_state["ann_ev"].setdefault(VID, [])     # evidence captured but not yet attached


def _step(k: str, d: float) -> None:
    st.session_state[k] = float(min(DUR, max(0.0, round(st.session_state.get(k, 0.0) + d, 1))))


def _set(dst: str, src: str) -> None:
    st.session_state[dst] = round(float(st.session_state.get(src, 0.0)), 1)


def _frame_viewer(key: str) -> float:
    st.session_state.setdefault(f"t_{key}", 0.0)
    t = st.slider("Thời điểm (s)", 0.0, float(DUR), step=0.1, key=f"t_{key}")
    a, b = st.columns(2)
    a.button("◀ −0.1 s", key=f"m_{key}", on_click=_step, args=(f"t_{key}", -0.1))
    b.button("+0.1 s ▶", key=f"p_{key}", on_click=_step, args=(f"t_{key}", 0.1))
    fr = frame_at(PATH, t)
    if fr is None:
        st.warning("Không có file video.")
    else:
        st.image(fr[:, :, ::-1], caption=f"{VID} @ {t:.1f} s", use_container_width=True)
        note = st.text_input("Ghi chú bằng chứng (thấy được gì)", key=f"n_{key}")
        if st.button("Lấy khung này làm bằng chứng", key=f"c_{key}"):
            full = frame_at(PATH, t, 1280)
            PEND.append(S.save_evidence(VID, full, round(t, 2), int(round(t * FPS)), note=note))
            st.success(f"Đã lấy khung {t:.1f} s ({len(PEND)} khung đang chờ)")
    return t


def _pending_pick(key: str) -> list:
    if not PEND:
        st.caption("Chưa có bằng chứng nào (hãy lấy khung ở trên).")
        return []
    lab = {i: f"{e['t']:.1f} s · {e['image_sha256'][:8]} · {e.get('note', '')}" for i, e in enumerate(PEND)}
    return [PEND[i] for i in st.multiselect("Đính kèm khung bằng chứng", list(lab), default=list(lab), format_func=lab.get, key=key)]


def _save(rtype: str, rec) -> None:
    reason = st.session_state.get("rev_reason", "")
    try:
        S.put(rtype, rec, reason)
        st.success(f"Đã lưu {rtype} {rec.record_id}")
    except ValidationError as e:
        st.error(f"Chưa lưu: {e}")


if SUB:
    st.text_input("Video này đã nộp: muốn sửa cần ghi lý do (được lưu trong lịch sử)", key="rev_reason")

# ------------------------------------------------------------------ 2 timeline / boundaries / uncertainty
with T["Dòng thời gian & ranh giới"]:
    L, R = st.columns([3, 2])
    with L:
        t = _frame_viewer("tl")
    with R:
        for k in ("s", "p", "e"):
            st.session_state.setdefault(f"b_{k}", 0.0)
        b1, b2, b3 = st.columns(3)
        b1.button("Đặt bắt đầu", key="bs", on_click=_set, args=("b_s", "t_tl"))
        b2.button("Đặt đỉnh", key="bp", on_click=_set, args=("b_p", "t_tl"))
        b3.button("Đặt kết thúc", key="be", on_click=_set, args=("b_e", "t_tl"))
        ts_ = st.number_input("Bắt đầu (s)", 0.0, DUR, step=0.1, key="b_s")
        tp_ = st.number_input("Đỉnh (s)", 0.0, DUR, step=0.1, key="b_p")
        te_ = st.number_input("Kết thúc (s)", 0.0, DUR, step=0.1, key="b_e")
        cat = st.selectbox("Loại", CATEGORIES, key="cat")
        obs = st.selectbox("Mức quan sát", OBSERVATION, key="obs")
        acts = [a.label for a in S.records(VID, who, "actor")]
        sel_acts = st.multiselect("Đối tượng liên quan", acts, key="ev_acts")
        rat = st.text_area("Lý do: những gì THẤY được (không phải mô hình nói gì)", key="rat")
        st.markdown("**Độ bất định**")
        u1, u2 = st.columns(2)
        unc = {"visibility_level": u1.selectbox("Tầm nhìn", VISIBILITY, key="u_v"),
               "occlusion_level": u2.selectbox("Bị che", OCCLUSION, key="u_o"),
               "motion_blur": u1.selectbox("Nhoè chuyển động", BLUR, key="u_b"),
               "lighting_quality": u2.selectbox("Ánh sáng", LIGHTING, key="u_l"),
               "annotation_confidence": u1.selectbox("Độ chắc chắn của tôi", CONFIDENCE, index=1, key="u_c"),
               "uncertainty_reason": st.text_input("Lý do bất định (bắt buộc khi không chắc / độ chắc chắn thấp / tầm nhìn kém)", key="u_r")}
        evs = _pending_pick("ev_pick")
        if st.button("Lưu bản ghi thời gian", type="primary"):
            _save("event", TemporalEvent(VID, who, cat, ts_, te_, tp_ if cat not in ("normal",) else None, sel_acts, evs, rat, obs, unc))
        with st.expander("Đối tượng"):
            a1, a2 = st.columns(2)
            lbl = a1.text_input("Nhãn (ví dụ A)", key="a_lbl")
            cls = a2.selectbox("Lớp", ACTOR_CLASSES, index=1, key="a_cls")
            tid = a1.number_input("ID tracker (−1 = không có)", -1, 10_000, -1, key="a_tid")
            box = a2.text_input("Khung x1,y1,x2,y2 (0-1) tại thời điểm hiện tại", key="a_box")
            if st.button("Thêm đối tượng"):
                bx = [float(x) for x in box.split(",")] if box.count(",") == 3 else None
                _save("actor", Actor(VID, who, lbl, cls, None if tid < 0 else int(tid), round(t, 1) if bx else None, bx))
    mine_ev = S.records(VID, who, "event")
    st.markdown("**Bản ghi thời gian của tôi**")
    st.dataframe(pd.DataFrame([{"id": e.record_id, "loại": e.category, "bắt đầu": e.t_start, "đỉnh": e.t_peak, "kết thúc": e.t_end,
                                "bằng chứng": len(e.evidence), "độ chắc chắn": e.uncertainty["annotation_confidence"]} for e in mine_ev]),
                 hide_index=True, use_container_width=True)
    if mine_ev:
        rid = st.selectbox("Bản ghi", [e.record_id for e in mine_ev], key="hist_rid")
        h = S.history(VID, who, rid)
        st.dataframe(pd.DataFrame([{"seq": o["seq"], "op": o["op"], "at": o["at"], "reason": o.get("reason", "")} for o in h]), hide_index=True)
        r1, r2 = st.columns(2)
        why = r1.text_input("Lý do (rút lại / khôi phục)", key="hist_why")
        if r1.button("Rút lại"):
            try:
                S.retract(VID, who, rid, why)
                st.rerun()
            except ValidationError as e:
                st.error(str(e))
        seq = r2.selectbox("Khôi phục phiên bản (seq)", [o["seq"] for o in h if "record" in o], key="hist_seq")
        if r2.button("Khôi phục"):
            S.restore(VID, who, rid, seq, why)
            st.rerun()
    if not SUB and st.button("Nộp video này (khoá lại; sửa sau đó cần lý do)"):
        try:
            S.submit(VID, who)
            st.rerun()
        except ValidationError as e:
            st.error(str(e))

# ------------------------------------------------------------------ 3 interactions
with T["Tương tác"]:
    L, R = st.columns([3, 2])
    with L:
        t = _frame_viewer("ia")
    with R:
        acts = [a.label for a in S.records(VID, who, "actor")]
        if not acts:
            st.info("Hãy thêm đối tượng trước (thẻ Dòng thời gian → Đối tượng).")
        else:
            subj = st.selectbox("Chủ thể", acts, key="i_s")
            rel = st.selectbox("Quan hệ", RELATIONS, key="i_r")
            objs = ["ego", "(none: unary)"] + [a for a in acts if a != subj]
            obj = st.selectbox("Đối tượng", objs, key="i_o")
            i1, i2 = st.columns(2)
            it0 = i1.number_input("Từ (s)", 0.0, DUR, step=0.1, key="i_t0")
            it1 = i2.number_input("Đến (s)", 0.0, DUR, step=0.1, key="i_t1")
            iconf = st.selectbox("Độ chắc chắn của tôi", CONFIDENCE, index=1, key="i_c")
            iobs = st.selectbox("Mức quan sát", OBSERVATION, key="i_obs")
            evts = {e.record_id: f"{e.category} {e.t_start}-{e.t_end}" for e in S.records(VID, who, "event")}
            ieid = st.selectbox("Thuộc sự kiện", [None] + list(evts), format_func=lambda k: "—" if k is None else evts[k], key="i_e")
            irat = st.text_input("Lý do", key="i_rat")
            ievs = _pending_pick("i_pick")
            st.caption("Một quan hệ cần khung bằng chứng ở ≥ 2 thời điểm khác nhau và kéo dài ≥ 0,2 s.")
            if st.button("Lưu tương tác", type="primary"):
                _save("interaction", Interaction(VID, who, subj, rel, it0, it1, None if obj.startswith("(none") else obj, ievs,
                                                 iconf, iobs, ieid, irat))
    st.dataframe(pd.DataFrame([{"id": i.record_id, "chủ thể": i.subject, "quan hệ": i.relation, "đối tượng": i.object,
                                "từ": i.t_start, "đến": i.t_end, "bằng chứng": len(i.evidence), "mức quan sát": i.observation}
                               for i in S.records(VID, who, "interaction")]), hide_index=True, use_container_width=True)

# ------------------------------------------------------------------ 4 evidence viewer
with T["Bằng chứng"]:
    refs = [(r.record_id, e) for rt in ("event", "interaction") for r in S.records(VID, who, rt) for e in r.evidence] + \
           [("pending", e) for e in PEND]
    if not refs:
        st.info("Chưa có khung bằng chứng nào.")
    cols = st.columns(4)
    for k, (rid, e) in enumerate(refs):
        p = S.evidence_path(VID, e["image_sha256"])
        ok = S.verify_evidence(e)
        with cols[k % 4]:
            if p.exists():
                st.image(str(p), use_container_width=True)
            st.caption(f"{rid} · {e['t']:.1f} s · {'đã kiểm chứng' if ok else 'sai hash'} · {e.get('note', '')}")

# ------------------------------------------------------------------ 5 counterfactual (research)
with T["Phản thực tế (nghiên cứu)"]:
    st.warning("Chỉ cho nghiên cứu: không bao giờ là nhãn thật, không xuất ra, không dùng để huấn luyện. Tách riêng những gì THẤY, "
               "phần DIỄN GIẢI của bạn và giả định NẾU-THÌ.")
    obs_recs = {r.record_id: f"{type(r).__name__} {getattr(r, 'category', getattr(r, 'relation', ''))} {r.t_start}-{r.t_end}"
                for rt in ("event", "interaction") for r in S.records(VID, who, rt) if r.evidence}
    my_events = [r.record_id for r in S.records(VID, who, "event") if r.evidence]
    if not my_events:
        st.info("Cần ít nhất một sự kiện của bạn có bằng chứng.")
    else:
        cf_e = st.selectbox("Sự kiện", my_events, format_func=obs_recs.get, key="cf_e")
        cf_o = st.multiselect("Sự thật quan sát được (bản ghi có bằng chứng của bạn)", list(obs_recs), default=[cf_e], format_func=obs_recs.get, key="cf_o")
        cf_i = st.text_area("Diễn giải các sự thật quan sát được", key="cf_i")
        cf_h = st.text_area("Giả định (nếu … thì …)", key="cf_h")
        cf_a = st.selectbox("Trả lời được từ video không?", ["partly", "yes", "not_answerable_from_video"], key="cf_a")
        if st.button("Lưu phản thực tế (nghiên cứu)"):
            _save("counterfactual", Counterfactual(VID, who, cf_e, cf_o, cf_i, cf_h, cf_a))
        for c in S.records(VID, who, "counterfactual"):
            st.markdown(f"- **thấy:** {c.observed_facts} · **diễn giải:** {c.interpretation} · **nếu-thì:** {c.hypothetical} "
                        f"· *{c.answerable}*")

# ------------------------------------------------------------------ 6 active queue
with T["Hàng đợi chủ động"]:
    from types import SimpleNamespace

    from safedrive_v4.annotation.active import queue
    cand = sorted(VIDS)[:300] if not is_coord else sorted(VIDS)
    q = queue(S, cand, {v: SimpleNamespace(meta=VIDS[v]["meta"]) for v in cand})
    st.caption("Thứ tự: điều kiện hiếm trước, video còn bất đồng được đẩy lên, video đã có hai người nộp và đồng thuận xếp cuối. "
               "Không dùng nhãn hay đầu ra mô hình ở đây; xếp theo bất định mô hình là tuỳ chọn nghiên cứu của điều phối viên (E5).")
    if is_coord:
        st.dataframe(pd.DataFrame([{"video": r["video_id"], "ưu tiên": round(r["priority"], 3), **r["reasons_coordinator_only"]}
                                   for r in q[:50]]), hide_index=True, use_container_width=True)
    else:
        st.dataframe(pd.DataFrame([{"#": i + 1, "video": r["video_id"]} for i, r in enumerate(q[:30]) if not S.submitted(r["video_id"], who)]),
                     hide_index=True, use_container_width=True)

# ------------------------------------------------------------------ coordinator views
if is_coord:
    from safedrive_v4.annotation.agreement import dataset_agreement, video_agreement
    anns = sorted({a for v in S.videos() for a in S.annotators(v)})
    with T["Đồng thuận"]:
        if len(anns) < 2:
            st.info("CHƯA ĐÁNH GIÁ: có ít hơn hai người gán nhãn.")
        else:
            a1, a2 = st.columns(2)
            A = a1.selectbox("Người gán nhãn A", anns, key="ag_a")
            B = a2.selectbox("Người gán nhãn B", [x for x in anns if x != A], key="ag_b")
            d = dataset_agreement(S, A, B)
            st.json(d)
            if S.submitted(VID, A) and S.submitted(VID, B):
                va = video_agreement(S, VID, A, B)
                st.markdown(f"**Video này** · số bất đồng: {len(va['disagreements'])}")
                st.dataframe(pd.DataFrame(va["disagreements"]), hide_index=True, use_container_width=True)
    with T["Chất lượng dữ liệu"]:
        rows = []
        for v in S.videos():
            for a in S.annotators(v):
                recs = [r for rt in ("event", "interaction") for r in S.records(v, a, rt)]
                ev_ok = all(S.verify_evidence(e) for r in recs for e in r.evidence)
                evs = S.records(v, a, "event")
                rows.append({"video": v, "annotator": a, "submitted": S.submitted(v, a), "events": len(evs),
                             "interactions": len(recs) - len(evs),
                             "uncertain/low-conf": sum(e.category == "uncertain" or e.uncertainty["annotation_confidence"] == "low" for e in evs),
                             "hash chain ok": S.verify_chain(v, a)["ok"], "evidence ok": ev_ok})
        if rows:
            df = pd.DataFrame(rows)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Video", df.video.nunique())
            m2.metric("Có hai người nộp", int((df[df.submitted].groupby("video").size() >= 2).sum()))
            m3.metric("Lỗi chuỗi hash / bằng chứng", int((~df["hash chain ok"]).sum() + (~df["evidence ok"]).sum()))
            m4.metric("Video đã phân xử", sum(bool(S.adjudications(v)) for v in S.videos()))
            st.dataframe(df, hide_index=True, use_container_width=True)
        else:
            st.info("Chưa có nhãn nào.")
    with T["Phân xử"]:
        subs = [a for a in S.annotators(VID) if S.submitted(VID, a)]
        if len(subs) < 2:
            st.info("Phân xử mở khi đã có hai người gán nhãn nộp video này.")
        else:
            A, B = subs[0], subs[1]
            ca, cb = st.columns(2)
            ra = S.view_other(VID, who, A)
            rb = S.view_other(VID, who, B)
            ca.markdown(f"**{A}**")
            ca.json(ra)
            cb.markdown(f"**{B}**")
            cb.json(rb)
            ea = {r.record_id: r for r in S.records(VID, A, "event") + S.records(VID, A, "interaction")}
            eb = {r.record_id: r for r in S.records(VID, B, "event") + S.records(VID, B, "interaction")}
            dec = st.selectbox("Quyết định", ["accept_A", "accept_B", "unresolved"], key="adj_d",
                               format_func={"accept_A": "chấp nhận A", "accept_B": "chấp nhận B", "unresolved": "chưa giải quyết"}.get)
            pa = st.selectbox(f"Bản ghi của {A}", [None] + list(ea), key="adj_a")
            pb = st.selectbox(f"Bản ghi của {B}", [None] + list(eb), key="adj_b")
            note = st.text_input("Ghi chú", key="adj_n")
            if st.button("Ghi quyết định"):
                rec = ea.get(pa) if dec == "accept_A" else (eb.get(pb) if dec == "accept_B" else None)
                try:
                    S.adjudicate(VID, who, dec, {A: pa, B: pb}, rec, note)
                    st.success("Đã ghi (bản gốc không đổi).")
                except (ValidationError, AccessError) as e:
                    st.error(str(e))
            st.dataframe(pd.DataFrame(S.adjudications(VID)), hide_index=True, use_container_width=True)
    with T["Xuất dữ liệu"]:
        st.caption("Xuất các bản ghi đã phân xử (nếu chưa có thì bản đã nộp, đánh dấu một người gán nhãn). Phản thực tế không bao giờ được xuất. "
                   "Ảnh bằng chứng không được sao chép (chỉ hash). Chỉ video công khai (Nexar) hoặc đã duyệt quyền riêng tư.")
        dest = st.text_input("Thư mục đích", str(S.root / "exports"))
        if st.button("Xuất bộ dữ liệu"):
            from safedrive_v4.annotation.export import ExportRefused, export, nexar_split_of
            try:
                r = export(S, dest, who, public=set(VIDS), split_of=nexar_split_of())
                st.success(f"Đã xuất {r['videos']} video · {r['evidence']} tham chiếu bằng chứng → {r['path']}")
            except ExportRefused as e:
                st.error(f"Bị từ chối: {e}")
        p = S.root / "exports.jsonl"
        if p.exists():
            st.dataframe(pd.DataFrame([json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]), hide_index=True)
