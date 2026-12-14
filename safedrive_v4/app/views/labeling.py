"""Page 6 · Labeling & review: human labels only (schema ann-v4.0). Three tabs:
1. Labeling (annotator): boundaries, interactions, evidence frames, research counterfactuals, active queue.
2. Blind rating (K3): rate scene difficulty without seeing any model score, uncertainty or selection rank.
3. Review (coordinator): agreement, data quality, adjudication, export, K3 package / sheet comparison, bounding-box QC.
An annotator never sees model output or another annotator's labels; AI never writes or confirms a label."""
from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from safedrive_v4.annotation.schema import (ACTOR_CLASSES, BLUR, CATEGORIES, CONFIDENCE, LIGHTING, OBSERVATION,  # noqa: E402
                                            OCCLUSION, RELATIONS, VISIBILITY, Actor, Counterfactual, Interaction,
                                            TemporalEvent, ValidationError)
from safedrive_v4.app.ui import frame_at, head, page, tabbar  # noqa: E402

K3 = Path(__file__).resolve().parents[3] / "data/n3_k3"
K3_LABEL_VI = {"difficulty": "Độ khó đánh giá tình huống (1 rất dễ · 5 rất khó)", "lighting": "Ánh sáng",
               "small_objects": "Xe / người nhỏ hoặc ở xa", "occlusion": "Bị che khuất", "motion_blur": "Ảnh nhoè"}
K3_VALUE_VI = {"good": "tốt", "low": "yếu", "very_low": "rất yếu", "glare": "chói", "none": "không", "some": "vài", "many": "nhiều",
               "partial": "một phần", "heavy": "nặng", "mild": "nhẹ", "severe": "nặng"}

page("Gán nhãn & kiểm duyệt")
head("Gán nhãn & kiểm duyệt")
tab = tabbar(["Gán nhãn", "Đánh giá mù", "Kiểm duyệt"], "lb")


@st.cache_data(show_spinner=False)
def nexar_videos() -> dict:
    from src.data.dataset_loader import load_dataset
    from safedrive_v4.frame_al.heldout_guard import heldout_ids
    from src.utils.config import load_config, resolve
    c = load_config()
    held = heldout_ids()                     # dev videos only: held-out clips are for the final evaluation
    return {r.video_id: {"path": str(r.path), "meta": {k: r.meta.get(k) for k in ("light_conditions", "weather", "scene")}}
            for r in load_dataset(resolve(c["paths"]["annotations"]), resolve(c["paths"]["raw_dir"])) if r.video_id not in held}


@st.cache_data(show_spinner=False)
def video_info(path: str) -> tuple[float, float]:
    import cv2
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or fps * 40
    cap.release()
    return float(n / fps), float(fps)


def open_store():
    from safedrive_v4.annotation.store import AccessError, AnnotationStore
    try:
        return AnnotationStore(require_encrypted=False), AccessError   # local folder next to the event store
    except AccessError as e:
        st.error(f"Không mở được kho gán nhãn: {e}")
        st.stop()


# ================================================================================================ 1. labeling (annotator)
if tab == "Gán nhãn":
    S, AccessError = open_store()
    VIDS = nexar_videos()
    c1, c2 = st.columns([2, 3])
    who = c1.text_input("Bí danh người gán nhãn (không dùng tên thật)", key="ann_who").strip()
    if not who:
        st.info("Nhập bí danh để bắt đầu (ví dụ ANN-A). Trang này không hiển thị điểm mô hình hay nhãn của người khác.")
        st.stop()
    try:
        S.check_annotator(who)
    except AccessError as e:
        st.error(str(e))
        st.stop()
    done = {v for v in S.videos() if S.submitted(v, who)}
    mine = {v for v in S.videos() if S.ops(v, who)}
    flt = c2.radio("Hiển thị", ["tất cả", "tôi chưa bắt đầu", "bản nháp của tôi", "đã nộp"], horizontal=True)
    ids = sorted(VIDS)
    ids = {"tất cả": ids, "tôi chưa bắt đầu": [v for v in ids if v not in mine], "bản nháp của tôi": sorted(mine - done),
           "đã nộp": sorted(done)}[flt]
    if not ids:
        st.info("Danh sách trống.")
        st.stop()
    cur = st.session_state.get("ann_video")
    vid = st.selectbox("Video", ids, index=ids.index(cur) if cur in ids else 0, key="ann_pick")
    st.session_state["ann_video"] = vid
    st.caption(f"Điều kiện: {VIDS[vid]['meta']} · trạng thái của tôi: "
               f"{'đã nộp' if vid in done else ('bản nháp' if vid in mine else 'chưa bắt đầu')}")
    VID = vid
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
            st.caption("Chưa có bằng chứng nào (hãy lấy khung ở bên trái).")
            return []
        lab = {i: f"{e['t']:.1f} s · {e['image_sha256'][:8]} · {e.get('note', '')}" for i, e in enumerate(PEND)}
        return [PEND[i] for i in st.multiselect("Đính kèm khung bằng chứng", list(lab), default=list(lab), format_func=lab.get, key=key)]

    def _save(rtype: str, rec) -> None:
        try:
            S.put(rtype, rec, st.session_state.get("rev_reason", ""))
            st.success(f"Đã lưu {rtype} {rec.record_id}")
        except ValidationError as e:
            st.error(f"Chưa lưu: {e}")

    if SUB:
        st.text_input("Video này đã nộp: muốn sửa cần ghi lý do (được lưu trong lịch sử)", key="rev_reason")

    names = ["Dòng thời gian & ranh giới", "Tương tác", "Bằng chứng", "Phản thực tế (nghiên cứu)", "Hàng đợi chủ động"]
    T = dict(zip(names, st.tabs(names)))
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
            cat = st.selectbox("Loại tình huống", CATEGORIES, key="cat")
            obs = st.selectbox("Mức quan sát", OBSERVATION, key="obs")
            acts = [a.label for a in S.records(VID, who, "actor")]
            sel_acts = st.multiselect("Đối tượng tương tác", acts, key="ev_acts")
            rat = st.text_area("Lý do: những gì THẤY được (không phải mô hình nói gì)", key="rat")
            st.markdown("**Độ bất định của người gán**")
            u1, u2 = st.columns(2)
            unc = {"visibility_level": u1.selectbox("Tầm nhìn", VISIBILITY, key="u_v"),
                   "occlusion_level": u2.selectbox("Bị che", OCCLUSION, key="u_o"),
                   "motion_blur": u1.selectbox("Nhoè chuyển động", BLUR, key="u_b"),
                   "lighting_quality": u2.selectbox("Ánh sáng", LIGHTING, key="u_l"),
                   "annotation_confidence": u1.selectbox("Độ chắc chắn của tôi", CONFIDENCE, index=1, key="u_c"),
                   "uncertainty_reason": st.text_input("Lý do bất định (bắt buộc khi không chắc / tầm nhìn kém)", key="u_r")}
            evs = _pending_pick("ev_pick")
            if st.button("Lưu bản ghi thời gian", type="primary"):
                _save("event", TemporalEvent(VID, who, cat, ts_, te_, tp_ if cat not in ("normal",) else None, sel_acts, evs, rat, obs, unc))
            with st.expander("Thêm đối tượng"):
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
            with st.expander("Lịch sử, rút lại, khôi phục"):
                rid = st.selectbox("Bản ghi", [e.record_id for e in mine_ev], key="hist_rid")
                h = S.history(VID, who, rid)
                st.dataframe(pd.DataFrame([{"seq": o["seq"], "op": o["op"], "at": o["at"], "reason": o.get("reason", "")} for o in h]),
                             hide_index=True)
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

    with T["Tương tác"]:
        L, R = st.columns([3, 2])
        with L:
            t = _frame_viewer("ia")
        with R:
            acts = [a.label for a in S.records(VID, who, "actor")]
            if not acts:
                st.info("Hãy thêm đối tượng trước (thẻ Dòng thời gian → Thêm đối tượng).")
            else:
                subj = st.selectbox("Chủ thể", acts, key="i_s")
                rel = st.selectbox("Quan hệ", RELATIONS, key="i_r")
                obj = st.selectbox("Đối tượng", ["ego", "(none: unary)"] + [a for a in acts if a != subj], key="i_o")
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

    with T["Bằng chứng"]:
        refs = [(r.record_id, e) for rt in ("event", "interaction") for r in S.records(VID, who, rt) for e in r.evidence] + \
               [("pending", e) for e in PEND]
        if not refs:
            st.info("Chưa có khung bằng chứng nào.")
        cols = st.columns(4)
        for k, (rid, e) in enumerate(refs):
            p = S.evidence_path(VID, e["image_sha256"])
            with cols[k % 4]:
                if p.exists():
                    st.image(str(p), use_container_width=True)
                st.caption(f"{rid} · {e['t']:.1f} s · {'đã kiểm chứng' if S.verify_evidence(e) else 'sai hash'} · {e.get('note', '')}")

    with T["Phản thực tế (nghiên cứu)"]:
        st.warning("Chỉ cho nghiên cứu: không bao giờ là nhãn thật, không xuất ra, không dùng để huấn luyện.")
        obs_recs = {r.record_id: f"{type(r).__name__} {getattr(r, 'category', getattr(r, 'relation', ''))} {r.t_start}-{r.t_end}"
                    for rt in ("event", "interaction") for r in S.records(VID, who, rt) if r.evidence}
        my_events = [r.record_id for r in S.records(VID, who, "event") if r.evidence]
        if not my_events:
            st.info("Cần ít nhất một sự kiện của bạn có bằng chứng.")
        else:
            cf_e = st.selectbox("Sự kiện", my_events, format_func=obs_recs.get, key="cf_e")
            cf_o = st.multiselect("Sự thật quan sát được", list(obs_recs), default=[cf_e], format_func=obs_recs.get, key="cf_o")
            cf_i = st.text_area("Diễn giải các sự thật quan sát được", key="cf_i")
            cf_h = st.text_area("Giả định (nếu … thì …)", key="cf_h")
            cf_a = st.selectbox("Trả lời được từ video không?", ["partly", "yes", "not_answerable_from_video"], key="cf_a")
            if st.button("Lưu phản thực tế (nghiên cứu)"):
                _save("counterfactual", Counterfactual(VID, who, cf_e, cf_o, cf_i, cf_h, cf_a))
            for c in S.records(VID, who, "counterfactual"):
                st.markdown(f"- **thấy:** {c.observed_facts} · **diễn giải:** {c.interpretation} · **nếu-thì:** {c.hypothetical} · *{c.answerable}*")

    with T["Hàng đợi chủ động"]:
        from types import SimpleNamespace

        from safedrive_v4.annotation.active import queue
        cand = sorted(VIDS)[:300]
        q = queue(S, cand, {v: SimpleNamespace(meta=VIDS[v]["meta"]) for v in cand})
        st.caption("Thứ tự: điều kiện hiếm trước, video còn bất đồng được đẩy lên. Người gán nhãn chỉ thấy thứ tự, không thấy lý do.")
        st.dataframe(pd.DataFrame([{"#": i + 1, "video": r["video_id"]} for i, r in enumerate(q[:30]) if not S.submitted(r["video_id"], who)]),
                     hide_index=True, use_container_width=True)

# ================================================================================================ 2. blind rating (K3)
elif tab == "Đánh giá mù":
    from safedrive_v4.n3_ext.k3_validation import ANSWER_FIELDS
    sheet_path = K3 / "annotator_sheet.csv"
    if not sheet_path.exists():
        if os.environ.get("SAFEDRIVE_PUBLIC_DEMO") == "1":
            st.info("Bản demo trực tuyến không kèm bộ clip đánh giá mù (chỉ phát cho người gán nhãn trong nghiên cứu). "
                    "Hãy thử tab Gán nhãn và Kiểm duyệt.")
        else:
            st.error("Chưa có gói đánh giá trên máy này. Hãy xin điều phối viên bộ clip và phiếu.")
        st.stop()
    sheet = pd.read_csv(sheet_path, dtype=str, keep_default_na=False)
    answers = st.session_state.setdefault("k3_answers", {})
    history = st.session_state.setdefault("k3_history", [])
    ids = list(sheet.task_id)
    with st.expander("Hướng dẫn (đọc trước khi bắt đầu)"):
        st.markdown("""
- Mỗi clip dài khoảng 3,5 giây; **khung cần đánh giá có viền đỏ**.
- **Độ khó** là mức khó để *đánh giá tình huống giao thông* ở khung đó (1 rất dễ, 5 rất khó), không phải mức nguy hiểm.
- Điền ánh sáng, vật nhỏ / ở xa, che khuất, nhoè theo những gì bạn thấy.
- Làm **độc lập**, không trao đổi với người khác. Đánh giá chỉ lưu trong phiên: **tải phiếu về trước khi đóng trang**.
""")
    with st.expander("Khôi phục phiếu đã tải trước đó"):
        resume = st.file_uploader("Phiếu của chính bạn (k3_answers.csv)", type=["csv"])
        if resume and st.button("Nạp các dòng đã làm"):
            try:
                previous = pd.read_csv(io.BytesIO(resume.getvalue()), dtype=str, keep_default_na=False)
                if previous.task_id.duplicated().any() or not set(previous.task_id) <= set(ids):
                    raise ValueError("Mã nhiệm vụ không hợp lệ")
                added = 0
                for record in previous.to_dict("records"):
                    if not any(record[k] for k in ANSWER_FIELDS):
                        continue
                    if any(record[k] not in options for k, options in ANSWER_FIELDS.items()):
                        raise ValueError("Dòng thiếu hoặc sai nhãn")
                    if record["task_id"] not in answers:
                        answers[record["task_id"]] = {**{k: record[k] for k in ANSWER_FIELDS}, "notes": record.get("notes", ""),
                                                      "revision": int(float(record.get("revision") or 1)),
                                                      "annotation_seconds": float(record.get("annotation_seconds") or 0)}
                        added += 1
                st.success(f"Đã nạp {added} nhiệm vụ; không ghi đè đánh giá đã có trong phiên.")
            except (KeyError, ValueError) as exc:
                st.error(str(exc))
    st.progress(len(answers) / len(ids), text=f"Đã đánh giá {len(answers)}/{len(ids)} clip trong phiên này")

    def next_undone(after: str | None = None) -> str | None:
        start = ids.index(after) + 1 if after in ids else 0
        return next((t for t in ids[start:] + ids[:start] if t not in answers), None)

    if "k3_select" not in st.session_state:
        st.session_state.k3_select = next_undone() or ids[0]
    if st.session_state.pop("k3_advance", False):
        st.session_state.k3_select = next_undone(st.session_state.k3_select) or st.session_state.k3_select
    left, right = st.columns([3, 1], vertical_alignment="bottom")
    task = left.selectbox("Clip", ids, key="k3_select", format_func=lambda t: f"{t} (đã làm)" if t in answers else t)
    if right.button("Clip chưa làm tiếp theo", use_container_width=True):
        st.session_state.k3_advance = True
        st.rerun()
    if st.session_state.get("k3_task") != task:
        st.session_state.update(k3_task=task, k3_start=time.monotonic())
    clip = K3 / "clips" / f"{task}.mp4"
    if not clip.exists():
        st.error("Thiếu clip; không gán nhãn nhiệm vụ này.")
        st.stop()
    video_col, form_col = st.columns([3, 2])
    video_col.video(str(clip))
    with form_col.form("k3_" + task):
        fields = {}
        for key, values in ANSWER_FIELDS.items():
            old = answers.get(task, {}).get(key)
            fields[key] = st.selectbox(K3_LABEL_VI.get(key, key), values, index=values.index(old) if old else None,
                                       format_func=lambda v: K3_VALUE_VI.get(v, v))
        fields["notes"] = st.text_input("Ghi chú (không bắt buộc)", value=answers.get(task, {}).get("notes", ""))
        advance = st.checkbox("Sau khi lưu, chuyển sang clip chưa làm", value=True)
        if st.form_submit_button("Lưu đánh giá", type="primary", use_container_width=True):
            if all(fields[k] for k in ANSWER_FIELDS):
                fields["annotation_seconds"] = round(time.monotonic() - st.session_state.k3_start, 2)
                fields["revision"] = int(answers.get(task, {}).get("revision", 0)) + 1
                answers[task] = fields
                history.append(dict(task_id=task, **fields))
                st.session_state.k3_start = time.monotonic()
                if advance and next_undone(task):
                    st.session_state.k3_advance = True
                    st.rerun()
                st.success("Đã ghi vào phiên. Nhớ tải phiếu trước khi đóng trang.")
            else:
                st.error("Cần điền đủ năm trường có nhãn (ghi chú không bắt buộc).")
    if answers:
        out = sheet.copy()
        for tid_, values in answers.items():
            for key, value in values.items():
                out.loc[out.task_id == tid_, key] = value
        d1, d2 = st.columns(2)
        d1.download_button("Tải phiếu đã làm", out.to_csv(index=False), "k3_answers.csv", type="primary", use_container_width=True)
        d2.download_button("Tải lịch sử sửa", pd.DataFrame(history).to_csv(index=False), "k3_history.csv", use_container_width=True)

# ================================================================================================ 3. review (coordinator)
else:
    S, AccessError = open_store()
    who = st.text_input("Bí danh điều phối viên", key="rv_who").strip()
    if not who:
        st.info("Nhập bí danh điều phối viên (có trong data/campaign/access.json) để đối chiếu, phân xử và xuất dữ liệu.")
        st.stop()
    try:
        S.check_annotator(who)
    except AccessError as e:
        st.error(str(e))
        st.stop()
    if not S.is_coordinator(who):
        st.error("Bí danh này không có trong danh sách điều phối viên (data/campaign/access.json).")
        st.stop()
    VIDS = nexar_videos()
    from safedrive_v4.annotation.agreement import dataset_agreement, video_agreement
    anns = sorted({a for v in S.videos() for a in S.annotators(v)})
    names = ["Đồng thuận", "Chất lượng dữ liệu", "Phân xử", "Xuất dữ liệu", "Phiếu mù K3", "QC bounding box"]
    T = dict(zip(names, st.tabs(names)))
    labeled = sorted(S.videos())
    with T["Đồng thuận"]:
        if len(anns) < 2:
            st.info("Chưa đánh giá được: có ít hơn hai người gán nhãn.")
        else:
            a1, a2 = st.columns(2)
            A = a1.selectbox("Người gán nhãn A", anns, key="ag_a")
            B = a2.selectbox("Người gán nhãn B", [x for x in anns if x != A], key="ag_b")
            st.json(dataset_agreement(S, A, B))
            both = [v for v in labeled if S.submitted(v, A) and S.submitted(v, B)]
            if both:
                v = st.selectbox("Video cả hai đã nộp", both, key="ag_v")
                va = video_agreement(S, v, A, B)
                st.markdown(f"**Video {v}** · số bất đồng: {len(va['disagreements'])}")
                st.dataframe(pd.DataFrame(va["disagreements"]), hide_index=True, use_container_width=True)
    with T["Chất lượng dữ liệu"]:
        rows = []
        for v in labeled:
            for a in S.annotators(v):
                recs = [r for rt in ("event", "interaction") for r in S.records(v, a, rt)]
                evs = S.records(v, a, "event")
                rows.append({"video": v, "annotator": a, "submitted": S.submitted(v, a), "events": len(evs),
                             "interactions": len(recs) - len(evs),
                             "uncertain/low-conf": sum(e.category == "uncertain" or e.uncertainty["annotation_confidence"] == "low" for e in evs),
                             "hash chain ok": S.verify_chain(v, a)["ok"], "evidence ok": all(S.verify_evidence(e) for r in recs for e in r.evidence)})
        if rows:
            df = pd.DataFrame(rows)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Video", df.video.nunique())
            m2.metric("Có hai người nộp", int((df[df.submitted].groupby("video").size() >= 2).sum()))
            m3.metric("Lỗi chuỗi hash / bằng chứng", int((~df["hash chain ok"]).sum() + (~df["evidence ok"]).sum()))
            m4.metric("Video đã phân xử", sum(bool(S.adjudications(v)) for v in labeled))
            st.dataframe(df, hide_index=True, use_container_width=True)
        else:
            st.info("Chưa có nhãn nào.")
        with st.expander("Hàng đợi chủ động kèm lý do (chỉ điều phối viên)"):
            from types import SimpleNamespace

            from safedrive_v4.annotation.active import queue
            q = queue(S, sorted(VIDS), {v: SimpleNamespace(meta=VIDS[v]["meta"]) for v in VIDS})
            st.dataframe(pd.DataFrame([{"video": r["video_id"], "ưu tiên": round(r["priority"], 3), **r["reasons_coordinator_only"]}
                                       for r in q[:50]]), hide_index=True, use_container_width=True)
    with T["Phân xử"]:
        ready = [v for v in labeled if sum(S.submitted(v, a) for a in S.annotators(v)) >= 2]
        if not ready:
            st.info("Phân xử mở khi đã có hai người gán nhãn nộp cùng một video.")
        else:
            VID = st.selectbox("Video", ready, key="adj_v")
            subs = [a for a in S.annotators(VID) if S.submitted(VID, a)]
            A, B = subs[0], subs[1]
            ca, cb = st.columns(2)
            ca.markdown(f"**{A}**")
            ca.json(S.view_other(VID, who, A))
            cb.markdown(f"**{B}**")
            cb.json(S.view_other(VID, who, B))
            ea = {r.record_id: r for r in S.records(VID, A, "event") + S.records(VID, A, "interaction")}
            eb = {r.record_id: r for r in S.records(VID, B, "event") + S.records(VID, B, "interaction")}
            dec = st.selectbox("Quyết định", ["accept_A", "accept_B", "unresolved"], key="adj_d",
                               format_func={"accept_A": "chấp nhận A", "accept_B": "chấp nhận B", "unresolved": "chưa giải quyết"}.get)
            pa = st.selectbox(f"Bản ghi của {A}", [None] + list(ea), key="adj_a")
            pb = st.selectbox(f"Bản ghi của {B}", [None] + list(eb), key="adj_b")
            note = st.text_input("Ghi chú", key="adj_n")
            if st.button("Ghi quyết định", type="primary"):
                rec = ea.get(pa) if dec == "accept_A" else (eb.get(pb) if dec == "accept_B" else None)
                try:
                    S.adjudicate(VID, who, dec, {A: pa, B: pb}, rec, note)
                    st.success("Đã ghi (bản gốc không đổi).")
                except (ValidationError, AccessError) as e:
                    st.error(str(e))
            st.dataframe(pd.DataFrame(S.adjudications(VID)), hide_index=True, use_container_width=True)
    with T["Xuất dữ liệu"]:
        st.caption("Xuất bản ghi đã phân xử (nếu chưa có thì bản đã nộp, đánh dấu một người gán nhãn). Phản thực tế không bao giờ được xuất. "
                   "Ảnh bằng chứng không được sao chép (chỉ hash). Chỉ video công khai (Nexar).")
        dest = st.text_input("Thư mục đích", str(S.root / "exports"))
        if st.button("Xuất bộ dữ liệu đã xác nhận", type="primary"):
            from safedrive_v4.annotation.export import ExportRefused, export, nexar_split_of
            try:
                r = export(S, dest, who, public=set(VIDS), split_of=nexar_split_of())
                st.success(f"Đã xuất {r['videos']} video · {r['evidence']} tham chiếu bằng chứng → {r['path']}")
            except ExportRefused as e:
                st.error(f"Bị từ chối: {e}")
        p = S.root / "exports.jsonl"
        if p.exists():
            st.dataframe(pd.DataFrame([json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]), hide_index=True)
    with T["Phiếu mù K3"]:
        sheet_path = K3 / "annotator_sheet.csv"
        if not sheet_path.exists():
            st.warning("Chưa có gói K3. Tạo bằng `python scripts/n3_step5_build_k3.py` rồi `scripts/n3_step5_export_clips.py`.")
        else:
            tasks = pd.read_csv(sheet_path, dtype=str, keep_default_na=False)
            known = set(tasks.task_id)
            b1, b2, b3 = st.columns([1, 1, 2], vertical_alignment="bottom")
            b1.metric("Nhiệm vụ", len(tasks))
            b2.metric("Clip có sẵn", f"{sum((K3 / 'clips' / f'{t}.mp4').exists() for t in tasks.task_id)}/{len(tasks)}")
            b3.download_button("Phiếu mù trống cho mỗi người gán nhãn", sheet_path.read_bytes(), "annotator_sheet.csv", use_container_width=True)
            st.markdown("**Đối chiếu hai phiếu độc lập**")
            u1, u2 = st.columns(2)
            up_a = u1.file_uploader("Phiếu A", type=["csv"], key="k3a")
            up_b = u2.file_uploader("Phiếu B", type=["csv"], key="k3b")
            if up_a and up_b:
                if up_a.getvalue() == up_b.getvalue():
                    st.warning("Hai tệp giống hệt nhau; cần hai nguồn độc lập trước khi tính đồng thuận.")
                else:
                    from safedrive_v4.n3_ext.adjudication import adjudicate
                    from safedrive_v4.n3_ext.k3_validation import ANSWER_FIELDS, analyse, read_sheet
                    try:
                        with tempfile.TemporaryDirectory() as tmp:
                            pa_, pb_ = Path(tmp) / "a.csv", Path(tmp) / "b.csv"
                            pa_.write_bytes(up_a.getvalue())
                            pb_.write_bytes(up_b.getvalue())
                            report = analyse(pa_, pb_, K3 / "coordinator/coordinator_key.json")
                            answers_a, answers_b = read_sheet(pa_), read_sheet(pb_)
                        if (answers_a.keys() | answers_b.keys()) - known:
                            raise ValueError("Có mã nhiệm vụ không thuộc bộ clip K3.")
                        with st.expander("Kết quả đồng thuận và AUROC của nhóm khó", expanded=True):
                            st.json(report)
                        disagreements = {}
                        for tid_ in sorted(answers_a.keys() & answers_b.keys()):
                            diff = {k: (answers_a[tid_][k], answers_b[tid_][k]) for k in ANSWER_FIELDS if answers_a[tid_][k] != answers_b[tid_][k]}
                            if diff:
                                disagreements[tid_] = diff
                        identity = hashlib.sha256(up_a.getvalue() + up_b.getvalue()).hexdigest()
                        decisions = st.session_state.setdefault("adjudication_" + identity, {})
                        if disagreements:
                            st.progress(len(decisions) / len(disagreements), text=f"Đã phân xử {len(decisions)}/{len(disagreements)} nhiệm vụ")
                            tid_ = st.selectbox("Nhiệm vụ cần phân xử", list(disagreements))
                            clip = K3 / "clips" / f"{tid_}.mp4"
                            if clip.exists():
                                st.video(str(clip))
                            for field, (va, vb) in disagreements[tid_].items():
                                val = st.selectbox(f"{field} · A = {va}, B = {vb}", ANSWER_FIELDS[field], index=None, key=identity + tid_ + field)
                                if val is not None:
                                    decisions.setdefault(tid_, {})[field] = val
                        else:
                            st.success("Hai phiếu không có bất đồng ở các nhiệm vụ chung.")
                        reviewer = st.text_input("Bí danh reviewer (bắt buộc để xuất)", key="k3_rev")
                        if reviewer:
                            verified = adjudicate(answers_a, answers_b, decisions, reviewer, known)
                            st.write(f"Đã chốt **{len(verified['accepted'])}** nhiệm vụ; còn **{len(verified['pending'])}** bất đồng.")
                            st.download_button("Nhãn độ khó đã chốt kèm nguồn gốc", json.dumps(verified, ensure_ascii=False, indent=2),
                                               "verified_scene_labels.json")
                    except (KeyError, ValueError, OSError) as exc:
                        st.error(f"Không thể đối chiếu: {exc}")
    with T["QC bounding box"]:
        st.caption("So box COCO xuất từ CVAT, chỉ trên các ảnh reviewer xác nhận đã xem đầy đủ. Box không khớp cần reviewer phân biệt "
                   "lỗi định vị với FP / FN.")
        q1, q2 = st.columns(2)
        ref = q1.file_uploader("Box tham chiếu hoặc annotator A", type=["json"], key="qc_a")
        comp = q2.file_uploader("Box so sánh hoặc annotator B", type=["json"], key="qc_b")
        reviewed = st.text_area("Tên ảnh đã review (mỗi dòng một tên)")
        if st.button("Đối chiếu box", disabled=not (ref and comp)):
            from safedrive_v4.n3_ext.box_qc import compare_boxes
            try:
                report = pd.DataFrame(compare_boxes(json.loads(ref.getvalue()), json.loads(comp.getvalue()),
                                                    {n.strip() for n in reviewed.splitlines() if n.strip()}))
                st.dataframe(report, hide_index=True, use_container_width=True)
                st.download_button("Xuất QC", report.to_csv(index=False), "box_qc.csv")
            except (KeyError, ValueError, TypeError) as exc:
                st.error(f"Dữ liệu COCO không hợp lệ: {exc}")
