"""Page 3 · Video analysis: analyse a video (library / upload / path), then four synchronised tabs on one focus time:
overview · timeline · traffic scene graph · AI explanation. Choosing a warning or moving the time slider updates every tab."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from safedrive_v4.app.ui import (CATEGORY_TEXT, KIND_TEXT, LEVEL_COLOR, LEVEL_STYLE, RELATION_VI, RULE_VI, STATUS_TEXT,  # noqa: E402
                                 TYPE_VI, draw, frame_at, graph_figure, head, legend, open_page, page, path_vi, pick_trip,
                                 pipeline, replay_graph, risk_chart, stores, tabbar, tiles, verdict, video_picker)

GROUP_VI = {"v3_motion": ("Chuyển động trong ảnh", "tốc độ / hướng di chuyển của các điểm ảnh và xe trong khung"),
            "v3_frame_difference": ("Thay đổi giữa các khung", "hình ảnh thay đổi đột ngột giữa các khung liên tiếp"),
            "v3_interaction": ("Tương tác giữa xe", "vị trí, kích thước, độ phóng to của các xe so với xe mình"),
            "v3_scene": ("Bối cảnh", "độ sáng, mật độ đối tượng"), "v3_ego": ("Chuyển động xe mình", "xe mình rẽ / phanh / tăng tốc")}
UNKNOWN_VI = [("physical distance", "Khoảng cách, tốc độ và thời gian va chạm thật (chỉ có một camera, chưa hiệu chuẩn)"),
              ("traffic lights", "Đèn giao thông / biển báo (bộ nhận diện không nhận các vật này)"),
              ("lane markings", "Vạch kẻ làn (hệ thống dùng vùng ảnh cố định thay cho làn)"),
              ("motion of some road users", "Chuyển động của một số đối tượng (bám vết quá ngắn hoặc không ổn định)"),
              ("full extent of partially occluded", "Toàn bộ hình dạng của đối tượng bị che một phần")]
VIS_VI = {"visible": "nhìn rõ", "partially_occluded": "bị che một phần", "truncated": "bị cắt ở mép ảnh", "new": "mới xuất hiện"}
TABS = ["Tổng quan", "Dòng thời gian", "Đồ thị giao thông", "Giải thích AI"]


def unknown_vi(x: str) -> str:
    for k, v in UNKNOWN_VI:
        if x.startswith(k):
            tail = x.split(":", 1)[1].strip() if ":" in x else ""
            return v + (f" ({tail.replace('obj:', '#')})" if tail else "")
    return x


def source_path(meta: dict) -> str | None:
    src = meta.get("source") or ""
    src = src[len("live:file:"):] if src.startswith("live:file:") else src
    return src if src and Path(src).exists() else None


def set_focus(t: float) -> None:
    st.session_state["va_focus"] = round(float(t), 1)


page("Phân tích video")
head("Phân tích video")
ev, ts = stores()

# ---- 1. new analysis -----------------------------------------------------------------------------------------------------
with st.expander("Phân tích video mới", expanded=not ts.list(), icon=":material/upload:"):
    pk = video_picker("analysis")
    _, bcol = st.columns([3, 1])
    go_ = bcol.button("Phân tích", type="primary", use_container_width=True, disabled=not pk["path"])
if go_:
    from safedrive_v4.frame_al.heldout_guard import HeldOutVideo
    try:
        if pk["mode"] == "library":
            from safedrive_v4.app.core import analyze_cached
            with st.spinner(f"Đang phân tích video {pk['video_id']}…"):
                r = analyze_cached(pk["video_id"], ev, pipeline())
        else:
            if not Path(pk["path"]).exists():
                st.error("Không tìm thấy file.")
                st.stop()
            from safedrive_v4.app.core import analyze_video
            bar = st.progress(0.0, "đang bắt đầu")
            r = analyze_video(pk["path"], ev, pk["kind"], pipeline(), lambda f, m: bar.progress(min(max(f, 0.0), 1.0), m))
            bar.progress(1.0, "xong")
        st.session_state["trip_id"] = r["trip_id"]
        st.session_state.pop("va_focus", None)
    except HeldOutVideo:
        st.error("Video này được giữ riêng để chấm điểm cuối, không dùng trong app. Hãy chọn video khác.")
        st.stop()
    except FileNotFoundError:
        st.error("Không tìm thấy dữ liệu cho video này.")
        st.stop()
    except Exception as e:  # noqa: BLE001  (decoder / perception failure on an unusual file: tell the user instead of a traceback)
        st.error(f"Phân tích không thành công: {e}. Hãy thử video khác hoặc chuyển video sang mp4 (H.264).")
        st.stop()

if not ts.list():
    st.info("Chưa có video nào được phân tích. Mở mục **Phân tích video mới** ở trên, chọn video và bấm **Phân tích**.")
    st.stop()

# ---- 2. trip + shared focus time -------------------------------------------------------------------------------------------
c_trip, c_time = st.columns([2, 3], vertical_alignment="bottom")
with c_trip:
    tid = pick_trip(ts)
if not tid or not (ts.root / tid / "meta.json").exists():
    st.stop()
meta, tl = ts.meta(tid), pd.DataFrame(ts.timeline(tid))
if tl.empty:
    st.warning("Chuyến đi này không có dữ liệu dòng thời gian.")
    st.stop()
evs = sorted(ev.all(tid), key=lambda e: e.t_onset)
t_max = float(tl["t"].max())
if st.session_state.get("va_trip") != tid or "va_focus" not in st.session_state:
    st.session_state["va_trip"] = tid
    st.session_state["va_focus"] = round(float(evs[0].t_peak if evs else tl.loc[tl["p"].idxmax(), "t"]), 1)
focus = min(max(float(st.session_state["va_focus"]), 0.0), t_max)

new_t = c_time.slider("Mốc thời gian (s)", 0.0, t_max, focus, 0.1)
if abs(new_t - focus) > 1e-6:
    set_focus(new_t)
    st.rerun()
t = focus
step = int(round(t * 10))
row = tl.iloc[(tl["t"] - t).abs().argmin()]

tab = tabbar(TABS, "va")
src = source_path(meta)

# ---- tab: overview ---------------------------------------------------------------------------------------------------------
if tab == "Tổng quan":
    tiles([(f"{meta.get('duration_s', 0):.0f} s", "Độ dài", "", "sys"),
           (str(len(evs)), "Lần cảnh báo", "", "warn" if evs else "sys"),
           (f"{tl['p'].max():.2f}", "Điểm nguy cơ cao nhất", "", "sys")])
    a, b = st.columns([3, 2], gap="large")
    with a:
        if src:
            st.video(src, start_time=int(t))
        else:
            st.info("Không còn video gốc trên máy (phiên camera trực tiếp không lưu video).")
    with b:
        st.markdown("**Các lần cảnh báo**")
        if not evs:
            st.success("Không có cảnh báo (không có nghĩa là chắc chắn an toàn).")
        else:
            for e in evs[:6]:
                c1, c2 = st.columns([3, 1], vertical_alignment="center")
                c1.markdown(f'<span style="color:{LEVEL_COLOR.get(e.level_peak)}">●</span> {e.t_onset:.1f}–{e.t_end:.1f} s · '
                            f'{CATEGORY_TEXT.get(e.category, e.category)}', unsafe_allow_html=True)
                c2.button("Xem", key=f"ov_{e.event_id}", on_click=set_focus, args=(e.t_peak,), use_container_width=True)

# ---- tab: timeline ---------------------------------------------------------------------------------------------------------
elif tab == "Dòng thời gian":
    st.plotly_chart(risk_chart(tl["t"], tl["p"], 280, [(e.t_onset, e.t_end) for e in evs], mark=t), use_container_width=True)
    a, b = st.columns([3, 2], gap="large")
    with a:
        img = frame_at(meta.get("source"), t)
        if img is not None:
            st.image(img[:, :, ::-1], caption=f"Khung hình lúc {t:.1f} s", use_container_width=True)
        else:
            st.info("Không còn video gốc để hiển thị khung hình.")
        n1, n2, n3, n4 = st.columns(4)
        n1.button("−1 s", on_click=set_focus, args=(max(0.0, t - 1),), use_container_width=True)
        n2.button("−0,1 s", on_click=set_focus, args=(max(0.0, t - 0.1),), use_container_width=True)
        n3.button("+0,1 s", on_click=set_focus, args=(min(t_max, t + 0.1),), use_container_width=True)
        n4.button("+1 s", on_click=set_focus, args=(min(t_max, t + 1),), use_container_width=True)
    with b:
        lvl = row["level"]
        st.markdown(f'<span class="sd-badge" style="background:{LEVEL_COLOR.get(lvl, "#64748b")}">{LEVEL_STYLE.get(lvl, ("", lvl))[1]}'
                    f'</span> &nbsp; lúc {t:.1f} s · điểm <b>{row["p"]:.2f}</b>', unsafe_allow_html=True)
        for e in evs:
            c1, c2 = st.columns([3, 1], vertical_alignment="center")
            c1.markdown(f'<span style="color:{LEVEL_COLOR.get(e.level_peak)}">●</span> {e.t_onset:.1f}–{e.t_end:.1f} s · '
                        f'điểm {e.p_peak:.2f}', unsafe_allow_html=True)
            c2.button("Đi tới", key=f"tl_{e.event_id}", on_click=set_focus, args=(e.t_peak,), use_container_width=True)

# ---- tab: traffic scene graph ----------------------------------------------------------------------------------------------
elif tab == "Đồ thị giao thông":
    with st.spinner("Đang dựng lại đồ thị cảnh tới mốc đã chọn…"):
        snap, res = replay_graph(tid, step)
    if snap is None:
        st.warning("Chuyến đi này không có dữ liệu để dựng lại đồ thị cảnh.")
        st.stop()
    hl = {f.subjects[0] for f in res.base.findings if f.kind == "risk" and f.subjects}
    legend([("#ef4444", "đối tượng gây nguy cơ"), ("#22c55e", "nhìn rõ"), ("#eab308", "bị che / mới xuất hiện"),
            ("#3b82f6", "xe mình (trong sơ đồ)")])
    a, b = st.columns(2)
    with a:
        img = frame_at(meta.get("source"), t)
        if img is not None:
            st.image(draw(img, snap, hl), caption=f"Khung hình lúc {t:.1f} s · khung xanh nhạt = vùng phía trước xe mình",
                     use_container_width=True)
        else:
            st.caption("Không còn video gốc để hiển thị khung hình.")
    with b:
        st.plotly_chart(graph_figure(snap, hl), use_container_width=True)
    ego_edges = [e for e in snap.edges if "ego" in (e.source_node, e.target_node) and e.relation_type != "LOCATED_IN"]
    st.markdown("### Ai đang tương tác với xe mình?")
    if ego_edges:
        rows = []
        for e in ego_edges:
            other = e.source_node if e.target_node == "ego" else e.target_node
            n = snap.nodes[other]
            op = e.opinion or {}
            rows.append({"Đối tượng": f"{TYPE_VI.get(n.node_type, n.node_type)} #{n.object_id}",
                         "Đang làm gì": RELATION_VI.get(e.relation_type, e.relation_type),
                         "Từ giây": round(e.temporal_validity.get("first_seen", 0), 1),
                         "AI tin chắc (0–1)": round(float(op.get("belief", e.confidence)), 2),
                         "Chưa chắc (0–1)": round(float(op.get("uncertainty", e.uncertainty or 0)), 2),
                         "Gây nguy cơ": "có" if other in hl else ""})
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    else:
        st.info("Tại mốc này không có xe / người nào có quan hệ rõ ràng với xe mình.")

# ---- tab: AI explanation ---------------------------------------------------------------------------------------------------
else:
    traces = ts.traces(tid)
    if not traces:
        st.info("Chuyến đi này không có lần cảnh báo nào nên không có lời giải thích để hiển thị.")
        st.stop()
    key = min(traces, key=lambda k: abs(traces[k].timestamp - t))
    tr = traces[key]
    if abs(tr.timestamp - t) > 0.6:
        st.caption(f"Không có cảnh báo đúng tại {t:.1f} s; đang giải thích cảnh báo gần nhất lúc {tr.timestamp:.1f} s.")
        st.button(f"Đặt mốc về {tr.timestamp:.1f} s", on_click=set_focus, args=(tr.timestamp,))
    w = tr.warning
    lvl = w["level"]
    rules = list(dict.fromkeys(RULE_VI.get(f["rule_id"], f["rule_id"]) for f in tr.findings))
    st.markdown(f'<div class="sd-verdict" style="border-left:5px solid {LEVEL_COLOR.get(lvl, "#64748b")}">'
                f'<div class="h">{LEVEL_STYLE.get(lvl, ("", lvl))[1]} lúc {tr.timestamp:.1f} s'
                f'{" · độ tin cậy thấp" if w.get("cautious") else ""}</div>'
                f'<div class="b">Điểm nguy cơ {tr.prediction["risk_probability"]:.2f} vượt ngưỡng {"cao" if lvl == "HIGH" else "vừa"} liên tục '
                f'0,3 s. ' + (f'Luật suy luận nhận ra: <b>{"; ".join(rules)}</b>.' if rules else
                              "Không luật nào nhận ra tình huống cụ thể; cảnh báo chỉ đến từ điểm của mô hình.") + '</div></div>',
                unsafe_allow_html=True)
    snap, res = replay_graph(tid, tr.step)
    try:
        from safedrive_v4.annotation.store import AnnotationStore
        _ann = AnnotationStore(require_encrypted=False)
    except Exception:  # noqa: BLE001  (no annotations yet)
        _ann = None
    from safedrive_v4.explainability.views import views
    V = views(tr, _ann)

    a, b = st.columns([1.1, 1], gap="large")
    with a:
        st.markdown("**AI thấy gì trong ảnh**")
        img = frame_at(meta.get("source"), tr.timestamp)
        if img is not None and snap is not None:
            st.image(draw(img, snap, {f"obj:{i}" for i in tr.track_ids}),
                     caption="Đỏ = đối tượng gây cảnh báo · xanh nhạt = vùng phía trước xe mình", use_container_width=True)
        else:
            st.caption("Không còn video gốc để hiển thị khung hình.")
        ev_ = V["evidence_explanation"]
        if ev_["measured_tracks"]:
            st.dataframe(pd.DataFrame([{"Đối tượng": f"{TYPE_VI.get(m['type'], m['type'])} {m['road_user'].replace('obj:', '#')}",
                                        "Chạm sau ≈ (s)": None if m["image_ttc_s"] is None else round(float(m["image_ttc_s"]), 1),
                                        "Nhận diện chắc": None if m["confidence"] is None else round(float(m["confidence"]), 2),
                                        "Hiển thị": VIS_VI.get(m["visibility"], m["visibility"])} for m in ev_["measured_tracks"]]),
                         hide_index=True, use_container_width=True)
        if ev_["human_evidence_frames"]:
            st.caption(f"Bằng chứng do người gán nhãn (đã phân xử): {len(ev_['human_evidence_frames'])} khung")
    with b:
        st.markdown("**Mô hình dựa vào đâu (SHAP)**")
        sh = pd.DataFrame(tr.shap)
        if len(sh):
            g = sh[sh["level"].str.startswith("group")].copy()
            tot = g["shap_logit"].abs().sum() or 1.0
            for r_ in g.sort_values("shap_logit", ascending=False).itertuples():
                name, desc = GROUP_VI.get(r_.group, (r_.group, ""))
                up = r_.shap_logit > 0
                pct = 100 * abs(r_.shap_logit) / tot
                st.markdown(f'<div class="sd-bar"><div class="lbl"><span><b>{name}</b></span>'
                            f'<b style="color:{"#dc2626" if up else "#16a34a"}">{"tăng" if up else "giảm"} nguy cơ · {pct:.0f} %</b></div>'
                            f'<div class="track"><div class="fill" style="width:{max(pct, 2):.0f}%;background:{"#ef4444" if up else "#22c55e"}">'
                            f'</div></div></div>', unsafe_allow_html=True)
        else:
            st.caption("Không có SHAP: " + V["model_explanation"].get("reason", "phiên trực tiếp không tính SHAP"))
        st.markdown("**Luật suy luận & Knowledge Graph**")
        if tr.findings:
            fo = tr.uncertainty.get("finding_opinions", {})
            for f in tr.findings:
                op = fo.get(f"{f['rule_id']}:{f['subjects'][0]}", {})
                subj = ", ".join(s.replace("obj:", "#") for s in f["subjects"])
                st.markdown(f"- **{RULE_VI.get(f['rule_id'], f['rule_id'])}** · đối tượng {subj} · tin chắc {op.get('belief', 0):.2f}, "
                            f"chưa chắc {op.get('uncertainty', 1):.2f}"
                            + (f" · giảm mức tin vì: {'; '.join(f['exceptions_applied'])}" if f["exceptions_applied"] else ""))
            for p_ in tr.kg_paths[:4]:
                st.caption("Chuỗi suy luận: " + path_vi(p_))
        else:
            st.caption("Không có luật nào kích hoạt ở lần cảnh báo này.")

    u = tr.uncertainty
    kgo = u.get("kg_risk_opinion_temporal") or {}
    rel = u.get("perception_reliability", {}).get("score", 0)
    tiles([(f"{u.get('mutual_info', 0):.3f}", "Mô hình phân vân (MI)", "càng gần 0 các thành viên càng đồng ý", "sys"),
           (f"{rel:.2f}", "Độ tin cậy hình ảnh", "dưới 0,45 thì cảnh báo bị đánh dấu thận trọng", "warn" if rel < 0.45 else "sys"),
           (f"{kgo.get('belief', 0):.2f} / {kgo.get('uncertainty', 1):.2f}", "Luật: tin chắc / chưa chắc", "bằng chứng theo thời gian", "sys")])

