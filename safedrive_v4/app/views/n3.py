"""Page 5 · Smart image selection (N3-07A). Three tabs:
1. Selection: run an implemented strategy on the dev candidate pool, see each pick with risk / uncertainty / reason, export.
2. Hard cases: real frames chosen by uncertainty vs random (studio pool or the E10 experiment), with evidence-only causes.
3. Effectiveness: verified E9 / E10 results, savings in simulation, confidence intervals, limits.
Dev data only; held-out is never loaded. Blind packages never contain scores."""
from __future__ import annotations

import hashlib
import json
import math
import secrets
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from safedrive_v4.app import facts as F  # noqa: E402
from safedrive_v4.app.ui import bars, big, frame_at, head, kpis, page, paginate, steps, tabbar  # noqa: E402
from safedrive_v4.n3_ext.studio import STRATEGIES, select  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "experiments/v4/n3_studio"
SELECTION_SEED = 72
STRATEGY_VI = {"random": "Ngẫu nhiên (đối chứng)", "risk": "Điểm rủi ro cao nhất", "mi": "Mô hình phân vân nhất (MI)",
               "proxy": "Dấu hiệu nhận diện khó", "fusion": "Phân vân + nhận diện khó", "context": "Ưu tiên bối cảnh ít gặp",
               "fusion_context": "Phân vân + nhận diện khó + bối cảnh", "cost_proxy": "(Phân vân + nhận diện khó) / chi phí"}
LIGHT = {"Normal": "ban ngày", "Twilight": "chạng vạng", "Dark": "ban đêm", "Bright": "nắng gắt"}
WEATHER = {"Clear": "trời quang", "Cloudy": "nhiều mây", "Rain": "mưa", "Snow": "tuyết"}
OBJ = {"empty": "không phát hiện xe / người", "two-wheel": "có xe hai bánh", "other": "có xe / người"}
BADGE = {"interval_positive": ("#ef4444", "nguy hiểm"), "clip_weak_negative": ("#22c55e", "bình thường")}


@st.cache_data(show_spinner=False)
def _csv(name: str, mtime: int) -> pd.DataFrame:
    return pd.read_csv(OUT / name, dtype={"video_id": str})


def artifact(name: str) -> pd.DataFrame | None:
    path = OUT / name
    return _csv(name, path.stat().st_mtime_ns) if path.exists() else None


@st.cache_resource(show_spinner="Đang nạp dữ liệu dev…")
def frame_study():
    from safedrive_v4.n3_07a.data import FrameStudy
    return FrameStudy(max_videos=100)


@st.cache_data(show_spinner=False, max_entries=64)
def frame_with_boxes(video_id: str, step: int):
    import cv2
    from safedrive_v4.n3_07a.data import source_frame_index
    study = frame_study()
    study.check_dev(video_id)
    f = study.feats(video_id)
    cap = cv2.VideoCapture(str(study.recs[video_id].path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, source_frame_index(step, f.meta["source_fps"], f.fps, f.meta.get("start_s", 0)))
        ok, image = cap.read()
    finally:
        cap.release()
    if not ok:
        raise ValueError("Không giải mã được khung.")
    h, w = image.shape[:2]
    tracks = f.tracks[f.tracks[:, 0] == step]
    for _, tid, cls, conf, x1, y1, x2, y2 in tracks:
        p1 = int(x1 * w), int(y1 * h)
        cv2.rectangle(image, p1, (int(x2 * w), int(y2 * h)), (50, 210, 70), 2)
        cv2.putText(image, f"#{int(tid)} {conf:.2f}", p1, cv2.FONT_HERSHEY_SIMPLEX, .5, (50, 210, 70), 1)
    return image[:, :, ::-1].copy(), len(tracks)


@st.cache_data(show_spinner=False, max_entries=512)
def thumb(fid: str):
    v, t, _ = F.frame_status(fid)
    info = F.dev_label_info().get(v)
    img = frame_at(info["path"], t, 360) if info else None
    return None if img is None else img[:, :, ::-1]


def entropy(p: float) -> float:
    """Binary predictive entropy (bits) of the ensemble mean probability."""
    p = min(max(float(p), 1e-12), 1 - 1e-12)
    return -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


def context_vi(c: str) -> str:
    light, weather, obj = (c.split("|") + ["", "", ""])[:3]
    return " · ".join(x for x in (LIGHT.get(light, light), WEATHER.get(weather, weather), OBJ.get(obj, obj)) if x and x != "?")


def reason(r, strategy: str, pct: pd.DataFrame) -> str:
    pr, n = pct.loc[r.frame_id], f"{len(pct):,}".replace(",", ".")
    rk = lambda c: f"{int(pr[c]):,}".replace(",", ".")  # noqa: E731
    mi_t = f"mô hình phân vân (MI {r.mi:.4f}, xếp thứ {rk('mi')}/{n} trong kho)"
    px_t = f"nhận diện khó (độ chắc thấp / vết mới-mất, xếp thứ {rk('proxy')}/{n})"
    base = {"random": "Chọn ngẫu nhiên để làm nhóm đối chứng.",
            "risk": f"Điểm rủi ro {r.risk:.3f}, xếp thứ {rk('risk')}/{n} trong kho.",
            "mi": f"Được chọn vì {mi_t}.", "proxy": f"Được chọn vì {px_t}.",
            "fusion": f"Kết hợp: {mi_t}; {px_t}.", "context": "Bối cảnh này ít được chọn trước đó.",
            "fusion_context": f"Kết hợp: {mi_t}; {px_t}.",
            "cost_proxy": f"Kết hợp phân vân + nhận diện khó, chia cho chi phí gán ({int(r.cost) - 1} đối tượng)."}[strategy]
    bonus = getattr(r, "selection_score", 0) - getattr(r, "base_score", 0)
    return base + (" Có thưởng vì bối cảnh ít gặp." if strategy not in ("context",) and bonus > 1e-9 else "")


def card(col, fid: str, r=None, why: str = "") -> None:
    v, t, stt = F.frame_status(fid)
    colr, txt = BADGE.get(stt, ("#94a3b8", "chưa rõ"))
    img = thumb(fid)
    if img is not None:
        col.image(img, use_container_width=True)
    col.markdown(f'<span class="sd-badge" style="background:{colr};font-size:.75rem;padding:2px 8px">{txt}</span> '
                 f'<span class="sd-note">video {v} · {t:.1f} s</span>', unsafe_allow_html=True)
    if r is not None:
        col.markdown(f'<div class="sd-reason">rủi ro <b>{r.risk:.3f}</b> · MI <b>{r.mi:.4f}</b> · entropy <b>{entropy(r.risk):.3f}</b><br>'
                     f'{context_vi(r.context)}<br>{why}</div>', unsafe_allow_html=True)


page("Lựa chọn ảnh thông minh")
head("Lựa chọn ảnh thông minh · N3-07A")
tab = tabbar(["Lựa chọn ảnh", "Khám phá ảnh khó", "Hiệu quả lựa chọn"], "n3")

pool = artifact("pool.csv")
try:
    initial = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))["initial"]
except (OSError, ValueError, KeyError):
    initial = None

# ============================================================== 1. selection
if tab == "Lựa chọn ảnh":
    if pool is None or initial is None:
        st.error("Chưa có kho ứng viên. Chạy `python -m scripts.n3_studio_pilot` trước (xem docs/N3_07A_REPRODUCIBILITY.md).")
        st.stop()
    pct = pool.set_index("frame_id")[["risk", "mi", "proxy"]].rank(ascending=False, method="min")
    with st.form("n3_sel", border=True):
        a, b, c = st.columns([2, 2, 1])
        a.selectbox("Nguồn dữ liệu", [f"Kho dev N3 Studio · {pool.video_id.nunique()} video · {len(pool):,} khung ứng viên".replace(",", ".")],
                    help="Khung lấy mẫu 2 Hz từ video dev, đã trừ khung dùng để đánh giá. Điểm rủi ro / MI từ ensemble nghiên cứu vòng đầu.")
        method = b.selectbox("Chiến lược", STRATEGIES, index=STRATEGIES.index("mi"), format_func=lambda s: STRATEGY_VI.get(s, s))
        budget = c.number_input("Ngân sách (khung)", 1, 500, 48)
        with st.expander("Tuỳ chọn nâng cao"):
            x1, x2, x3 = st.columns(3)
            cap = x1.number_input("Tối đa khung / video", 1, 20, 5)
            gap = x2.number_input("Cách nhau tối thiểu (giây)", 0., 30., 1.)
            cost = x3.number_input("Trần chi phí giả lập (0 = không giới hạn)", 0, 10000, 0)
        submitted = st.form_submit_button("Chạy lựa chọn", type="primary", icon=":material/play_arrow:")
    if submitted:
        with st.spinner("Đang xếp hạng ứng viên…"):
            st.session_state["n3_result"] = (method, int(budget), select(pool, method, int(budget), SELECTION_SEED, initial,
                                                                         int(cap), float(gap), cost or None))
        st.session_state.pop("n3_package", None)
        st.session_state.pop("_page_n3_sel", None)
    if "n3_result" not in st.session_state:
        st.info("Chọn chiến lược và ngân sách rồi bấm **Chạy lựa chọn**.")
        st.stop()
    name, requested, batch = st.session_state["n3_result"]
    if not len(batch):
        st.warning("Không chọn được khung nào với ràng buộc hiện tại. Hãy nới tuỳ chọn nâng cao.")
        st.stop()
    m = st.columns(4)
    m[0].metric("Đã chọn", f"{len(batch)}/{requested}")
    m[1].metric("Số video", batch.video_id.nunique())
    m[2].metric("Số bối cảnh", batch.context.nunique())
    m[3].metric("Chi phí giả lập", f"{batch.cost.sum():.0f}")

    view = st.radio("Hiển thị", ["Lưới ảnh", "Bảng"], horizontal=True, label_visibility="collapsed")
    rows = list(batch.itertuples())
    if view == "Lưới ảnh":
        items = paginate(rows, "n3_sel", 8)
        for i in range(0, len(items), 4):
            cols = st.columns(4)
            for col, r in zip(cols, items[i:i + 4]):
                card(col, r.frame_id, r, reason(r, name, pct))
    else:
        tb = batch.assign(entropy=[entropy(p) for p in batch.risk], bối_cảnh=[context_vi(c) for c in batch.context],
                          lý_do=[reason(r, name, pct) for r in rows])
        st.dataframe(tb[["frame_id", "video_id", "t", "risk", "mi", "entropy", "bối_cảnh", "lý_do"]], hide_index=True,
                     use_container_width=True, column_config={
                         "t": st.column_config.NumberColumn("t (s)", format="%.1f"),
                         "risk": st.column_config.ProgressColumn("Rủi ro", min_value=0., max_value=1., format="%.3f"),
                         "mi": st.column_config.NumberColumn("MI", format="%.4f"),
                         "entropy": st.column_config.NumberColumn("Entropy", format="%.3f")})

    st.markdown("### Xem chi tiết một khung")
    fid = st.selectbox("Khung", batch.frame_id, format_func=lambda f: f"video {f.split('@')[0]} · {int(f.split('@')[1]) / 10:.1f} s")
    r = batch.set_index("frame_id").loc[fid]
    a, b = st.columns([3, 2], gap="large")
    try:
        with st.spinner("Đang mở khung kèm box nhận diện…"):
            image, n_tracks = frame_with_boxes(r.video_id, int(r.step))
        a.image(image, caption="Box và mã vết từ bộ nhận diện / bám vết (không phải nhãn người).", use_container_width=True)
    except (OSError, ValueError, KeyError) as exc:
        a.error(f"Không mở được khung: {exc}")
        n_tracks = None
    with b:
        st.markdown(kpis([(f"{r.risk:.3f}", "Điểm rủi ro", "trung bình ensemble", "neutral"),
                          (f"{r.mi:.4f}", "Độ bất định MI", "các thành viên bất đồng", "neutral"),
                          (f"{entropy(r.risk):.3f}", "Entropy (bit)", "từ điểm trung bình", "neutral")]), unsafe_allow_html=True)
        st.markdown(f"- Bối cảnh (metadata Nexar): {context_vi(r.context)}\n- Đối tượng trong khung: "
                    f"{n_tracks if n_tracks is not None else int(r.cost) - 1}\n- Lý do: {reason(next(x for x in rows if x.frame_id == fid), name, pct)}")
    st.markdown("### Xuất để gán nhãn")
    d1, d2 = st.columns(2)
    d1.download_button("Danh sách điều phối (CSV, có điểm, không giao người gán nhãn)", batch.to_csv(index=False), "selection.csv",
                       use_container_width=True)
    fingerprint = hashlib.sha256(batch.frame_id.to_csv(index=False).encode()).hexdigest()
    if d2.button("Chuẩn bị gói ảnh mù (ZIP, không có điểm)", use_container_width=True):
        from safedrive_v4.n3_ext.blind_export import build_package
        try:
            with st.spinner("Đang trích ảnh dev…"):
                package, mapping = build_package(batch, secrets.token_hex(16))
            st.session_state["n3_package"] = fingerprint, package, mapping
        except (OSError, ValueError) as exc:
            st.error(f"Không xuất được lô này: {exc}")
    saved = st.session_state.get("n3_package")
    if saved and saved[0] == fingerprint:
        e1, e2 = st.columns(2)
        e1.download_button("Tải ZIP ảnh mù cho người gán nhãn", saved[1], "blind_images.zip", use_container_width=True, type="primary")
        e2.download_button("Tải khoá đối chiếu (chỉ điều phối viên giữ)", saved[2], "private_mapping.json", use_container_width=True)

# ============================================================== 2. hard cases
elif tab == "Khám phá ảnh khó":
    src = st.radio("Nguồn", ["Kho chọn mẫu (chạy lựa chọn thật)", "Thí nghiệm E10 (khung đã được chọn)"], horizontal=True)
    if src.startswith("Kho"):
        if pool is None or initial is None:
            st.error("Chưa có kho ứng viên trên máy này.")
            st.stop()
        pct = pool.set_index("frame_id")[["risk", "mi", "proxy"]].rank(ascending=False, method="min")
        n = st.select_slider("Số khung mỗi bên", [4, 8, 12, 16], 8)
        uh = select(pool, "mi", n, SELECTION_SEED, initial)
        rnd = select(pool, "random", n, SELECTION_SEED, initial)
        g1, g2 = st.columns(2, gap="large")
        for g, df, title, strat in ((g1, uh, "AI chọn: mô hình phân vân nhất", "mi"), (g2, rnd, "Chọn ngẫu nhiên: để so sánh", "random")):
            with g:
                st.markdown(f"**{title}**")
                rows = list(df.itertuples())
                for i in range(0, len(rows), 2):
                    cols = st.columns(2)
                    for col, r in zip(cols, rows[i:i + 2]):
                        card(col, r.frame_id, r, reason(r, strat, pct))
        st.caption("Nhãn nguy hiểm / bình thường do người (Nexar) đánh dấu. Che khuất, vật nhỏ, nhoè chưa có nhãn người nên không suy đoán.")
    else:
        units = F.e10_units()
        if not units:
            st.info("Chưa có kết quả E10 trên máy này.")
            st.stop()
        a, b = st.columns(2)
        unit = a.selectbox("Lần chạy", units, format_func=lambda u: f"Nhóm dữ liệu {u.split('_')[0][1:]} · lần ngẫu nhiên {u.split('_')[1][1:]}")
        U = F.e10_unit(unit)
        uh_rounds = [i for i, r in enumerate(U["arms"]["uh"]["rounds"]) if r["basis"] == "U-H"]
        if not uh_rounds:
            st.info("Lần chạy này chưa có vòng nào chọn theo độ bất định.")
            st.stop()
        cum = lambda i: len(U["arms"]["uh"]["seed"]) + sum(r["n"] for r in U["arms"]["uh"]["rounds"][:i + 1])  # noqa: E731
        ri = b.selectbox("Vòng", uh_rounds, format_func=lambda i: f"Vòng {U['arms']['uh']['rounds'][i]['round']}: "
                         f"{U['arms']['uh']['rounds'][i]['n']} khung mới (tổng {cum(i)})")
        R = {arm: U["arms"][arm]["rounds"][ri] for arm in ("uh", "random", "top_p") if arm in U["arms"]}
        st.markdown(bars([(F.E10_NAMES.get(arm, arm), R[arm]["dangerous"], f"{R[arm]['dangerous']}/{R[arm]['n']} khung nguy hiểm", col)
                          for arm, col in (("uh", "#1e3a8a"), ("top_p", "#3b82f6"), ("random", "#94a3b8")) if arm in R],
                         max(r["n"] for r in R.values())), unsafe_allow_html=True)
        n = st.select_slider("Số khung mỗi bên", [4, 8, 12, 16], 8, key="e10_n")
        g1, g2 = st.columns(2, gap="large")
        for g, arm, title in ((g1, "uh", "Bất định (U-H): AI phân vân nhất"), (g2, "random", "Ngẫu nhiên: cùng vòng")):
            with g:
                st.markdown(f"**{title}**")
                ids = R[arm]["ids"][:n]
                for i in range(0, len(ids), 2):
                    cols = st.columns(2)
                    for col, fid in zip(cols, ids[i:i + 2]):
                        card(col, fid)

# ============================================================== 3. effectiveness
else:
    e9, e10 = F.e9(), F.e10()
    if not (e9 and e10):
        st.warning("Thiếu tệp kết quả E9 / E10 trong experiments/v4/.")
        st.stop()
    ftt = e9.get("cost_quality", {}).get("frames_to_target", {})
    r, u = ftt.get("I1_random"), ftt.get("I2_uncertainty")
    d = e10["descriptive"]
    pos_r = d["random"]["per_budget"]["3200"]["train_positives"]["mean"]
    pos_u = d["uh"]["per_budget"]["3200"]["train_positives"]["mean"]
    p2, p1 = e10["primary"]["P2"], e10["primary"]["P1"]
    c = st.columns(3)
    if r and u:
        c[0].markdown(big(f"~{1 - u / r:.0%}", "ít khung phải gán nhãn", f"{u:,.0f} thay vì {r:,.0f} khung (E9)".replace(",", "."), "sys"),
                      unsafe_allow_html=True)
    c[1].markdown(big(f"×{pos_u / pos_r:.0f}", "nhiều tình huống nguy hiểm hơn", "trong 3.200 khung được chọn (E10)", "sys"),
                  unsafe_allow_html=True)
    c[2].markdown(big(f"+{p2['estimate']:.3f}", "AUC-mAP so với ngẫu nhiên",
                      f"CI95 [{F.num(p2['ci95'][0])}; {F.num(p2['ci95'][1])}] · {F.DECISION_VI.get(p2['decision'], p2['decision'])}", "sys"),
                  unsafe_allow_html=True)
    st.markdown("### Độ chính xác theo ngân sách gán nhãn (E10)")
    PLAIN = {"Ngẫu nhiên": ("Ngẫu nhiên", "#94a3b8", "dot"), "Top-p̄ (điểm rủi ro cao nhất)": ("Điểm rủi ro cao nhất", "#3b82f6", "solid"),
             "Bất định (U-H)": ("Bất định (U-H)", "#1e3a8a", "solid")}
    fig = go.Figure()
    for nm, cc in F.e10_curves().items():
        lab, col, dash = PLAIN.get(nm, (nm, None, "solid"))
        xs = sorted(cc)
        fig.add_trace(go.Scatter(x=xs, y=[cc[x] for x in xs], mode="lines+markers", name=lab, line=dict(width=3, color=col, dash=dash)))
    fig.update_xaxes(type="log", tickvals=[100, 200, 400, 800, 1600, 3200], ticktext=["100", "200", "400", "800", "1.600", "3.200"],
                     title="Số khung đã gán nhãn")
    fig.update_yaxes(title="mAP dự báo sự kiện")
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), template="plotly_white", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Mô phỏng với nhãn Nexar trên video dev; chưa đo với người gán nhãn thật.")
    with st.expander("Chi tiết thống kê và quy trình"):
        q1 = e9["primary"]["Q1"]["auc"]
        rows = []
        N10 = {"P1": "U-H − Top-p̄", "P2": "U-H − ngẫu nhiên", "S1": "Top-p̄ − ngẫu nhiên",
               "F1": "U-H − Top-p̄", "F2": "U-H − ngẫu nhiên", "F3": "Top-p̄ − ngẫu nhiên"}
        for fam, dd in (("chính", e10["primary"]), ("phụ", e10["secondary"])):
            for k, x in dd.items():
                rows.append({"Thí nghiệm": "E10", "Mã": k, "Họ": fam, "So sánh": N10.get(k, k),
                             "Chỉ số": "mAP cuối (3.200)" if x.get("metric") == "final" else "AUC-mAP",
                             "Δ [CI95]": F.fmt_ci(x["estimate"], x["ci95"], 4), "p Holm": F.pval(x.get("p_holm")),
                             "Quyết định": F.DECISION_VI.get(x.get("decision"), x.get("decision"))})
        N9 = {"Q1": "U-H − ngẫu nhiên", "Q2": "U-H + đa dạng + hiếm − ngẫu nhiên"}
        for k, x in e9["primary"].items():
            a_ = x["auc"]
            rows.append({"Thí nghiệm": "E9", "Mã": k, "Họ": "chính", "So sánh": N9.get(k, k), "Chỉ số": "AUC-mAP",
                         "Δ [CI95]": F.fmt_ci(a_["estimate"], a_["ci95"], 4), "p Holm": F.pval(a_.get("p_holm", a_.get("p"))),
                         "Quyết định": F.DECISION_VI.get(e9["decisions"].get(k), e9["decisions"].get(k))})
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.caption(f"E9 Q1: {F.fmt_ci(q1['estimate'], q1['ci95'], 4)}. E10: bootstrap 2 tầng 10.000 lần; được ủng hộ khi p Holm < 0,05 và "
                   "cận dưới CI > 0. E9: bootstrap 2 tầng 2.000 lần. AUC-mAP = diện tích dưới đường mAP theo log₂(ngân sách) 100 → 3.200.")
        fig9 = go.Figure()
        for nm, cc in F.e9_curves().items():
            xs = sorted(cc)
            fig9.add_trace(go.Scatter(x=xs, y=[cc[x] for x in xs], mode="lines+markers", name=nm))
        fig9.update_xaxes(type="log", tickvals=[100, 200, 400, 800, 1600, 3200], title="Số khung đã gán nhãn")
        fig9.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), template="plotly_white", title="E9 · 6 chiến lược",
                           legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
        st.plotly_chart(fig9, use_container_width=True)
        rep = artifact("replication/results.csv")
        if rep is not None:
            last = rep[rep.labeled == rep.labeled.max()]
            summ = last.groupby("strategy").mAP.agg(["mean", "std"]).sort_values("mean", ascending=False)
            summ.index = [STRATEGY_VI.get(s, s) for s in summ.index]
            st.markdown(f"**Kho Studio (thăm dò, 4 fold dev, {int(rep.labeled.max())} khung):** chênh lệch giữa các chiến lược nhỏ hơn "
                        "độ lệch giữa các fold, chưa có chiến lược nào thắng rõ.")
            st.dataframe(summ.rename(columns={"mean": "mAP trung bình", "std": "Độ lệch chuẩn"}).style.format("{:.3f}"),
                         use_container_width=True)
        sha = F.lock_sha()
        steps([("Khoá protocol", f"Nhãn, lấy mẫu, chiến lược, thống kê, quy tắc quyết định{f' (lock {sha[:12]}…)' if sha else ''}."),
               ("Giai đoạn 0 (fold 0)", "Chọn chỉ số bất định U-H theo quy tắc đã khoá; fold 0 không dùng cho kết quả."),
               ("E9 · thí nghiệm chính", "6 chiến lược × 40 đơn vị; hash mã lúc kết thúc trùng lúc bắt đầu."),
               ("E10 · xác nhận", "Khoá mã, nhật ký nối chuỗi hash, kiểm tra độ trùng trước khi xem hiệu ứng.")])
        st.caption("Tài liệu: docs/SAFEDRIVE_V4_N3_07A_PROTOCOL_LOCK.md · docs/SAFEDRIVE_V4_N3_07A_E9_MAIN_RESULTS.md · "
                   "docs/SAFEDRIVE_V4_E10_RESULTS.md")
