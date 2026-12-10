"""N3-07A Studio (coordinator only): pick frames to label, explain each pick, review the pilot experiments, build blind packages,
compare two independent K3 sheets and adjudicate. Blind packages never contain scores; annotators use the separate K3 page.
Dev data only (pool and K3 come from Nexar dev; blind_export refuses anything else)."""
from __future__ import annotations

import hashlib
import json
import secrets
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from safedrive_v4.app.ui import intro, page  # noqa: E402
from safedrive_v4.n3_ext.studio import STRATEGIES, select  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "experiments/v4/n3_studio"
K3 = ROOT / "data/n3_k3"
SELECTION_SEED = 72
STRATEGY_VI = {
    "random": "Ngẫu nhiên",
    "risk": "Điểm rủi ro cao nhất",
    "mi": "Bất định MI cao nhất",
    "proxy": "Proxy lỗi nhận thức",
    "fusion": "MI + proxy lỗi",
    "context": "Ưu tiên bối cảnh ít gặp",
    "fusion_context": "MI + proxy lỗi + bối cảnh",
    "cost_proxy": "(MI + proxy lỗi) / chi phí",
}

page("Studio chọn mẫu")
intro("Đề tài N3-07A · công cụ", "Studio chọn khung hình để gán nhãn",
      "Nơi chạy thử ý tưởng của N3-07A: thay vì gán nhãn khung hình chọn ngẫu nhiên, để AI chọn những khung nó <b>phân vân nhất</b> "
      "rồi mới đưa cho người gán nhãn. Dành cho điều phối viên; dữ liệu pilot trên tập dev. “Điểm lỗi” chỉ là gợi ý, không phải lỗi đã xác nhận.",
      [("Chọn chiến lược", "ngẫu nhiên / bất định / …"), ("Xem khung được chọn", "kèm lý do và box dự đoán"),
       ("So kết quả", "6 chiến lược × 4 fold"), ("Gói mù & phân xử", "cho người gán nhãn thật")], kind="n3")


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
        cv2.putText(image, f"ID {int(tid)} cls {int(cls)} {conf:.2f}", p1, cv2.FONT_HERSHEY_SIMPLEX, .5, (50, 210, 70), 1)
    return image[:, :, ::-1].copy(), len(tracks)


pool, results = artifact("pool.csv"), artifact("results.csv")
try:
    initial = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))["initial"]
except (OSError, ValueError, KeyError):
    initial = None
if pool is None or results is None or initial is None:
    st.error("Chưa có kết quả pilot. Chạy `python scripts/n3_studio_pilot.py` trước (xem docs/N3_07A_REPRODUCIBILITY.md).")
    st.stop()

c1, c2, c3 = st.columns(3)
c1.metric("Video trong kho", pool.video_id.nunique())
c2.metric("Khung ứng viên", f"{len(pool):,}".replace(",", "."))
c3.metric("Nhãn khởi tạo (mô phỏng)", len(initial))

tab_pick, tab_exp, tab_blind, tab_qc = st.tabs(["Chọn mẫu & giải thích", "Kết quả thí nghiệm", "Gói gán nhãn mù",
                                                "Đối chiếu & phân xử"])

# ---------------------------------------------------------------- 1. selection
with tab_pick:
    with st.form("selection"):
        a, b = st.columns(2)
        method = a.selectbox("Chiến lược", STRATEGIES, format_func=lambda s: f"{STRATEGY_VI.get(s, s)} ({s})")
        budget = b.number_input("Số khung cần chọn", 1, 100, 48)
        a, b, c = st.columns(3)
        cap = a.number_input("Tối đa khung / video (kể cả tập đầu)", 1, 20, 5)
        gap = b.number_input("Cách nhau tối thiểu (giây)", 0., 30., 1.)
        cost = c.number_input("Trần chi phí giả lập (0 = không giới hạn)", 0, 10000, 0)
        submitted = st.form_submit_button("Chạy lựa chọn", type="primary")
    if submitted:
        with st.spinner("Đang xếp hạng ứng viên…"):
            st.session_state["n3_result"] = (method, int(budget), select(pool, method, int(budget), SELECTION_SEED, initial,
                                                                         int(cap), float(gap), cost or None))
        st.session_state.pop("n3_package", None)

    if "n3_result" not in st.session_state:
        st.info("Chọn chiến lược và bấm **Chạy lựa chọn**. Kết quả có giải thích từng khung, xuất được bảng điều phối và gói ảnh mù.")
    else:
        name, requested, batch = st.session_state["n3_result"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Đã chọn", f"{len(batch)}/{requested}", delta=f"thiếu {requested - len(batch)}" if len(batch) < requested else None,
                  delta_color="inverse")
        m2.metric("Số video", batch.video_id.nunique() if len(batch) else 0)
        m3.metric("Số bối cảnh", batch.context.nunique() if len(batch) else 0)
        m4.metric("Chi phí giả lập", f"{batch.cost.sum():.0f}" if len(batch) else "0")
        st.caption(f"Chiến lược: **{STRATEGY_VI.get(name, name)}**. `base_score` là điểm xếp hạng; `selection_score − base_score` là "
                   "phần thưởng cho bối cảnh ít được chọn. Bối cảnh = ánh sáng | thời tiết | loại cảnh.")
        cols = [c for c in ("frame_id", "video_id", "t", "risk", "mi", "proxy", "context", "cost", "base_score", "selection_score")
                if c in batch]
        st.dataframe(batch[cols], hide_index=True, use_container_width=True, column_config={
            "t": st.column_config.NumberColumn("t (s)", format="%.1f"),
            "risk": st.column_config.ProgressColumn("Rủi ro", min_value=0., max_value=1., format="%.3f"),
            "mi": st.column_config.NumberColumn("MI", format="%.4f"),
            "proxy": st.column_config.ProgressColumn("Proxy lỗi", min_value=0., max_value=1., format="%.2f"),
            "base_score": st.column_config.NumberColumn(format="%.4f"),
            "selection_score": st.column_config.NumberColumn(format="%.4f"),
        })
        d1, d2 = st.columns(2)
        d1.download_button("Bảng điều phối (có điểm, không giao cho người gán nhãn)", batch.to_csv(index=False),
                           "selection.csv", use_container_width=True)

        fingerprint = hashlib.sha256(batch.frame_id.to_csv(index=False).encode()).hexdigest()
        if len(batch) and d2.button("Chuẩn bị ZIP ảnh mù của lô này", use_container_width=True):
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
            e1.download_button("ZIP mù cho người gán nhãn", saved[1], "blind_images.zip", use_container_width=True)
            e2.download_button("Khoá riêng cho điều phối viên", saved[2], "private_mapping.json", use_container_width=True)

        if len(batch):
            st.subheader("Xem khung đã chọn kèm box dự đoán")
            fid = st.selectbox("Khung", batch.frame_id)
            row = batch.set_index("frame_id").loc[fid]
            try:
                image, n_tracks = frame_with_boxes(row.video_id, int(row.step))
                left, right = st.columns([3, 1])
                left.image(image, caption="Box và ID từ cache detector/tracker; không phải ground truth.", use_container_width=True)
                right.metric("Track", n_tracks)
                right.metric("Rủi ro", f"{row.risk:.3f}")
                right.metric("MI", f"{row.mi:.4f}")
                right.metric("Proxy lỗi", f"{row.proxy:.2f}")
                right.caption(f"Bối cảnh: {row.context}")
            except (OSError, ValueError, KeyError) as exc:
                st.error(str(exc))

# ---------------------------------------------------------------- 2. experiments
with tab_exp:
    st.caption("mAP ở đây là mAP **dự báo sự kiện** theo nhãn Nexar, không phải AP bounding box. Tất cả là thăm dò trên dev, một seed.")
    rep = artifact("replication/results.csv")
    if rep is not None:
        st.subheader("Kết quả chính: 6 chiến lược × 4 fold dev")
        last = rep[rep.labeled == rep.labeled.max()]
        summary = (last.groupby("strategy").mAP.agg(["mean", "std", "count"]).sort_values("mean", ascending=False)
                   .rename(columns={"mean": "mAP trung bình", "std": "Độ lệch chuẩn", "count": "Số fold"}))
        summary.index = [f"{STRATEGY_VI.get(s, s)} ({s})" for s in summary.index]
        left, right = st.columns([2, 3])
        left.dataframe(summary.style.format({"mAP trung bình": "{:.3f}", "Độ lệch chuẩn": "{:.3f}"}), use_container_width=True)
        curve = rep.groupby(["labeled", "strategy"]).mAP.mean().unstack()
        right.line_chart(curve, x_label="Số khung đã gán nhãn", y_label="mAP trung bình 4 fold")
        st.warning(f"Ở {int(rep.labeled.max())} khung, chênh lệch giữa các chiến lược nhỏ hơn nhiều so với độ lệch giữa các fold "
                   "(khoảng 0,2): **chưa có chiến lược nào thắng rõ**. Không chọn fusion làm mặc định.")
        with st.expander("Bảng từng fold"):
            st.dataframe(last.pivot(index="strategy", columns="fold", values="mAP").style.format("{:.3f}"),
                         use_container_width=True)

    with st.expander("Pilot một fold (fold 1, hai vòng)"):
        st.line_chart(results.pivot(index="labeled", columns="strategy", values="mAP"))
        st.dataframe(results, hide_index=True, use_container_width=True)

    extra = [("association.csv", "MI và rủi ro trùng nhau tới mức nào", "Overlap/jaccard của 48 khung đầu theo từng bối cảnh."),
             ("graph_ablation.csv", "Thị giác và Knowledge Graph", "KG tăng độ phủ bối cảnh nhưng không cải thiện mAP đáng tin cậy."),
             ("fixed_cost.csv", "Cùng ngân sách chi phí giả lập", "Chi phí giả lập = 1 + số đối tượng; không phải thời gian thật."),
             ("temporal_ablation.csv", "Proxy tĩnh và proxy theo thời gian", "Không nâng proxy thời gian thành mặc định.")]
    for name, title, note in extra:
        table = artifact(name)
        if table is not None:
            with st.expander(title):
                st.caption(note)
                st.dataframe(table, hide_index=True, use_container_width=True)
    pics = [p for p in ("high-risk-low-proxy", "high-proxy-low-risk") if (OUT / f"{p}.jpg").exists()]
    if pics:
        with st.expander("Ví dụ hai điểm xếp hạng bất đồng"):
            for col, name in zip(st.columns(len(pics)), pics):
                col.image(str(OUT / f"{name}.jpg"), caption=f"{name}: không phải lỗi đã xác nhận.", use_container_width=True)

# ---------------------------------------------------------------- 3. blind K3 package
with tab_blind:
    st.markdown("Giao cho **mỗi người gán nhãn**: cùng bộ clip và một bản phiếu trống riêng. **Không** giao bảng điều phối hay khoá "
                "đối chiếu. Người gán nhãn làm trên trang **Phiếu đánh giá mù** (nên mở ở một phiên app riêng, không có Studio).")
    sheet_path = K3 / "annotator_sheet.csv"
    if not sheet_path.exists():
        st.warning("Chưa có gói K3. Tạo bằng `python scripts/n3_step5_build_k3.py` rồi `scripts/n3_step5_export_clips.py`.")
    else:
        tasks = pd.read_csv(sheet_path, dtype=str, keep_default_na=False)
        n_clips = sum((K3 / "clips" / f"{t}.mp4").exists() for t in tasks.task_id)
        b1, b2 = st.columns(2)
        b1.metric("Nhiệm vụ", len(tasks))
        b2.metric("Clip có sẵn", f"{n_clips}/{len(tasks)}")
        st.download_button("Phiếu mù trống (annotator_sheet.csv)", sheet_path.read_bytes(), "annotator_sheet.csv")
        task = st.selectbox("Xem thử clip", tasks.task_id)
        clip = K3 / "clips" / f"{task}.mp4"
        if clip.exists():
            st.video(str(clip))
        else:
            st.error("Thiếu clip tương ứng.")

# ---------------------------------------------------------------- 4. QC and adjudication
with tab_qc:
    st.subheader("Đối chiếu hai phiếu K3 độc lập")
    known = set(pd.read_csv(K3 / "annotator_sheet.csv", dtype=str).task_id) if (K3 / "annotator_sheet.csv").exists() else set()
    u1, u2 = st.columns(2)
    up_a = u1.file_uploader("Phiếu A", type=["csv"])
    up_b = u2.file_uploader("Phiếu B", type=["csv"])
    if up_a and up_b:
        if up_a.getvalue() == up_b.getvalue():
            st.warning("Hai tệp giống hệt nhau; cần xác minh hai nguồn độc lập trước khi tính QC.")
        elif not known:
            st.error("Thiếu gói K3 (phiếu và khoá điều phối) trên máy này.")
        else:
            from safedrive_v4.n3_ext.adjudication import adjudicate
            from safedrive_v4.n3_ext.k3_validation import ANSWER_FIELDS, analyse, read_sheet
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    pa, pb = Path(tmp) / "a.csv", Path(tmp) / "b.csv"
                    pa.write_bytes(up_a.getvalue())
                    pb.write_bytes(up_b.getvalue())
                    report = analyse(pa, pb, K3 / "coordinator/coordinator_key.json")
                    answers_a, answers_b = read_sheet(pa), read_sheet(pb)
                if (answers_a.keys() | answers_b.keys()) - known:
                    raise ValueError("Có mã nhiệm vụ không thuộc bộ clip K3.")
                with st.expander("Kết quả đồng thuận và AUROC của nhóm khó", expanded=True):
                    st.json(report)

                st.subheader("Phân xử bất đồng")
                disagreements = {}
                for tid in sorted(answers_a.keys() & answers_b.keys()):
                    diff = {k: (answers_a[tid][k], answers_b[tid][k]) for k in ANSWER_FIELDS if answers_a[tid][k] != answers_b[tid][k]}
                    if diff:
                        disagreements[tid] = diff
                identity = hashlib.sha256(up_a.getvalue() + up_b.getvalue()).hexdigest()
                decisions = st.session_state.setdefault("adjudication_" + identity, {})
                if disagreements:
                    st.progress(len(decisions) / len(disagreements),
                                text=f"Đã phân xử {len(decisions)}/{len(disagreements)} nhiệm vụ có bất đồng")
                    tid = st.selectbox("Nhiệm vụ cần phân xử", list(disagreements))
                    clip = K3 / "clips" / f"{tid}.mp4"
                    if clip.exists():
                        st.video(str(clip))
                    for field, (va, vb) in disagreements[tid].items():
                        val = st.selectbox(f"{field} · A = {va}, B = {vb}", ANSWER_FIELDS[field], index=None, key=identity + tid + field)
                        if val is not None:
                            decisions.setdefault(tid, {})[field] = val
                else:
                    st.success("Hai phiếu không có bất đồng ở các nhiệm vụ chung.")
                reviewer = st.text_input("Bí danh reviewer (bắt buộc để xuất)")
                if reviewer:
                    verified = adjudicate(answers_a, answers_b, decisions, reviewer, known)
                    st.write(f"Đã chốt **{len(verified['accepted'])}** nhiệm vụ; còn **{len(verified['pending'])}** bất đồng.")
                    st.download_button("Nhãn độ khó đã chốt kèm nguồn gốc", json.dumps(verified, ensure_ascii=False, indent=2),
                                       "verified_scene_labels.json")
            except (KeyError, ValueError, OSError) as exc:
                st.error(f"Không thể đối chiếu: {exc}")

    st.divider()
    st.subheader("QC bounding box (COCO xuất từ CVAT)")
    st.caption("Chỉ so các ảnh reviewer xác nhận đã xem đầy đủ. Hai tệp phải cùng hệ toạ độ và tên ảnh. Box không khớp cần reviewer "
               "phân biệt lỗi định vị với FP/FN.")
    q1, q2 = st.columns(2)
    ref = q1.file_uploader("Box tham chiếu hoặc annotator A", type=["json"])
    comp = q2.file_uploader("Box so sánh hoặc annotator B", type=["json"])
    reviewed = st.text_area("Tên ảnh đã review (mỗi dòng một tên)")
    if st.button("Đối chiếu box") and ref and comp:
        from safedrive_v4.n3_ext.box_qc import compare_boxes
        try:
            report = pd.DataFrame(compare_boxes(json.loads(ref.getvalue()), json.loads(comp.getvalue()),
                                                {n.strip() for n in reviewed.splitlines() if n.strip()}))
            st.dataframe(report, hide_index=True, use_container_width=True)
            st.download_button("Xuất QC", report.to_csv(index=False), "box_qc.csv")
        except (KeyError, ValueError, TypeError) as exc:
            st.error(f"Dữ liệu COCO không hợp lệ: {exc}")
