from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from safedrive_v4.app.ui import LEVEL_STYLE, draw, frame_at, header, level_pill, page, pick_trip, replay_graph, stores  # noqa: E402

page("Giải thích rủi ro", "🔍")
header("🔍 Giải thích rủi ro",
       "Mọi nội dung dưới đây lấy từ dữ liệu đã lưu của pipeline (đồ thị, luật, mô hình). Không có mô hình ngôn ngữ nào tự viết ra nguyên nhân.")
ev, ts = stores()
tid = pick_trip(ts)
if not tid:
    st.stop()
traces = ts.traces(tid)
if not traces:
    st.info("Chuyến đi này không có cảnh báo nào.")
    st.stop()
meta = ts.meta(tid)
key = st.selectbox("Cảnh báo", list(traces), format_func=lambda k: f"{traces[k].timestamp:.1f} s · "
                   f"{LEVEL_STYLE.get(traces[k].warning['level'], ('', traces[k].warning['level']))[1]}"
                   f"{' (thận trọng)' if traces[k].warning.get('cautious') else ''} · p={traces[k].prediction['risk_probability']:.2f}")
tr = traces[key]
v = tr.verify()
st.markdown(level_pill(tr.warning["level"], tr.warning.get("cautious", False))
            + f" &nbsp; lúc <b>{tr.timestamp:.1f} s</b> · toàn vẹn vết bằng chứng: {'✅ đã kiểm chứng' if v['ok'] else '❌ ' + str(v)}",
            unsafe_allow_html=True)
st.caption("Lý do: " + " · ".join(tr.warning.get("reasons", [])))
snap, res = replay_graph(tid, tr.step)
a, b = st.columns(2)
img = frame_at(meta.get("source"), tr.timestamp)
if img is not None and snap is not None:
    a.image(draw(img, snap, {f"obj:{i}" for i in tr.track_ids}),
            caption=f"khung bằng chứng lúc {tr.timestamp:.1f} s (khung {tr.frame_refs[0]}–{tr.frame_refs[-1]})", use_container_width=True)
from safedrive_v4.explainability.views import views  # noqa: E402

try:
    from safedrive_v4.annotation.store import AnnotationStore
    _ann = AnnotationStore(require_encrypted=False)   # same local store as the Annotation page (owner decision 2026-12-06)
except Exception:  # noqa: BLE001  (no annotations yet)
    _ann = None
V = views(tr, _ann)
st.info("Ba loại giải thích khác nhau, hiển thị riêng: (1) những gì MÔ HÌNH đã tính, (2) những gì QUAN SÁT được, "
        "(3) cách các LUẬT của đồ thị tri thức đọc tình huống. Mô hình v3 không dùng các luật này.")
with b:
    st.subheader("2 · Bằng chứng: những gì quan sát được")
    ev_ = V["evidence_explanation"]
    if ev_["measured_tracks"]:
        vis_vi = {"visible": "nhìn rõ", "partially_occluded": "bị che một phần", "truncated": "bị cắt ở mép ảnh",
                  "new": "mới xuất hiện"}
        rows = [{"Đối tượng": m["road_user"].replace("obj:", "#"), "Loại": m["type"],
                 "Độ tin cậy phát hiện": None if m["confidence"] is None else round(float(m["confidence"]), 2),
                 "TTC ảnh (s)": None if m["image_ttc_s"] is None else round(float(m["image_ttc_s"]), 2),
                 "Tốc độ phóng to (/s)": None if m["scale_growth_per_s"] is None else round(float(m["scale_growth_per_s"]), 2),
                 "Hiển thị": vis_vi.get(m["visibility"], m["visibility"])} for m in ev_["measured_tracks"]]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.caption("Khung đỏ trên ảnh = đối tượng gây cảnh báo; khung xanh = vùng phía trước xe mình. TTC ảnh ≈ 1 / tốc độ phóng to "
                   "của khung bao: ước lượng trên ảnh, không phải đo khoảng cách thật. Độ tin cậy phát hiện dưới 0,5 nghĩa là "
                   "detector chưa chắc về đối tượng.")
    else:
        st.write("Không có phương tiện nào gắn với cảnh báo này (không luật nào kích hoạt).")
    if ev_["human_evidence_frames"]:
        st.caption(f"Bằng chứng của người gán nhãn (đã phân xử): {len(ev_['human_evidence_frames'])} khung")
        for h in ev_["human_evidence_frames"][:4]:
            pth = _ann.evidence_path(tr.video_id, h["image_sha256"]) if _ann else None
            if pth and pth.exists():
                st.image(str(pth), caption=f"{h['category']} · {h['frame_t']:.1f} s · {h['provenance'].get('adjudication', '')}")
    else:
        st.caption("Không có nhãn đã phân xử nào trùng với cảnh báo này.")
st.subheader("1 · Giải thích của mô hình: mô hình v3 đã tính gì (TreeSHAP chính xác)")
sh = pd.DataFrame(tr.shap)
if len(sh):
    st.markdown("**Theo nhóm đặc trưng** (ổn định giữa các thành viên ensemble)")
    st.dataframe(sh[sh["level"].str.startswith("group")].drop(columns=["level"]), hide_index=True, use_container_width=True)
    with st.expander("Từng đặc trưng (chỉ để tham khảo: thứ hạng không ổn định giữa các thành viên ensemble)"):
        st.dataframe(sh[sh["level"].str.startswith("feature")].drop(columns=["level"]), hide_index=True, use_container_width=True)
else:
    st.write("Không có: " + V["model_explanation"].get("reason", ""))
st.subheader("3 · Diễn giải theo luật (đồ thị tri thức; mô hình v3 KHÔNG dùng)")
if tr.kg_paths:
    for p in tr.kg_paths:
        st.code(" → ".join(p), language=None)
    for f in tr.findings:
        op = tr.uncertainty.get("finding_opinions", {}).get(f"{f['rule_id']}:{f['subjects'][0]}", {})
        st.markdown(f"- **{f['rule_id']}** {f['explanation']} · niềm tin {op.get('belief', 0):.2f}, bất định {op.get('uncertainty', 1):.2f}"
                    + (f" · ngoại lệ: {'; '.join(f['exceptions_applied'])}" if f["exceptions_applied"] else ""))
else:
    st.write("Không có luật nào của đồ thị tri thức kích hoạt ở cảnh báo này.")
st.subheader("Độ bất định")
u = tr.uncertainty
c1, c2, c3 = st.columns(3)
c1.metric("Bất định mô hình (thông tin tương hỗ)", f"{u.get('mutual_info', 0):.3f}")
c2.metric("Độ tin cậy nhận thức", f"{u.get('perception_reliability', {}).get('score', 0):.2f}")
kgo = u.get("kg_risk_opinion_temporal") or {}
c3.metric("Bằng chứng rủi ro KG (niềm tin / bất định)", f"{kgo.get('belief', 0):.2f} / {kgo.get('uncertainty', 1):.2f}")
st.subheader("Những gì hệ thống không xác định được")
for x in tr.unknowns:
    st.write("• " + x)
if not meta.get("video_id", "").startswith("live") and tr.track_ids:
    st.subheader("Nếu khác đi thì sao? (phản thực tế nhất quán vật lý)")
    if st.button("Tính (tính lại mọi đặc trưng từ quỹ đạo đã chỉnh; vài giây)"):
        import safedrive_v4.evaluation.xai_eval as xe
        xe._KIND, xe._MODEL = "a3", None
        from safedrive_v4.config import resolve
        if resolve(f"data/processed/features/clean/{meta.get('video_id')}.npz").exists():
            st.dataframe(pd.DataFrame(xe.counterfactual_suite(meta["video_id"], tr.timestamp, tr.track_ids[:1])), hide_index=True, use_container_width=True)
        else:
            st.info("Phản thực tế cần cache đặc trưng v3 của clip (có sẵn cho clip Nexar).")
with st.expander("Toàn bộ vết bằng chứng (JSON đã niêm phong)"):
    st.json(tr.__dict__)
