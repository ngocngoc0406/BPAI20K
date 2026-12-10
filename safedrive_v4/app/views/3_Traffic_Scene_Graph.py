from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from safedrive_v4.app.ui import (RELATION_VI, TYPE_VI, draw, frame_at, graph_figure, intro, legend, page, pick_trip,  # noqa: E402
                                 replay_graph, risk_chart, stores, verdict)

page("Đồ thị cảnh giao thông")
intro("Đồ thị cảnh giao thông", "AI “thấy” gì quanh xe mình?",
      "Tại mỗi thời điểm, AI biến khung hình thành một sơ đồ: mỗi xe / người là một chấm, mỗi đường nối là một quan hệ với xe mình "
      "(đang tiến lại gần, chen vào phía trước, cắt ngang…). Quan hệ chỉ được vẽ khi thấy ở ít nhất 2 trong 3 lần quan sát liên tiếp.",
      [("Chọn chuyến đi", "Video đã phân tích hoặc lần chạy trực tiếp"), ("Kéo thanh thời gian", "Mặc định: lúc nguy cơ cao nhất"),
       ("Nhìn ảnh + sơ đồ", "Đỏ = đối tượng gây nguy cơ"), ("Đọc bảng", "Ai đang làm gì với xe mình")])
ev, ts = stores()
tid = pick_trip(ts)
if not tid:
    st.stop()
meta, tl = ts.meta(tid), pd.DataFrame(ts.timeline(tid))
t = st.slider("Thời điểm (giây)", 0.0, float(tl["t"].max()), float(tl.loc[tl["p"].idxmax(), "t"]), 0.1,
              help="Mặc định là thời điểm có điểm nguy cơ cao nhất")
st.plotly_chart(risk_chart(tl["t"], tl["p"], 150, mark=t), use_container_width=True)
step = int(round(t * 10))
snap, res = replay_graph(tid, step)
if snap is None:
    st.warning("Chuyến đi này không có dữ liệu để dựng lại sơ đồ.")
    st.stop()
hl = {f.subjects[0] for f in res.base.findings if f.kind == "risk" and f.subjects}
legend([("#ef4444", "đối tượng gây nguy cơ"), ("#22c55e", "nhìn rõ"), ("#eab308", "bị che / mới xuất hiện"),
        ("#3b82f6", "xe mình (trong sơ đồ)")])
a, b = st.columns(2)
with a:
    st.markdown("**Khung hình**")
    img = frame_at(meta.get("source"), t)
    if img is not None:
        st.image(draw(img, snap, hl), caption="Khung xanh dương nhạt = vùng phía trước xe mình", use_container_width=True)
    else:
        st.caption("Không còn video gốc để hiển thị khung hình.")
with b:
    st.markdown("**Sơ đồ quan hệ** (xe mình ở dưới cùng, giữa)")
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
    with st.expander("Bằng chứng đo được của từng quan hệ (kỹ thuật)"):
        st.dataframe(pd.DataFrame([{"quan hệ": f"{e.source_node} → {e.target_node}", "loại": e.relation_type,
                                    "độ tin cậy cạnh": round(e.confidence, 2),
                                    "bằng chứng": {k: round(v, 3) for k, v in e.evidence_features.items()}} for e in ego_edges]).astype(str),
                     hide_index=True, use_container_width=True)
else:
    st.info("Tại thời điểm này không có xe / người nào có quan hệ rõ ràng với xe mình.")

st.markdown("### Tình huống đang xấu đi hay tốt lên?")
w = tl[(tl["t"] >= t - 3) & (tl["t"] <= t + 0.01)]
if len(w) > 2:
    d = w["kg_risk_expectation"].iloc[-1] - w["kg_risk_expectation"].iloc[0]
    tone, word = ("neg", "Đang xấu đi") if d > 0.05 else (("ok", "Đang tốt lên") if d < -0.05 else ("na", "Ổn định"))
    verdict(tone, f"{word} trong 3 giây gần nhất",
            f"Bằng chứng nguy cơ từ sơ đồ: {w['kg_risk_expectation'].iloc[0]:.2f} → {w['kg_risk_expectation'].iloc[-1]:.2f} · "
            f"điểm nguy cơ của mô hình: {w['p'].iloc[0]:.2f} → {w['p'].iloc[-1]:.2f} · mức chưa chắc chắn hiện tại "
            f"{w['kg_risk_uncertainty'].iloc[-1]:.2f}.")
else:
    st.caption("Cần ít nhất 0,3 giây trước thời điểm đã chọn để so sánh.")
