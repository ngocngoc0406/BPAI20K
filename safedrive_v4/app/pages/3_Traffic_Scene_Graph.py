from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from safedrive_v4.app.ui import draw, frame_at, graph_figure, header, page, pick_trip, replay_graph, stores  # noqa: E402

page("Đồ thị cảnh giao thông", "🕸️")
header("🕸️ Đồ thị cảnh giao thông",
       "Phương tiện nào đang tương tác với xe mình, từ khi nào, bằng chứng thay đổi ra sao. Quan hệ chỉ được tạo khi có bằng chứng "
       "(xuất hiện ở ≥ 2 trong 3 bước); mỗi quan hệ có một ý kiến subjective logic (niềm tin / bất định).")
ev, ts = stores()
tid = pick_trip(ts)
if not tid:
    st.stop()
meta, tl = ts.meta(tid), pd.DataFrame(ts.timeline(tid))
t = st.slider("Thời điểm (s)", 0.0, float(tl["t"].max()), float(tl.loc[tl["p"].idxmax(), "t"]), 0.1,
              help="Mặc định là thời điểm có xác suất rủi ro cao nhất")
step = int(round(t * 10))
snap, res = replay_graph(tid, step)
if snap is None:
    st.warning("Chuyến đi này không có dữ liệu để dựng lại đồ thị.")
    st.stop()
hl = {f.subjects[0] for f in res.base.findings if f.kind == "risk" and f.subjects}
a, b = st.columns(2)
img = frame_at(meta.get("source"), t)
if img is not None:
    a.image(draw(img, snap, hl), caption="đỏ = phương tiện trong phát hiện rủi ro · vàng = bị che / mới xuất hiện", use_container_width=True)
b.plotly_chart(graph_figure(snap, hl), use_container_width=True)
ego_edges = [e for e in snap.edges if "ego" in (e.source_node, e.target_node) and e.relation_type != "LOCATED_IN"]
st.subheader("Phương tiện đang tương tác với xe mình")
if ego_edges:
    st.dataframe(pd.DataFrame([{"phương tiện": e.source_node if e.target_node == "ego" else e.target_node,
                                "loại": snap.nodes[e.source_node if e.target_node == "ego" else e.target_node].node_type,
                                "quan hệ": e.relation_type, "từ (s)": round(e.temporal_validity.get("first_seen", 0), 1),
                                "độ tin cậy cạnh": round(e.confidence, 2), "niềm tin": e.opinion.get("belief") if e.opinion else None,
                                "bất định": e.uncertainty, "bằng chứng": {k: round(v, 3) for k, v in e.evidence_features.items()}}
                               for e in ego_edges]).astype(str), hide_index=True, use_container_width=True)
else:
    st.write("Không có quan hệ nào với xe mình tại thời điểm này.")
st.subheader("Tình huống có đang xấu đi không?")
w = tl[(tl["t"] >= t - 3) & (tl["t"] <= t + 0.01)]
if len(w) > 2:
    st.line_chart(w.set_index("t")[["p", "kg_risk_expectation", "kg_risk_uncertainty"]].rename(
        columns={"p": "xác suất rủi ro", "kg_risk_expectation": "bằng chứng rủi ro (KG)", "kg_risk_uncertainty": "bất định (KG)"}), height=180)
    trend = w["kg_risk_expectation"].iloc[-1] - w["kg_risk_expectation"].iloc[0]
    st.write(f"Bằng chứng rủi ro của đồ thị tri thức trong 3 s gần nhất: "
             f"**{'tăng' if trend > 0.05 else ('giảm' if trend < -0.05 else 'ổn định')}** "
             f"({w['kg_risk_expectation'].iloc[0]:.2f} → {w['kg_risk_expectation'].iloc[-1]:.2f}); độ bất định hiện tại "
             f"{w['kg_risk_uncertainty'].iloc[-1]:.2f}.")
