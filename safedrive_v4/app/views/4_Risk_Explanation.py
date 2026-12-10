from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from safedrive_v4.app.ui import (LEVEL_COLOR, LEVEL_STYLE, RULE_VI, TYPE_VI, draw, frame_at, intro, page, pick_trip, replay_graph,  # noqa: E402
                                 risk_chart, stores, tiles, verdict)
from safedrive_v4.explainability.views import views  # noqa: E402

GROUP_VI = {"v3_motion": ("Chuyển động trong ảnh", "tốc độ / hướng di chuyển của các điểm ảnh và xe trong khung"),
            "v3_frame_difference": ("Thay đổi giữa các khung", "hình ảnh thay đổi đột ngột giữa các khung liên tiếp"),
            "v3_interaction": ("Tương tác giữa xe", "vị trí, kích thước, độ phóng to của các xe so với xe mình"),
            "v3_scene": ("Bối cảnh", "độ sáng, mật độ đối tượng"), "v3_ego": ("Chuyển động xe mình", "xe mình rẽ / phanh / tăng tốc")}
UNKNOWN_VI = [("physical distance", "Khoảng cách, tốc độ và thời gian va chạm thật (chỉ có một camera, chưa hiệu chuẩn)"),
              ("traffic lights", "Đèn giao thông / biển báo (bộ nhận diện không nhận các vật này)"),
              ("lane markings", "Vạch kẻ làn (hệ thống dùng vùng ảnh cố định thay cho làn)"),
              ("motion of some road users", "Chuyển động của một số đối tượng trên đường đi (bám vết quá ngắn hoặc không ổn định)"),
              ("full extent of partially occluded", "Toàn bộ hình dạng của đối tượng bị che một phần")]
VIS_VI = {"visible": "nhìn rõ", "partially_occluded": "bị che một phần", "truncated": "bị cắt ở mép ảnh", "new": "mới xuất hiện"}


def unknown_vi(x: str) -> str:
    for k, v in UNKNOWN_VI:
        if x.startswith(k):
            tail = x.split(":", 1)[1].strip() if ":" in x else ""
            return v + (f" ({tail.replace('obj:', '#')})" if tail else "")
    return x


page("Giải thích rủi ro")
intro("Giải thích rủi ro", "Vì sao AI cảnh báo?",
      "Chọn một lần bị cảnh báo. Trang này trả lời ba câu hỏi, mỗi câu từ một nguồn riêng: <b>AI thấy gì</b> trong ảnh, "
      "<b>mô hình dựa vào đâu</b> để chấm điểm, và <b>luật suy luận</b> đọc tình huống thế nào. Mọi chữ ở đây sinh ra từ dữ liệu "
      "đã lưu; không có mô hình ngôn ngữ nào tự viết ra nguyên nhân.",
      [("Chọn chuyến đi", "rồi chọn một lần cảnh báo"), ("Xem khung hình", "khung đỏ = đối tượng gây cảnh báo"),
       ("Đọc 3 lời giải thích", "thấy gì · mô hình · luật"), ("Xem điều AI không biết", "giới hạn của lần cảnh báo này")])
ev, ts = stores()
tid = pick_trip(ts)
if not tid:
    st.stop()
traces = ts.traces(tid)
if not traces:
    st.info("Chuyến đi này không có lần cảnh báo nào nên không có gì để giải thích. Hãy chọn chuyến đi khác.")
    st.stop()
meta = ts.meta(tid)
key = st.selectbox("Chọn lần cảnh báo", list(traces), format_func=lambda k: f"giây {traces[k].timestamp:.1f} · "
                   f"{LEVEL_STYLE.get(traces[k].warning['level'], ('', traces[k].warning['level']))[1]}"
                   f"{' (độ tin cậy thấp)' if traces[k].warning.get('cautious') else ''} · điểm {traces[k].prediction['risk_probability']:.2f}")
tr = traces[key]
w = tr.warning
tl = pd.DataFrame(ts.timeline(tid))
lvl = w["level"]
st.markdown(f'<div class="sd-verdict" style="border-left:5px solid {LEVEL_COLOR.get(lvl, "#64748b")}">'
            f'<div class="h">{LEVEL_STYLE.get(lvl, ("", lvl))[1]} lúc giây {tr.timestamp:.1f}'
            f'{" · độ tin cậy thấp" if w.get("cautious") else ""}</div>'
            f'<div class="b">Điểm nguy cơ {tr.prediction["risk_probability"]:.2f} đã vượt ngưỡng {"cao" if lvl == "HIGH" else "vừa"} '
            f'liên tục 0,3 giây. ' + (f'Luật suy luận nhận ra: <b>{"; ".join(dict.fromkeys(RULE_VI.get(f["rule_id"], f["rule_id"]) for f in tr.findings))}</b>.'
                                       if tr.findings else "Không luật suy luận nào nhận ra tình huống cụ thể; cảnh báo chỉ đến từ điểm của mô hình.")
            + '</div></div>', unsafe_allow_html=True)
st.plotly_chart(risk_chart(tl["t"], tl["p"], 150, mark=tr.timestamp), use_container_width=True)

snap, res = replay_graph(tid, tr.step)
try:
    from safedrive_v4.annotation.store import AnnotationStore
    _ann = AnnotationStore(require_encrypted=False)   # same local store as the Annotation page (owner decision 2026-12-06)
except Exception:  # noqa: BLE001  (no annotations yet)
    _ann = None
V = views(tr, _ann)

st.markdown("### 1 · AI thấy gì trong ảnh")
a, b = st.columns([1.1, 1])
img = frame_at(meta.get("source"), tr.timestamp)
with a:
    if img is not None and snap is not None:
        st.image(draw(img, snap, {f"obj:{i}" for i in tr.track_ids}),
                 caption=f"Khung hình lúc {tr.timestamp:.1f} s · đỏ = đối tượng gây cảnh báo · xanh dương nhạt = vùng phía trước xe mình",
                 use_container_width=True)
    else:
        st.caption("Không còn video gốc để hiển thị khung hình.")
with b:
    ev_ = V["evidence_explanation"]
    if ev_["measured_tracks"]:
        st.dataframe(pd.DataFrame([{"Đối tượng": f"{TYPE_VI.get(m['type'], m['type'])} {m['road_user'].replace('obj:', '#')}",
                                    "Chạm sau ≈ (s)": None if m["image_ttc_s"] is None else round(float(m["image_ttc_s"]), 1),
                                    "Phóng to (/s)": None if m["scale_growth_per_s"] is None else round(float(m["scale_growth_per_s"]), 2),
                                    "Nhận diện chắc (0–1)": None if m["confidence"] is None else round(float(m["confidence"]), 2),
                                    "Hiển thị": VIS_VI.get(m["visibility"], m["visibility"])} for m in ev_["measured_tracks"]]),
                     hide_index=True, use_container_width=True)
        st.caption("**Chạm sau ≈** là ước lượng trên ảnh: đối tượng to lên càng nhanh thì càng sớm chạm (≈ 1 / tốc độ phóng to). "
                   "Không phải khoảng cách đo thật. **Nhận diện chắc** dưới 0,5 nghĩa là AI chưa chắc đó là xe / người.")
    else:
        st.info("Không có xe / người cụ thể nào gắn với cảnh báo này: điểm cao đến từ chuyển động chung của cả khung hình.")
    if ev_["human_evidence_frames"]:
        st.caption(f"Bằng chứng do người gán nhãn (đã phân xử): {len(ev_['human_evidence_frames'])} khung")
        for h in ev_["human_evidence_frames"][:4]:
            pth = _ann.evidence_path(tr.video_id, h["image_sha256"]) if _ann else None
            if pth and pth.exists():
                st.image(str(pth), caption=f"{h['category']} · {h['frame_t']:.1f} s · {h['provenance'].get('adjudication', '')}")

st.markdown("### 2 · Mô hình dựa vào đâu để chấm điểm")
sh = pd.DataFrame(tr.shap)
if len(sh):
    g = sh[sh["level"].str.startswith("group")].copy()
    tot = g["shap_logit"].abs().sum() or 1.0
    for r in g.sort_values("shap_logit", ascending=False).itertuples():
        name, desc = GROUP_VI.get(r.group, (r.group, ""))
        up = r.shap_logit > 0
        pct = 100 * abs(r.shap_logit) / tot
        st.markdown(f'<div class="sd-bar"><div class="lbl"><span><b>{name}</b> · <span style="color:#b4c0da">{desc}</span></span>'
                    f'<b style="color:{"#f87171" if up else "#4ade80"}">{"làm tăng" if up else "làm giảm"} nguy cơ · {pct:.0f} %</b></div>'
                    f'<div class="track"><div class="fill" style="width:{max(pct, 2):.0f}%;background:{"#ef4444" if up else "#22c55e"}"></div>'
                    f'</div></div>', unsafe_allow_html=True)
    st.caption("Mức đóng góp của từng nhóm tín hiệu vào điểm nguy cơ (tính chính xác bằng TreeSHAP trên mô hình v3).")
    with st.expander("Từng đặc trưng (kỹ thuật; thứ hạng không ổn định giữa các thành viên ensemble)"):
        st.dataframe(sh[sh["level"].str.startswith("feature")].drop(columns=["level"]), hide_index=True, use_container_width=True)
else:
    st.write("Không có: " + V["model_explanation"].get("reason", ""))

st.markdown("### 3 · Luật suy luận đọc tình huống thế nào")
st.caption("Đây là một lớp đọc tình huống riêng (đồ thị tri thức). Mô hình chấm điểm v3 **không** dùng các luật này.")
if tr.findings:
    fo = tr.uncertainty.get("finding_opinions", {})
    for f in tr.findings:
        op = fo.get(f"{f['rule_id']}:{f['subjects'][0]}", {})
        subj = ", ".join(s.replace("obj:", "#") for s in f["subjects"])
        verdict("neg" if f.get("kind") == "risk" else "na", f"{RULE_VI.get(f['rule_id'], f['rule_id'])} · đối tượng {subj}",
                f"AI tin chắc {op.get('belief', 0):.2f} · chưa chắc {op.get('uncertainty', 1):.2f}"
                + (f" · đã giảm mức tin vì: {'; '.join(f['exceptions_applied'])}" if f["exceptions_applied"] else "")
                + f'<br><span style="color:#8592b0">{f["explanation"]}</span>')
    with st.expander("Chuỗi suy luận (đồ thị tri thức)"):
        for p in tr.kg_paths:
            st.code(" → ".join(p), language=None)
else:
    st.info("Không có luật nào kích hoạt ở lần cảnh báo này.")

st.markdown("### AI chắc chắn đến đâu, và không biết gì")
u = tr.uncertainty
kgo = u.get("kg_risk_opinion_temporal") or {}
rel = u.get("perception_reliability", {}).get("score", 0)
tiles([(f"{u.get('mutual_info', 0):.3f}", "Mô hình phân vân", "càng gần 0 càng nhất quán", "sys"),
       (f"{rel:.2f}", "Độ tin cậy của hình ảnh", "dưới 0,45 thì cảnh báo bị đánh dấu thận trọng", "warn" if rel < 0.45 else "sys"),
       (f"{kgo.get('belief', 0):.2f} / {kgo.get('uncertainty', 1):.2f}", "Luật: tin chắc / chưa chắc", "bằng chứng nguy cơ theo thời gian", "sys")])
st.markdown("**Những điều hệ thống không xác định được ở lần cảnh báo này:**")
for x in tr.unknowns:
    st.markdown("- " + unknown_vi(x))
st.caption(f"Vết bằng chứng được niêm phong bằng hash: {'đã kiểm chứng, không bị sửa' if tr.verify()['ok'] else 'LỖI: không khớp hash'}.")

if not meta.get("video_id", "").startswith("live") and tr.track_ids:
    with st.expander("Nếu khác đi thì sao? (phản thực tế, dành cho nghiên cứu)"):
        st.caption("Chỉnh quỹ đạo của đối tượng (dừng lại, đi chậm hơn…) rồi tính lại toàn bộ đặc trưng để xem điểm nguy cơ thay đổi ra sao.")
        if st.button("Tính (vài giây)"):
            import safedrive_v4.evaluation.xai_eval as xe
            xe._KIND, xe._MODEL = "a3", None
            from safedrive_v4.config import resolve
            if resolve(f"data/processed/features/clean/{meta.get('video_id')}.npz").exists():
                st.dataframe(pd.DataFrame(xe.counterfactual_suite(meta["video_id"], tr.timestamp, tr.track_ids[:1])), hide_index=True,
                             use_container_width=True)
            else:
                st.info("Phản thực tế cần dữ liệu đặc trưng tính sẵn (chỉ có cho video có sẵn).")
with st.expander("Toàn bộ vết bằng chứng (JSON đã niêm phong)"):
    st.json(tr.__dict__)
