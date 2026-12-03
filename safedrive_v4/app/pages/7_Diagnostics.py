from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd  # noqa: E402
import psutil  # noqa: E402
import streamlit as st  # noqa: E402

from safedrive_v4.app.ui import LEVEL_STYLE, header, page, pipeline, stores  # noqa: E402
from safedrive_v4.config import resolve  # noqa: E402

page("Chẩn đoán mô hình & hệ thống", "🩺")
header("🩺 Chẩn đoán mô hình & hệ thống", "Nguồn gốc mô hình, kết quả đánh giá, độ trễ và tài nguyên máy.")
ev, ts = stores()
p = pipeline()
st.subheader("Nguồn gốc mô hình")
from src.realworld import provenance  # noqa: E402

c = provenance.compute("models/safedrive_v3")
chk = provenance.check(c)
m1, m2, m3 = st.columns(3)
m1.metric("Bộ dự đoán", str(p.model.meta.get("version")))
m2.metric("Trùng bản đóng băng", "✅ Có" if chk.get("eligible") else "❌ Không")
m3.metric("Lược đồ đồ thị cảnh / tri thức", "sg-1.0 / kg-1.0")
with st.expander("Chi tiết (hash, ngưỡng cảnh báo)"):
    st.json({"bộ dự đoán": p.model.meta.get("version"), "nguồn": p.model.meta.get("source"),
             "model_sha256": c["model_sha256"][:16], "feature_sha256": c["feature_config_sha256"][:16],
             "threshold_sha256": c["threshold_config_sha256"][:16], "trùng bản đóng băng": chk.get("eligible"),
             "ngưỡng cảnh báo (dev OOF)": p.model.meta.get("thresholds_from_dev_oof"),
             "lược đồ v4": {"đồ thị cảnh": "sg-1.0", "đồ thị tri thức": "kg-1.0", "đặc trưng": "v4feat-1.0"}})
st.subheader("Kết quả đánh giá (Nexar held-out, 224 video)")
ab = resolve("experiments/v4/latest_ablation.json")
if ab.exists():
    r = json.loads(ab.read_text(encoding="utf-8"))
    st.dataframe(pd.DataFrame([{"cấu hình": k, "mAP": round(h["window"]["mAP"], 3), "ROC-AUC": round(h["window"]["roc_auc"], 3),
                                "ECE": round(h["window"]["ece"], 3),
                                **{f"recall@{b}": f"{h['streaming'][b]['recall']:.3f} ({h['streaming'][b]['fa_per_hour']:.1f} báo động giả/giờ)"
                                   for b in h["streaming"]}} for k, h in r.get("heldout", {}).items()]),
                 hide_index=True, use_container_width=True)
hy = resolve("experiments/v4/latest_hypotheses.json")
if hy.exists():
    h = json.loads(hy.read_text(encoding="utf-8"))
    st.write({k: h[k]["verdict"] for k in ("H2", "H4") if k in h})
st.caption("Bảng đầy đủ: docs/SAFEDRIVE_V4_EXPERIMENT_PLAN.md")
st.subheader("Độ trễ (các chuyến đi gần nhất, ms mỗi bước 10 Hz, không tính phần nhận thức)")
rows = []
for t in ts.list()[:10]:
    for k, v in (t.get("latency") or {}).items():
        rows.append({"chuyến đi": t["trip_id"], "khâu": k, "mean_ms": round(v.get("mean_ms", 0), 2)})
if rows:
    st.dataframe(pd.DataFrame(rows).pivot_table(index="chuyến đi", columns="khâu", values="mean_ms"), use_container_width=True)
st.subheader("Tài nguyên")
proc = psutil.Process()
gpu = {}
try:
    import torch
    if torch.cuda.is_available():
        gpu = {"gpu": torch.cuda.get_device_name(0), "vram_dang_dung_mb": round(torch.cuda.memory_allocated() / 1e6, 1),
               "vram_tong_mb": round(torch.cuda.get_device_properties(0).total_memory / 1e6)}
except Exception:  # noqa: BLE001
    pass
r1, r2, r3 = st.columns(3)
r1.metric("CPU", f"{psutil.cpu_percent(interval=0.2):.0f} %")
r2.metric("RAM của app", f"{round(proc.memory_info().rss / 1e6)} MB")
r3.metric("RAM hệ thống đang dùng", f"{psutil.virtual_memory().percent:.0f} %")
st.json({**gpu, "kho sự kiện": str(ev.root), "kho sự kiện được mã hoá": ev.encrypted})
st.subheader("Tỷ lệ thời gian theo mức (trên các chuyến đi đã lưu)")
agg: dict = {}
for t in ts.list():
    for k, v in (t.get("levels") or {}).items():
        agg[k] = agg.get(k, 0) + v
if agg:
    tot = sum(agg.values())
    cols = st.columns(len(agg))
    for col, (k, v) in zip(cols, agg.items()):
        col.metric(f"{LEVEL_STYLE.get(k, ('', k))[0]} {LEVEL_STYLE.get(k, ('', k))[1]}", f"{100 * v / tot:.1f} %")
