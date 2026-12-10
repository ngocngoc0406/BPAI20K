from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd  # noqa: E402
import psutil  # noqa: E402
import streamlit as st  # noqa: E402

from safedrive_v4.app.ui import LEVEL_COLOR, LEVEL_STYLE, intro, page, pipeline, stores, tiles, verdict  # noqa: E402
from safedrive_v4.config import resolve  # noqa: E402

page("Chẩn đoán mô hình & hệ thống")
intro("Chẩn đoán", "Hệ thống có đang chạy đúng không?",
      "Ba câu hỏi: (1) mô hình đang chạy có đúng là bản đã khoá, không bị sửa? (2) mô hình đó tốt đến đâu trên bộ chấm điểm cuối? "
      "(3) máy có đủ sức chạy không?")
ev, ts = stores()
p = pipeline()
from src.realworld import provenance  # noqa: E402

st.markdown("### 1 · Mô hình có đúng bản đã khoá?")
c = provenance.compute("models/safedrive_v3")
chk = provenance.check(c)
if chk.get("eligible"):
    verdict("ok", "Đúng bản v3 đã đóng băng",
            "Mã băm (hash) của mô hình, cấu hình đặc trưng và ngưỡng cảnh báo khớp với bản đã khoá. Không ai sửa mô hình sau khi đánh giá.")
else:
    verdict("neg", "KHÔNG khớp bản đóng băng", "Mô hình, đặc trưng hoặc ngưỡng đã thay đổi so với bản đã khoá. Kết quả đánh giá bên dưới "
            "không còn áp dụng cho mô hình đang chạy.")
thr = p.model.meta.get("thresholds_from_dev_oof") or {}
with st.expander("Chi tiết (hash, ngưỡng cảnh báo)"):
    st.json({"bộ dự đoán": p.model.meta.get("version"), "nguồn": p.model.meta.get("source"),
             "model_sha256": c["model_sha256"][:16], "feature_sha256": c["feature_config_sha256"][:16],
             "threshold_sha256": c["threshold_config_sha256"][:16], "trùng bản đóng băng": chk.get("eligible"),
             "ngưỡng cảnh báo (dev OOF)": thr,
             "lược đồ v4": {"đồ thị cảnh": "sg-1.0", "đồ thị tri thức": "kg-1.0", "đặc trưng": "v4feat-1.0"}})

st.markdown("### 2 · Mô hình tốt đến đâu?")
ab = resolve("experiments/v4/latest_ablation.json")
if ab.exists():
    r = json.loads(ab.read_text(encoding="utf-8"))
    H = r.get("heldout", {})
    base = next((v for k, v in H.items() if k.startswith("A0")), None)
    if base:
        s10, s20 = base["streaming"]["@10FA"], base["streaming"]["@20FA"]
        st.caption(f"Đo trên {s10['n_pos']} video có va chạm / suýt va chạm và {s10['neg_hours']:.1f} giờ lái bình thường, "
                   "được giữ riêng để chấm điểm cuối (mô hình chưa từng thấy).")
        tiles([(f"{100 * base['window']['roc_auc']:.0f} %", "Phân biệt nguy hiểm / bình thường",
                "ROC-AUC: chọn ngẫu nhiên một cặp, mô hình xếp đúng bao nhiêu %", "sys"),
               (f"{100 * s10['recall']:.0f} %", "Bắt được sự kiện (mức cao)", f"kèm {s10['fa_per_hour']:.1f} báo động giả mỗi giờ", "warn"),
               (f"{100 * s20['recall']:.0f} %", "Bắt được sự kiện (mức vừa)", f"kèm {s20['fa_per_hour']:.1f} báo động giả mỗi giờ", "warn"),
               (f"{100 * s10['edr@2s']:.1f} %", "Báo trước ≥ 2 giây", "ở mức cao", "warn")])
        st.caption("Nói đơn giản: mô hình phân biệt khá tốt khi nhìn cả đoạn, nhưng khi phải cảnh báo đúng lúc với ít báo động giả "
                   "thì chỉ bắt được một phần nhỏ, và rất hiếm khi báo đủ sớm.")
    with st.expander("Bảng đầy đủ các cấu hình (ablation)"):
        st.dataframe(pd.DataFrame([{"cấu hình": k, "mAP": round(h["window"]["mAP"], 3), "ROC-AUC": round(h["window"]["roc_auc"], 3),
                                    "ECE": round(h["window"]["ece"], 3),
                                    **{f"recall{b}": f"{h['streaming'][b]['recall']:.3f} ({h['streaming'][b]['fa_per_hour']:.1f} FA/h)"
                                       for b in h["streaming"]}} for k, h in H.items()]),
                     hide_index=True, use_container_width=True)
        hy = resolve("experiments/v4/latest_hypotheses.json")
        if hy.exists():
            h = json.loads(hy.read_text(encoding="utf-8"))
            st.write({k: h[k]["verdict"] for k in ("H2", "H4") if k in h})
        st.caption("Bảng đầy đủ: docs/SAFEDRIVE_V4_EXPERIMENT_PLAN.md")

st.markdown("### 3 · Máy có đủ sức không?")
proc = psutil.Process()
gpu_name, vram = "không có (chạy bằng CPU)", ""
try:
    import torch
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram = f"{torch.cuda.memory_allocated() / 1e9:.1f} / {torch.cuda.get_device_properties(0).total_memory / 1e9:.0f} GB đang dùng"
except Exception:  # noqa: BLE001
    pass
cpu, ram = psutil.cpu_percent(interval=0.2), psutil.virtual_memory().percent
tiles([(f"{cpu:.0f} %", "CPU đang dùng", "", "warn" if cpu > 85 else "sys"),
       (f"{ram:.0f} %", "RAM hệ thống đang dùng", f"app dùng {round(proc.memory_info().rss / 1e6)} MB", "warn" if ram > 85 else "sys"),
       ("GPU" if vram else "CPU", gpu_name, vram, "sys")])
st.caption(f"Kho sự kiện: `{ev.root}` · mã hoá: {'có' if ev.encrypted else 'không'}")
rows = []
for t in ts.list()[:10]:
    for k, v in (t.get("latency") or {}).items():
        rows.append({"chuyến đi": t["trip_id"], "khâu": k, "mean_ms": round(v.get("mean_ms", 0), 2)})
if rows:
    df = pd.DataFrame(rows)
    tot = df[df["khâu"] == "total"]["mean_ms"] if (df["khâu"] == "total").any() else df.groupby("chuyến đi")["mean_ms"].sum()
    st.markdown(f"Phần suy luận sau nhận diện (đồ thị, luật, cảnh báo) mất trung bình **{tot.mean():.2f} ms** mỗi bước, "
                f"trong ngân sách 100 ms của nhịp 10 lần/giây.")
    with st.expander("Độ trễ từng khâu (ms mỗi bước, 10 chuyến đi gần nhất)"):
        st.dataframe(df.pivot_table(index="chuyến đi", columns="khâu", values="mean_ms"), use_container_width=True)

agg: dict = {}
for t in ts.list():
    for k, v in (t.get("levels") or {}).items():
        agg[k] = agg.get(k, 0) + v
if agg:
    st.markdown("### Tỷ lệ thời gian theo mức (mọi chuyến đi đã lưu)")
    tot = sum(agg.values())
    order = [k for k in LEVEL_STYLE if agg.get(k)]
    st.markdown('<div style="display:flex;height:30px;border-radius:8px;overflow:hidden;border:1px solid #24304d">'
                + "".join(f'<div style="width:{100 * agg[k] / tot:.2f}%;background:{LEVEL_COLOR[k]}"></div>' for k in order) + "</div>",
                unsafe_allow_html=True)
    st.markdown(" &nbsp; ".join(f'<span style="color:{LEVEL_COLOR[k]}">●</span> {LEVEL_STYLE[k][1]} <b>{100 * agg[k] / tot:.1f} %</b>'
                                for k in order), unsafe_allow_html=True)
