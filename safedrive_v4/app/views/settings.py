"""Settings (bottom of the sidebar): application configuration (read-only), architecture, model information and integrity,
resources and latency, error diagnostics. Nothing here changes the model, thresholds or research protocol."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from safedrive_v4.app import facts as F  # noqa: E402
from safedrive_v4.app.ui import LEVEL_COLOR, LEVEL_STYLE, head, page, pipeline, stores, tabbar, tiles, verdict  # noqa: E402
from safedrive_v4.config import resolve  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
LOG = ROOT / "experiments/v4/log_app.txt"

page("Cài đặt hệ thống")
head("Cài đặt hệ thống")
ev, ts = stores()
tab = tabbar(["Cấu hình", "Kiến trúc", "Mô hình & toàn vẹn", "Tài nguyên & độ trễ", "Chẩn đoán lỗi"], "set")

# ============================================================== configuration
if tab == "Cấu hình":
    p = pipeline()
    rows = [("Địa chỉ ứng dụng", "http://localhost:8502 (chỉ máy này)"),
            ("Dung lượng tải lên tối đa", f"{st.get_option('server.maxUploadSize')} MB"),
            ("Kho sự kiện & chuyến đi", f"{ev.root} ({'mã hoá' if ev.encrypted else 'thư mục thường, không mã hoá'})"),
            ("Clip camera trực tiếp", "được lưu" if ev.camera_clips_allowed else "không lưu (cần ổ mã hoá)"),
            ("Mô hình đang chạy", str(p.model.meta.get("version"))),
            ("Ngưỡng cảnh báo vừa / cao", f"{p.policy.mod:.3f} / {p.policy.high:.3f} (khoá, từ dev OOF @20 / @10 FA/h)"),
            ("Nhịp phân tích", "10 lần mỗi giây (0,1 s), cửa sổ 1 s"),
            ("Tập held-out", "224 video, bị chặn trong mọi trang của app")]
    st.dataframe(pd.DataFrame(rows, columns=["Mục", "Giá trị"]), hide_index=True, use_container_width=True)
    if st.button("Xoá bộ nhớ đệm giao diện", icon=":material/refresh:"):
        st.cache_data.clear()
        st.success("Đã xoá bộ nhớ đệm dữ liệu hiển thị. Mô hình và dữ liệu đã lưu không bị ảnh hưởng.")

# ============================================================== architecture
elif tab == "Kiến trúc":
    st.graphviz_chart("""
digraph G { rankdir=LR; bgcolor="transparent"; nodesep=0.35; ranksep=0.45;
 node [shape=box style="rounded,filled" fillcolor="#ffffff" color="#1e3a8a" fontcolor="#0f172a" fontname="Helvetica" fontsize=12 margin="0.18,0.1"];
 edge [color="#64748b" arrowsize=0.7];
 V [label="Camera / video\\n10 Hz"]; P [label="Nhận thức\\nYOLO + ByteTrack"]; X [label="Đặc trưng\\nchuyển động · khác biệt khung"];
 M [label="Mô hình rủi ro V3\\nLightGBM ×5 (đóng băng)" color="#16a34a" penwidth=2]; G [label="Đồ thị cảnh\\nvật thể · quan hệ"];
 R [label="Suy luận bất định\\n+ Knowledge Graph"]; W [label="5 mức cảnh báo"]; E [label="Sự kiện & báo cáo"];
 V->P->X->M->W; P->G->R->W; W->E;
 subgraph cluster_n3 { label="N3-07A · dữ liệu"; fontcolor="#4338ca"; color="#6366f1"; style="rounded,dashed";
   S [label="Chọn khung\\ntheo bất định" color="#4338ca"]; A [label="Gán nhãn mù\\n& kiểm duyệt" color="#4338ca"]; }
 E->S [style=dashed color="#6366f1"]; S->A [color="#6366f1"]; A->M [style=dashed color="#6366f1" label=" (chỉ khi chứng minh cải thiện)" fontsize=10];
}""", use_container_width=True)
    st.dataframe(pd.DataFrame([
        {"Lớp": "Nhận thức", "Thành phần": "YOLO + ByteTrack, bù chuyển động camera", "Mã nguồn": "src/perception, src/preprocessing"},
        {"Lớp": "Dự báo rủi ro", "Thành phần": "V3: LightGBM ×5, hiệu chỉnh Platt, cửa sổ 1 s", "Mã nguồn": "src/prediction, safedrive_v4/pipeline.py"},
        {"Lớp": "Hiểu cảnh", "Thành phần": "Đồ thị cảnh sg-1.0, đồ thị tri thức kg-1.0", "Mã nguồn": "safedrive_v4/scene_graph, knowledge_graph"},
        {"Lớp": "Bất định & cảnh báo", "Thành phần": "Suy luận niềm tin / bất định, 5 mức", "Mã nguồn": "safedrive_v4/reasoning, warning, uncertainty"},
        {"Lớp": "Giải thích", "Thành phần": "TreeSHAP, luật, chuỗi suy luận, vết bằng chứng có hash", "Mã nguồn": "safedrive_v4/explainability"},
        {"Lớp": "Sự kiện & báo cáo", "Thành phần": "Bộ nhớ sự kiện, báo cáo PDF / JSON", "Mã nguồn": "safedrive_v4/event_memory"},
        {"Lớp": "Dữ liệu N3-07A", "Thành phần": "Chọn khung, gói ảnh mù, phiếu K3, phân xử", "Mã nguồn": "safedrive_v4/n3_07a, n3_ext, annotation"},
    ]), hide_index=True, use_container_width=True)

# ============================================================== model & integrity
elif tab == "Mô hình & toàn vẹn":
    from src.realworld import provenance
    p = pipeline()
    with st.spinner("Đang tính hash mô hình…"):
        c = provenance.compute("models/safedrive_v3")
        chk = provenance.check(c)
    if chk.get("eligible"):
        verdict("ok", "Mô hình V3 đúng bản đóng băng", "Hash của mô hình, cấu hình đặc trưng và ngưỡng cảnh báo khớp bản đã khoá.")
    else:
        verdict("neg", "KHÔNG khớp bản đóng băng", "Mô hình, đặc trưng hoặc ngưỡng đã khác bản khoá; kết quả đánh giá không còn áp dụng.")
    st.json({"bộ dự đoán": p.model.meta.get("version"), "model_sha256": c["model_sha256"][:16],
             "feature_sha256": c["feature_config_sha256"][:16], "threshold_sha256": c["threshold_config_sha256"][:16],
             "N3-07A protocol lock": (F.lock_sha() or "không có")[:16]}, expanded=False)
    h = F.heldout_v3()
    if h:
        s10, s20 = h["streaming"]["@10FA"], h["streaming"]["@20FA"]
        st.markdown("### Hiệu năng trên tập held-out (224 video, đo một lần)")
        tiles([(f"{h['window']['roc_auc']:.0%}", "ROC-AUC", "phân biệt nguy hiểm / bình thường", "sys"),
               (f"{s10['recall']:.0%}", "Bắt được sự kiện (mức cao)", f"{s10['fa_per_hour']:.1f} báo động giả / giờ", "warn"),
               (f"{s20['recall']:.0%}", "Bắt được sự kiện (mức vừa)", f"{s20['fa_per_hour']:.1f} báo động giả / giờ", "warn"),
               (f"{s10['edr@2s']:.1%}", "Báo trước ≥ 2 s", "ở mức cao", "warn")])
    ab = resolve("experiments/v4/latest_ablation.json")
    if ab.exists():
        with st.expander("Bảng các cấu hình (ablation)"):
            H = json.loads(ab.read_text(encoding="utf-8")).get("heldout", {})
            st.dataframe(pd.DataFrame([{"cấu hình": k, "mAP": round(x["window"]["mAP"], 3), "ROC-AUC": round(x["window"]["roc_auc"], 3),
                                        "ECE": round(x["window"]["ece"], 3),
                                        **{f"recall{b}": f"{x['streaming'][b]['recall']:.3f} ({x['streaming'][b]['fa_per_hour']:.1f} FA/h)"
                                           for b in x["streaming"]}} for k, x in H.items()]), hide_index=True, use_container_width=True)
    st.markdown("### Vết bằng chứng của các chuyến đi")
    if st.button("Kiểm tra hash toàn bộ vết bằng chứng", icon=":material/verified:"):
        bad, n = [], 0
        with st.spinner("Đang kiểm tra…"):
            for t in ts.list():
                for k, tr in ts.traces(t["trip_id"]).items():
                    n += 1
                    if not tr.verify()["ok"]:
                        bad.append((t["trip_id"], k))
        (st.error(f"{len(bad)}/{n} vết không khớp hash: {bad[:10]}") if bad else st.success(f"Cả {n} vết bằng chứng khớp hash."))

# ============================================================== resources & latency
elif tab == "Tài nguyên & độ trễ":
    import psutil
    proc = psutil.Process()
    gpu_name, vram = "không có (chạy bằng CPU)", ""
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            vram = f"{torch.cuda.memory_allocated() / 1e9:.1f} / {torch.cuda.get_device_properties(0).total_memory / 1e9:.0f} GB"
    except Exception:  # noqa: BLE001
        pass
    cpu, ram = psutil.cpu_percent(interval=0.2), psutil.virtual_memory().percent
    tiles([(f"{cpu:.0f} %", "CPU", "", "warn" if cpu > 85 else "sys"),
           (f"{ram:.0f} %", "RAM hệ thống", f"app dùng {round(proc.memory_info().rss / 1e6)} MB", "warn" if ram > 85 else "sys"),
           ("GPU" if vram else "CPU", gpu_name, vram, "sys")])
    rows = [{"chuyến đi": t["trip_id"], "khâu": k, "mean_ms": round(v.get("mean_ms", 0), 2)}
            for t in ts.list()[:10] for k, v in (t.get("latency") or {}).items()]
    if rows:
        df = pd.DataFrame(rows)
        tot = df[df["khâu"] == "total"]["mean_ms"] if (df["khâu"] == "total").any() else df.groupby("chuyến đi")["mean_ms"].sum()
        st.markdown(f"Suy luận sau nhận diện (đồ thị, luật, cảnh báo): trung bình **{tot.mean():.2f} ms** mỗi bước, trong ngân sách 100 ms.")
        st.dataframe(df.pivot_table(index="chuyến đi", columns="khâu", values="mean_ms"), use_container_width=True)
    else:
        st.info("Chưa có chuyến đi nào để đo độ trễ.")
    agg: dict = {}
    for t in ts.list():
        for k, v in (t.get("levels") or {}).items():
            agg[k] = agg.get(k, 0) + v
    if agg:
        tot = sum(agg.values())
        order = [k for k in LEVEL_STYLE if agg.get(k)]
        st.markdown("**Tỷ lệ thời gian theo mức (mọi chuyến đi đã lưu)**")
        st.markdown('<div style="display:flex;height:24px;border-radius:8px;overflow:hidden;border:1px solid #d6dde8">'
                    + "".join(f'<div style="width:{100 * agg[k] / tot:.2f}%;background:{LEVEL_COLOR[k]}"></div>' for k in order) + "</div>",
                    unsafe_allow_html=True)
        st.markdown(" &nbsp; ".join(f'<span style="color:{LEVEL_COLOR[k]}">●</span> {LEVEL_STYLE[k][1]} <b>{100 * agg[k] / tot:.1f} %</b>'
                                    for k in order), unsafe_allow_html=True)

# ============================================================== diagnostics
else:
    if not LOG.exists():
        st.info("Chưa có tệp nhật ký ứng dụng (experiments/v4/log_app.txt).")
    else:
        lines = LOG.read_text(encoding="utf-8", errors="replace").splitlines()
        errs = [i for i, x in enumerate(lines) if any(k in x for k in ("Traceback", "Error", "Exception"))]
        tiles([(str(len(lines)), "Dòng nhật ký", "phiên chạy hiện tại", "sys"),
               (str(len(errs)), "Dòng có lỗi", "Traceback / Error / Exception", "warn" if errs else "sys")])
        only = st.toggle("Chỉ hiện đoạn có lỗi", value=bool(errs))
        show = "\n".join("\n".join(lines[max(0, i - 2): i + 8]) for i in errs[-5:]) if only and errs else "\n".join(lines[-60:])
        st.code(show or "(trống)", language=None)
    st.caption("Lỗi của phiên giám sát trực tiếp hiện ngay trên trang Giám sát trực tiếp (mục Chi tiết lỗi).")
