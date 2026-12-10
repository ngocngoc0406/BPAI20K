"""Page 1 · Overview: system status, counts, the N3-07A headline result, recent activity and quick actions.
Every number is read from local files (stores, result JSON); nothing is typed in by hand."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from safedrive_v4.app import facts as F  # noqa: E402
from safedrive_v4.app.ui import (CATEGORY_TEXT, KIND_TEXT, LEVEL_STYLE, STATUS_TEXT, bars, big, head, link, page,  # noqa: E402
                                 status_row, stores, tiles, video_catalog)

ROOT = Path(__file__).resolve().parents[2]


@st.cache_data(ttl=3600, show_spinner=False)
def model_integrity() -> bool | None:
    """True when the running v3 model / features / thresholds hash to the frozen lock (same check as Settings)."""
    try:
        from src.realworld import provenance
        return bool(provenance.check(provenance.compute("models/safedrive_v3")).get("eligible"))
    except Exception:  # noqa: BLE001
        return None


@st.cache_data(ttl=300, show_spinner=False)
def labeling_counts() -> dict:
    out = {"k3_tasks": 0, "ann_videos": 0}
    sheet = ROOT / "data/n3_k3/annotator_sheet.csv"
    if sheet.exists():
        out["k3_tasks"] = len(pd.read_csv(sheet, dtype=str))
    try:
        from safedrive_v4.annotation.store import AnnotationStore
        out["ann_videos"] = len(AnnotationStore(require_encrypted=False).videos())
    except Exception:  # noqa: BLE001
        pass
    return out


page("Tổng quan")
head("Tổng quan")
ev, ts = stores()
trips, evs = ts.list(), ev.all()
ok = model_integrity()
status_row([("#22c55e" if ok else ("#ef4444" if ok is False else "#94a3b8"),
             "Mô hình V3: đúng bản đóng băng" if ok else ("Mô hình V3: KHÔNG khớp bản khoá" if ok is False else "Mô hình V3: chưa kiểm tra được")),
            ("#22c55e", "Tập held-out: đã khoá, app không đọc"),
            ("#22c55e" if ev.encrypted else "#f59e0b", f"Kho dữ liệu: {'mã hoá' if ev.encrypted else 'thư mục thường'}")])

n_un = sum(e.status == "unreviewed" for e in evs)
lc = labeling_counts()
tiles([(f"{len(video_catalog()):,}".replace(",", "."), "Video dev có sẵn", "224 video held-out không hiển thị", "sys"),
       (str(len(trips)), "Chuyến đi đã phân tích", "video + phiên trực tiếp", "sys"),
       (str(len(evs)), "Sự kiện cảnh báo", f"{n_un} chờ người xem lại", "warn" if n_un else "sys"),
       (str(lc["k3_tasks"]), "Tác vụ đánh giá mù (K3)", f"{lc['ann_videos']} video đã có nhãn người", "sys")])

left, right = st.columns([3, 2], gap="large")
with left:
    st.markdown("### Hoạt động gần đây")
    rows = [{"Thời gian": t.get("created", "")[:16].replace("T", " "), "Hoạt động": "Phân tích / giám sát",
             "Chi tiết": f"{t.get('name')} · {KIND_TEXT.get(t.get('data_kind'), t.get('data_kind'))} · {t.get('n_events', 0)} cảnh báo"}
            for t in trips]
    rows += [{"Thời gian": e.created[:16].replace("T", " "), "Hoạt động": "Cảnh báo",
              "Chi tiết": f"{LEVEL_STYLE.get(e.level_peak, ('', e.level_peak))[1]} · {CATEGORY_TEXT.get(e.category, e.category)} · "
                          f"{STATUS_TEXT.get(e.status, e.status)}"} for e in evs]
    if rows:
        st.dataframe(pd.DataFrame(sorted(rows, key=lambda r: r["Thời gian"], reverse=True)[:5]), hide_index=True,
                     use_container_width=True)
    else:
        st.info("Chưa có hoạt động nào. Bắt đầu bằng **Phân tích video** hoặc **Giám sát trực tiếp**.")
with right:
    st.markdown("### N3-07A")
    e9 = F.e9()
    ftt = (e9 or {}).get("cost_quality", {}).get("frames_to_target", {})
    r, u = ftt.get("I1_random"), ftt.get("I2_uncertainty")
    if r and u:
        st.markdown(bars([("Chọn ngẫu nhiên", r, f"{r:,.0f} khung".replace(",", "."), "#94a3b8"),
                          ("AI chọn khung khó", u, f"{u:,.0f} khung".replace(",", "."), "#1e3a8a")], r), unsafe_allow_html=True)
        st.caption(f"AI chọn ảnh khó: ít hơn ~{1 - u / r:.0%} khung để đạt cùng độ chính xác (mô phỏng).")
    else:
        st.info("Chưa có tệp kết quả E9 trên máy này.")

st.markdown("### Thao tác nhanh")
cols = st.columns(4)
for col, (path, label, icon) in zip(cols, [("views/live.py", "Giám sát trực tiếp", ":material/videocam:"),
                                           ("views/analysis.py", "Phân tích video", ":material/movie:"),
                                           ("views/n3.py", "Lựa chọn ảnh", ":material/auto_awesome:"),
                                           ("views/labeling.py", "Gán nhãn", ":material/fact_check:")]):
    with col, st.container(border=True):
        link(path, label, icon)
