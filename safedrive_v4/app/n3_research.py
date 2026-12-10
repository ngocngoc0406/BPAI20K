"""N3-07A showcase: research question, locked protocol, E9 + E10 results, what it means for labelling, limits.
All numbers are read from experiments/v4/e9_main/analysis.json and experiments/v4/e10_main/analysis.json."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from safedrive_v4.app import facts as F  # noqa: E402
from safedrive_v4.app.ui import hero, kpis, link, page, steps, verdict  # noqa: E402

page("N3-07A · Chọn dữ liệu khó")
e9, e10 = F.e9(), F.e10()

hero("Đề tài N3-07A",
     "Chọn đúng khung hình để gán nhãn",
     "Với cùng ngân sách gán nhãn, chọn khung hình theo độ bất định hoặc điểm rủi ro của mô hình có giúp mô hình dự báo va chạm học "
     "tốt hơn chọn ngẫu nhiên không? N3-07A trả lời bằng hai thí nghiệm đăng ký trước trên Nexar dev: E9 (thí nghiệm chính, 6 chiến "
     "lược) và E10 (thí nghiệm xác nhận, khoá mã v7).",
     ["Protocol khoá trước", "4 fold × 10 seed", "Bootstrap 2 tầng + Holm", "Held-out không nạp", "Kết quả âm được giữ"])

if not (e9 and e10):
    st.warning("Thiếu tệp kết quả E9/E10 trong experiments/v4/. Trang này chỉ hiển thị số đọc từ tệp, nên không có gì để hiển thị.")
    st.stop()

# ---- headline numbers -------------------------------------------------------------------------------------------------
p2, p1 = e10["primary"]["P2"], e10["primary"]["P1"]
q1 = e9["primary"]["Q1"]["auc"]
ftt = e9.get("cost_quality", {}).get("frames_to_target", {})
rnd, unc = ftt.get("I1_random"), ftt.get("I2_uncertainty")
saving = (1 - unc / rnd) if rnd and unc else None
st.markdown(kpis([
    (F.fmt_ci(p2["estimate"], p2["ci95"]).split(" ")[0], "E10 · AUC-mAP: bất định − ngẫu nhiên",
     f"CI95 [{F.num(p2['ci95'][0])}; {F.num(p2['ci95'][1])}] · {F.DECISION_VI.get(p2['decision'], p2['decision'])}", "good"),
    (F.fmt_ci(q1["estimate"], q1["ci95"]).split(" ")[0], "E9 · AUC-mAP: bất định − ngẫu nhiên",
     f"CI95 [{F.num(q1['ci95'][0])}; {F.num(q1['ci95'][1])}] · {F.DECISION_VI.get(e9['decisions']['Q1'], '')}", "good"),
    (f"{unc:,.0f} / {rnd:,.0f}".replace(",", ".") if saving else "—", "Khung cần gán để đạt mAP cuối của ngẫu nhiên",
     f"bất định / ngẫu nhiên (E9) · ít hơn ~{saving:.0%}" if saving else "", "good"),
    (F.fmt_ci(p1["estimate"], p1["ci95"], 4).split(" ")[0], "E10 · bất định − Top-p̄",
     f"CI95 [{F.num(p1['ci95'][0], 4)}; {F.num(p1['ci95'][1], 4)}] · {F.DECISION_VI.get(p1['decision'], p1['decision'])}", "neutral"),
]), unsafe_allow_html=True)
st.caption("AUC-mAP = diện tích dưới đường mAP theo log₂(ngân sách) từ 100 đến 3.200 khung, chuẩn hoá. mAP = trung bình AP ở 3 mốc "
           "dự báo 0,5 / 1,0 / 1,5 s (giao thức Nexar). Mô phỏng: \"người gán nhãn\" là nhãn Nexar có sẵn (oracle).")

# ---- conclusions --------------------------------------------------------------------------------------------------------
st.subheader("Kết luận")
c1, c2, c3 = st.columns(3)
with c1:
    verdict("ok", "Chọn có định hướng tốt hơn ngẫu nhiên",
            f"Cả E9 và E10 đều ủng hộ, bền qua mọi fold. Ở 3.200 khung, nhánh bất định có khoảng "
            f"{e10['descriptive']['uh']['per_budget']['3200']['train_positives']['mean']:.0f} khung nguy hiểm trong tập huấn luyện, "
            f"so với {e10['descriptive']['random']['per_budget']['3200']['train_positives']['mean']:.0f} của ngẫu nhiên.")
with c2:
    verdict("na", "Bất định không hơn Top-p̄",
            "E10 không thấy khác biệt dù hai tập khung đã tách nhau đủ (Jaccard "
            f"{F.num(e10['overlap']['J'], 2)}). Đây là \"không có bằng chứng\", không phải \"tương đương\".")
with c3:
    verdict("ok", "Hệ quả cho quy trình gán nhãn",
            "Dùng chọn có định hướng thay vì ngẫu nhiên. Giữa hai cách, Top-p̄ đơn giản hơn và đủ tốt. Studio chọn mẫu đã cài cả hai.")

# ---- learning curves ----------------------------------------------------------------------------------------------------
st.subheader("Đường học theo ngân sách gán nhãn")
COLORS = {"Ngẫu nhiên": "#94a3b8", "Bất định (U-H)": "#a855f7", "Top-p̄ (điểm rủi ro cao nhất)": "#38bdf8",
          "Đa dạng (k-center)": "#22c55e", "Cân bằng lớp": "#f59e0b", "Bất định + đa dạng": "#ec4899",
          "Bất định + đa dạng + hiếm": "#14b8a6"}


def curve_fig(curves: dict[str, dict[int, float]]):
    fig = go.Figure()
    for name, c in curves.items():
        xs = sorted(c)
        fig.add_trace(go.Scatter(x=xs, y=[c[x] for x in xs], mode="lines+markers", name=name,
                                 line=dict(width=3 if name in ("Ngẫu nhiên", "Bất định (U-H)") else 2,
                                           color=COLORS.get(name), dash="dot" if name == "Ngẫu nhiên" else "solid")))
    fig.update_xaxes(type="log", tickvals=[100, 200, 400, 800, 1600, 3200], title="Số khung đã gán nhãn")
    fig.update_yaxes(title="mAP (trung bình 3 mốc)")
    fig.update_layout(height=400, margin=dict(l=10, r=10, t=10, b=10), template="plotly_dark",
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(18,26,46,.6)",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    return fig


t1, t2 = st.tabs(["E10 · xác nhận (3 nhánh)", "E9 · thí nghiệm chính (6 chiến lược)"])
with t1:
    st.plotly_chart(curve_fig(F.e10_curves()), use_container_width=True)
    st.caption(f"{e10['units_valid']} đơn vị hợp lệ (4 fold × 10 seed, 1 đơn vị NA theo quy tắc đã đăng ký). Hai nhánh có định hướng "
               "trùng nhau ở ngân sách nhỏ và chỉ tách ra từ khoảng 800 khung.")
with t2:
    st.plotly_chart(curve_fig(F.e9_curves()), use_container_width=True)
    st.caption("40 đơn vị. Lợi thế của bất định lớn nhất ở 400–800 khung và thu hẹp ở ngân sách lớn.")

# ---- comparison tables --------------------------------------------------------------------------------------------------
st.subheader("Các so sánh đã đăng ký")
rows = []
NAMES10 = {"P1": "Bất định − Top-p̄", "P2": "Bất định − ngẫu nhiên", "S1": "Top-p̄ − ngẫu nhiên",
           "F1": "Bất định − Top-p̄", "F2": "Bất định − ngẫu nhiên", "F3": "Top-p̄ − ngẫu nhiên"}
for fam, d in (("chính", e10["primary"]), ("phụ", e10["secondary"])):
    for k, r in d.items():
        rows.append({"Thí nghiệm": "E10", "Mã": k, "Họ": fam, "So sánh": NAMES10.get(k, k),
                     "Chỉ số": "mAP cuối (3.200)" if r.get("metric") == "final" else "AUC-mAP",
                     "Δ [CI95]": F.fmt_ci(r["estimate"], r["ci95"], 4), "p Holm": F.pval(r.get("p_holm")),
                     "Quyết định": F.DECISION_VI.get(r.get("decision"), r.get("decision"))})
NAMES9 = {"Q1": "Bất định − ngẫu nhiên", "Q2": "Bất định + đa dạng + hiếm − ngẫu nhiên"}
for k, r in e9["primary"].items():
    a = r["auc"]
    rows.append({"Thí nghiệm": "E9", "Mã": k, "Họ": "chính", "So sánh": NAMES9.get(k, k), "Chỉ số": "AUC-mAP",
                 "Δ [CI95]": F.fmt_ci(a["estimate"], a["ci95"], 4), "p Holm": F.pval(a.get("p_holm", a.get("p"))),
                 "Quyết định": F.DECISION_VI.get(e9["decisions"].get(k), e9["decisions"].get(k))})
st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
st.caption("E10: bootstrap 2 tầng 10.000 lần; quy tắc: được ủng hộ khi p Holm < 0,05 và cận dưới CI > 0; có hại khi cận trên < 0; còn "
           "lại là không có bằng chứng. E9: bootstrap 2 tầng 2.000 lần (bootstrap phụ theo seed đã chạy lại 10.000 lần, xem báo cáo E9).")

# ---- protocol ----------------------------------------------------------------------------------------------------------
st.subheader("Quy trình nghiên cứu")
left, right = st.columns([3, 2])
with left:
    sha = F.lock_sha()
    steps([
        ("Khoảng trống nghiên cứu", "Học chủ động đã có nhiều cho phân loại ảnh và phát hiện vật thể, nhưng chưa thấy nghiên cứu có hệ "
                                    "thống cho dự báo va chạm từ dashcam, nơi nhãn cửa sổ suy ra từ mốc thời gian sự kiện."),
        ("Khoá protocol trước khi chạy", f"Nhãn, lấy mẫu, chiến lược, thống kê và quy tắc quyết định được khoá"
                                         f"{f' (lock {sha[:12]}…)' if sha else ''}. Mọi sửa đổi được ghi thành amendment riêng."),
        ("Giai đoạn 0 (chỉ fold 0)", "Chọn chỉ số bất định U-H theo quy tắc đã khoá; fold 0 không dùng cho kết quả."),
        ("E9 · thí nghiệm chính", "6 chiến lược × 40 đơn vị, ngân sách 100 → 3.200 khung. Hash mã lúc kết thúc trùng lúc bắt đầu."),
        ("E10 · thí nghiệm xác nhận", "Khoá mã v7, tệp uỷ quyền do chủ dự án tạo, nhật ký nối chuỗi hash, kiểm tra độ trùng trước khi "
                                      "xem hiệu ứng."),
        ("Đưa vào vận hành", "Studio chọn mẫu (điều phối viên) và Phiếu đánh giá mù (người gán nhãn không thấy điểm mô hình)."),
    ])
with right:
    st.markdown("**Giới hạn cần nói rõ**")
    st.markdown("""
- Mô phỏng: nhãn Nexar dev đóng vai người gán nhãn; **chưa** đo chi phí hay sai số của người thật.
- Kết quả không nói gì về an toàn lái xe thực tế.
- Đơn vị là khung (2 Hz) trên video; "ảnh" trong đề bài được hiểu là khung hình.
- K3 (đánh giá độ khó bởi người) cần **2 người gán độc lập**, đang chờ.
- Nhánh gán nhãn chỉ bằng máy (N3-07A-AI) tách riêng; nhãn máy **không** được coi là nhãn người.
""")
    st.markdown("**Tài liệu**")
    st.caption("docs/SAFEDRIVE_V4_N3_07A_PROTOCOL_LOCK.md · docs/SAFEDRIVE_V4_N3_07A_E9_MAIN_RESULTS.md · "
               "docs/SAFEDRIVE_V4_E10_RESULTS.md · docs/SAFEDRIVE_V4_N3_07A_RESEARCH_GAP.md · docs/N3_07A_AI_ONLY_PROTOCOL.md")

st.subheader("Dùng N3-07A")
a, b = st.columns(2)
with a:
    link("pages/9_N3_Studio.py", label="Studio chọn mẫu (điều phối viên)", icon=":material/filter_center_focus:")
    st.caption("Chọn khung theo rủi ro / bất định / bối cảnh, xem lý do từng khung, xuất gói ảnh mù.")
with b:
    link("pages/10_K3_Blind.py", label="Phiếu đánh giá mù (người gán nhãn)", icon=":material/edit_note:")
    st.caption("Chấm độ khó từng clip mà không thấy điểm mô hình.")
