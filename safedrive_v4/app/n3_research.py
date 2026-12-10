"""N3-07A page. Top half in plain words for any visitor (question, how, result, why trust it); the bottom expander keeps the
full statistics for researchers. All numbers come from experiments/v4/e9_main and e10_main analysis.json."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from safedrive_v4.app import facts as F  # noqa: E402
from safedrive_v4.app.ui import big, bars, flow, hero, kpis, link, page, section, steps, verdict  # noqa: E402

page("N3-07A · Chọn dữ liệu khó")
e9, e10 = F.e9(), F.e10()

hero("Đề tài N3-07A",
     "Để AI tự chỉ ra khung hình nào đáng gán nhãn",
     "Gán nhãn dữ liệu là phần tốn công nhất khi xây dựng AI. N3-07A kiểm chứng một ý tưởng đơn giản: thay vì chọn khung hình ngẫu nhiên, "
     "hãy để AI chọn những khung nó thấy <b>nguy hiểm</b> hoặc <b>còn phân vân</b>, giống như khi ôn thi ta tập trung vào những câu hay "
     "làm sai.",
     ["Câu hỏi rõ ràng", "Quy trình khoá trước khi chạy", "Kết quả đã được xác nhận lần hai"])

if not (e9 and e10):
    st.warning("Thiếu tệp kết quả E9/E10 trong experiments/v4/, nên trang này chưa có số liệu để hiển thị.")
    st.stop()

# ---- question + method --------------------------------------------------------------------------------------------------
section("n3", "Câu hỏi", "Cùng một số khung được gán nhãn, cách chọn nào giúp AI học tốt hơn?")
flow("n3", [("AI chấm từng khung", "Mô hình hiện tại cho mỗi khung một điểm nguy hiểm và một mức phân vân"),
            ("Chọn khung theo một chiến lược", "Ngẫu nhiên, hoặc nguy hiểm nhất, hoặc AI phân vân nhất…"),
            ("Gán nhãn những khung đó", "Trong thí nghiệm: dùng nhãn có sẵn của bộ dữ liệu Nexar"),
            ("Huấn luyện & chấm điểm", "Đo độ chính xác trên video kiểm tra riêng; lặp lại khi tăng dần số khung")])

# ---- results in plain words ---------------------------------------------------------------------------------------------
section("n3", "Kết quả", "AI chọn khung tốt hơn hẳn chọn ngẫu nhiên")
ftt = e9.get("cost_quality", {}).get("frames_to_target", {})
r, u = ftt.get("I1_random"), ftt.get("I2_uncertainty")
d = e10["descriptive"]
pos_r = d["random"]["per_budget"]["3200"]["train_positives"]["mean"]
pos_u = d["uh"]["per_budget"]["3200"]["train_positives"]["mean"]
left, right = st.columns([3, 2], gap="large")
with left:
    st.markdown("**Số khung phải gán nhãn để đạt cùng một mức chính xác**")
    if r and u:
        st.markdown(bars([("Chọn ngẫu nhiên", r, f"{r:,.0f} khung".replace(",", "."), "#64748b"),
                          ("AI chọn khung khó", u, f"{u:,.0f} khung".replace(",", "."), "#a855f7")], r), unsafe_allow_html=True)
    st.markdown("**Trong 3.200 khung được gán nhãn, có bao nhiêu khung là tình huống nguy hiểm?**")
    st.markdown(bars([("Chọn ngẫu nhiên", pos_r, f"{pos_r:.0f} khung", "#64748b"),
                      ("AI chọn khung khó", pos_u, f"{pos_u:.0f} khung", "#a855f7")], max(pos_r, pos_u)), unsafe_allow_html=True)
with right:
    if r and u:
        st.markdown(big(f"~{1 - u / r:.0%}", "ít công gán nhãn hơn", "để AI đạt cùng độ chính xác như khi chọn ngẫu nhiên.", "n3"),
                    unsafe_allow_html=True)
    st.write("")
    st.markdown(big(f"×{pos_u / pos_r:.0f}", "nhiều tình huống nguy hiểm hơn",
                    "trong dữ liệu huấn luyện. Đây là lý do chính AI học nhanh hơn: nó được xem nhiều ví dụ hiếm hơn.", "n3"),
                unsafe_allow_html=True)

st.markdown("**Độ chính xác của AI khi tăng dần số khung được gán nhãn** (thí nghiệm xác nhận E10)")
PLAIN = {"Ngẫu nhiên": ("Chọn ngẫu nhiên", "#94a3b8", "dot"), "Top-p̄ (điểm rủi ro cao nhất)": ("AI chọn: trông nguy hiểm nhất", "#38bdf8", "solid"),
         "Bất định (U-H)": ("AI chọn: phân vân nhất", "#a855f7", "solid")}
fig = go.Figure()
for name, c in F.e10_curves().items():
    lab, col, dash = PLAIN.get(name, (name, None, "solid"))
    xs = sorted(c)
    fig.add_trace(go.Scatter(x=xs, y=[c[x] for x in xs], mode="lines+markers", name=lab, line=dict(width=3, color=col, dash=dash)))
fig.update_xaxes(type="log", tickvals=[100, 200, 400, 800, 1600, 3200], ticktext=["100", "200", "400", "800", "1.600", "3.200"],
                 title="Số khung đã gán nhãn")
fig.update_yaxes(title="Độ chính xác (mAP)")
fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                  plot_bgcolor="rgba(18,26,46,.6)", legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0), font=dict(size=14))
st.plotly_chart(fig, use_container_width=True)
st.caption("Hai đường tím và xanh gần như trùng nhau: chọn khung \"trông nguy hiểm nhất\" đã đủ tốt, không cần cách phức tạp hơn.")

c = st.columns(3)
with c[0]:
    verdict("ok", "Chọn có định hướng thắng ngẫu nhiên", "Thấy ở cả thí nghiệm chính (E9) lẫn thí nghiệm xác nhận (E10), ở mọi nhóm dữ liệu.")
with c[1]:
    verdict("na", "Cách đơn giản là đủ", "\"Trông nguy hiểm nhất\" và \"phân vân nhất\" cho kết quả như nhau, nên chọn cách đơn giản.")
with c[2]:
    verdict("ok", "Đã đưa vào công cụ", "Studio chọn mẫu dùng các chiến lược này để đề xuất khung cho người gán nhãn.")

# ---- why trust it -------------------------------------------------------------------------------------------------------
section("neu", "Độ tin cậy", "Vì sao kết quả này đáng tin")
a, b = st.columns(2, gap="large")
with a:
    st.markdown("""
- **Luật chơi viết trước khi chơi:** cách chia dữ liệu, các chiến lược, cách tính điểm và quy tắc kết luận được khoá lại trước khi chạy.
- **Lặp lại nhiều lần:** 40 lần chạy (4 nhóm dữ liệu × 10 lần ngẫu nhiên khác nhau) cho mỗi chiến lược.
- **Chấm trên video riêng:** video dùng để chấm điểm không bao giờ được dùng để chọn hay huấn luyện.
""")
with b:
    st.markdown("""
- **Kiểm chứng lần hai:** E10 chạy lại với mã nguồn bị khoá và nhật ký có mã băm (hash) để không ai sửa được giữa chừng.
- **Không giấu kết quả xấu:** các so sánh không có khác biệt cũng được báo cáo đầy đủ.
- **Giới hạn:** đây là mô phỏng với nhãn có sẵn; chưa đo với người gán nhãn thật (cần ít nhất 2 người độc lập).
""")

# ---- researcher details -------------------------------------------------------------------------------------------------
with st.expander("Chi tiết cho người làm nghiên cứu (chỉ số, khoảng tin cậy, kiểm định, quy trình)"):
    p2, p1 = e10["primary"]["P2"], e10["primary"]["P1"]
    q1 = e9["primary"]["Q1"]["auc"]
    st.markdown(kpis([
        (F.fmt_ci(p2["estimate"], p2["ci95"]).split(" ")[0], "E10 · AUC-mAP: U-H − ngẫu nhiên",
         f"CI95 [{F.num(p2['ci95'][0])}; {F.num(p2['ci95'][1])}] · {F.DECISION_VI.get(p2['decision'], p2['decision'])}", "good"),
        (F.fmt_ci(q1["estimate"], q1["ci95"]).split(" ")[0], "E9 · AUC-mAP: U-H − ngẫu nhiên",
         f"CI95 [{F.num(q1['ci95'][0])}; {F.num(q1['ci95'][1])}] · {F.DECISION_VI.get(e9['decisions']['Q1'], '')}", "good"),
        (F.fmt_ci(p1["estimate"], p1["ci95"], 4).split(" ")[0], "E10 · U-H − Top-p̄",
         f"CI95 [{F.num(p1['ci95'][0], 4)}; {F.num(p1['ci95'][1], 4)}] · {F.DECISION_VI.get(p1['decision'], p1['decision'])} "
         f"(Jaccard {F.num(e10['overlap']['J'], 2)})", "neutral"),
    ]), unsafe_allow_html=True)
    st.caption("AUC-mAP = diện tích dưới đường mAP theo log₂(ngân sách) 100 → 3.200 khung, chuẩn hoá. mAP = trung bình AP ở 3 mốc dự báo "
               "0,5 / 1,0 / 1,5 s (giao thức Nexar). Khung lấy trên lưới 2 Hz, chỉ video dev; held-out không được nạp.")

    rows = []
    N10 = {"P1": "U-H − Top-p̄", "P2": "U-H − ngẫu nhiên", "S1": "Top-p̄ − ngẫu nhiên",
           "F1": "U-H − Top-p̄", "F2": "U-H − ngẫu nhiên", "F3": "Top-p̄ − ngẫu nhiên"}
    for fam, dd in (("chính", e10["primary"]), ("phụ", e10["secondary"])):
        for k, x in dd.items():
            rows.append({"Thí nghiệm": "E10", "Mã": k, "Họ": fam, "So sánh": N10.get(k, k),
                         "Chỉ số": "mAP cuối (3.200)" if x.get("metric") == "final" else "AUC-mAP",
                         "Δ [CI95]": F.fmt_ci(x["estimate"], x["ci95"], 4), "p Holm": F.pval(x.get("p_holm")),
                         "Quyết định": F.DECISION_VI.get(x.get("decision"), x.get("decision"))})
    N9 = {"Q1": "U-H − ngẫu nhiên", "Q2": "U-H + đa dạng + hiếm − ngẫu nhiên"}
    for k, x in e9["primary"].items():
        a_ = x["auc"]
        rows.append({"Thí nghiệm": "E9", "Mã": k, "Họ": "chính", "So sánh": N9.get(k, k), "Chỉ số": "AUC-mAP",
                     "Δ [CI95]": F.fmt_ci(a_["estimate"], a_["ci95"], 4), "p Holm": F.pval(a_.get("p_holm", a_.get("p"))),
                     "Quyết định": F.DECISION_VI.get(e9["decisions"].get(k), e9["decisions"].get(k))})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption("E10: bootstrap 2 tầng 10.000 lần; được ủng hộ khi p Holm < 0,05 và cận dưới CI > 0; có hại khi cận trên < 0; còn lại là "
               "không có bằng chứng. E9: bootstrap 2 tầng 2.000 lần.")

    st.markdown("**E9 · đường học của 6 chiến lược**")
    fig9 = go.Figure()
    for name, cc in F.e9_curves().items():
        xs = sorted(cc)
        fig9.add_trace(go.Scatter(x=xs, y=[cc[x] for x in xs], mode="lines+markers", name=name))
    fig9.update_xaxes(type="log", tickvals=[100, 200, 400, 800, 1600, 3200], title="Số khung đã gán nhãn")
    fig9.update_yaxes(title="mAP")
    fig9.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10), template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                       legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    st.plotly_chart(fig9, use_container_width=True)

    sha = F.lock_sha()
    st.markdown("**Quy trình**")
    steps([
        ("Khoảng trống nghiên cứu", "Học chủ động đã có nhiều cho phân loại ảnh, nhưng chưa thấy nghiên cứu có hệ thống cho dự báo va "
                                    "chạm từ dashcam, nơi nhãn cửa sổ suy ra từ mốc thời gian sự kiện."),
        ("Khoá protocol", f"Nhãn, lấy mẫu, chiến lược, thống kê, quy tắc quyết định{f' (lock {sha[:12]}…)' if sha else ''}; "
                          "mọi sửa đổi ghi thành amendment."),
        ("Giai đoạn 0 (chỉ fold 0)", "Chọn chỉ số bất định U-H theo quy tắc đã khoá; fold 0 không dùng cho kết quả."),
        ("E9 · thí nghiệm chính", "6 chiến lược × 40 đơn vị; hash mã lúc kết thúc trùng lúc bắt đầu."),
        ("E10 · xác nhận", "Khoá mã v7, tệp uỷ quyền, nhật ký nối chuỗi hash, kiểm tra độ trùng trước khi xem hiệu ứng."),
    ])
    st.caption("Tài liệu: docs/SAFEDRIVE_V4_N3_07A_PROTOCOL_LOCK.md · docs/SAFEDRIVE_V4_N3_07A_E9_MAIN_RESULTS.md · "
               "docs/SAFEDRIVE_V4_E10_RESULTS.md · docs/SAFEDRIVE_V4_N3_07A_RESEARCH_GAP.md")

section("n3", "Dùng thử", "Công cụ N3-07A")
a, b = st.columns(2)
with a:
    with st.container(border=True):
        link("pages/9_N3_Studio.py", "Studio chọn mẫu", ":material/filter_center_focus:")
        st.caption("Cho điều phối viên: xem AI đề xuất khung nào, vì sao, và xuất gói ảnh cho người gán nhãn.")
with b:
    with st.container(border=True):
        link("pages/10_K3_Blind.py", "Phiếu đánh giá mù", ":material/edit_note:")
        st.caption("Cho người gán nhãn: chấm độ khó từng clip mà không thấy điểm của AI.")
