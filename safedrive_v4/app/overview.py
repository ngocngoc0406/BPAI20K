"""Overview = the landing page. Written for someone who has never seen the project: problem -> what the system does ->
what N3-07A adds -> results in plain words -> try it. Numbers are read from the result files (safedrive_v4/app/facts.py)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st  # noqa: E402

from safedrive_v4.app import facts as F  # noqa: E402
from safedrive_v4.app.ui import big, bars, flow, hero, link, page, problem, section, stores  # noqa: E402

page("Tổng quan")
h, e9, e10 = F.heldout_v3(), F.e9(), F.e10()

hero("SafeDrive AI V4 · Đề tài N3-07A",
     "AI xem video camera hành trình và cảnh báo sớm nguy cơ va chạm",
     "Dự án gồm hai phần: <b>(1) một hệ thống</b> nhìn video, nhận ra xe cộ, người đi đường và báo khi tình huống trở nên nguy hiểm; "
     "<b>(2) đề tài N3-07A</b> tìm cách chọn đúng những khung hình nên đưa cho người gán nhãn, để AI học nhanh hơn mà tốn ít công sức hơn.",
     ["Chạy hoàn toàn trên máy", "Không điều khiển xe", "Kết quả có kiểm chứng thống kê"])

# ---- 1. problem ---------------------------------------------------------------------------------------------------------
section("neu", "Vấn đề", "Vì sao cần dự án này")
c = st.columns(3)
c[0].markdown(problem("Va chạm xảy ra trong vài giây",
                      "Người lái thường chỉ có 1–2 giây để phản ứng. Một cảnh báo sớm dù chỉ một chút cũng có giá trị."), unsafe_allow_html=True)
c[1].markdown(problem("AI cần rất nhiều dữ liệu có nhãn",
                      "Để học nhận ra tình huống nguy hiểm, AI cần hàng nghìn khung hình được con người đánh dấu \"nguy hiểm\" hay \"bình thường\"."),
              unsafe_allow_html=True)
c[2].markdown(problem("Gán nhãn tốn công, mà phần lớn khung hình lại dễ",
                      "Đa số video là lái xe bình thường. Nếu chọn ngẫu nhiên để gán nhãn, công sức bị dồn vào những khung AI đã biết."),
              unsafe_allow_html=True)

# ---- 2. system ----------------------------------------------------------------------------------------------------------
section("sys", "Phần 1 · Hệ thống", "Hệ thống làm gì",
        "Mỗi giây video đi qua bốn bước. Kết quả là một mức cảnh báo kèm lời giải thích vì sao.")
flow("sys", [("Xem video", "Camera trực tiếp hoặc video đã quay"),
             ("Nhận ra vật thể", "Xe, xe máy, người đi bộ… và theo dõi chúng qua từng khung"),
             ("Ước lượng nguy cơ", "Ai đang lại gần, nhanh đến đâu, từ khi nào"),
             ("Cảnh báo & giải thích", "Thấp / vừa / cao, hoặc \"chưa đủ bằng chứng\"; lưu lại để xem sau")])
if h:
    s10 = h["streaming"]["@10FA"]
    c = st.columns(3)
    c[0].markdown(big(f"{h['window']['roc_auc']:.0%}", "Phân biệt nguy hiểm với bình thường",
                      "Lấy một khoảnh khắc nguy hiểm và một khoảnh khắc bình thường bất kỳ: hệ thống chấm khoảnh khắc nguy hiểm cao hơn "
                      f"trong {h['window']['roc_auc']:.0%} số lần (ROC-AUC {F.num(h['window']['roc_auc'])}).", "sys"),
                  unsafe_allow_html=True)
    c[1].markdown(big(f"{s10['recall']:.0%}", "va chạm / suýt va chạm được cảnh báo",
                      f"Khi giới hạn khoảng {F.num(s10['fa_per_hour'], 0)} báo động sai mỗi giờ lái, cứ khoảng "
                      f"{round(1 / s10['recall'])} sự kiện thì hệ thống cảnh báo được 1.", "warn"), unsafe_allow_html=True)
    c[2].markdown(big("224", "video kiểm tra chưa từng thấy",
                      "Các con số trên đo trên video được giữ riêng từ đầu, không dùng khi xây dựng hay chọn mô hình.", "sys"),
                  unsafe_allow_html=True)
    st.caption("Nói thẳng: hệ thống hữu ích để nhận biết và xem lại rủi ro, nhưng vẫn bỏ sót nhiều. Vì vậy nó luôn cho biết mức độ tin "
               "cậy và không bao giờ phanh hay đánh lái thay người.")

# ---- 3. N3-07A ----------------------------------------------------------------------------------------------------------
section("n3", "Phần 2 · Đề tài N3-07A", "Chọn đúng khung hình để gán nhãn",
        "Thay vì đưa cho người gán nhãn những khung hình ngẫu nhiên, để AI tự chỉ ra những khung nó thấy \"khó\" hoặc \"đáng ngờ\" nhất. "
        "Người chỉ cần gán nhãn những khung đó.")
flow("n3", [("AI chấm từng khung", "Khung nào trông nguy hiểm, khung nào AI còn phân vân"),
            ("Chọn khung khó", "Ưu tiên những khung đó, giữ khoảng cách để không trùng lặp"),
            ("Người gán nhãn", "Gán nhãn mù: không thấy điểm của AI"),
            ("AI học lại", "Mô hình tốt lên nhanh hơn với cùng số khung")])
if e9 and e10:
    ftt = e9.get("cost_quality", {}).get("frames_to_target", {})
    r, u = ftt.get("I1_random"), ftt.get("I2_uncertainty")
    d = e10["descriptive"]
    m_r, m_t = d["random"]["per_budget"]["800"]["mAP"]["mean"], d["top_p"]["per_budget"]["800"]["mAP"]["mean"]
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("**Cần bao nhiêu khung gán nhãn để AI đạt cùng một mức chính xác?**")
        if r and u:
            st.markdown(bars([("Chọn ngẫu nhiên", r, f"{r:,.0f} khung".replace(",", "."), "#64748b"),
                              ("AI chọn khung khó", u, f"{u:,.0f} khung".replace(",", "."), "#a855f7")], r), unsafe_allow_html=True)
            st.caption(f"Mức chính xác đích = mức mà cách chọn ngẫu nhiên đạt được sau 3.200 khung (thí nghiệm E9, trung bình 40 lần chạy).")
    with right:
        if r and u:
            st.markdown(big(f"~{1 - u / r:.0%}", "ít khung phải gán nhãn hơn",
                            "để đạt cùng độ chính xác như chọn ngẫu nhiên.", "n3"), unsafe_allow_html=True)
    st.write("")
    c = st.columns(3)
    c[0].markdown(big(f"{F.num(m_r, 2)} → {F.num(m_t, 2)}", "Độ chính xác sau 800 khung",
                      "Ngẫu nhiên → AI chọn (mAP, thí nghiệm xác nhận E10).", "n3"), unsafe_allow_html=True)
    c[1].markdown(big("2 / 2", "thí nghiệm đều ủng hộ",
                      "E9 (6 cách chọn) và E10 (xác nhận độc lập) đều cho thấy chọn có định hướng tốt hơn ngẫu nhiên, với kiểm định thống kê.",
                      "n3"), unsafe_allow_html=True)
    c[2].markdown(big("Đơn giản là đủ", "Không cần cách phức tạp",
                      "Chọn khung \"trông nguy hiểm nhất\" tốt ngang chọn theo độ phân vân của AI, nên dùng cách đơn giản hơn.", "n3"),
                  unsafe_allow_html=True)
    st.caption("Đây là thí nghiệm mô phỏng trên bộ dữ liệu Nexar: nhãn có sẵn đóng vai người gán nhãn. Bước tiếp theo là chạy với người "
               "gán nhãn thật.")
link("n3_research.py", "Xem chi tiết đề tài N3-07A", ":material/science:")

# ---- 4. honest status ---------------------------------------------------------------------------------------------------
section("neu", "Hiện trạng", "Đã làm được gì, chưa làm được gì")
a, b = st.columns(2, gap="large")
with a:
    st.markdown("**Đã có**")
    st.markdown("""
- Hệ thống chạy được trên camera trực tiếp và video đã quay, có giải thích từng cảnh báo
- Lưu sự kiện suýt va chạm, xem lại, xác nhận và xuất báo cáo chuyến đi
- Đề tài N3-07A: hai thí nghiệm khoá quy trình trước, kết quả nhất quán
- Công cụ chọn mẫu và phiếu gán nhãn mù để dùng với người thật
""")
with b:
    st.markdown("**Chưa đạt / đang chờ**")
    st.markdown("""
- Cảnh báo sớm trước 2 giây còn hiếm, phần lớn do chính nhãn dữ liệu chỉ đánh dấu khoảng 1,4 giây trước va chạm
- Các mô hình thử nghiệm mới (độ sâu, video học sâu…) chưa vượt được mô hình hiện tại một cách chắc chắn
- Gán nhãn với người thật cần ít nhất 2 người độc lập
""")

# ---- 5. try it ----------------------------------------------------------------------------------------------------------
section("neu", "Thử ngay", "Bắt đầu từ đâu")
GO = [("pages/2_Video_Analysis.py", "Phân tích một video", ":material/movie:", "Chọn video mẫu và xem hệ thống cảnh báo thế nào."),
      ("pages/1_Live_Driving_Assistant.py", "Trợ lý lái xe trực tiếp", ":material/directions_car:", "Theo dõi rủi ro theo thời gian thực."),
      ("pages/4_Risk_Explanation.py", "Vì sao hệ thống cảnh báo", ":material/search:", "Xem vật thể, quan hệ và khung hình làm bằng chứng."),
      ("pages/9_N3_Studio.py", "Studio chọn mẫu (N3-07A)", ":material/filter_center_focus:", "Xem AI chọn khung nào để gán nhãn và vì sao."),
      ("system.py", "Kiến trúc hệ thống", ":material/account_tree:", "Sơ đồ đầy đủ và trạng thái các thử nghiệm."),
      ("pages/5_Near_Miss_Memory.py", "Xem lại sự kiện", ":material/history:", "Các khoảnh khắc nguy hiểm đã lưu.")]
cols = st.columns(3)
for i, (path, label, icon, desc) in enumerate(GO):
    with cols[i % 3]:
        with st.container(border=True):
            link(path, label, icon)
            st.caption(desc)

ev, ts = stores()
trips = ts.list()
st.caption(f"Trên máy này: {len(trips)} chuyến đi · {sum(e.status == 'unreviewed' for e in ev.all())} sự kiện chờ xem lại. "
           "SafeDrive là nguyên mẫu nghiên cứu, không phải hệ thống an toàn được chứng nhận.")
