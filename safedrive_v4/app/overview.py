"""Overview page (default page of the navigation in Home.py): the two pillars, the system and N3-07A, then quick access."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st  # noqa: E402

from safedrive_v4.app import facts as F  # noqa: E402
from safedrive_v4.app.ui import hero, kpis, link, page, store_banner, stores  # noqa: E402

page("Tổng quan")
hero("SafeDrive AI V4",
     "Trợ lý an toàn lái xe từ camera hành trình",
     "Hệ thống ước lượng nguy cơ va chạm từ video dashcam, nói rõ khi bằng chứng còn yếu và giải thích từng cảnh báo. Đề tài N3-07A "
     "bổ sung phần dữ liệu: chọn đúng khung hình để gán nhãn, giúp mô hình học nhanh hơn với cùng ngân sách.",
     ["Hệ thống trợ lý lái xe", "Đề tài N3-07A", "Chạy cục bộ trên máy"])

h, e9, e10 = F.heldout_v3(), F.e9(), F.e10()
left, right = st.columns(2, gap="large")

with left:
    items = []
    if h:
        s10 = h["streaming"]["@10FA"]
        items = [(F.num(h["window"]["roc_auc"]), "ROC-AUC trên held-out", "224 video chưa từng dùng", ""),
                 (f"{s10['recall']:.0%}", "Sự kiện được cảnh báo", f"ở {F.num(s10['fa_per_hour'], 1)} báo động giả/giờ", "neutral"),
                 ("5", "Mức cảnh báo", "kể cả \"thiếu bằng chứng\"", "")]
    st.markdown('<div class="sd-pillar sys"><div class="kicker">Hệ thống</div><h3>Phát hiện → dự báo → giải thích</h3>'
                "<p>Nhận diện và theo dõi phương tiện, học chuyển động theo thời gian, ước lượng rủi ro bằng mô hình V3 đóng băng, "
                "dựng đồ thị cảnh để giải thích, lưu sự kiện để xem lại.</p>" + kpis(items) + "</div>", unsafe_allow_html=True)
    st.write("")
    link("system.py", label="Xem kiến trúc hệ thống", icon=":material/account_tree:")
    link("pages/1_Live_Driving_Assistant.py", label="Mở trợ lý lái xe trực tiếp", icon=":material/directions_car:")

with right:
    items = []
    if e9 and e10:
        p2, q1 = e10["primary"]["P2"], e9["primary"]["Q1"]["auc"]
        ftt = e9.get("cost_quality", {}).get("frames_to_target", {})
        r, u = ftt.get("I1_random"), ftt.get("I2_uncertainty")
        items = [(f"{p2['estimate']:+.3f}".replace(".", ","), "AUC-mAP so với ngẫu nhiên", "E10 xác nhận · CI > 0", "good"),
                 (f"{q1['estimate']:+.3f}".replace(".", ","), "AUC-mAP so với ngẫu nhiên", "E9 thí nghiệm chính", "good")]
        if r and u:
            items.append((f"−{1 - u / r:.0%}", "Số khung cần gán", "để đạt mAP cuối của ngẫu nhiên", "good"))
    st.markdown('<div class="sd-pillar n3"><div class="kicker">Đề tài N3-07A</div><h3>Chọn dữ liệu khó để gán nhãn</h3>'
                "<p>Chọn khung theo độ bất định hoặc điểm rủi ro giúp mô hình học tốt hơn chọn ngẫu nhiên ở cùng ngân sách. "
                "Kết quả từ hai thí nghiệm khoá protocol trước, mô phỏng trên Nexar dev.</p>" + kpis(items) + "</div>",
                unsafe_allow_html=True)
    st.write("")
    link("n3_research.py", label="Xem kết quả N3-07A", icon=":material/science:")
    link("pages/9_N3_Studio.py", label="Mở Studio chọn mẫu", icon=":material/filter_center_focus:")

st.subheader("Hoạt động trên máy này")
ev, ts = stores()
trips = ts.list()
c1, c2, c3 = st.columns(3)
c1.metric("Chuyến đi", len(trips))
c2.metric("Sự kiện chờ xem lại", sum(e.status == "unreviewed" for e in ev.all()))
c3.metric("Giờ lái thực tế đã ghi", f"{sum(t.get('duration_s', 0) for t in trips if t.get('counts_as_real_driving')) / 3600:.1f}")
store_banner(ev)

st.subheader("Bắt đầu từ đâu")
GO = [("pages/2_Video_Analysis.py", "Phân tích video", ":material/movie:", "Phân tích trọn một video dashcam đã quay."),
      ("pages/4_Risk_Explanation.py", "Giải thích rủi ro", ":material/search:", "Vì sao hệ thống cảnh báo: vật thể, quan hệ, khung bằng chứng."),
      ("pages/5_Near_Miss_Memory.py", "Bộ nhớ suýt va chạm", ":material/history:", "Xem lại, xác nhận hoặc bác bỏ sự kiện."),
      ("pages/6_Trip_Report.py", "Báo cáo chuyến đi", ":material/description:", "Dòng thời gian sự kiện; tải PDF / JSON."),
      ("pages/10_K3_Blind.py", "Phiếu đánh giá mù", ":material/edit_note:", "Người gán nhãn chấm độ khó, không thấy điểm mô hình."),
      ("pages/7_Diagnostics.py", "Chẩn đoán", ":material/monitor_heart:", "Nguồn gốc mô hình, độ trễ, tài nguyên.")]
cols = st.columns(3)
for i, (path, label, icon, desc) in enumerate(GO):
    with cols[i % 3]:
        with st.container(border=True):
            link(path, label=label, icon=icon)
            st.caption(desc)

st.caption("App luôn dùng mô hình V3 đóng băng. Các mô hình thử nghiệm chỉ là kết quả nghiên cứu trên dev, chưa được xác nhận nên không "
           "chạy trong app. SafeDrive là công cụ hỗ trợ nhận biết và xem lại, không phải hệ thống an toàn được chứng nhận.")
