"""Overview page (default page of the navigation in Home.py)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st  # noqa: E402

from safedrive_v4.app.ui import header, page, store_banner, stores  # noqa: E402

page("Tổng quan")
header("SafeDrive AI V4", "Trợ lý an toàn lái xe từ camera hành trình")
st.markdown("""
Hệ thống hiểu tình huống giao thông quanh xe từ video dashcam, **ước lượng nguy cơ va chạm**, **nói rõ khi bằng chứng còn yếu**,
giải thích mỗi cảnh báo bằng các vật thể, quan hệ và khung hình liên quan, lưu lại các khoảnh khắc nguy hiểm để xem lại và tóm tắt
từng chuyến đi.
""")
ev, ts = stores()
store_banner(ev)
trips = ts.list()
c1, c2, c3 = st.columns(3)
c1.metric("Chuyến đi", len(trips))
c2.metric("Sự kiện chờ xem lại", sum(e.status == "unreviewed" for e in ev.all()))
c3.metric("Giờ lái thực tế đã ghi", f"{sum(t.get('duration_s', 0) for t in trips if t.get('counts_as_real_driving')) / 3600:.1f}")

st.subheader("Các màn hình")
st.markdown("""
| Màn hình | Bạn làm gì ở đó |
|---|---|
| **Trợ lý lái xe trực tiếp** | Kết nối camera (hoặc phát video demo) và theo dõi rủi ro, cảnh báo, chất lượng đầu vào theo thời gian thực |
| **Phân tích video** | Phân tích trọn một video dashcam đã quay |
| **Đồ thị cảnh giao thông** | Xem phương tiện nào đang tương tác với xe mình, từ khi nào, bằng chứng thay đổi ra sao |
| **Giải thích rủi ro** | Mở một cảnh báo: vật thể, quan hệ, chuỗi suy luận, yếu tố đóng góp, khung hình bằng chứng, độ bất định |
| **Bộ nhớ suýt va chạm** | Xem lại sự kiện (trước / trong / sau), xác nhận hoặc bác bỏ, gán nhãn và xuất dữ liệu |
| **Báo cáo chuyến đi** | Dòng thời gian sự kiện, giải thích và giới hạn; tải PDF / JSON |
| **Chẩn đoán mô hình & hệ thống** | Nguồn gốc mô hình, kết quả đánh giá, độ trễ, tài nguyên |
| **Gán nhãn thông minh** | Gán nhãn có bằng chứng, nhiều người gán, đồng thuận |
| **Studio chọn mẫu** | Chọn khung nên gán nhãn theo rủi ro / bất định / bối cảnh, xem lý do từng khung, xuất gói ảnh mù, đối chiếu phiếu (điều phối viên) |
| **Phiếu đánh giá mù** | Người gán nhãn chấm độ khó từng clip mà không thấy điểm mô hình |
""")
st.info("**Mô hình rủi ro tốt đến đâu?** Trên 224 video Nexar held-out, hệ thống bắt được khoảng 12 % va chạm / suýt va chạm ở mức "
        "khoảng 9 báo động giả mỗi giờ, và dưới 5 % được báo trước ít nhất 2 giây. SafeDrive là công cụ hỗ trợ nhận biết và xem lại, "
        "không phải hệ thống an toàn: nó không bao giờ phanh hay đánh lái. Chi tiết ở trang Chẩn đoán.")
st.caption("App luôn dùng mô hình V3 đóng băng. Các mô hình thử nghiệm (rel2, độ sâu, DINOv2) chỉ là kết quả nghiên cứu trên dev, "
           "chưa được xác nhận nên không chạy trong app (xem docs/SAFEDRIVE_V4_PERF_REPORT.md).")
