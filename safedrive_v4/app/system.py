"""System showcase: how SafeDrive AI V4 works end to end, what runs in the product, how good it is, and the research status."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from safedrive_v4.app import facts as F  # noqa: E402
from safedrive_v4.app.ui import hero, kpis, link, page, verdict  # noqa: E402

page("Hệ thống")
hero("Kiến trúc hệ thống",
     "Từ video dashcam đến cảnh báo có giải thích",
     "Mỗi khung hình đi qua nhận thức, đặc trưng chuyển động, mô hình rủi ro V3 đóng băng, đồ thị cảnh và suy luận bất định, rồi thành "
     "mức cảnh báo, sự kiện để xem lại và báo cáo chuyến đi. Nhánh dữ liệu N3-07A quyết định khung nào nên được gán nhãn tiếp.",
     ["Chạy cục bộ", "V3 đóng băng trong sản phẩm", "Không phanh, không đánh lái", "Nói rõ khi bằng chứng yếu"])

st.subheader("Luồng xử lý")
st.graphviz_chart("""
digraph G { rankdir=LR; bgcolor="transparent"; nodesep=0.35; ranksep=0.45;
 node [shape=box style="rounded,filled" fillcolor="#121a2e" color="#38bdf8" fontcolor="#e2e8f0" fontname="Helvetica" fontsize=12 margin="0.18,0.1"];
 edge [color="#64748b" arrowsize=0.7];
 V [label="Camera / video\\n10 Hz"];
 P [label="Nhận thức\\nYOLO + ByteTrack"];
 X [label="Đặc trưng\\nchuyển động · khác biệt khung"];
 M [label="Mô hình rủi ro V3\\nLightGBM (đóng băng)" color="#22c55e" penwidth=2];
 G [label="Đồ thị cảnh\\nvật thể · quan hệ"];
 R [label="Suy luận bất định\\nniềm tin / bất định"];
 W [label="Mức cảnh báo\\nthấp · vừa · cao\\nthiếu bằng chứng · đầu vào kém"];
 E [label="Bộ nhớ sự kiện\\n& báo cáo chuyến đi"];
 V->P->X->M->W; P->G->R->W; W->E;
 subgraph cluster_n3 { label="Nhánh dữ liệu N3-07A"; fontcolor="#c084fc"; color="#a855f7"; style="rounded,dashed";
   S [label="Chọn khung\\nrủi ro / bất định" color="#a855f7"];
   A [label="Gán nhãn mù\\nK3 · nhiều người" color="#a855f7"];
 }
 E->S [style=dashed color="#a855f7"]; S->A [color="#a855f7"]; A->M [style=dashed color="#a855f7" label=" dữ liệu huấn luyện" fontcolor="#c084fc" fontsize=10];
}""", use_container_width=True)

st.subheader("Mô hình trong sản phẩm tốt đến đâu")
h = F.heldout_v3()
if h:
    s10, s20 = h["streaming"]["@10FA"], h["streaming"]["@20FA"]
    st.markdown(kpis([
        (F.num(h["window"]["mAP"]), "mAP cửa sổ", "224 video Nexar held-out, chưa từng dùng để chọn", ""),
        (F.num(h["window"]["roc_auc"]), "ROC-AUC", "held-out", ""),
        (f"{s10['recall']:.0%}", "Bắt được sự kiện", f"ở {F.num(s10['fa_per_hour'], 1)} báo động giả/giờ", "neutral"),
        (f"{s20['recall']:.0%}", "Bắt được sự kiện", f"ở {F.num(s20['fa_per_hour'], 1)} báo động giả/giờ", "neutral"),
        (f"{s10['edr@2s']:.1%}".replace(".", ","), "Báo trước ≥ 2 giây", "ở mức 10 báo động giả/giờ", "neutral"),
    ]), unsafe_allow_html=True)
    st.caption("Mô hình hữu ích để nhận biết và xem lại rủi ro, nhưng còn bỏ sót nhiều và hiếm khi báo sớm 2 giây. Vì vậy app luôn hiện "
               "mức độ tin cậy và không bao giờ can thiệp vào việc điều khiển xe.")
else:
    st.info("Chưa có tệp experiments/v4/latest_ablation.json.")

st.subheader("Các thành phần")
st.dataframe(pd.DataFrame([
    {"Lớp": "Nhận thức", "Thành phần": "YOLO + ByteTrack, bù chuyển động camera", "Mã nguồn": "src/perception, src/preprocessing"},
    {"Lớp": "Dự báo rủi ro", "Thành phần": "V3: LightGBM trên đặc trưng chuyển động + khác biệt khung, cửa sổ 1 s", "Mã nguồn": "src/prediction, safedrive_v4/pipeline.py"},
    {"Lớp": "Hiểu cảnh", "Thành phần": "Đồ thị cảnh sg-1.0, đồ thị tri thức kg-1.0", "Mã nguồn": "safedrive_v4/scene_graph, knowledge_graph"},
    {"Lớp": "Bất định & cảnh báo", "Thành phần": "Suy luận niềm tin/bất định, 5 mức cảnh báo", "Mã nguồn": "safedrive_v4/reasoning, warning, uncertainty"},
    {"Lớp": "Giải thích", "Thành phần": "Vật thể, quan hệ, khung bằng chứng, yếu tố đóng góp", "Mã nguồn": "safedrive_v4/explainability"},
    {"Lớp": "Sự kiện & báo cáo", "Thành phần": "Bộ nhớ suýt va chạm, báo cáo chuyến đi PDF/JSON", "Mã nguồn": "safedrive_v4/event_memory"},
    {"Lớp": "Dữ liệu (N3-07A)", "Thành phần": "Chọn khung, gói ảnh mù, phiếu K3, đối chiếu", "Mã nguồn": "safedrive_v4/n3_07a, n3_ext, frame_al"},
]), hide_index=True, use_container_width=True)

st.subheader("Trạng thái nghiên cứu cải tiến mô hình")
st.caption("Đánh giá nội bộ OOF trên 1.276 video dev. Chỉ thay V3 khi có cải thiện đáng tin cậy được xác nhận trên dữ liệu độc lập.")
c1, c2, c3 = st.columns(3)
with c1:
    verdict("ok", "V3 — trong sản phẩm", "Đóng băng, hash được kiểm tra ở trang Chẩn đoán. Là mốc so sánh cho mọi thử nghiệm.")
    verdict("na", "rel2 + độ sâu + DINOv2", "S tăng từ 0,147 lên 0,181 (khai báo trước) trên dev; CI chưa loại trừ 0, chưa xác nhận "
                                           "trên dữ liệu độc lập → chưa đưa vào app.")
with c2:
    verdict("neg", "VideoMAE (video học sâu)", "Âm trên cả pilot và toàn bộ dev; kém hơn nhánh đối chứng.")
    verdict("neg", "GRU / TCN, tối ưu siêu tham số, thêm dữ liệu ngoài", "Không vượt V3. Kết quả âm được giữ lại.")
with c3:
    verdict("na", "Giới hạn chính: nhãn", "Chỉ 27 % sự kiện có mốc cảnh báo của người sớm ≥ 2 s, nên cảnh báo sớm 2 s bị chặn trần.")
    verdict("na", "Hướng tiếp theo", "Nhãn \"thời điểm sớm nhất nhận ra nguy hiểm\" do người gán, và thêm giờ lái bình thường.")

link("pages/7_Diagnostics.py", label="Xem chẩn đoán chi tiết (hash, độ trễ, tài nguyên)", icon=":material/monitor_heart:")
