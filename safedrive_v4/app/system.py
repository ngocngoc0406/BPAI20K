"""System page: how SafeDrive AI V4 works, in plain words first (steps, what you see, how good), technical detail below."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from safedrive_v4.app import facts as F  # noqa: E402
from safedrive_v4.app.ui import big, flow, hero, link, page, section, verdict  # noqa: E402

page("Hệ thống")
hero("Phần 1 · Hệ thống",
     "Từ video camera hành trình đến một cảnh báo có lý do",
     "Hệ thống xem video theo từng phần mười giây, nhận ra các phương tiện và người đi đường, theo dõi xem ai đang lại gần xe mình, rồi "
     "đưa ra mức cảnh báo. Mỗi cảnh báo đều kèm lý do, và hệ thống nói rõ khi nó chưa đủ chắc chắn.",
     ["Chạy trên máy, không gửi video đi đâu", "Không phanh, không đánh lái", "Mô hình đã được khoá phiên bản"])

section("sys", "Cách hoạt động", "Bốn bước, lặp lại 10 lần mỗi giây")
flow("sys", [("Xem", "Nhận khung hình từ camera hoặc video"),
             ("Nhận ra", "Tìm xe, xe máy, người… và gắn số theo dõi cho từng đối tượng"),
             ("Ước lượng", "Đo đối tượng nào đang to dần (lại gần), lệch sang làn mình, nhanh đến đâu"),
             ("Cảnh báo", "Chọn 1 trong 5 mức, ghi lại lý do và lưu khoảnh khắc nguy hiểm")])

section("sys", "Bạn sẽ thấy gì", "Năm mức cảnh báo")
LV = [("#22c55e", "Rủi ro thấp", "Không có gì đáng lo"), ("#f59e0b", "Rủi ro vừa", "Có đối tượng cần để ý"),
      ("#ef4444", "Rủi ro cao", "Tình huống có thể dẫn đến va chạm"), ("#94a3b8", "Thiếu bằng chứng", "Có dấu hiệu nhưng AI chưa đủ chắc"),
      ("#475569", "Đầu vào kém", "Ảnh tối, mờ, rung: không nên tin kết quả")]
cols = st.columns(5)
for c, (col, t, d) in zip(cols, LV):
    c.markdown(f'<div class="sd-problem" style="border-top:4px solid {col}"><div class="t">{t}</div><div class="d">{d}</div></div>',
               unsafe_allow_html=True)

section("sys", "Kết quả", "Hệ thống tốt đến đâu")
h = F.heldout_v3()
if h:
    s10, s20 = h["streaming"]["@10FA"], h["streaming"]["@20FA"]
    c = st.columns(3)
    c[0].markdown(big(f"{h['window']['roc_auc']:.0%}", "Phân biệt nguy hiểm với bình thường",
                      "Lấy ngẫu nhiên một khoảnh khắc nguy hiểm và một khoảnh khắc bình thường: hệ thống chấm khoảnh khắc nguy hiểm cao "
                      f"hơn trong {h['window']['roc_auc']:.0%} số lần.", "sys"), unsafe_allow_html=True)
    c[1].markdown(big(f"{s10['recall']:.0%} → {s20['recall']:.0%}", "sự kiện được cảnh báo",
                      f"khi cho phép khoảng {F.num(s10['fa_per_hour'], 0)} → {F.num(s20['fa_per_hour'], 0)} báo động sai mỗi giờ. "
                      "Nhạy hơn thì bắt được nhiều hơn nhưng báo nhầm nhiều hơn.", "warn"), unsafe_allow_html=True)
    c[2].markdown(big(f"{s10['edr@2s']:.0%}", "được báo trước ít nhất 2 giây",
                      "Còn thấp. Một phần vì nhãn dữ liệu gốc chỉ đánh dấu nguy hiểm khoảng 1,4 giây trước va chạm.", "warn"),
                  unsafe_allow_html=True)
    st.caption("Đo trên 224 video Nexar được giữ riêng từ đầu, chưa từng dùng khi xây dựng hay chọn mô hình.")

section("neu", "Cải tiến", "Đã thử những gì để làm hệ thống tốt hơn")
st.markdown('<div class="sd-lead">Mô hình trong app chỉ được thay khi một mô hình mới tốt hơn <b>một cách chắc chắn</b> trên dữ liệu '
            'chưa thấy. Đến nay chưa có mô hình nào đạt điều đó.</div>', unsafe_allow_html=True)
c1, c2, c3 = st.columns(3)
with c1:
    verdict("ok", "Đang dùng: mô hình V3", "Học từ chuyển động của các đối tượng trong khoảng 1 giây gần nhất. Nhẹ, chạy được trên CPU.")
with c2:
    verdict("na", "Hứa hẹn: thêm độ sâu & hiểu cảnh", "Tốt hơn V3 khoảng 20 % trên dữ liệu phát triển, nhưng chưa đủ chắc chắn để thay.")
with c3:
    verdict("neg", "Không hiệu quả: video học sâu", "Mô hình video lớn (VideoMAE) và mạng chuỗi (GRU/TCN) đều không hơn V3. Kết quả vẫn được giữ.")

with st.expander("Sơ đồ kỹ thuật và các thành phần"):
    st.graphviz_chart("""
digraph G { rankdir=LR; bgcolor="transparent"; nodesep=0.35; ranksep=0.45;
 node [shape=box style="rounded,filled" fillcolor="#121a2e" color="#38bdf8" fontcolor="#e2e8f0" fontname="Helvetica" fontsize=12 margin="0.18,0.1"];
 edge [color="#64748b" arrowsize=0.7];
 V [label="Camera / video\\n10 Hz"]; P [label="Nhận thức\\nYOLO + ByteTrack"]; X [label="Đặc trưng\\nchuyển động · khác biệt khung"];
 M [label="Mô hình rủi ro V3\\nLightGBM (đóng băng)" color="#22c55e" penwidth=2]; G [label="Đồ thị cảnh\\nvật thể · quan hệ"];
 R [label="Suy luận bất định"]; W [label="5 mức cảnh báo"]; E [label="Bộ nhớ sự kiện\\n& báo cáo chuyến đi"];
 V->P->X->M->W; P->G->R->W; W->E;
 subgraph cluster_n3 { label="Nhánh dữ liệu N3-07A"; fontcolor="#c084fc"; color="#a855f7"; style="rounded,dashed";
   S [label="Chọn khung\\nrủi ro / bất định" color="#a855f7"]; A [label="Gán nhãn mù" color="#a855f7"]; }
 E->S [style=dashed color="#a855f7"]; S->A [color="#a855f7"]; A->M [style=dashed color="#a855f7"];
}""", use_container_width=True)
    st.dataframe(pd.DataFrame([
        {"Lớp": "Nhận thức", "Thành phần": "YOLO + ByteTrack, bù chuyển động camera", "Mã nguồn": "src/perception, src/preprocessing"},
        {"Lớp": "Dự báo rủi ro", "Thành phần": "V3: LightGBM, đặc trưng chuyển động + khác biệt khung, cửa sổ 1 s", "Mã nguồn": "src/prediction, safedrive_v4/pipeline.py"},
        {"Lớp": "Hiểu cảnh", "Thành phần": "Đồ thị cảnh sg-1.0, đồ thị tri thức kg-1.0", "Mã nguồn": "safedrive_v4/scene_graph, knowledge_graph"},
        {"Lớp": "Bất định & cảnh báo", "Thành phần": "Suy luận niềm tin / bất định, 5 mức", "Mã nguồn": "safedrive_v4/reasoning, warning, uncertainty"},
        {"Lớp": "Giải thích", "Thành phần": "Vật thể, quan hệ, khung bằng chứng", "Mã nguồn": "safedrive_v4/explainability"},
        {"Lớp": "Sự kiện & báo cáo", "Thành phần": "Bộ nhớ suýt va chạm, báo cáo PDF / JSON", "Mã nguồn": "safedrive_v4/event_memory"},
        {"Lớp": "Dữ liệu (N3-07A)", "Thành phần": "Chọn khung, gói ảnh mù, phiếu K3", "Mã nguồn": "safedrive_v4/n3_07a, n3_ext, frame_al"},
    ]), hide_index=True, use_container_width=True)
    if h:
        st.caption(f"Held-out: mAP {F.num(h['window']['mAP'])}, ROC-AUC {F.num(h['window']['roc_auc'])}. Thử nghiệm cải tiến: đánh giá "
                   "nội bộ trên 1.276 video dev (S 0,147 → 0,181 với rel2 + độ sâu + DINOv2, CI chạm 0). Báo cáo: "
                   "docs/SAFEDRIVE_V4_PERF_REPORT.md, docs/SAFEDRIVE_V4_VIDEO_ANTICIPATION_REPORT.md.")

section("sys", "Thử ngay", "Xem hệ thống chạy")
a, b, c = st.columns(3)
for col, (path, lab, icon, desc) in zip((a, b, c), [
        ("views/2_Video_Analysis.py", "Phân tích một video", ":material/movie:", "Chọn video mẫu, xem cảnh báo theo thời gian."),
        ("views/4_Risk_Explanation.py", "Vì sao cảnh báo", ":material/search:", "Mở một cảnh báo và xem bằng chứng."),
        ("views/7_Diagnostics.py", "Chẩn đoán", ":material/monitor_heart:", "Phiên bản mô hình, độ trễ, tài nguyên máy.")]):
    with col:
        with st.container(border=True):
            link(path, lab, icon)
            st.caption(desc)
