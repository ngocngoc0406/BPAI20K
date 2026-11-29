# SafeDrive AI v4: Nghiên cứu liên quan và định vị

Tổng quan này được viết **trước** mọi tuyên bố về đóng góp. Phần định vị cuối cùng (§4) được sửa lại **sau** thí nghiệm (§5 của
[SAFEDRIVE_V4_EXPERIMENT_PLAN.md](SAFEDRIVE_V4_EXPERIMENT_PLAN.md)).

**Cách lấy nguồn.**
- Các nguồn được truy xuất ngày 2026-11-23 và được đối chiếu với trang arXiv, nhà xuất bản hoặc kỷ yếu chính thức. Đường dẫn ở
  §6.
- Hai tài liệu kinh điển (Lee 1976; Chan và cộng sự 2016) được trích từ kiến thức sẵn có, không truy xuất lại. Chúng được đánh
  dấu †.

## 1. Dự báo tai nạn từ video dashcam
| Công trình | Ý tưởng | Liên quan tới v4 |
|---|---|---|
| Chan và cộng sự, ACCV 2016† (DSA) | Dynamic soft attention trên các đối tượng phát hiện được, RNN; bộ dữ liệu DAD | Dự báo hướng đối tượng từ dashcam: điểm khởi đầu của lĩnh vực |
| Bao, Yu, Kong, ACM MM 2020 (UString, arXiv:2008.00334) | Tích chập đồ thị trên các tác nhân, đặt trên trạng thái ẩn RNN, cộng một đầu Bayes cho bất định; bộ dữ liệu CCD | Gần nhất với hướng B (đồ thị + mô hình thời gian + bất định). Quan hệ của nó được học, không phải ký hiệu |
| Karim và cộng sự, IEEE T-ITS 23(7) 2022 (DSTA, arXiv:2106.10197) | Attention động theo không gian và thời gian, GRU | Baseline học máy mạnh; không có quan hệ tường minh |
| Thakur, Gouripeddi, Li, WACV 2024 (Graph(Graph)) | Đồ thị lồng nhau của đối tượng trong và giữa các khung, cộng đặc trưng toàn cục | Dự báo dựa trên đồ thị. Các tác giả nhấn mạnh rằng các phương pháp trước sinh nhiều dương tính giả |
| Moura, Zhu, Zvitia, CVPRW 2025 (arXiv:2503.03848) | Bộ dữ liệu dự đoán va chạm dashcam Nexar (1.500 clip), AP ở 0.5 / 1.0 / 1.5 s | **Bộ dữ liệu và chỉ số SafeDrive dùng** (window mAP = giao thức Nexar) |

## 2. Scene graph cho rủi ro lái xe
| Công trình | Ý tưởng | Liên quan |
|---|---|---|
| Yu, Malawade và cộng sự, IEEE T-ITS 23(7) 2022 (arXiv:2009.06435) | Scene graph, MR-GCN, LSTM và attention cho rủi ro chủ quan khi chuyển làn | Scene graph như biểu diễn trung gian cho rủi ro; đánh giá trên dữ liệu chuyển làn tổng hợp và thật |
| Malawade và cộng sự, arXiv:2111.06123 (SG2VEC; roadscene2vec) | Nhúng scene graph không gian–thời gian (MR-GCN + LSTM) để dự đoán va chạm | Công trình đi trước gần nhất với "Dynamic Traffic Scene Graph → GNN → dự đoán va chạm" (hướng B) |

## 3. Knowledge graph và khả năng giải thích cho lái xe tự động
| Công trình | Ý tưởng | Liên quan |
|---|---|---|
| Luettin, Monka, Henson, Halilaj, KGSWC 2022 (arXiv:2210.08119) | Khảo sát ontology và KG cho lái xe tự động | Cho thấy hiểu cảnh dựa trên KG là hướng đã có |
| Halilaj và cộng sự, ESWC 2021 (CoSI) | KG hợp nhất thông tin ngữ cảnh và tình huống không đồng nhất | KG để hiểu tình huống |
| Mlodzian và cộng sự, ICCVW 2023 (nuScenes Knowledge Graph, arXiv:2312.09676) | KG dựa trên ontology gồm tác nhân, bản đồ và quan hệ, dùng cho dự đoán quỹ đạo | KG phong phú, xây từ **bản đồ HD có chú thích**. SafeDrive chỉ có một camera và không có bản đồ |
| Atakishiyev và cộng sự (arXiv:2112.11561; 2403.12176) và Kuznietsov và cộng sự (arXiv:2402.10086) | Khảo sát XAI cho xe tự hành và các hệ quả an toàn của nó | Khung cho yêu cầu giải thích và giới hạn của chúng |
| Lundberg và cộng sự, Nature Machine Intelligence 2(1), 2020 (TreeExplainer, arXiv:1905.04610) | Giá trị Shapley chính xác trong thời gian đa thức cho ensemble cây | **Dùng nguyên vẹn** (TreeSHAP có sẵn trong LightGBM) |
| Jacob và cộng sự, ECCV 2022 (STEEX); Zemni và cộng sự (OCTET) | Counterfactual ảnh bằng mô hình sinh cho bộ phân loại cảnh lái xe | Counterfactual mức điểm ảnh. v4 thay vào đó chỉnh **quỹ đạo** rồi tính lại đặc trưng |
| Lee, Perception 1976† | Time-to-contact thị giác tau = s / (ds/dt) | Cơ sở của đại lượng TTC dựa trên ảnh (đã dùng ở v3) |

## 4. v4 kế thừa gì, khác gì, không tuyên bố gì
**Kế thừa (không mới):**
- scene graph của người tham gia giao thông với quan hệ có kiểu;
- mạng nơ-ron đồ thị trên scene graph kết hợp hồi quy theo thời gian;
- tri thức giao thông dựa trên luật và ontology;
- TreeSHAP;
- giải thích counterfactual;
- bất định của ensemble.

**Khác biệt của bản cài đặt này.** Đây là các lựa chọn kỹ thuật, không phải tính mới khoa học:
1. **Scene graph một camera, không bản đồ, có bù chuyển động ego**, xây từ pipeline dashcam rẻ (YOLO + ByteTrack + homography).
   - Quan hệ chỉ được sinh ra khi có bằng chứng và duy trì theo thời gian.
   - Quan hệ mà ảnh không đủ để suy ra (hướng đi, tức OPPOSITE_DIRECTION) bị tắt thay vì đoán.
2. **Luật tạo ra bằng chứng, không tạo cảnh báo.** Luật KG là đầu vào cho một bộ dự đoán học máy đã hiệu chỉnh, và được đánh
   giá bằng ablation theo giao thức Nexar với ngân sách báo động giả cố định.
3. **Mỗi cảnh báo mang một vết bằng chứng niêm phong.** Vết liên kết các yếu tố SHAP với nút, cạnh, dấu thời gian và phát hiện
   của luật trong đồ thị, cùng với những gì hệ thống không xác định được.
4. **Counterfactual mức quỹ đạo.** Mọi đặc trưng được tính lại từ track đã chỉnh. Việc tái lập đồng nhất đã được kiểm chứng là
   chính xác.

**Không tuyên bố:**
- "đầu tiên", "khung mới", hay bất kỳ sự vượt trội nào so với các phương pháp trên. Không phương pháp nào trong số đó được chạy
  lại trên Nexar ở đây, nên không có so sánh trực tiếp;
- được chứng nhận an toàn, hoặc ngăn được tai nạn.

Các thí nghiệm (kế hoạch thí nghiệm §5) chỉ trả lời một câu hỏi: **v4 có tốt hơn v3 trên cùng giao thức hay không.**

## 5. Khoảng trống còn lại
- Chưa so sánh với UString, DSTA, Graph(Graph) hay SG2VEC trên Nexar. Mã của chúng có cho các bộ dữ liệu khác, nhưng chuyển sang
  Nexar là một dự án riêng.
- Chưa có đánh giá giải thích bởi con người (người gán nhãn chưa được đào tạo).
- Chưa có dữ liệu lái xe thực tế (0.0 h).

## 6. Nguồn
- Bao, Yu, Kong: [arXiv:2008.00334](https://arxiv.org/abs/2008.00334v1), [DOI 10.1145/3394171.3413827](https://www.doi.org/10.1145/3394171.3413827)
- Karim và cộng sự: [arXiv:2106.10197](https://arxiv.org/abs/2106.10197v2), [mã nguồn](https://github.com/monjurulkarim/DSTA)
- Thakur và cộng sự: [bài WACV 2024](https://openaccess.thecvf.com/content/WACV2024/papers/Thakur_GraphGraph_A_Nested_Graph-Based_Framework_for_Early_Accident_Anticipation_WACV_2024_paper.pdf)
- Moura và cộng sự: [arXiv:2503.03848](https://arxiv.org/abs/2503.03848), [CVPRW 2025](https://openaccess.thecvf.com/content/CVPR2025W/WAD/html/Moura_Nexar_Dashcam_Collision_Prediction_Dataset_and_Challenge_CVPRW_2025_paper.html)
- Yu và cộng sự: [arXiv:2009.06435](https://arxiv.org/abs/2009.06435)
- Malawade và cộng sự: [arXiv:2111.06123](https://arxiv.org/abs/2111.06123v1)
- Luettin và cộng sự: [arXiv:2210.08119](https://arxiv.org/abs/2210.08119v1)
- Halilaj và cộng sự (CoSI): [Springer, DOI 10.1007/978-3-030-77385-4_42](https://link.springer.com/chapter/10.1007/978-3-030-77385-4_42)
- Mlodzian và cộng sự: [arXiv:2312.09676](https://arxiv.org/pdf/2312.09676), [ICCVW 2023](https://openaccess.thecvf.com/content/ICCV2023W/SG2RL/papers/Mlodzian_nuScenes_Knowledge_Graph_-_A_Comprehensive_Semantic_Representation_of_Traffic_ICCVW_2023_paper.pdf)
- Atakishiyev và cộng sự: [arXiv:2112.11561](https://arxiv.org/abs/2112.11561v3), [arXiv:2403.12176](https://arxiv.org/pdf/2403.12176)
- Kuznietsov và cộng sự: [arXiv:2402.10086](https://arxiv.org/html/2402.10086v2)
- Lundberg và cộng sự: [arXiv:1905.04610](https://arxiv.org/pdf/1905.04610)
- Jacob và cộng sự (STEEX): [ECCV 2022](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/4953_ECCV_2022_paper.php), [mã nguồn](https://github.com/valeoai/STEEX)

## 7. Bổ sung ở vòng sản phẩm V4 (bất định, dự đoán có chọn lọc, giải thích trung thực)
Truy xuất ngày 2026-11-23 và đối chiếu với trang nhà xuất bản hoặc arXiv.

| Công trình | Ý tưởng | Dùng trong V4 |
|---|---|---|
| Jøsang, *Subjective Logic*, Springer 2016 ([DOI 10.1007/978-3-319-42337-1](https://link.springer.com/doi/10.1007/978-3-319-42337-1)) | Opinion nhị thức (belief, disbelief, uncertainty, base rate) ≡ bằng chứng Beta; phép hội, hợp nhất tích luỹ, chiết khấu | **Nền tảng của KG có xét bất định** (opinion của cạnh / nút / phát hiện / theo thời gian) |
| Zhao, Chen, Hu, Cho, NeurIPS 2020 ([arXiv:2010.12783](https://arxiv.org/abs/2010.12783v2)) | Bất định subjective logic (vacuity, dissonance) trên dữ liệu đồ thị | Cho thấy subjective logic là mô hình bất định trên đồ thị. V4 dùng nó trong suy luận ký hiệu, không dùng trong GNN |
| Sensoy, Kaplan, Kandemir, NeurIPS 2018 ([arXiv:1806.01768](https://arxiv.org/abs/1806.01768v3)) | Evidential deep learning: đầu ra Dirichlet / subjective logic | Bất định dựa trên bằng chứng có liên quan. Không dùng, vì bộ dự đoán v3 là ensemble cây đã đóng băng |
| Geifman, El-Yaniv, NeurIPS 2017 ([arXiv:1705.08500](https://arxiv.org/abs/1705.08500)) | Phân loại có chọn lọc: đánh đổi rủi ro–độ phủ với tuỳ chọn từ chối | Khung của H4 (độ phủ, rủi ro chọn lọc của cảnh báo có cổng độ tin cậy) |
| Jacovi, Goldberg, ACL 2020 ([2020.acl-main.386](https://aclanthology.org/2020.acl-main.386)) | Trung thực không phải là hợp lý, và nên được đánh giá theo mức độ | Lý do H3 tách **khả năng kiểm chứng** (bằng chứng đồ thị) khỏi **tính trung thực với mô hình** |
| STAGNet (arXiv:2508.15216), dự báo có xét độ sâu (arXiv:2502.18496) | Dự báo tai nạn gần đây, dùng attention đồ thị / xét che khuất, có bất định | Công trình liên quan mới hơn. Chưa so sánh trên Nexar |

**Định vị sau thí nghiệm.**
- **V4 làm khác ở chỗ** kết hợp trong một sản phẩm:
  - scene graph động một camera, không bản đồ;
  - KG giao thông dựa trên luật, có bất định subjective logic;
  - vết bằng chứng niêm phong;
  - chính sách cảnh báo 5 trạng thái.
- **Điều nó không chứng minh được.** Thí nghiệm **không** cho thấy sự kết hợp này cải thiện dự đoán hay độ bền (H1, H2, H4 không
  được ủng hộ).
- **Tuyên bố duy nhất được ủng hộ** là khả năng kiểm chứng của phần giải thích (H3, một phần).
- **Không tuyên bố:** "mới", "đầu tiên" hay "tốt nhất hiện nay".

## 8. Bổ sung ở vòng gán nhãn (2026-11-29): gán nhãn video, nhiều người gán nhãn, gán nhãn chủ động
**Cách lấy nguồn.** Các tài liệu dưới đây được trích từ kiến thức sẵn có, **chưa được truy xuất và đối chiếu lại** trong vòng
này (đánh dấu †). Cần kiểm tra lại trước khi trích dẫn trong bài báo.

| Công trình | Ý tưởng | Quan hệ với annotation của SafeDrive |
|---|---|---|
| CVAT, Label Studio† (công cụ mã nguồn mở) | Gán nhãn khung bao / track theo thời gian, nội suy, đoạn video | Công cụ gán nhãn video là hạ tầng đã có. SafeDrive không thay thế chúng; nó thêm ràng buộc bằng chứng và nguồn gốc cho nhãn rủi ro |
| Ramanishka và cộng sự, CVPR 2018† (HDD) | Gán nhãn hành vi lái xe nhiều tầng, có tầng "nguyên nhân / kích thích" | Nhãn sự kiện theo thời gian kèm nguyên nhân trong lái xe đã có |
| Yao và cộng sự, TPAMI 2022† (DoTA) | Bất thường giao thông với nhãn theo thời gian, theo không gian và theo loại | Nhãn sự kiện (bắt đầu–kết thúc, loại) trên dashcam đã có |
| Singh và cộng sự, TPAMI 2022† (ROAD) | Nhãn bộ ba tác nhân–hành động–vị trí trong video lái xe | Nhãn có cấu trúc cho đối tượng và hành động đã có |
| Ji và cộng sự, CVPR 2020† (Action Genome) | Gán nhãn scene graph không gian–thời gian trên video | Gán nhãn quan hệ theo thời gian đã có |
| Kim và cộng sự, ECCV 2018† (BDD-X) | Giải thích bằng văn bản cho hành vi lái xe | Nhãn lý do đã có; SafeDrive yêu cầu lý do gắn với khung hình bằng chứng có hash |
| Xu và cộng sự, CVPR 2021† (SUTD-TrafficQA); Yi và cộng sự, ICLR 2020† (CLEVRER) | Câu hỏi suy luận phản thực trên video | Counterfactual trên video đã có. SafeDrive chỉ lưu counterfactual cho nghiên cứu, tách điều thấy / diễn giải / giả định |
| Dawid và Skene, 1979†; Cohen 1960†; Krippendorff† | Gộp nhãn nhiều người; hệ số đồng thuận | Đo đồng thuận nhiều người gán nhãn là phương pháp kinh điển |
| Settles 2009† (khảo sát); Houlsby và cộng sự 2011† (BALD); Sener và Savarese, ICLR 2018† (core-set) | Học chủ động: chọn mẫu theo bất định, theo đa dạng | Chọn dữ liệu theo bất định / độ hiếm đã có. E5 chỉ kiểm tra lại nó trên Nexar |
| W3C PROV, 2013† | Mô hình nguồn gốc dữ liệu | Nguồn gốc / vết kiểm toán là chuẩn đã có |

**Định vị.**
- Mọi thành phần riêng lẻ của annotation SafeDrive đều đã có trong các công trình trên: sự kiện theo thời gian, quan hệ, bất
  định, đồng thuận, học chủ động, counterfactual, nguồn gốc.
- Phần khác là **cách ghép trong một hệ thống** cho nhãn rủi ro dashcam:
  - bằng chứng khung hình bắt buộc, có hash;
  - nhật ký chỉ-ghi-thêm có chuỗi hash;
  - gán nhãn mù với khoá khi nộp;
  - liên kết nhãn người vào KG có nguồn gốc;
  - kiểm chứng scene graph tự động bằng nhãn người.

  Đây là lựa chọn kỹ thuật, **không phải tính mới khoa học**, và chưa được đánh giá với người gán nhãn thật (E1–E4, E6: NOT
  EVALUATED).
