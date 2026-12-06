# N3-07A · EXPERIMENT RESULTS

[Đường học và thời gian từng lô](../experiments/v4/n3_studio/results.csv). Cùng điểm đầu 0,606. mAP Nexar @256: risk 0,951; fusion 0,937; MI 0,871; random 0,836; proxy 0,793; fusion_context 0,745; cost_proxy 0,678; context 0,323. Chỉ một fold/seed, không kiểm định ưu thế theo các khung. Không loại baseline mạnh.

[E11](N3_07A_E11_RESULTS.md) cho bằng chứng rộng hơn: MI−risk +0,0027 (Holm p=0,107); MI−random +0,0504 [0,041;0,059]. Không bác bỏ không có nghĩa tương đương. Quota khó làm giảm AUC-mAP 0,0042 [−0,0066;−0,0018] so với risk.

[Liên hệ theo nhóm](../experiments/v4/n3_studio/association.csv): tại cùng model đầu, 3.582 khung chưa chọn, risk–MI Pearson 0,935; Spearman 0,967; top 48 chung 46, mỗi bên riêng 2. Jaccard 0,920. Không suy ra rằng MI chỉ là hàm của risk.

## Chi phí giả lập
Trên cùng pool/model đầu, trần 120 đơn vị proxy và tối đa 48 ảnh: risk 29 ảnh/120, random 36/120, fusion 36/120, cost_proxy 48/65. [Đủ tám nhánh](../experiments/v4/n3_studio/fixed_cost.csv). Không phải phút công, không có kết luận duy trì chất lượng ở cùng thời gian người.

### Độ ổn định trên bốn fold (thăm dò)
Cùng 100 video dev, một seed, đủ ngân sách tất cả nhánh. mAP trung bình ± SD giữa bốn fold ở 256: random 0,634±0,202; risk 0,629±0,226; proxy 0,609±0,155; MI 0,586±0,220; fusion 0,563±0,273; fusion_context 0,531±0,188. [Bảng từng fold và vòng](../experiments/v4/n3_studio/replication/results.csv). Tập huấn luyện giữa các fold chồng lấn: SD là mô tả, không phải sai số chuẩn. Không tuyên bố random vượt risk. I5 nguyên bản đã được chạy ở E9 (2/3 uncertainty + 1/3 diversity; AUC-mAP 0,525); khác ngân sách nên không đặt vào bảng mAP@256.
