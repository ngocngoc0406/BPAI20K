# N3-07A · RELATED WORK

| Công trình | Dữ liệu / phương pháp | Khác biệt liên quan |
|---|---|---|
| [Sener & Savarese, ICLR 2018](https://arxiv.org/abs/1708.00489) | Phân loại ảnh; core-set phủ không gian đặc trưng | Diversity hình ảnh, không phải xác nhận lỗi detector trên clip |
| [Wu et al., CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/papers/Wu_Entropy-Based_Active_Learning_for_Object_Detection_With_Progressive_Diversity_Constraint_CVPR_2022_paper.pdf) | COCO/VOC; entropy và ràng buộc diversity theo tiến trình | Đánh giá detector sau huấn luyện, khác endpoint sự kiện Nexar |
| [Exploring Diversity-based Active Learning for 3D Object Detection](https://arxiv.org/abs/2205.07708) | Lái tự động 3D; diversity không gian và thời gian | Khác camera đơn, không chuyển kết quả định lượng |
| [Sharma et al., CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Sharma_Portable_Active_Learning_for_Object_Detection_CVPR_2026_paper.pdf) | GUIDE dùng entropy theo lớp và diversity lớp hiếm | Việc ghép entropy và diversity tự nó không mới |

Đóng góp được hỗ trợ ở đây là đối chiếu risk–uncertainty trên cùng pool, tách learning utility khỏi hardness và công khai kết quả âm. Chưa chứng minh giảm chi phí người hoặc phát hiện lỗi detector tốt hơn; đây là rà soát có mục tiêu, không phải tổng quan hệ thống.
