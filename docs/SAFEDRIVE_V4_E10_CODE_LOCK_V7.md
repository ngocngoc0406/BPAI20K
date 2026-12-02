# SafeDrive V4: E10: Inventory video dev và code lock v7

**Ngày:** 2026-12-01. **Nhánh:** `v4-ai-core`. Commit cuối **chưa tạo**; chỉ có các commit kiểm chứng trên nhánh phụ `verify/*`. **Chưa push.**

**Cập nhật 2026-12-03:** E10 **đã chạy** dưới khoá v7, theo uỷ quyền của chủ dự án; kết quả ở `docs/SAFEDRIVE_V4_E10_RESULTS.md`. Nội dung dưới đây là trạng thái lúc khoá.

**Trạng thái (lúc khoá):** khoá v7 là `READY_TO_RUN`. **E10 CHƯA CHẠY.** **Không có tệp uỷ quyền chạy.** `experiments/v4/e10_main/` không
tồn tại. `READY_TO_RUN` không phải là phép chạy.

## 1. Vì sao có v7
`FrameStudy` (N3-07A, đã khoá, **không sửa**) chỉ giữ một video dev nếu trong `paths.raw_dir` (`data/raw/nexar`) có một tệp video
cùng tên. Vì vậy input chính thức của E10 phụ thuộc vào danh sách tệp của thư mục này. v6 không ghim danh sách đó, cũng không đưa
nó vào danh sách artifact; clone sạch của v6 bị BLOCKED với `KeyError: '00000'`. Tính toàn vẹn của v6 không bị phá: thiếu video thì
E10 bị chặn. Lỗ hổng nằm ở khả năng tái lập.

## 2. Inventory video dev
Tệp `experiments/v4/e10_preregistration/dev_video_inventory.json` được Git theo dõi, và hash của nó được ghim trong khoá v7.

| Mục | Giá trị |
|---|---|
| Video | 1276: đúng các id dev đã đăng ký (train, val, dev_new trong `splits_full.json`) **có cache đặc trưng**, tức `FrameStudy.dev` |
| Mỗi video | đường dẫn tương đối, tên tệp, kích thước byte, SHA-256 của byte thô, nhóm split, fold (fold v3 cấp video, rng 13) |
| Dung lượng | 21,79 GB |
| Nhóm | dev_new 936, train 280, val 60 |
| Fold | 0: 256, 1: 256, 2: 256, 3: 254, 4: 254 |
| `content_integrity` | `CONTENT_SHA256_RECORDED` (byte thô được băm; video không bao giờ được giải mã) |
| `manifest_sha256` | `c78d4f76d7bd90814a32ed8ec54582193477b7f69b2dd068061a5894260da0d7` |
| SHA-256 của tệp | `53e2f6b7ddb186321189546931a319d06df9cdc342944ab8c836deec27c6dbe9` |
| Held-out | **không liệt kê.** Tệp held-out trong thư mục chỉ được đếm, không ghi tên hay đường dẫn |

Đường dẫn tương đối có thư mục con `train/positive` hoặc `train/negative`, tức chứa nhãn của **video dev**. Nhãn dev vốn được dùng
cho huấn luyện. Không có nhãn held-out nào được ghi.

## 3. Ai kiểm tra gì
| Nơi | Kiểm tra |
|---|---|
| `check_official` (cổng, mỗi lần gọi) | con dấu inventory, id khớp đăng ký, không có held-out trong inventory, đường dẫn hợp lệ, tệp tồn tại đúng chỗ, không trùng tên, đúng kích thước. Khoảng 1 giây; chưa qua thì không dựng input thật |
| Preflight | như trên, **cộng SHA-256 nội dung** của cả 1276 video; thiếu `data/raw/nexar` thì BLOCKED ngay; kiểm tra 40 unit và cấu hình protocol v3 |
| Orchestrator `run` | SHA-256 nội dung của cả 1276 video **một lần trước khi tạo bất cứ thứ gì**; mỗi unit qua lại cổng |
| `scripts/e10_artifacts.py verify` | các tệp ngoài Git cộng video (kích thước và nội dung). Mặc định là chế độ **bản cấp phát**: có tệp video nào ngoài inventory, kể cả held-out, là BLOCKED. `--allow-other-videos` dành cho thư mục dữ liệu gốc: video khác chỉ được đếm |
| `provide --part videos [--link]` | chỉ chép (hoặc tạo hard link) đúng 1276 video trong inventory, sau khi đã kiểm tra kích thước và SHA-256 của tất cả; không bao giờ chép held-out; không tìm hay thay tệp khác |

Lý do BLOCKED luôn được ghi rõ: thiếu, sai vị trí, trùng tên, sai kích thước, sai nội dung, inventory bị sửa, held-out trong
inventory, có tệp thừa hoặc held-out trong bản cấp phát.

## 4. Thay đổi so với v6
| Phần | Thay đổi |
|---|---|
| `frame_al/e10_prereg.py` | inventory (tạo và kiểm tra); thêm vào báo cáo toàn vẹn (`dev_video_inventory_problems`); mục kiểm tra bắt buộc mới `dev_video_inventory`; `LOCK_V7` và `_v6_chain_ok`; preflight kiểm tra inventory và 40 unit |
| `frame_al/r_runner.py` | chỉ đường dẫn khoá và yêu cầu phiên bản: v7, `previous_lock_file` là v6 |
| `frame_al/e10_orchestrator.py` | kiểm tra nội dung video một lần trước khi chạy; ghi hash inventory vào provenance |
| artifact được ghim | thêm đúng `dev_video_inventory.json` |
| `scripts/e10_artifacts.py` (không thuộc khoá) | thêm phần video |
| 27 dependency, 11 thư viện, 1287 artifact cũ | không đổi |

Không đổi: protocol v1–v3, seed manifest, E9, N3-07A (gồm `FrameStudy`), V3, PRE-E10, model, threshold, nhãn, held-out, fold, seed,
nhánh, ngân sách.

## 5. Bằng chứng trước khi khoá
| Mục kiểm tra | Kết quả |
|---|---|
| Toàn bộ test | 652 passed, 3 warnings (vẫn 3 cảnh báo cũ); tệp không đổi trong lúc chạy |
| Probe | thực thi được phép `{"SYNTHETIC": 6}`; không ghi gì vào `e10_main` |
| Test inventory (tổng hợp) | 41 passed: mọi trường hợp sai đều BLOCKED trước bước dựng input thật |
| Test orchestrator | 42 passed |
| Kiểm tra động | PASS: mọi tệp được đọc **và mọi thư mục được liệt kê** đều nằm trong phạm vi được ghim; 0 tệp held-out bị mở |
| Inventory trên máy gốc | `inventory_integrity` VERIFIED, `content_integrity` VERIFIED (1276/1276 video được băm) |
| Clone sạch trước khi khoá (commit `e15025f3`) | 64/64 tệp giống từng byte ở cả 3 chế độ `autocrlf`; 57 module import chỉ từ clone |
| Chuỗi khoá, V3, N3-07A, E9, PRE-E10 | đạt |

## 6. Khoá
| Khoá | `lock_sha256` | SHA-256 của tệp |
|---|---|---|
| **v7** | `80d029ebbd6e27cbbe77b9b57146e8ae7b29f4b6bf8fbd00da10fead2c806acb` | `3f4e7b6f38b29cd0f5cbc3c8fe214876dc2a80e10e9bf3dc8f5e819c4ea8231c` |
| v6 (đã thay thế) | `9c9c9a186a84410880bb91efb35959d23789650c3585aed534b8e6d3cd404fe3` | `3ae5d7759487d4224e7dcf050d009434ad50783c41c997de192ee44689cb2918` |
| v5 (đã thay thế) | `f53fa1183faa6034de75781ed487f69fd9046c9236037694ce731ab88f85660f` | `e4a48418b645140897879e2cf6e56ef3a4bffe8f457eea955bab595d05018091` |
| v4 (đã thay thế) | `106bc527cb30771f08ca94faae537012ff23ebdb7c19dd83e69a251a4b6e8c80` | `0a4c43640ae47b376ddffbdf31deb0cc16633072db8b24c0d67dcae079f3b60a` |
| v3 | `861108408c3bf94bc672405f54fed8869d85505666a6a5c997b45b261d587a91` | `b998ade96ac29b1d86fdc5607286c9d44e737a51eb6738a7048c7ff81bbb3b83` |
| v2 | `75bccad1704094bc64c1e87a154da5518644b5e915cda01757fbb549fbdf7c37` | `b48fa0c99498ff81db14c17c3572ab8372dc12310fb2a24c47072537d6f77b1b` |
| v1 | `41c96f8b0bcf0c356fd05dd2968e1b8dcd27dd93d5960e22c2157ad4bc7b78a2` | `ebbdd8786ab440e1219106c7a169cccf9be1af7240e4b80aaeef8e3899653d01` |

Digest của manifest được ghim: `75fc55be41287e300f8f4a8f7d18f7be5662d026f7d30b486cef9e4f2e45c381`. Khoá ghim 30 tệp mã, 27
dependency source, 1288 artifact và 11 thư viện.

## 7. Chạy E10 sau này (chỉ khi chủ dự án phê duyệt riêng)
1. `python scripts/e10_artifacts.py verify` phải PASS (trên máy gốc: `--allow-other-videos`).
2. `python -m safedrive_v4.frame_al.e10_prereg --preflight --with-tests` phải báo `ready_to_run: true`.
3. Chủ dự án tự viết tệp uỷ quyền, gắn với `lock_sha256` của v7.
4. `python -m safedrive_v4.frame_al.e10_orchestrator run --authorization <tệp>`.

Không bước nào trong số này đã được thực hiện.

## 8. Giới hạn
- **Chưa có chữ ký số:** nhật ký và tệp uỷ quyền chỉ phát hiện thay đổi vô tình, không chống làm giả có chủ đích.
- **Không giám sát sau kiểm tra:** cổng chỉ kiểm tra kích thước video mỗi lần gọi; nội dung được kiểm tra ở preflight và một lần
  khi bắt đầu chạy. Nếu ai đó thay video **cùng kích thước** giữa hai lần kiểm tra nội dung, cổng sẽ không thấy.
- **Video không phân phối lại được:** clone cần chủ dự án cung cấp 21,8 GB video dev từ nguồn hợp lệ.
