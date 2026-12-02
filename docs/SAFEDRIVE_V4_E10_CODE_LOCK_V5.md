# SafeDrive V4: E10: Hardening sau khoá và code lock v5

**Ngày:** 2026-12-01. **Nhánh:** `v4-ai-core`. **Chưa commit, chưa push.**

> **ĐÃ BỊ THAY THẾ (2026-12-01):** khoá v5 không còn chạy được; khoá hiện hành là v6, xem `SAFEDRIVE_V4_E10_CODE_LOCK_V6.md`.
> Lý do: clone sạch phát hiện cổng kiểm tra đọc `models/safedrive_v3_stabilized`, nhưng v5 không ghim thư mục này. Nội dung dưới đây là lịch sử.

**Trạng thái:** khoá v5 `READY_TO_RUN`, xác minh đạt. **E10 CHƯA CHẠY.** `experiments/v4/e10_main/` không tồn tại. **Không có tệp uỷ quyền
chạy nào**, nên chế độ OFFICIAL bị từ chối. `READY_TO_RUN` không phải là phép chạy.

## 1. Tệp đã sửa
| Tệp | Thay đổi |
|---|---|
| `safedrive_v4/frame_al/r_runner.py` | `READINESS` chỉ kiểm tra; uỷ quyền riêng; ranh giới thực thi tự kiểm tra quyền; `run_synthetic` |
| `safedrive_v4/frame_al/e10_analysis.py` | `load_run` fail-closed; nhãn chính thức và ghi báo cáo chỉ sau khi xác minh |
| `safedrive_v4/frame_al/e10_prereg.py` | Build / verify khoá v5; kiểm tra Git và ký tự xuống dòng trong preflight; 4 mục kiểm tra bắt buộc mới |
| `.gitignore` | Ngoại lệ đúng 3 tệp trong `src/data/` |
| `.gitattributes` | 46 dòng quy tắc, mỗi dòng một tệp |
| `tests/` | `conftest.py`, `e10_synthetic.py` (mới), `test_frame_al_e10_load.py` (mới), test của gate, runner, prereg, analysis, PRE-E10 |

Phụ thuộc (27), dữ liệu và cấu hình (1285), thư viện (11) **giống hệt** giữa v4 và v5. Trong 29 tệp mã chỉ 3 tệp trên thay đổi.
`protocol()`, seed manifest, v1–v3, E9, N3-07A, V3 và PRE-E10 (mã, kết quả) không đổi.

## 2. READINESS tách khỏi thực thi
**`READINESS`** (mặc định): kiểm tra khoá, chuỗi, toàn vẹn và đăng ký unit; tự dựng pool và tập đánh giá; so digest; trả báo cáo chỉ
gồm digest và số lượng. Hàm trả về **trước** ranh giới thực thi. Báo cáo không ghi được thành kết quả unit.

**Ranh giới `_execute_unit`** tự gọi `_require_permit`, không tin nhãn chế độ:
- `OFFICIAL`: khoá hiện hành xác minh lại, tệp uỷ quyền hợp lệ, unit đăng ký, đúng digest pool và tập đánh giá.
- `SYNTHETIC` (chỉ cho test): tập ứng viên đánh dấu synthetic; **mọi** id video và khung bắt đầu bằng `synthetic_`; không dùng seed key
  đã đăng ký; không có khoá hay uỷ quyền.
- Mọi giá trị khác bị từ chối. Một pool dev thật chỉ đổi nhãn thành synthetic cũng bị từ chối (có test).

**Uỷ quyền:** tệp JSON do người gọi truyền vào, không có đường dẫn mặc định, không mã nào tạo. Trường bắt buộc: `id="E10"`,
`action="RUN_E10"`, `code_lock_sha256` = sha của khoá hiện hành, `statement` = "I authorize running the E10 experiment under this code
lock.", `authorized_by`, `authorized_at`. Khoá mới làm mọi uỷ quyền cũ mất hiệu lực. `write_unit` yêu cầu lại đúng uỷ quyền đó.

**Bằng chứng**
- Test: ranh giới và mọi hàm huấn luyện, chấm điểm, chọn khung bị bẫy; `READINESS` không chạm bẫy nào.
- Trên khoá thật, với đầu vào thật, 4 unit (`k1_s0` … `k4_s0`): `executed=False`, không chạm bẫy nào, kể cả bẫy đặt vào hàm của
  LightGBM. Digest khớp đăng ký ở cả 4 fold.
- Trên khoá thật: OFFICIAL không uỷ quyền, uỷ quyền không tồn tại, seed key lạ, ngân sách lạ, study truyền vào: bị từ chối 5 / 5.
- Bộ quan sát trong toàn bộ test (trước và sau khi có v5): 5 lần được phép thực thi, **cả 5 là `SYNTHETIC`**; không ghi vào `e10_main`.

## 3. load_run fail-closed
Chế độ OFFICIAL: thiếu `provenance` → từ chối; cần khoá hiện hành xác minh; `provenance`, seed manifest, ngân sách và danh sách
held-out phải bằng bản đăng ký; **dựng lại** pool và tập đánh giá cho 4 fold để so digest; mảng `y`, `g`, `video` trong tệp dự đoán
phải bằng tập đánh giá dựng lại; mỗi unit phải khớp fold, seed, seed key, nhánh, ngân sách, ensemble, nhãn, khoá, mã, uỷ quyền (một
cho cả 40 unit); khung đã chọn phải thuộc pool và nhất quán với seed set, các vòng và ngân sách.

`analyse` chỉ gắn nhãn chính thức cho run đã qua xác minh, và khi đó khoá cứng bootstrap, seed và ngưỡng đã đăng ký. `write_analysis`
và `write_insufficient_report` từ chối báo cáo mang nhãn chính thức mà không có xác minh dưới khoá hiện hành. 53 test, dùng đầu vào giả
và unit giả trong thư mục tạm.

## 4. Ba tệp source được đưa lại vào Git
Nguyên nhân: dòng `data/` trong `.gitignore` khớp cả gói mã `src/data`.

| Tệp | Được nạp bởi | Trong closure / khoá | sha256 |
|---|---|---|---|
| `src/data/__init__.py` | import gói `src.data` | có (`dependency_sources`) | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `src/data/annotation_parser.py` | `dataset_loader` (`parse_annotations`: đọc nhãn) | có (`dependency_sources`) | `2e6206f3d74e6338ea9884e5033384c9af0872a2d3d6b90b25f081853bd4353b` |
| `src/data/dataset_loader.py` | `n3_07a.data.FrameStudy` (`load_dataset`) | có (`dependency_sources`) | `a947800cd1aa9e1921f8d2caebb86cb97a3638333ce760803ccaeb06fd863ae2` |

Đã `git add` (**staged, chưa commit**), blob khớp byte trên đĩa. Bốn tệp khác trong `src/data/` (`dataset_splitter`,
`dataset_statistics`, `dataset_validator`, `downloader`) **vẫn bị ignore**: E10 không phụ thuộc chúng và nằm ngoài phạm vi được duyệt.
Thư mục dữ liệu `data/` và `models/` vẫn bị ignore.

## 5. Ký tự xuống dòng và checkout sạch
46 tệp cần quy tắc: 43 tệp đã báo cáo trước, cộng 3 tệp ở mục 4. Mỗi quy tắc khớp byte hiện tại (`eol=lf` / `eol=crlf`; tệp rỗng dùng
`-text`). Không tệp nào trộn hai kiểu. Không có quy tắc cho cả repo. 16 tệp được ghim khác trong phạm vi Git đã được bảo vệ từ trước,
tổng 62.

**Cách kiểm tra (không commit):** index tạm (bản sao index thật + `git add -A`) được xuất bằng `git checkout-index` ra thư mục trống,
tức đi qua đúng bộ chuyển đổi của một checkout. Đây **không** phải `git clone` từ một commit. Index thật không đổi.

| Cấu hình | Giống từng byte |
|---|---|
| `autocrlf=true` | 62 / 62 |
| `autocrlf=false` | 62 / 62 |
| `autocrlf=input` | 62 / 62 |
| Đối chứng: `.gitattributes` / `.gitignore` cũ, `autocrlf=true` | 25 tệp đổi byte; `HEAD` không có tệp nào của `src/data` |

Trong checkout: 56 module được ghim import được chỉ từ checkout. Sau khi chép 1284 tệp dữ liệu / model cục
bộ mà Git cố ý bỏ qua (không có held-out), v1–v3, dependency closure và **khoá v5** (`READY_TO_RUN`) đều xác minh đạt.

### Danh sách 46 tệp
"Đối chứng đổi" = tệp này bị đổi byte khi dùng quy tắc cũ. Cột sha256 là giá trị trên đĩa **và** trong cả ba checkout.

| # | Tệp | Quy tắc | Trên đĩa | Đối chứng đổi | sha256 |
|---|---|---|---|---|---|
| 1 | `configs/default.yaml` | `text eol=lf` | LF | có | `f25a6543d2e384e77dd097fe83796882e0c69115b299f9e9f9181c32b3b854a3` |
| 2 | `configs/frozen_v3_hashes.json` | `text eol=crlf` | CRLF |  | `1d15d1ccf83350b9bfcc90be87f1d8e953675060f031a13c6622a54922a5d75f` |
| 3 | `docs/SAFEDRIVE_V4_E10_AMENDMENT_1.md` | `text eol=lf` | LF | có | `0e19718d7f153b8f0c74919eb808064a5d61c875b8702498c166b93f3f51a877` |
| 4 | `docs/SAFEDRIVE_V4_E10_AMENDMENT_2.md` | `text eol=lf` | LF | có | `7161677cb5d4243be8ce2def99ccfc895649a054a356e23d1ca7c76c2f275527` |
| 5 | `docs/SAFEDRIVE_V4_E10_PREREGISTRATION.md` | `text eol=lf` | LF | có | `43895da517de6faf7486e24ec22525b4ac41a722117d36aef7ccffb674c252fc` |
| 6 | `safedrive_v4/__init__.py` | `text eol=lf` | LF | có | `79052fb3ebb77f4f8d8d30f1fecda663e2cacd00263941d82bb8f8ea757625df` |
| 7 | `safedrive_v4/frame_al/__init__.py` | `text eol=lf` | LF | có | `4195398e6ca8c36d7c28a90f00706187c721f841a60f7ff5ffa04b0a484bac19` |
| 8 | `safedrive_v4/frame_al/candidates.py` | `text eol=lf` | LF | có | `eb49a981210dd9390ea3884fd1755f4d2304b75bb1945895c0eec600a8a771b7` |
| 9 | `safedrive_v4/frame_al/dev_pool.py` | `text eol=lf` | LF | có | `bd9fc12a0f768440159c0aa58b35ac0dbd9173d3188c4d8bd0499b95a7207e96` |
| 10 | `safedrive_v4/frame_al/e10_analysis.py` | `text eol=crlf` | CRLF |  | `a5e91d47f345d69e8f0d64dd7816905e09d210a7a91b80b2b221a9a6d6c6a929` |
| 11 | `safedrive_v4/frame_al/e10_prereg.py` | `text eol=crlf` | CRLF |  | `8b39a9bba7ecf2084428734bcd123ef2a469854a7e05878cf55cef7b2b8800c4` |
| 12 | `safedrive_v4/frame_al/e9_compat.py` | `text eol=lf` | LF | có | `2cfb99d3dc6c828bbaae85eb7dfd71f74d7e182f5226786a8f5e68f2d94fee2c` |
| 13 | `safedrive_v4/frame_al/explain.py` | `text eol=crlf` | CRLF |  | `e7d4d8cbee5d07ad47c7c49a9d85c78b7c790aa787ecb066d9b543d3f86e23e8` |
| 14 | `safedrive_v4/frame_al/features_adapter.py` | `text eol=lf` | LF | có | `a9f6d641d3eea1850449914bb9d8f5ab805abf186db0cfa76fe2f05379b3586d` |
| 15 | `safedrive_v4/frame_al/heldout_guard.py` | `text eol=lf` | LF | có | `a8ba03f2e66835d4a283d231321f6bfe562ea6449fd01a1b9d459cfec8d35b49` |
| 16 | `safedrive_v4/frame_al/pre_e10_diagnostic.py` | `text eol=crlf` | CRLF |  | `9cce0bc3d119e9a4965ef2045f9d9d1f9b80331b8c31464bf2797be924f3d7c0` |
| 17 | `safedrive_v4/frame_al/r_runner.py` | `text eol=crlf` | CRLF |  | `1c7df1bbaa3ad874f5cb3da7c840219158e9c6bd11fb2e0b6a178c5b1fc63d91` |
| 18 | `safedrive_v4/frame_al/scoring.py` | `text eol=crlf` | CRLF |  | `f5bb65e0a099956dc8f086e4105ffcb8fb7e653eaec0f642a1ffb487104d1a8f` |
| 19 | `safedrive_v4/frame_al/selection.py` | `text eol=crlf` | CRLF |  | `4a9de80bd117be25fbb0b607c1cf60418fb8985299c9dac25024152540ffa291` |
| 20 | `safedrive_v4/frame_al/stage.py` | `text eol=lf` | LF | có | `56a9c6366e01d1e87460bed95aa8608c5dcbaa8b3aa00b6b659ccb19b13ee365` |
| 21 | `src/__init__.py` | `-text` | rỗng |  | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| 22 | `src/data/__init__.py` | `-text` | rỗng |  | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| 23 | `src/data/annotation_parser.py` | `text eol=lf` | LF | có | `2e6206f3d74e6338ea9884e5033384c9af0872a2d3d6b90b25f081853bd4353b` |
| 24 | `src/data/dataset_loader.py` | `text eol=lf` | LF | có | `a947800cd1aa9e1921f8d2caebb86cb97a3638333ce760803ccaeb06fd863ae2` |
| 25 | `src/detection/__init__.py` | `-text` | rỗng |  | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| 26 | `src/detection/detector.py` | `text eol=lf` | LF | có | `06e5fafb6ea2b6c9ca591871ab63da4c9fe64780286532a748998913dff51073` |
| 27 | `src/evaluation/__init__.py` | `-text` | rỗng |  | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| 28 | `src/evaluation/metrics.py` | `text eol=lf` | LF | có | `aa0659b59d02268820a93dd8f5906e77dc4a4ed092c822f5dd9f690afbfbbc3c` |
| 29 | `src/features/__init__.py` | `-text` | rỗng |  | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| 30 | `src/features/ego_motion.py` | `text eol=lf` | LF | có | `18783174d0083b40b13f963e5b5373ab7ae8452e0bfc1f0d8eb6f35803f02b00` |
| 31 | `src/features/frame_diff.py` | `text eol=lf` | LF | có | `f3f05346c3500f8ce894a5786cf5cd01b48dd958246029aea10ad16f89bf2376` |
| 32 | `src/features/motion_features.py` | `text eol=lf` | LF | có | `364e5e63dab129ba458997a381fe4fc02558b9f2cd18838b2efb77758864d939` |
| 33 | `src/features/optical_flow.py` | `text eol=crlf` | CRLF |  | `8e786c902ab196b13e1c6eaf4dcc69dace12a3732cd5e0288f1302091ee59b50` |
| 34 | `src/features/relational.py` | `text eol=lf` | LF | có | `6168ae2f9a67062304c934368ae0148a8b387b08b721069ef57018da60763e91` |
| 35 | `src/features/window_features.py` | `text eol=crlf` | CRLF |  | `335dea2044ba93493d7673293ea40555e5622f0fc4e6ee564a32289785d39a2f` |
| 36 | `src/prediction/__init__.py` | `-text` | rỗng |  | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| 37 | `src/prediction/light_models.py` | `text eol=lf` | LF | có | `f26c6fddb4592e483bb9b79c4a62056b06c18f1d5917e64e3a26b11adf27f498` |
| 38 | `src/prediction/windows.py` | `text eol=crlf` | CRLF |  | `f47a06c0226455aafd52c91992eac00acb7176689cb988ad4b3178fc28370455` |
| 39 | `src/preprocessing/__init__.py` | `-text` | rỗng |  | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| 40 | `src/preprocessing/feature_cache.py` | `text eol=crlf` | CRLF |  | `032cf6adb004b67d5af1c068fb318e60d0f4a5202c3b7102f12a12dd8f58a1e7` |
| 41 | `src/realworld/__init__.py` | `text eol=lf` | LF | có | `6c63b1609bac817aaf69b5cbf7335b6cd92dff7909134103a8419d1d260672b0` |
| 42 | `src/realworld/provenance.py` | `text eol=lf` | LF | có | `33641f4c18e98882bdad92558a52fca4163fcd41d5045e34d98b63fe143bebfa` |
| 43 | `src/uncertainty/__init__.py` | `-text` | rỗng |  | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| 44 | `src/uncertainty/calibration.py` | `text eol=lf` | LF | có | `072e14231f7cba14af56bf00e706958de260c879ab829912e37ae72c4852dcdc` |
| 45 | `src/utils/__init__.py` | `-text` | rỗng |  | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| 46 | `src/utils/config.py` | `text eol=lf` | LF | có | `afacdeb6ad4f6c2a3e9dfbb47645f9279d6eb1e6cd760f9cfd78ad8c1f59ada2` |

## 6. Chuỗi khoá và SHA-256
| Khoá | Trạng thái ghi trong tệp | Hiệu lực | `lock_sha256` | sha256 của tệp |
|---|---|---|---|---|
| v1 | `FROZEN_PENDING_APPROVAL` | protocol | `41c96f8b0bcf0c356fd05dd2968e1b8dcd27dd93d5960e22c2157ad4bc7b78a2` | `ebbdd8786ab440e1219106c7a169cccf9be1af7240e4b80aaeef8e3899653d01` |
| v2 | `FROZEN_AMENDED_PENDING_CODE_LOCK` | protocol | `75bccad1704094bc64c1e87a154da5518644b5e915cda01757fbb549fbdf7c37` | `b48fa0c99498ff81db14c17c3572ab8372dc12310fb2a24c47072537d6f77b1b` |
| v3 | `FROZEN_AMENDED_PENDING_CODE_LOCK` | protocol | `861108408c3bf94bc672405f54fed8869d85505666a6a5c997b45b261d587a91` | `b998ade96ac29b1d86fdc5607286c9d44e737a51eb6738a7048c7ff81bbb3b83` |
| v4 | `READY_TO_RUN` | **đã bị thay thế, không chạy được** | `106bc527cb30771f08ca94faae537012ff23ebdb7c19dd83e69a251a4b6e8c80` | `0a4c43640ae47b376ddffbdf31deb0cc16633072db8b24c0d67dcae079f3b60a` |
| v5 | `READY_TO_RUN` | **hiện hành** | `f53fa1183faa6034de75781ed487f69fd9046c9236037694ce731ab88f85660f` | `e4a48418b645140897879e2cf6e56ef3a4bffe8f457eea955bab595d05018091` |

Tệp v4 **không bị sửa** nên vẫn ghi `READY_TO_RUN`. Nó không còn hiệu lực vì runner đòi phiên bản 5 và mã mà v4 ghim đã đổi; v5 ghi
rõ việc thay thế. Lưu ý: nếu khôi phục đúng mã cũ thời v4 thì mã cũ đó lại chấp nhận v4.

- Seed manifest: `f17a43408d8d6e5aae26429afc2e042fd51946a9f626755a0656463e4bd9933e`
- Protocol v3: `0571f622e15f83139301ca3ee2b33167d49da548b5648fa1eabce44f5b9cff66`
- Digest trạng thái được ghim (bằng trạng thái đã test): `521ca4e41f8bb15f71b616cd5e669cff7553727639571d6e013ec4a2750df73f`

**Mã được ghim (29 tệp).** Allowlist, lý do, phụ thuộc loại trừ và dependency graph không đổi so với
`SAFEDRIVE_V4_E10_CODE_LOCK_V4.md`; bản đầy đủ nằm trong tệp khoá v5.

| Tệp | sha256 |
|---|---|
| `safedrive_v4/frame_al/__init__.py` | `4195398e6ca8c36d7c28a90f00706187c721f841a60f7ff5ffa04b0a484bac19` |
| `safedrive_v4/frame_al/candidates.py` | `eb49a981210dd9390ea3884fd1755f4d2304b75bb1945895c0eec600a8a771b7` |
| `safedrive_v4/frame_al/dev_pool.py` | `bd9fc12a0f768440159c0aa58b35ac0dbd9173d3188c4d8bd0499b95a7207e96` |
| `safedrive_v4/frame_al/e10_analysis.py` | `a5e91d47f345d69e8f0d64dd7816905e09d210a7a91b80b2b221a9a6d6c6a929` |
| `safedrive_v4/frame_al/e10_prereg.py` | `8b39a9bba7ecf2084428734bcd123ef2a469854a7e05878cf55cef7b2b8800c4` |
| `safedrive_v4/frame_al/e9_compat.py` | `2cfb99d3dc6c828bbaae85eb7dfd71f74d7e182f5226786a8f5e68f2d94fee2c` |
| `safedrive_v4/frame_al/explain.py` | `e7d4d8cbee5d07ad47c7c49a9d85c78b7c790aa787ecb066d9b543d3f86e23e8` |
| `safedrive_v4/frame_al/features_adapter.py` | `a9f6d641d3eea1850449914bb9d8f5ab805abf186db0cfa76fe2f05379b3586d` |
| `safedrive_v4/frame_al/heldout_guard.py` | `a8ba03f2e66835d4a283d231321f6bfe562ea6449fd01a1b9d459cfec8d35b49` |
| `safedrive_v4/frame_al/pre_e10_diagnostic.py` | `9cce0bc3d119e9a4965ef2045f9d9d1f9b80331b8c31464bf2797be924f3d7c0` |
| `safedrive_v4/frame_al/r_runner.py` | `1c7df1bbaa3ad874f5cb3da7c840219158e9c6bd11fb2e0b6a178c5b1fc63d91` |
| `safedrive_v4/frame_al/scoring.py` | `f5bb65e0a099956dc8f086e4105ffcb8fb7e653eaec0f642a1ffb487104d1a8f` |
| `safedrive_v4/frame_al/selection.py` | `4a9de80bd117be25fbb0b607c1cf60418fb8985299c9dac25024152540ffa291` |
| `safedrive_v4/frame_al/stage.py` | `56a9c6366e01d1e87460bed95aa8608c5dcbaa8b3aa00b6b659ccb19b13ee365` |
| `safedrive_v4/n3_07a/__init__.py` | `12d9ba692fa736ced2201a14e8f2c1245a5f11c8ed751b790b6a362f02cd02fb` |
| `safedrive_v4/n3_07a/analysis.py` | `33e08e5a5f9412f151f5889a9773caad418fc554f1c0d51f882098744c42bdc7` |
| `safedrive_v4/n3_07a/data.py` | `fb80e26f0bcb087f73919c72de6a460a90b36cb44a7b3df677a9b2e87ebdf13c` |
| `safedrive_v4/n3_07a/decoded.py` | `393647d455311523e9cc26fce4c46097e914f746ef7267e498c0ae1e640a7fd9` |
| `safedrive_v4/n3_07a/evaluation.py` | `f5b80a0dc1e28d402773eba3a95c48f380c379307d1ecb5bc9c5853b57537c50` |
| `safedrive_v4/n3_07a/features.py` | `cda7dbe42c6fab94ba57e49c41d04f5145f0cfcb0bd3dcf1a8f9615aa04e87aa` |
| `safedrive_v4/n3_07a/labels.py` | `2c57e8cbfce8486c8c326a0e0dd15d01d1338cc1b0f2cea44c7017bd599dbaae` |
| `safedrive_v4/n3_07a/loop.py` | `8361a975851ce57278f2b5063b421ad1c9604f5f992cace09f79d75dfa5f14fd` |
| `safedrive_v4/n3_07a/manifest.py` | `d52b30219fac70ec7c4687dbd8445b4519a7002a86ca02f90b0e5e0ce3e91ca4` |
| `safedrive_v4/n3_07a/model.py` | `10e7ae96cbe7593a34daa0f2407bdfd5df9ec6d7e29cf88cc17832d9368fd18b` |
| `safedrive_v4/n3_07a/pilot.py` | `7155dc2d103020a6a0f717673ebdf8b9542718210c14fbecf0c821f680f0f67c` |
| `safedrive_v4/n3_07a/runner.py` | `4c0bed322566a863a40f14fb51ea152d22762c72d71a7ef4403cb92351f99bfb` |
| `safedrive_v4/n3_07a/sampler.py` | `bde3ffa2906a4ecb1c55d2d647e365078764be7f23725b590e448f2180fe0997` |
| `safedrive_v4/n3_07a/stage0.py` | `7ecb1ba5c6d56711bbc969397c33ef90894fe5e6ea9d466a32d14420c5fa1ba5` |
| `safedrive_v4/n3_07a/uncertainty.py` | `349b6bf51e573849cbf182ebbb911fda8f0841fd3cc3d7c82d2b0a9688151889` |

**14 mục kiểm tra khi tạo v5:** `tests`, `v3`, `n3_07a`, `e9`, `pre_e10`, `readiness_separated`, `git_tracking`, `line_endings`, `clean_checkout`, `dependency_closure`, `dynamic_completeness_and_official_inputs`, `protocol_chain_v3_v2_v1`, `only_approved_modules_changed`, `no_run_authorization_exists`. Tất cả `true`.

## 7. Test và preflight
| Giai đoạn | Kết quả | Thời gian | Cảnh báo |
|---|---|---|---|
| A: trước khi tạo v5 | 563 passed, 3 warnings in 1170.48s (0:19:30) | | 3 (như cũ) |
| D: v5 thật đang READY | 563 đạt | 18 phút 39 giây | 3 (như cũ) |
| D: `--preflight --with-tests` | 245 đạt; `ready_to_run: true`; `blocking: []` | 15 phút 25 giây | |

- Test E10: gate 109, load_run 53, analysis 33, prereg 18, PRE-E10 9, runner 6, E9 compatibility 4.
- E9 compatibility đến 3200 (fold 1, seed 0): `PASS`, 3100 / 3100 khung ở cả hai chiến lược. Đây là phát lại E9 bằng seed key của E9.
- Kiểm tra phụ thuộc động (engine trên dữ liệu tổng hợp, dựng đầu vào 4 fold): `PASS`. Lần chạy đầu `BLOCKED` vì test helper kéo theo
  `pytest`; helper được sửa rồi chạy lại.
- Vòng test đầu sau khi sửa: 223 đạt, 5 lỗi (dữ liệu tổng hợp không qua cold start; thông báo đổi sang v5; thứ tự fixture; preflight
  chặn đúng vì chưa sửa Git và ký tự xuống dòng). Đã sửa, không nới kiểm tra nào.
- Yêu cầu "READINESS không huấn luyện": không chạy `READINESS` cũ sau khi nhận yêu cầu. Một số test đơn vị (scoring, selection,
  explain, top_p, PRE-E10, E9 compatibility) vẫn huấn luyện trên dữ liệu dev với seed không thuộc E10 và không qua runner.

## 8. PRE-E10
Mã và kết quả PRE-E10 không đổi; `summary.json` tạo lại giống từng byte. **Đường chạy lại** của chẩn đoán gọi runner ở chế độ
`READINESS`, nay bị từ chối trước khi huấn luyện (có test). Test đánh dấu khung đã gán nhãn dùng quỹ đạo fixture thay cho runner.

## 9. Held-out
Không đọc nhãn hay giải mã held-out. Không cache hay video held-out nào bị mở trên đường E10 được truy vết. `nexar_train.csv` được đọc
cả tệp, bộ đọc bỏ ngay các dòng held-out (hành vi có từ trước). Truy cập tệp không được giám sát trong suốt toàn bộ bộ test.

## 10. Giới hạn còn lại
1. Bảo vệ áp dụng cho các đường mã của runner và phân tích. Nó không chặn được người viết lại thí nghiệm từ các hàm thư viện, giả mạo
   id synthetic, tệp uỷ quyền hay tệp unit, hoặc sửa mã.
2. Tệp uỷ quyền là kiểm soát quy trình, **không có chữ ký số**: ai có quyền ghi đều tạo được.
3. Chưa có script điều phối 40 unit. Đặt trong `frame_al/` sẽ cần khoá mới.
4. 13 tệp được ghim còn chờ commit; khoá, tài liệu và test mới cũng chưa commit.
5. Dữ liệu và model cục bộ không nằm trong Git; clone mới cần chép chúng vào thì khoá mới xác minh được.
6. Không ghim tệp nhị phân thư viện, hệ điều hành, CPU.
