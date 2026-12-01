# SafeDrive V4: E10: Hardening và code lock v4

**Ngày:** 2026-11-30. **Nhánh:** `v4-ai-core`. **Chưa commit, chưa push.**

> **ĐÃ BỊ THAY THẾ (2026-12-01):** khoá v4 không còn chạy được; khoá hiện hành là v5, xem `SAFEDRIVE_V4_E10_CODE_LOCK_V5.md`. Nội dung dưới đây là lịch sử.

**Trạng thái:** khoá v4 là `READY_TO_RUN` và xác minh đạt. **E10 CHƯA CHẠY.** `experiments/v4/e10_main/` không tồn tại.
`READY_TO_RUN` **không** phải là phép chạy E10; việc chạy cần chủ dự án duyệt riêng.

Phần allowlist, danh sách loại trừ và dependency graph dưới đây được sinh từ tệp khoá v4.

## 1. Chuỗi khoá
| Khoá | Trạng thái | `lock_sha256` | sha256 của tệp |
|---|---|---|---|
| v1 | `FROZEN_PENDING_APPROVAL` | `41c96f8b0bcf0c356fd05dd2968e1b8dcd27dd93d5960e22c2157ad4bc7b78a2` | `ebbdd8786ab440e1219106c7a169cccf9be1af7240e4b80aaeef8e3899653d01` |
| v2 | `FROZEN_AMENDED_PENDING_CODE_LOCK` | `75bccad1704094bc64c1e87a154da5518644b5e915cda01757fbb549fbdf7c37` | `b48fa0c99498ff81db14c17c3572ab8372dc12310fb2a24c47072537d6f77b1b` |
| v3 | `FROZEN_AMENDED_PENDING_CODE_LOCK` | `861108408c3bf94bc672405f54fed8869d85505666a6a5c997b45b261d587a91` | `b998ade96ac29b1d86fdc5607286c9d44e737a51eb6738a7048c7ff81bbb3b83` |
| v4 | `READY_TO_RUN` | `106bc527cb30771f08ca94faae537012ff23ebdb7c19dd83e69a251a4b6e8c80` | `0a4c43640ae47b376ddffbdf31deb0cc16633072db8b24c0d67dcae079f3b60a` |

- Seed manifest (không đổi): `f17a43408d8d6e5aae26429afc2e042fd51946a9f626755a0656463e4bd9933e`.
- Protocol v3: `0571f622e15f83139301ca3ee2b33167d49da548b5648fa1eabce44f5b9cff66`.
- Digest của trạng thái được ghim (bằng trạng thái đã test ở Giai đoạn A): `fdad1c4a4ec49d654d8bbfefb4686835f1eed97bb41c1cf78619d43844a1ba0b`.
- Xác minh trên tệp thật: bốn khoá đúng niêm phong; v4 → v3, v3 → v2, v2 → v1 đúng sha tệp. Bản sao của chuỗi thật có v2 bị sửa thì bị
  từ chối.

## 2. Mã và test đã sửa
| Tệp | Thay đổi |
|---|---|
| `safedrive_v4/frame_al/r_runner.py` | Cổng OFFICIAL, ranh giới thực thi `_execute_unit`, kiểm tra đăng ký unit, kiểm tra trước khi ghi |
| `safedrive_v4/frame_al/e10_prereg.py` | Dependency closure, allowlist, xác minh toàn vẹn, build / verify khoá v4, preflight. `protocol()` không đổi: v1–v3 vẫn khớp mã |
| `tests/conftest.py` | Hai lớp an toàn (chặn ranh giới thực thi; ẩn khoá thật) và fixture mock |
| `tests/test_frame_al_r_runner.py` | Viết lại `test_official_runs_are_refused_without_the_e10_lock` |
| `tests/test_frame_al_e10_prereg.py` | Viết lại 3 test còn lại |
| `tests/test_frame_al_e10_gate.py` | Mới: 81 test cho cổng chặn, closure và việc ghi kết quả |

`e10_analysis.py`, 15 tệp `n3_07a` và mọi tệp trong `src/`, `configs/` không bị sửa.

## 3. Cổng OFFICIAL
Thứ tự, tất cả trước huấn luyện và inference:
1. Khoá v4: niêm phong, chuỗi tệp, `READY_TO_RUN`, hash `frame_al`, phiên bản khoá, không còn điểm protocol mở, đủ kiểm tra bắt buộc.
2. Chuỗi protocol v3 → v2 → v1 được xác minh lại; protocol và seed manifest khớp.
3. Toàn vẹn: 29 tệp, phụ thuộc, dữ liệu / cấu hình và thư viện.
4. Không nhận `study` hay `prepared` truyền từ ngoài.
5. Đăng ký unit: fold, seed, seed key, ngân sách, nhánh (đúng thứ tự), 5 thành viên ensemble, định nghĩa nhãn, hằng số sampler.
6. Pool tự dựng: digest, số khung, đặc trưng giống từng bit với E9; digest tập đánh giá.

`write_unit` lặp lại bước 1–3 và 5, đối chiếu digest, chỉ ghi vào `experiments/v4/e10_main/`. Kết quả không phải OFFICIAL không được
ghi vào thư mục đó. Mọi sai lệch đều bị từ chối; không giá trị nào được tự thay.

"Branch" trong yêu cầu được hiểu là **nhánh thí nghiệm (arm)**: `random`, `top_p`, `uh`.

## 4. Allowlist

### 4.1 Gói khoá toàn bộ: 29 tệp

| Tệp | sha256 |
|---|---|
| `safedrive_v4/frame_al/__init__.py` | `4195398e6ca8c36d7c28a90f00706187c721f841a60f7ff5ffa04b0a484bac19` |
| `safedrive_v4/frame_al/candidates.py` | `eb49a981210dd9390ea3884fd1755f4d2304b75bb1945895c0eec600a8a771b7` |
| `safedrive_v4/frame_al/dev_pool.py` | `bd9fc12a0f768440159c0aa58b35ac0dbd9173d3188c4d8bd0499b95a7207e96` |
| `safedrive_v4/frame_al/e10_analysis.py` | `aa6532e4d1b37eb6abfa2f6caa365d426f89305cb3c8d78601b0c0e7162fd00a` |
| `safedrive_v4/frame_al/e10_prereg.py` | `e5eb10f6bb28964e63e016c4f508358d09d7e028d3ef9c2bdadc803d239be72b` |
| `safedrive_v4/frame_al/e9_compat.py` | `2cfb99d3dc6c828bbaae85eb7dfd71f74d7e182f5226786a8f5e68f2d94fee2c` |
| `safedrive_v4/frame_al/explain.py` | `e7d4d8cbee5d07ad47c7c49a9d85c78b7c790aa787ecb066d9b543d3f86e23e8` |
| `safedrive_v4/frame_al/features_adapter.py` | `a9f6d641d3eea1850449914bb9d8f5ab805abf186db0cfa76fe2f05379b3586d` |
| `safedrive_v4/frame_al/heldout_guard.py` | `a8ba03f2e66835d4a283d231321f6bfe562ea6449fd01a1b9d459cfec8d35b49` |
| `safedrive_v4/frame_al/pre_e10_diagnostic.py` | `9cce0bc3d119e9a4965ef2045f9d9d1f9b80331b8c31464bf2797be924f3d7c0` |
| `safedrive_v4/frame_al/r_runner.py` | `f1a29ad3573405325aba302328a65f379b464e28501e2c52a2db93e8205b3417` |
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

### 4.2 Phụ thuộc trong repo: 27 tệp

| Tệp | Loại | Lý do | sha256 |
|---|---|---|---|
| `safedrive_v4/__init__.py` | package-init | parent package of the locked packages | `79052fb3ebb77f4f8d8d30f1fecda663e2cacd00263941d82bb8f8ea757625df` |
| `src/__init__.py` | package-init | executed on import | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `src/data/__init__.py` | package-init | executed on import | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `src/data/annotation_parser.py` | labels | parses the annotation CSV (oracle and evaluation labels) | `2e6206f3d74e6338ea9884e5033384c9af0872a2d3d6b90b25f081853bd4353b` |
| `src/data/dataset_loader.py` | data | FrameStudy: video records / dev list | `a947800cd1aa9e1921f8d2caebb86cb97a3638333ce760803ccaeb06fd863ae2` |
| `src/detection/__init__.py` | package-init | executed on import | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `src/detection/detector.py` | features-import | vehicle classes imported by motion_features (no detector is run) | `06e5fafb6ea2b6c9ca591871ab63da4c9fe64780286532a748998913dff51073` |
| `src/evaluation/__init__.py` | package-init | executed on import | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `src/evaluation/metrics.py` | evaluation | nexar_map: the primary metric | `aa0659b59d02268820a93dd8f5906e77dc4a4ed092c822f5dd9f690afbfbbc3c` |
| `src/features/__init__.py` | package-init | executed on import | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `src/features/ego_motion.py` | features | ego layout used by window / relational features | `18783174d0083b40b13f963e5b5373ab7ae8452e0bfc1f0d8eb6f35803f02b00` |
| `src/features/frame_diff.py` | features | frame-difference channel list used by window_features | `f3f05346c3500f8ce894a5786cf5cd01b48dd958246029aea10ad16f89bf2376` |
| `src/features/motion_features.py` | features | motion channel list used by window_features | `364e5e63dab129ba458997a381fe4fc02558b9f2cd18838b2efb77758864d939` |
| `src/features/optical_flow.py` | features-import | flow feature names, part of MOTION_FEATURES | `8e786c902ab196b13e1c6eaf4dcc69dace12a3732cd5e0288f1302091ee59b50` |
| `src/features/relational.py` | features | derives the rel_none channels from cached tracks | `6168ae2f9a67062304c934368ae0148a8b387b08b721069ef57018da60763e91` |
| `src/features/window_features.py` | features | model inputs: window feature matrices (pool and evaluation) | `335dea2044ba93493d7673293ea40555e5622f0fc4e6ee564a32289785d39a2f` |
| `src/prediction/__init__.py` | package-init | executed on import | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `src/prediction/light_models.py` | model | make_model('lgbm') and GBM_PARAMS: model creation | `f26c6fddb4592e483bb9b79c4a62056b06c18f1d5917e64e3a26b11adf27f498` |
| `src/prediction/windows.py` | evaluation | window indexing and the evaluation window sampler | `f47a06c0226455aafd52c91992eac00acb7176689cb988ad4b3178fc28370455` |
| `src/preprocessing/__init__.py` | package-init | executed on import | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `src/preprocessing/feature_cache.py` | data | loads the per-video feature caches | `032cf6adb004b67d5af1c068fb318e60d0f4a5202c3b7102f12a12dd8f58a1e7` |
| `src/realworld/__init__.py` | package-init | executed on import | `6c63b1609bac817aaf69b5cbf7335b6cd92dff7909134103a8419d1d260672b0` |
| `src/realworld/provenance.py` | integrity-gate | V3 eligibility / feature-configuration check | `33641f4c18e98882bdad92558a52fca4163fcd41d5045e34d98b63fe143bebfa` |
| `src/uncertainty/__init__.py` | package-init | executed on import | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `src/uncertainty/calibration.py` | evaluation-import | imported at module level by evaluation.metrics | `072e14231f7cba14af56bf00e706958de260c879ab829912e37ae72c4852dcdc` |
| `src/utils/__init__.py` | package-init | executed on import | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `src/utils/config.py` | config | load_config / resolve: which config and files are read | `afacdeb6ad4f6c2a3e9dfbb47645f9279d6eb1e6cd760f9cfd78ad8c1f59ada2` |

### 4.3 Dữ liệu và cấu hình: 1285 tệp
**1276 cache đặc trưng dev** (`data/processed/features/clean/*.npz`), mỗi tệp một sha256 trong khoá. Digest gộp:
`eede96f195bad8e034e64daae2bfb3ffcd9162497141757c71ade51629a1f4cb`. Lý do: `candidate_digest` chỉ băm đặc trưng của pool,
còn `eval_set_sha256` chỉ băm id, thời điểm và nhãn; **không digest nào bao phủ đặc trưng đánh giá**.

| Tệp còn lại | sha256 |
|---|---|
| `configs/default.yaml` | `f25a6543d2e384e77dd097fe83796882e0c69115b299f9e9f9181c32b3b854a3` |
| `configs/frozen_v3_hashes.json` | `1d15d1ccf83350b9bfcc90be87f1d8e953675060f031a13c6622a54922a5d75f` |
| `data/annotations/nexar_train.csv` | `08c4a82dd2720f8e55ff5e4287716d89990e321f6f967407d9778ac67437df23` |
| `data/processed/n3_07a/heldout_video_sha256.json` | `102f2a80fb83ca37947965e1b032ab46e27ffc13cdd9be86baf6dc4917f4bd71` |
| `data/processed/splits_full.json` | `49654f7d93aeba25bbd0c24ed06ecbf432f203f4419ad373cb86547c699e9c09` |
| `experiments/v4/e10_preregistration/seed_manifest.json` | `0c3e6206ba898fdb82a5dea420199e446319800e0fea9fc8e76c87d8fa50f6bc` |
| `models/safedrive_v3/bundle.json` | `a9225d21c5f92c497de3a2020d1000d01da70f48330b300f7153ea52b3b1213f` |
| `models/safedrive_v3/model.pkl` | `0ec042c91d971e5225ffaa036d692b2e1a8d76238dd6339cedb08b07779a8f82` |
| `models/yolov8n.pt` | `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36` |

### 4.4 Thư viện (phải khớp chính xác)
| Thư viện | Phiên bản | Lý do |
|---|---|---|
| python | 3.12.10 | trình thông dịch |
| numpy | 2.5.4 | all array computation and random generators |
| scipy | 1.18.1 | rankdata in the sampler; Wilcoxon in the analysis |
| scikit-learn | 1.9.1 | average precision; LightGBM sklearn wrapper |
| lightgbm | 4.7.0 | model training and prediction |
| pandas | 2.3.3 | candidate tables, grouping order, annotation parsing |
| PyYAML | 6.0.3 | configuration parsing |
| joblib | 1.6.0 | scikit-learn / LightGBM dependency |
| threadpoolctl | 3.8.0 | scikit-learn thread control |
| opencv-python | 5.1.0.95 | imported at module level by the feature modules |
| opencv-python-headless | 5.1.0.95 | same cv2 namespace |

## 5. Đã kiểm tra nhưng loại khỏi khoá
| Mã nguồn | Lý do |
|---|---|
| `safedrive_v4/config.py` | only imported inside n3_07a.manifest._resolve and n3_07a.decoded; neither is called on the E10 path (decoded proxies belong to E9 strategies) |
| `src/features/extractor.py` | only reachable through candidates.default_extractor (feature extraction from a user video); E10 reads the dev feature caches, whose bytes are hashed in the lock |
| `src/features/visual_features.py` | only reachable through candidates.default_extractor (feature extraction from a user video); E10 reads the dev feature caches, whose bytes are hashed in the lock |
| `src/preprocessing/frame_extractor.py` | only reachable through candidates.default_extractor (feature extraction from a user video); E10 reads the dev feature caches, whose bytes are hashed in the lock |
| `src/preprocessing/frame_sampler.py` | only reachable through candidates.default_extractor (feature extraction from a user video); E10 reads the dev feature caches, whose bytes are hashed in the lock |
| `src/preprocessing/video_reader.py` | only reachable through candidates.default_extractor (feature extraction from a user video); E10 reads the dev feature caches, whose bytes are hashed in the lock |
| `src/tracking/__init__.py` | only reachable through candidates.default_extractor (feature extraction from a user video); E10 reads the dev feature caches, whose bytes are hashed in the lock |
| `src/tracking/tracker.py` | only reachable through candidates.default_extractor (feature extraction from a user video); E10 reads the dev feature caches, whose bytes are hashed in the lock |
| `src/uncertainty/mc_dropout.py` | only imported inside light_models.summarize_probs, which no E10 module calls |
| `src/utils/device.py` | only reachable through candidates.default_extractor (feature extraction from a user video); E10 reads the dev feature caches, whose bytes are hashed in the lock |
| `src/utils/logging_utils.py` | only reachable through candidates.default_extractor (feature extraction from a user video); E10 reads the dev feature caches, whose bytes are hashed in the lock |

| Thư viện | Lý do |
|---|---|
| torch / torchvision / ultralytics | perception stack used only for feature extraction (excluded path); not loaded |
| xgboost / catboost | other make_model kinds; the registered model is 'lgbm'; not loaded |
| streamlit / altair | annotation / app UI; not in the static or traced E10 import graph |
| psutil / pyarrow / narwhals / rich / attrs / cloudpickle / charset-normalizer | loaded incidentally by other libraries; no E10 code calls them; E10 inputs are numpy arrays and a CSV read with the default pandas parser |
| python-dateutil / pytz / tzdata / setuptools | import-time dependencies; E10 does no date or packaging computation |

Annotation UI, `pages/`, `ui/`, Streamlit và Altair không xuất hiện trong đồ thị import tĩnh hay trong truy vết thực thi.

## 6. Dependency graph
Đồ thị import tĩnh từ `r_runner` và `e10_analysis`, **gồm cả import bên trong hàm**. `(f)` nghĩa là import nằm trong hàm f; `[X]` nghĩa
là đích bị loại (mục 5). Cạnh tới `__init__.py` của gói cha được lược bỏ. Bản đầy đủ nằm trong `code_lock.static_import_graph`.

```
v4/frame_al/candidates.py
    -> src/features/extractor.py [X] (default_extractor)
    -> src/realworld/provenance.py (frozen_feature_config_ok)
    -> src/utils/config.py (default_extractor)
    -> src/utils/device.py [X] (default_extractor)
    -> v4/frame_al/features_adapter.py
    -> v4/frame_al/heldout_guard.py
    -> v4/n3_07a/data.py
    -> v4/n3_07a/features.py (_build)
    -> v4/n3_07a/labels.py
v4/frame_al/dev_pool.py
    -> v4/frame_al/candidates.py
    -> v4/n3_07a/features.py (pool_candidates)
v4/frame_al/e10_analysis.py
    -> src/evaluation/metrics.py (weighted_ap_parity_check)
    -> src/utils/config.py (_resolve)
    -> v4/frame_al/heldout_guard.py (load_run)
    -> v4/n3_07a/analysis.py
    -> v4/n3_07a/evaluation.py
v4/frame_al/e10_prereg.py
    -> src/preprocessing/feature_cache.py (dev_cache_files)
    -> src/realworld/provenance.py (provenance)
    -> src/utils/config.py (_resolve)
    -> src/utils/config.py (dev_cache_files)
    -> v4/frame_al/dev_pool.py (pool_digests)
    -> v4/frame_al/pre_e10_diagnostic.py (preflight)
    -> v4/frame_al/r_runner.py (build_code_lock)
    -> v4/frame_al/r_runner.py (provenance)
    -> v4/n3_07a/data.py (pool_digests)
    -> v4/n3_07a/manifest.py (provenance)
v4/frame_al/heldout_guard.py
    -> src/utils/config.py (_resolve)
    -> src/utils/config.py (build_registry)
v4/frame_al/pre_e10_diagnostic.py
    -> src/utils/config.py (main)
    -> src/utils/config.py (summarise)
    -> v4/frame_al/dev_pool.py
    -> v4/frame_al/r_runner.py
    -> v4/frame_al/scoring.py
    -> v4/frame_al/selection.py
    -> v4/frame_al/stage.py
    -> v4/n3_07a/data.py (main)
    -> v4/n3_07a/sampler.py
    -> v4/n3_07a/uncertainty.py (math_check)
v4/frame_al/r_runner.py
    -> src/utils/config.py (check_official)
    -> src/utils/config.py (check_output)
    -> src/utils/config.py (run_unit)
    -> v4/frame_al/dev_pool.py
    -> v4/frame_al/e10_prereg.py (check_official)
    -> v4/frame_al/e10_prereg.py (check_registration)
    -> v4/frame_al/scoring.py
    -> v4/frame_al/selection.py
    -> v4/frame_al/stage.py
    -> v4/n3_07a/data.py (_build_inputs)
    -> v4/n3_07a/evaluation.py (_build_inputs)
    -> v4/n3_07a/evaluation.py (_execute_unit)
    -> v4/n3_07a/sampler.py (check_registration)
v4/frame_al/scoring.py
    -> src/utils/config.py (_resolve)
    -> v4/frame_al/candidates.py (_current_feature_config)
    -> v4/frame_al/stage.py (score)
    -> v4/n3_07a/features.py (feature_schema)
    -> v4/n3_07a/features.py (score)
    -> v4/n3_07a/loop.py
    -> v4/n3_07a/manifest.py (locked_code_hashes)
    -> v4/n3_07a/model.py
    -> v4/n3_07a/uncertainty.py
v4/frame_al/selection.py
    -> v4/frame_al/heldout_guard.py (select_batch)
    -> v4/frame_al/stage.py
    -> v4/n3_07a/sampler.py
v4/frame_al/stage.py
    -> v4/n3_07a/sampler.py
v4/n3_07a/analysis.py
    -> v4/n3_07a/evaluation.py
    -> v4/n3_07a/evaluation.py (unit_values)
v4/n3_07a/data.py
    -> src/data/dataset_loader.py (__init__)
    -> src/prediction/windows.py (eval_windows)
    -> src/preprocessing/feature_cache.py (__init__)
    -> src/preprocessing/feature_cache.py (feats)
    -> src/utils/config.py (__init__)
    -> v4/n3_07a/labels.py
v4/n3_07a/decoded.py
    -> v4/config.py [X] (load)
    -> v4/config.py [X] (main)
    -> v4/n3_07a/data.py (main)
    -> v4/n3_07a/features.py (main)
v4/n3_07a/evaluation.py
    -> src/evaluation/metrics.py (evaluate)
    -> src/features/window_features.py (__init__)
    -> v4/n3_07a/features.py (__init__)
v4/n3_07a/features.py
    -> src/features/motion_features.py (cache_proxies)
    -> src/features/window_features.py (frame_matrix)
    -> src/prediction/windows.py (frame_matrix)
    -> src/utils/config.py (bundle_spec)
v4/n3_07a/loop.py
    -> v4/n3_07a/decoded.py (prepare)
    -> v4/n3_07a/evaluation.py (run_unit)
    -> v4/n3_07a/features.py
    -> v4/n3_07a/model.py
    -> v4/n3_07a/sampler.py
    -> v4/n3_07a/uncertainty.py
v4/n3_07a/manifest.py
    -> v4/config.py [X] (_resolve)
v4/n3_07a/model.py
    -> src/prediction/light_models.py (fit)
v4/n3_07a/sampler.py
    -> v4/n3_07a/data.py
src/data/dataset_loader.py
    -> src/data/annotation_parser.py
src/evaluation/metrics.py
    -> src/uncertainty/calibration.py
src/features/extractor.py [X]
    -> src/features/ego_motion.py
    -> src/features/frame_diff.py
    -> src/features/motion_features.py
    -> src/features/optical_flow.py
    -> src/features/visual_features.py [X]
    -> src/preprocessing/feature_cache.py
    -> src/preprocessing/frame_extractor.py [X]
    -> src/preprocessing/frame_sampler.py [X]
    -> src/preprocessing/video_reader.py [X]
    -> src/tracking/tracker.py [X]
    -> src/utils/config.py
    -> src/utils/device.py [X]
    -> src/utils/logging_utils.py [X]
src/features/motion_features.py
    -> src/detection/detector.py
    -> src/features/optical_flow.py
src/features/relational.py
    -> src/features/ego_motion.py
src/features/window_features.py
    -> src/features/ego_motion.py
    -> src/features/frame_diff.py
    -> src/features/motion_features.py
    -> src/features/relational.py
    -> src/prediction/windows.py
    -> src/preprocessing/feature_cache.py
src/prediction/light_models.py
    -> src/uncertainty/calibration.py (choose_calibration)
    -> src/uncertainty/mc_dropout.py [X] (summarize_probs)
src/prediction/windows.py
    -> src/data/dataset_loader.py
    -> src/preprocessing/feature_cache.py
src/preprocessing/frame_extractor.py [X]
    -> src/preprocessing/video_reader.py [X]
src/realworld/provenance.py
    -> src/features/window_features.py (compute)
    -> src/utils/config.py
src/tracking/tracker.py [X]
    -> src/detection/detector.py
```

**Kiểm tra đầy đủ bằng truy vết động** (đường thực thi `READINESS`, dựng đầu vào chính thức cho fold 1–4, nạp phân tích): 49 module
repo và 1285 tệp dữ liệu, không thiếu tệp nào trong khoá. Ngoại lệ duy nhất được phân loại riêng là `e10_protocol_lock_v3.json`, được
ghim qua chuỗi khoá. Lần chạy đầu của script báo `BLOCKED` vì tệp này; quy tắc phân loại được sửa rồi chạy lại. 21 thư viện được nạp
đều đã phân loại. Không mở cache hay video held-out nào trên đường này.

## 7. Kiểm tra
| Giai đoạn | Lệnh | Kết quả | Thời gian | Cảnh báo |
|---|---|---|---|---|
| Trước hardening | toàn bộ test | 399 đạt | 17 phút 09 giây | 3 |
| A (trước khi có v4) | toàn bộ test | 480 đạt | 16 phút 53 giây | 3 (như cũ) |
| C (v4 thật đang READY) | toàn bộ test + plugin quan sát | 480 đạt | 16 phút 03 giây | 3 (như cũ) |
| C | `--preflight --with-tests` | 162 đạt; `ready_to_run: true`; `blocking: []` | 13 phút 50 giây | — |

- **G1, G2, ngưỡng 8 / 32:** nằm trong `test_frame_al_e10_analysis.py` và `test_frame_al_e10_prereg.py`, đạt ở cả hai giai đoạn.
- **E9 compatibility** (fold 1, seed 0, đến 3200): `PASS`; `I1_random` và `I2_uncertainty` đều khớp 3100 / 3100 khung.
- **Đầu vào chính thức fold 1–4:** digest pool và tập đánh giá khớp đăng ký; đặc trưng pool giống từng bit với E9. Không huấn luyện.

### Bằng chứng test không chạy E10
- Plugin quan sát gắn **dưới** lớp chặn, trong lần chạy toàn bộ test khi v4 đang READY: **6 lần thực thi thật, cả 6 ở chế độ
  `READINESS`**; không có lần `OFFICIAL` nào; không có thao tác ghi dưới `e10_main`. Plugin không quan sát tiến trình con của preflight;
  tiến trình đó vẫn dùng lớp chặn trong `conftest`.
- Trên khoá thật, với ranh giới thực thi và bước dựng đầu vào đã bị thay bằng bẫy: cả 40 unit đăng ký qua được hàm kiểm tra đăng ký
  (chỉ kiểm tra), 6 / 6 yêu cầu sai bị từ chối, bẫy không bị chạm.

## 8. Bảo toàn
- So với hash trước hardening, trong 43 tệp được theo dõi chỉ `r_runner.py` và `e10_prereg.py` thay đổi.
- E9, N3-07A, `src/`, `pages/`, `ui/`, `configs/`, `models/`, `app.py` không khác `HEAD`. Hai mô hình V3 `eligible`.
- PRE-E10: `summary.json` tạo lại giống từng byte.
- Khoá v1–v3, protocol và seed manifest không đổi.
- **Held-out:** không đọc nhãn, không giải mã. `nexar_train.csv` được băm theo byte thô; bộ đọc đã khoá phân tích cả tệp rồi bỏ ngay
  các dòng held-out (hành vi có từ trước). Truy cập tệp không được giám sát trong suốt toàn bộ bộ test.

## 9. Giới hạn còn lại (chưa sửa)
1. **`READINESS` không bị cổng chặn.** Gọi `run_unit` ở chế độ `READINESS` với seed key đã đăng ký vẫn tính được cùng kết quả (mang
   nhãn "not evidence", không ghi được vào `e10_main`). Việc không xem trước kết quả E10 hiện dựa vào quy trình.
2. **Quyền chạy không được cưỡng chế bằng mã.** Khi khoá đã `READY_TO_RUN`, mã nào gọi chế độ `OFFICIAL` với đúng thông số đều chạy
   được. Phê duyệt riêng là ràng buộc quy trình.
3. **Chưa có script điều phối 40 unit.** Đặt trong `frame_al/` sẽ làm khoá không còn xác minh được (cần khoá mới). Đặt ngoài đó thì
   script không bị ghim, nhưng mỗi unit vẫn phải qua cổng.
4. **Phân tích:** `load_run` chỉ đối chiếu digest pool và tập đánh giá khi được truyền `provenance`; khi chạy phân tích phải truyền.
5. **3 tệp `src/data/*.py` không nằm trong Git** vì dòng `data/` của `.gitignore` (có từ trước). Khoá ghim hash của chúng, nhưng bản
   clone mới sẽ thiếu.
6. **Ký tự xuống dòng:** `core.autocrlf=true`; 43 tệp được ghim nằm trong phạm vi Git chưa có `-text`, trong đó 23 tệp đang là LF. Một
   lần checkout mới có thể đổi byte và làm khoá không xác minh được. Nên thêm quy tắc `-text` **trước khi** commit.
7. **Dữ liệu cục bộ:** cache, nhãn, split và model không nằm trong Git; chúng chỉ được bảo vệ bằng hash.
8. **Không ghim:** tệp nhị phân của thư viện (chỉ ghim phiên bản), hệ điều hành, CPU. Tính tái lập từng bit mới được kiểm chứng trên
   máy này.
