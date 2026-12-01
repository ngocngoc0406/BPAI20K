# SafeDrive V4: E10: Tái lập từ Git, script điều phối 40 unit và code lock v6

**Ngày:** 2026-12-01. **Nhánh:** `v4-ai-core`. Commit cuối cùng **chưa tạo**; chỉ có các commit kiểm chứng trên nhánh phụ `verify/*`. **Chưa push.**

> **ĐÃ BỊ THAY THẾ (2026-12-01):** khoá v6 không còn chạy được; khoá hiện hành là v7, xem `SAFEDRIVE_V4_E10_CODE_LOCK_V7.md`.
> Lý do: clone sạch của v6 bị BLOCKED vì `FrameStudy` cần các video dev gốc trong `data/raw/nexar`. Nội dung dưới đây là lịch sử.

**Trạng thái:** khoá v6 là `READY_TO_RUN`. **E10 CHƯA CHẠY.** **Không có tệp uỷ quyền chạy.** `experiments/v4/e10_main/` không
tồn tại. `READY_TO_RUN` không phải là phép chạy.

## 1. Vì sao có v6
1. **Lỗ hổng của v5, do clone sạch phát hiện.** `R.check_official()` gọi `verify_amendment_2()`. Hàm này đi theo chuỗi xuống
   `verify()` rồi `provenance()`, nơi kiểm tra V3 eligibility cho **cả hai** model: `models/safedrive_v3` và
   `models/safedrive_v3_stabilized`. Thư mục thứ hai không nằm trong Git và cũng không được v5 ghim. Vì vậy một clone sạch có đủ
   artifact theo v5 vẫn không xác minh được khoá. Kết quả là **BLOCKED**, không phải PASS.
2. **Script điều phối 40 unit** nằm trong `safedrive_v4/frame_al/`, tức trong phạm vi khoá, nên cần khoá mới.

Tệp v5 được giữ nguyên. Mã hiện tại yêu cầu `version == 6` và `previous_lock_file == v5`, nên **v4 và v5 không còn chạy được**.

## 2. Thay đổi so với v5
| Phần | Thay đổi |
|---|---|
| `frame_al/e10_orchestrator.py` | **mới**; điều phối 40 unit (mục 3) |
| `frame_al/r_runner.py` | chỉ đường dẫn khoá và yêu cầu phiên bản: v6, `previous_lock_file` là v5 |
| `frame_al/e10_prereg.py` | `LOCK_V6`; entry point thêm orchestrator; `ARTIFACT_TREES` thêm `models/safedrive_v3_stabilized`; mục kiểm tra bắt buộc mới `orchestrator_safety`; `_v5_chain_ok`; preflight báo BLOCKED (thay vì crash) khi thiếu tệp cục bộ |
| artifact được ghim | thêm đúng 2 tệp: `models/safedrive_v3_stabilized/bundle.json` và `model.pkl` |
| 27 dependency, 11 thư viện, 1283 artifact cũ | không đổi |

Không đổi: protocol v1–v3, seed manifest, E9, N3-07A, V3, PRE-E10 (mã và kết quả), model, threshold, nhãn, held-out.

## 3. Script điều phối `e10_orchestrator.py`
- **Lệnh:** `plan` (chỉ kiểm tra), `readiness` (READINESS cho 40 unit, không ghi gì) và `run --authorization FILE`.
- **Không có tuỳ chọn nào** cho fold, seed, seed key, nhánh, ngân sách, kích thước ensemble hay thư mục kết quả. Tất cả lấy từ
  protocol v3 và seed manifest; tham số lạ bị từ chối.
- **Trước mỗi unit và trước khi ghi kết quả:** kiểm tra lại khoá (toàn vẹn đầy đủ) và uỷ quyền. Cả hai phải trùng với lúc bắt đầu.
- **Mọi unit đều qua runner:** `r_runner.run_unit` và `write_unit`, nơi kiểm tra lại đăng ký, digest và đầu ra.
- **Nhật ký** `orchestrator_journal.jsonl`: chỉ ghi thêm, các mục nối chuỗi bằng hash. Nhật ký ghi hash khoá, uỷ quyền, mã nguồn,
  orchestrator, plan, thư viện và nền tảng, cùng hash tệp kết quả của từng unit.
- **Kết thúc:** ghi `orchestrator_run_manifest.json`; không bao giờ ghi đè.
- **Dừng ngay ở lỗi đầu tiên.** Lỗi được ghi vào nhật ký; không tự thử lại, không thay cấu hình, không bỏ qua, không xoá gì.
- **Chạy tiếp một lượt đã dừng** (một lệnh `run` mới, với cùng khoá và uỷ quyền): chỉ bỏ qua unit có tệp khớp nhật ký và qua được
  bước kiểm tra đầu ra. Gặp tệp dở, tệp không có trong nhật ký, tệp đã bị sửa, tệp lạ, hoặc tệp khoá chặn (`.orchestrator.guard`)
  còn sót thì dừng trước khi thực thi bất cứ gì.
- **Không** phân tích kết quả, không in metric, không tự đọc nhãn hay held-out. Script chỉ import `e10_prereg` và `r_runner`.
- **Giới hạn:** nhật ký không có chữ ký số. Nó phát hiện thay đổi vô tình hoặc dở dang, không chống được làm giả có chủ đích.

## 4. Artifact ngoài Git
`experiments/v4/e10_preregistration/external_artifacts.json` liệt kê 1299 tệp (khoảng 273 MB) mà clone cần nhận riêng:
- 1276 cache đặc trưng dev;
- tệp nhãn CSV;
- 2 tệp dữ liệu;
- 5 tệp model;
- 15 tệp kết quả PRE-E10.

Không có tệp held-out nào. `scripts/e10_artifacts.py` có ba lệnh:
- `verify`: chạy **trước** preflight; thiếu hoặc sai một tệp thì BLOCKED.
- `provide --source DIR`: kiểm tra hash của mọi tệp trước khi chép tệp đầu tiên, và kiểm tra lại sau khi chép.
- `export`: tạo danh sách; không ghi đè.

Hash của artifact trong khoá được đối chiếu với khoá hiện hành, và `summary.json` của PRE-E10 với protocol lock v3. Vì vậy sửa danh
sách không thể khiến công cụ chấp nhận byte khác cho các tệp đó. Tệp nhãn CSV chứa cả các dòng held-out (parser bỏ chúng ngay khi
đọc), nên **không được phân phối lại**.

## 5. Bằng chứng trước khi khoá
| Mục kiểm tra | Kết quả |
|---|---|
| Toàn bộ test | 608 passed, 3 warnings (vẫn 3 cảnh báo cũ); tệp không đổi trong lúc chạy |
| Probe | thực thi được phép `{"SYNTHETIC": 6}`; không ghi gì vào `e10_main` |
| Test orchestrator | 41 passed (dữ liệu và runner tổng hợp; một test dùng engine thật trên dữ liệu tổng hợp) |
| Tách READINESS khỏi thực thi | 31 passed |
| E9 compatibility, fold 1, seed 0, đến 3200 | PASS, 3100/3100 ở cả hai chiến lược |
| Kiểm tra động, gồm cả các tệp cổng kiểm tra đọc | PASS: 52 module đều được ghim; 0 lượt đọc chưa phân loại; 0 tệp held-out bị mở; input chính thức của fold 1–4 khớp đăng ký |
| Clone sạch trước khi khoá (commit `a12c60e5`) | 63/63 tệp giống từng byte với `autocrlf` = `true`, `false`, `input`; 57 module import chỉ từ clone |
| Chuỗi v3 → v2 → v1, V3, N3-07A, E9, PRE-E10 | đạt |

## 6. Khoá
| Khoá | `lock_sha256` | SHA-256 của tệp |
|---|---|---|
| **v6** | `9c9c9a186a84410880bb91efb35959d23789650c3585aed534b8e6d3cd404fe3` | `3ae5d7759487d4224e7dcf050d009434ad50783c41c997de192ee44689cb2918` |
| v5 (đã thay thế) | `f53fa1183faa6034de75781ed487f69fd9046c9236037694ce731ab88f85660f` | `e4a48418b645140897879e2cf6e56ef3a4bffe8f457eea955bab595d05018091` |
| v4 (đã thay thế) | `106bc527cb30771f08ca94faae537012ff23ebdb7c19dd83e69a251a4b6e8c80` | `0a4c43640ae47b376ddffbdf31deb0cc16633072db8b24c0d67dcae079f3b60a` |
| v3 | `861108408c3bf94bc672405f54fed8869d85505666a6a5c997b45b261d587a91` | `b998ade96ac29b1d86fdc5607286c9d44e737a51eb6738a7048c7ff81bbb3b83` |
| v2 | `75bccad1704094bc64c1e87a154da5518644b5e915cda01757fbb549fbdf7c37` | `b48fa0c99498ff81db14c17c3572ab8372dc12310fb2a24c47072537d6f77b1b` |
| v1 | `41c96f8b0bcf0c356fd05dd2968e1b8dcd27dd93d5960e22c2157ad4bc7b78a2` | `ebbdd8786ab440e1219106c7a169cccf9be1af7240e4b80aaeef8e3899653d01` |

Digest của manifest được ghim: `b249913a5ddae4602f364698817a0dc0477314a2145a38adc5e996e4e821301d`. Khoá ghim 30 tệp mã, 27
dependency source, 1287 artifact và 11 thư viện.

## 7. Chạy E10 sau này (chỉ khi chủ dự án phê duyệt riêng)
1. `python scripts/e10_artifacts.py verify` phải PASS.
2. `python -m safedrive_v4.frame_al.e10_prereg --preflight --with-tests` phải báo `ready_to_run: true`.
3. Chủ dự án tự viết tệp uỷ quyền, gắn với `lock_sha256` của v6.
4. `python -m safedrive_v4.frame_al.e10_orchestrator run --authorization <tệp>`.

Không bước nào trong số này đã được thực hiện.
