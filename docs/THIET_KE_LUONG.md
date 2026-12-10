# SafeDrive AI V4: Thiết kế luồng

Tài liệu này mô tả các luồng chính của bản chốt **v4.0-final** bằng sơ đồ Mermaid. GitHub và VS Code (Markdown Preview, có
extension Mermaid) đều hiển thị được. Mỗi sơ đồ ghi rõ file code tương ứng.

Đọc kèm [HUONG_DAN_TIEP_NHAN_DU_AN.md](HUONG_DAN_TIEP_NHAN_DU_AN.md) (thuật ngữ, bản đồ thư mục) và
[SAFEDRIVE_V4_ARCHITECTURE.md](SAFEDRIVE_V4_ARCHITECTURE.md) (chi tiết kiến trúc).

---

## 1. Luồng tổng thể

```mermaid
flowchart LR
    A["Video dashcam<br/>file hoặc camera"] --> B["V3 nhận thức<br/>YOLOv8n + ByteTrack<br/>src/detection, src/tracking"]
    B --> C["V3 đặc trưng<br/>optical flow, ego motion,<br/>28 chuyển động + 18 tương tác<br/>src/features"]
    C --> D["V3 dự đoán<br/>cửa sổ 1 s, 528 đặc trưng<br/>LightGBM x5 + Platt<br/>src/prediction"]
    B --> E["V4 scene graph<br/>+ ổn định APPROACHING<br/>safedrive_v4/scene_graph"]
    C --> E
    E --> F["V4 suy luận<br/>luật R01-R10 + KG<br/>subjective logic<br/>safedrive_v4/reasoning"]
    D -- "xác suất p, bất định MI" --> G["V4 chính sách cảnh báo<br/>5 trạng thái<br/>safedrive_v4/warning/policy.py"]
    F -- "bằng chứng KG, độ tin cậy (chỉ hiển thị)" --> G
    G --> H["Giải thích<br/>chuỗi đồ thị + TreeSHAP<br/>safedrive_v4/explainability"]
    G --> I["Bộ nhớ sự kiện<br/>vết bằng chứng niêm phong,<br/>clip 5 s trước / sau<br/>safedrive_v4/event_memory"]
    H --> J["App Streamlit<br/>localhost:8502<br/>safedrive_v4/app"]
    I --> J
```

**Nguyên tắc thiết kế:**
- **V3 đóng băng:** xác suất rủi ro p luôn do mô hình v3 sinh ra. V4 không huấn luyện lại hay thay mô hình.
- **V4 bổ sung, không thay thế:** scene graph, suy luận và giải thích giúp **hiểu vì sao**, nhưng không quyết định thay p (audit
  C1: độ tin cậy SL không được dùng làm cổng chặn).
- **Nhân quả:** mỗi bước chỉ dùng dữ liệu tới thời điểm hiện tại. Không nhìn trước tương lai.

---

## 2. Luồng xử lý một bước 0.1 s (`V4Pipeline.step`)

File: [safedrive_v4/pipeline.py](../safedrive_v4/pipeline.py).

```mermaid
sequenceDiagram
    autonumber
    participant In as Đầu vào bước s
    participant SG as SceneGraphBuilder
    participant ST as ApproachingEdgeReplacer
    participant RE as UncertainReasoningEngine
    participant M as Mô hình v3 (LightGBM x5)
    participant P as WarningPolicy
    participant X as Giải thích + Trace

    In->>SG: track (id, lớp, khung bao), biến đổi camera M, kênh cảnh
    SG-->>ST: Snapshot (nút, cạnh, bằng chứng)
    ST->>ST: thay cạnh APPROACHING bằng bản ổn định (g thô, trung vị 5 bước)
    ST-->>RE: Snapshot đã ổn định
    RE-->>In: phát hiện rủi ro, bằng chứng KG, độ tin cậy nhận thức
    In->>M: cửa sổ đặc trưng v3 (1 s) + kênh SG/KG
    M-->>P: p (xác suất rủi ro), MI (bất định ensemble)
    In->>P: chất lượng đầu vào (tối, đứng hình, mờ, ...)
    P-->>X: mức cảnh báo + lý do
    alt mức mới là MODERATE hoặc HIGH
        X->>X: TreeSHAP + chuỗi đồ thị, niêm phong EvidenceTrace
    end
    X-->>In: dòng timeline (t, p, mức, độ tin cậy, bằng chứng)
```

**Độ trễ đo được** (chạy live, mỗi bước): phát hiện và bám vết khoảng 15–22 ms; đặc trưng khoảng 10–14 ms; scene graph và suy
luận khoảng 1–6 ms; tổng khoảng 25–36 ms. Như vậy đủ cho nhịp 10 bước mỗi giây.

---

## 3. Luồng quyết định cảnh báo (`WarningPolicy.decide`)

File: [safedrive_v4/warning/policy.py](../safedrive_v4/warning/policy.py).

```mermaid
flowchart TD
    S(["Bước mới: p, MI, chất lượng đầu vào"]) --> Q{"Đầu vào hỏng?<br/>tối, cháy sáng, đứng hình, mờ, mất khung"}
    Q -- có --> DG["DEGRADED_INPUT<br/>xoá bộ đếm, không diễn giải p"]
    Q -- không --> K{"3 bước liên tiếp<br/>p >= ngưỡng HIGH (10 FA/h)?"}
    K -- có --> H["HIGH"]
    K -- không --> K2{"3 bước liên tiếp<br/>p >= ngưỡng MODERATE (20 FA/h)?"}
    K2 -- có --> MO["MODERATE"]
    K2 -- không --> L["LOW"]
    H -. "nhánh tuỳ chọn, TẮT trong sản phẩm" .-> W1{"Bất định cao?<br/>(MI > mi_max hoặc OOD)"}
    W1 -. có .-> HC["HIGH + cờ thận trọng<br/>vẫn HIỂN THỊ, không bao giờ giấu rủi ro cao"]
    MO -. "nhánh tuỳ chọn, TẮT" .-> W2{"Bất định cao?"}
    L -.-> W2
    W2 -. có .-> IE["INSUFFICIENT_EVIDENCE"]
```

**Ghi chú:**
- Ngưỡng được đặt trên dữ liệu **dev** (dự đoán out-of-fold), theo ngân sách báo động giả mỗi giờ. `V4Pipeline` lấy ngưỡng
  `@20FA` và `@10FA`, k = 3 bước liên tiếp.
- **Trong sản phẩm hiện tại**, `V4Pipeline` không truyền `mi_max` và truyền `ood = None`. Vì vậy nhánh nét đứt không chạy, và
  các mức thực tế là LOW, MODERATE, HIGH hoặc DEGRADED_INPUT. Trạng thái INSUFFICIENT_EVIDENCE và cờ thận trọng có trong code
  và test, nhưng chưa được bật vì chưa được kiểm chứng (entropy ensemble AUROC 0.71 là tín hiệu tốt nhất nhưng chưa nối vào).
- **Không dùng làm điều kiện quyết định:**
  - độ tin cậy nhận thức (subjective logic) chỉ để hiển thị (audit C1, AUROC 0.52);
  - OOD không được nối vào (audit H1);
  - cổng bằng chứng KG (H4) có trong code nhưng **tắt** mặc định.

---

## 4. Luồng Live Driving Assistant (đa luồng)

Files: [safedrive_v4/app/live.py](../safedrive_v4/app/live.py),
[views/1_Live_Driving_Assistant.py](../safedrive_v4/app/views/1_Live_Driving_Assistant.py),
[src/live/capture.py](../src/live/capture.py), [src/live/engine.py](../src/live/engine.py).

```mermaid
flowchart LR
    subgraph T1["Luồng capture (CaptureThread)"]
        CAM["Camera hoặc video demo<br/>30 fps, tốc độ thật"] --> LAST["Khung mới nhất<br/>(chỉ giữ 1 khung)"]
    end
    subgraph T2["Luồng xử lý v4-live, nhịp 10 Hz"]
        LAST --> ENG["LiveEngine v3<br/>detect, track, đặc trưng, p"]
        ENG --> PIPE["V4Pipeline.step<br/>(p_external từ v3)"]
        PIPE --> EVT{"MODERATE / HIGH?"}
        EVT -- "bắt đầu / kéo dài" --> EP["Mở / cập nhật sự kiện<br/>EventRecorder: clip 5 s trước, 5 s sau"]
        EVT -- "kết thúc" --> SAVE["Đóng sự kiện → EventStore (mã hoá)"]
        PIPE --> STATE["state + overlay<br/>(khung bao, mức, p)"]
    end
    subgraph T3["Luồng hiển thị"]
        LAST --> MJ["Máy chủ MJPEG<br/>127.0.0.1:8503, khoảng 27 fps<br/>khung gốc + overlay bước gần nhất"]
        STATE --> MJ
        STATE --> PANEL["Bảng thông số Streamlit<br/>cập nhật 2 Hz"]
    end
    MJ --> BR["Trình duyệt<br/>localhost:8502"]
    PANEL --> BR
    T2 -- "Stop" --> TRIP["TripStore: timeline, traces,<br/>tracks, replay.npz"]
```

**Thiết kế chính:**
- **Đường cảnh báo không chờ hiển thị.** Luồng xử lý chạy độc lập; hiển thị chỉ đọc trạng thái mới nhất.
- **Hiển thị mượt tách khỏi phân tích.** Video phát ở tốc độ gốc; khung bao cập nhật 10 lần mỗi giây theo bước phân tích.
- **Camera chỉ mở khi bấm Start.** Mọi cổng chỉ nghe trên localhost.
- **Đứt luồng quá 1 s** thì đặt lại tracker và pipeline, vì lịch sử track không còn hợp lệ.

---

## 5. Luồng phân tích video (Video Analysis, offline)

Files: [safedrive_v4/app/core.py](../safedrive_v4/app/core.py) (`analyze_video`, `run_trip`).

```mermaid
flowchart TD
    V["File video"] --> FX["FeatureExtractor v3<br/>YOLO + ByteTrack + flow + ego motion<br/>→ VideoFeatures (10 Hz)"]
    FX --> PV["V4Pipeline.process_video<br/>chạy step cho từng bước"]
    PV --> TL["Timeline mức rủi ro<br/>+ EvidenceTrace cho mỗi khởi phát cảnh báo"]
    TL --> EV["Gom các bước MODERATE / HIGH<br/>thành sự kiện"]
    EV --> ST["EventStore: lưu sự kiện<br/>+ clip 5 s trước / sau (nếu ổ mã hoá đã mount)"]
    TL --> TS["TripStore: meta, timeline, traces, tracks"]
    ST --> UI["Các trang: Scene Graph, Risk Explanation,<br/>Near-Miss Memory, Trip Report"]
    TS --> UI
```

---

## 6. Luồng gán nhãn và xem lại sự kiện

```mermaid
flowchart LR
    E["Sự kiện tự động<br/>(potential_near_miss, risk_event, uncertain)"] --> R["Người xem lại<br/>Near-Miss Memory"]
    R --> C{"Xác nhận"}
    C --> NM["near_miss / collision<br/>(kèm bằng chứng)"]
    C --> FA["normal: báo động giả"]
    NM --> AN["Annotation Intelligence<br/>nhiều người gán nhãn, đồng thuận,<br/>nhật ký nối chuỗi hash"]
    FA --> AN
    AN --> EX["Xuất dữ liệu gán nhãn<br/>safedrive_v4/annotation/export.py"]
```

---

## 7. Luồng nghiên cứu (đăng ký trước)

Áp dụng cho mọi thí nghiệm so sánh của lõi AI (vòng 1, vòng 2) và N3-07A (E9, E10).

```mermaid
flowchart TD
    G["Giả thuyết + tiêu chí đạt<br/>+ cách phân tích"] --> LK["KHOÁ bản đăng ký<br/>SHA-256"]
    LK --> SP["Chia dữ liệu DEV<br/>DEV80 (chọn) + hộp khoá (chấm 1 lần)"]
    SP --> AA["Phụ lục kiểm tra<br/>(tiêm lỗi, tình huống tổng hợp)"]
    AA --> SEL["Chọn cấu hình trên DEV80<br/>(cross-fit, quy tắc chọn định sẵn)"]
    SEL --> FZ["Đóng băng cấu hình<br/>SHA-256"]
    FZ --> LB["Chấm hộp khoá MỘT LẦN<br/>(script từ chối lần 2)"]
    LB --> DEC{"Đạt mọi tiêu chí?"}
    DEC -- có --> PR["Đưa vào sản phẩm<br/>ví dụ: ổn định APPROACHING"]
    DEC -- không --> NEG["Commit như kết quả âm tính<br/>không sửa bản đăng ký"]
    HO[("Held-out<br/>KHÔNG BAO GIỜ đọc khi phát triển<br/>HeldOutGuard chặn")] -.- SP
```

---

## 8. Bảng tra nhanh: luồng nào nằm ở file nào

| Luồng | Điểm vào | File chính |
|---|---|---|
| Một bước xử lý | `V4Pipeline.step` | `safedrive_v4/pipeline.py` |
| Cả video (offline) | `V4Pipeline.process_video`, `analyze_video`, `run_trip` | `safedrive_v4/pipeline.py`, `safedrive_v4/app/core.py` |
| Live | `V4LiveController.start` / `_run` | `safedrive_v4/app/live.py` |
| Hiển thị live mượt | `V4LiveController.stream_url`, `display_frame` | `safedrive_v4/app/live.py` |
| Scene graph | `SceneGraphBuilder.update`, `ApproachingEdgeReplacer.apply` | `safedrive_v4/scene_graph/` |
| Suy luận | `UncertainReasoningEngine.evaluate` | `safedrive_v4/reasoning/uncertain_engine.py` |
| Cảnh báo | `WarningPolicy.decide` | `safedrive_v4/warning/policy.py` |
| Giải thích | `shap_tree.explain`, `graph_explain.chains` | `safedrive_v4/explainability/` |
| Sự kiện | `EventStore.save`, `EvidenceTrace.seal` | `safedrive_v4/event_memory/` |
| Video demo | `render` | `scripts/render_v4_demo.py` |
