"""AI-assisted annotation (machine PROPOSALS, never human labels) for N3-07A K3 clips and the night round-2 images.

  python -m scripts.auto_annotate audit                 # data inventory -> data/auto_annotation/audit.json
  python -m scripts.auto_annotate k3 [--limit N]        # 2 independent machine pipelines on the 200 K3 clips
  python -m scripts.auto_annotate night                 # night round-2 proposals (+ validation of the same procedure on round 1)
  python -m scripts.auto_annotate qc                    # quality checks, review queue, review.html, manifest
  python -m scripts.auto_annotate all [--limit N]
  python -m scripts.auto_annotate ingest <review.csv>   # import decisions exported from review.html (the ONLY way to HUMAN_VERIFIED)

Output (git-ignored): data/auto_annotation/{k3_ai_proposals, night_r2_ai_proposals, tracking, motion_analysis, uncertain_cases,
human_review_queue, annotation_manifest.json, quality_report.json}.

Integrity rules (asserted or enforced in code):
  * every label carries status AI_PROPOSED / UNCERTAIN / UNKNOWN; HUMAN_VERIFIED is set only by `ingest` from a reviewer's file;
  * the two K3 pipelines (A, B) are two MACHINE configurations, not two annotators; they are never written into the K3 sheets,
    never copied into data/n3_k3/goi_A|goi_B, and the K3 study (k3_pipeline) never reads them;
  * K3 proposals do not use V3 / rel2 / any risk score (K3 measures how well model-derived proxies match humans: using a model to
    propose the labels would be circular) and do not read the coordinator key (K2 groups, source videos);
  * night proposals must NOT be pre-loaded into the round-2 CVAT task: round 2 compares yolov8n with yolo11m, so model-made boxes
    shown to annotators would bias the ground truth towards the model;
  * raw data is only read. Thresholds of the rules are fixed constants below, set from unlabelled distributions (no human label).
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import html
import json
import platform
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

OUT = ROOT / "data/auto_annotation"
K3 = ROOT / "data/n3_k3"
K3_CLIPS = K3 / "goi_A/clips"
R2 = ROOT / "data/n3_night_r2"
R1_IMAGES = ROOT / "data/n3_night/goi_A1/images"
VERSION = "auto_annotate 1.0"
STATUSES = ("AI_PROPOSED", "HUMAN_VERIFIED", "UNCERTAIN", "UNKNOWN")
K3_FIELDS = {"difficulty": ("1", "2", "3", "4", "5"), "lighting": ("good", "low", "very_low", "glare"),
             "small_objects": ("none", "some", "many"), "occlusion": ("none", "partial", "heavy"), "motion_blur": ("none", "mild", "severe")}
NIGHT_CLASSES = ["Pedestrian", "Bicycle", "Car", "Motorcycle", "Bus", "Truck"]
COCO2NIGHT = {"person": "Pedestrian", "bicycle": "Bicycle", "car": "Car", "motorcycle": "Motorcycle", "bus": "Bus", "truck": "Truck"}

# ---- rule constants (fixed before any output was inspected against people; no human label exists) ----
BORDER = 24                         # px cropped from each side of K3 frames (the red border marks the frame to judge)
LIGHT_A = (70.0, 35.0)              # median luma: >= 70 good, >= 35 low, else very_low
GLARE_A = 0.005                     # largest saturated (>= 250) blob, fraction of frame -> glare
LIGHT_B = (80.0, 40.0)              # mean HSV-V
GLARE_B = 0.005                     # largest bright (V >= 250) blob fraction, counted only when the rest of the frame is dark (median V < 100)
BLUR_A = (60.0, 20.0)               # contrast-normalised Laplacian variance x 1000: >= 60 none, >= 20 mild, else severe
BLUR_B = (0.75, 0.50)               # target-frame sharpness / median sharpness of frames within +-0.5 s: >= .75 none, >= .50 mild, else severe
SMALL_H = 36                        # A: box height < 36 px (720p) = small
SMALL_AREA = 1500                   # B: box area < 1500 px^2 = small
OCC_A = (0.15, 0.5)                 # max IoA between road-user boxes
OCC_B = (0.15, 0.5)                 # max fraction of a farther box (depth) covered by nearer boxes
MARGIN = 0.15                       # a value within +-15 % of a threshold is "near the boundary" -> lower confidence
CORRIDOR = (0.30, 0.70, 0.45)       # ego corridor: bottom-centre x in [.30, .70] W and bottom y > .45 H
TTC_YES, TTC_CUTIN, TTC_NO = 1.5, 3.0, 4.0
SUSTAIN = 5                         # frames a hazard criterion must hold
NIGHT_MIN_AREA = 1000               # round-1 consensus rule ignores boxes < 1000 px^2
NIGHT_STRONG = 0.15                 # yolo11m-only box is AI_PROPOSED if conf >= threshold + 0.15


# ------------------------------------------------------------------ utilities
def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def ahash(img, w=16, h=9) -> int:
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (w, h), interpolation=cv2.INTER_AREA)
    bits = (g > g.mean()).ravel()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def iou_xyxy(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = w * h
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def ioa_xyxy(a, b):
    """intersection / area of the smaller box"""
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    m = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return w * h / m if m > 0 else 0.0


def xywh2xyxy(b):
    return (b[0], b[1], b[0] + b[2], b[1] + b[3])


def near(v, thresholds, rel=MARGIN):
    return any(abs(v - t) <= rel * abs(t) for t in thresholds)


def device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def weights(name):
    from night_detector_ideas import fetch
    return fetch(name)


def models_info():
    import torch
    import ultralytics
    info = {"python": platform.python_version(), "torch": torch.__version__, "ultralytics": ultralytics.__version__,
            "opencv": cv2.__version__, "numpy": np.__version__}
    for m in ("yolov8n", "yolo11m"):
        p = ROOT / f"models/{m}.pt"
        info[f"{m}.pt_sha256"] = sha_file(p) if p.exists() else None
    info["depth_model"] = "depth-anything/Depth-Anything-V2-Small-hf (relative disparity)"
    info["tracker"] = "Ultralytics ByteTrack (bytetrack.yaml) + project ClassStabilizer"
    info["optical_flow"] = "OpenCV DIS (preset FAST) at 320x180"
    return info


def label(value, status, confidence, method, evidence, reason="", **extra):
    assert status in STATUSES and status != "HUMAN_VERIFIED", "machine code can never write HUMAN_VERIFIED"
    return {"label": value, "status": status, "confidence": round(float(confidence), 3), "annotation_method": method,
            "evidence": evidence, "reason": reason, "review_status": "pending", **extra}


# ------------------------------------------------------------------ audit
def audit():
    t0 = time.perf_counter()
    res = {"created": datetime.now().isoformat(timespec="seconds")}
    # K3
    clipsA, clipsB = sorted(K3_CLIPS.glob("*.mp4")), sorted((K3 / "goi_B/clips").glob("*.mp4"))
    same = [a.name for a in clipsA] == [b.name for b in clipsB] and all(sha_file(a) == sha_file(K3 / "goi_B/clips" / a.name) for a in clipsA)
    k3 = {"clips": len(clipsA), "packages_A_B_identical_clips": same, "frames": 0, "fps": Counter(), "resolution": Counter(),
          "broken": [], "no_red_border": [], "md5_duplicates": [], "near_duplicate_target_frames": []}
    md5, hashes = defaultdict(list), {}
    for p in clipsA:
        md5[hashlib.md5(p.read_bytes()).hexdigest()].append(p.stem)
        fr, fps = read_clip(p)
        if len(fr) < 30:
            k3["broken"].append(p.stem)
            continue
        k3["frames"] += len(fr)
        k3["fps"][round(fps)] += 1
        k3["resolution"][f"{fr[0].shape[1]}x{fr[0].shape[0]}"] += 1
        tgt = red_frames(fr)
        if not tgt:
            k3["no_red_border"].append(p.stem)
        else:
            hashes[p.stem] = ahash(inner(fr[tgt[len(tgt) // 2]]))
    k3["md5_duplicates"] = [v for v in md5.values() if len(v) > 1]
    ks = sorted(hashes)
    k3["near_duplicate_target_frames"] = [(a, b) for i, a in enumerate(ks) for b in ks[i + 1:] if hamming(hashes[a], hashes[b]) <= 6]
    sheet = list(csv.DictReader((K3 / "annotator_sheet.csv").open(encoding="utf-8-sig")))
    k3["sheet_rows"] = len(sheet)
    k3["sheet_task_ids_match_clip_names"] = sorted(r["task_id"] for r in sheet) == sorted(p.stem for p in clipsA)
    k3["human_sheets_returned"] = sorted(str(p.relative_to(ROOT)) for p in (K3 / "coordinator").glob("returned*/**/*.csv"))
    k3["fps"], k3["resolution"] = dict(k3["fps"]), dict(k3["resolution"])
    res["k3"] = k3
    # night round 2 (+ round 1 images)
    imgs = sorted((R2 / "anh").glob("*.jpg"))
    nh = {p.name: ahash(cv2.imread(str(p))) for p in imgs}
    r1 = {p.name: ahash(cv2.imread(str(p))) for p in sorted(R1_IMAGES.glob("*.jpg"))}
    md5n = defaultdict(list)
    for p in imgs:
        md5n[hashlib.md5(p.read_bytes()).hexdigest()].append(p.name)
    res["night_r2"] = {"images": len(imgs), "resolution": dict(Counter(f"{cv2.imread(str(p)).shape[1]}x{cv2.imread(str(p)).shape[0]}" for p in imgs)),
                       "md5_duplicates": [v for v in md5n.values() if len(v) > 1],
                       "near_duplicates_within_r2": [(a, b) for i, a in enumerate(sorted(nh)) for b in sorted(nh)[i + 1:] if hamming(nh[a], nh[b]) <= 6],
                       "near_duplicates_vs_round1": [(a, b) for a in nh for b in r1 if hamming(nh[a], r1[b]) <= 6],
                       "labels_returned": sorted(p.name for p in (R2 / "returned").glob("*") if p.is_dir()) if (R2 / "returned").exists() else [],
                       "cvat_classes": [c["name"] for c in json.loads((R2 / "cvat_labels.json").read_text(encoding="utf-8"))],
                       "round1_images": len(r1)}
    # dev videos (labels already exist: Nexar event times). Held-out is not loaded.
    from compare_y11m_v3 import make_study
    st = make_study("data/processed/features")
    assert not st.test and not st.test_ext
    dev = sorted(st.dev)
    dur = [float(st.feats[v].times[-1]) for v in dev if v in st.feats]
    res["dev"] = {"videos": len(dev), "positives": int(sum(st.recs[v].label for v in dev)),
                  "hours": round(sum(dur) / 3600, 2), "feature_cache_missing": [v for v in dev if v not in st.feats],
                  "video_file_missing": [v for v in dev if not Path(st.recs[v].path).exists()],
                  "existing_labels": "Nexar time_of_event / time_of_alert per positive video (human, from the dataset)",
                  "predictions_available": {s: sum((ROOT / f"data/processed/{d}" / f"{v}.{e}").exists() for v in dev)
                                            for s, d, e in (("rel2", "features_rel2", "npy"), ("depth_dino_flow", "features_vis", "npz"))},
                  "note": "dev videos already carry human event labels; no AI proposal is generated for them"}
    res["docs"] = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "docs").glob("N3_*.md"))
    res["seconds"] = round(time.perf_counter() - t0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "audit.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: (v if k != "dev" else {kk: vv for kk, vv in v.items() if not isinstance(vv, list) or len(vv) < 5}) for k, v in res.items()},
                     ensure_ascii=False, default=str)[:3000])


# ------------------------------------------------------------------ K3: frame-level measurements
def read_clip(p: Path):
    c = cv2.VideoCapture(str(p))
    fps = c.get(cv2.CAP_PROP_FPS) or 30.0
    fr = []
    while True:
        ok, f = c.read()
        if not ok:
            break
        fr.append(f)
    return fr, fps


def red_frames(fr):
    out = []
    for i, f in enumerate(fr):
        b = f[:4].reshape(-1, 3).mean(0)
        if b[2] - b[1] > 100 and b[2] - b[0] > 100:
            out.append(i)
    return out


def inner(f):
    return f[BORDER:-BORDER, BORDER:-BORDER]


def light_A(f):
    g = cv2.cvtColor(inner(f), cv2.COLOR_BGR2GRAY)
    med = float(np.median(g))
    n, lab, stats, _ = cv2.connectedComponentsWithStats((g >= 250).astype(np.uint8), 8)
    blob = float(stats[1:, cv2.CC_STAT_AREA].max() / g.size) if n > 1 else 0.0
    if blob >= GLARE_A:
        v = "glare"
    else:
        v = "good" if med >= LIGHT_A[0] else ("low" if med >= LIGHT_A[1] else "very_low")
    return v, {"median_luma": round(med, 1), "largest_saturated_blob": round(blob, 4)}, near(med, LIGHT_A) or near(blob, [GLARE_A])


def light_B(f):
    hsv = cv2.cvtColor(inner(f), cv2.COLOR_BGR2HSV)
    V, S = hsv[..., 2].astype(float), hsv[..., 1]
    mv = float(V.mean())
    m = (V >= 250).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    blob = float(stats[1:, cv2.CC_STAT_AREA].max() / m.size) if n > 1 else 0.0
    rest = float(np.median(V[m == 0])) if (m == 0).any() else 255.0
    glare = blob >= GLARE_B and rest < 100           # a bright source against a dark scene (headlights, low sun); a bright sky is not glare
    v = "glare" if glare else ("good" if mv >= LIGHT_B[0] else ("low" if mv >= LIGHT_B[1] else "very_low"))
    return v, {"mean_V": round(mv, 1), "largest_bright_blob": round(blob, 4), "median_V_rest": round(rest, 1)}, near(mv, LIGHT_B) or (rest < 100 and near(blob, [GLARE_B]))


def sharp_lap(f):
    g = cv2.cvtColor(cv2.resize(inner(f), (640, 360), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    return float(cv2.Laplacian(g, cv2.CV_32F).var() / (g.std() ** 2 + 1.0) * 1000.0)


def sharp_ten(f):
    g = cv2.cvtColor(cv2.resize(inner(f), (640, 360), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    return float((gx ** 2 + gy ** 2).mean() / (g.mean() ** 2 + 1.0))


def bucket3(v, hi, lo, names=("none", "mild", "severe")):
    return names[0] if v >= hi else (names[1] if v >= lo else names[2])


def count_bucket(n):
    return "none" if n == 0 else ("some" if n <= 2 else "many")


def occ_bucket(v, th):
    return "none" if v < th[0] else ("partial" if v < th[1] else "heavy")


LIGHT_PEN = {"good": 0.0, "low": 1.0, "very_low": 2.0, "glare": 1.5}
BLUR_PEN = {"none": 0.0, "mild": 0.75, "severe": 1.5}
SMALL_PEN = {"none": 0.0, "some": 0.5, "many": 1.0}
OCC_PEN = {"none": 0.0, "partial": 0.5, "heavy": 1.0}


class Depth:
    HW = (252, 448)

    def __init__(self):
        import torch
        from transformers import AutoModelForDepthEstimation
        self.torch = torch
        self.dev = device()
        self.m = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf").to(self.dev).eval()
        if self.dev == "cuda":
            self.m = self.m.half()

    def __call__(self, f):
        t = self.torch
        a = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (self.HW[1], self.HW[0]), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        a = (a - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        x = t.from_numpy(a).permute(2, 0, 1)[None].to(self.dev)
        x = x.half() if self.dev == "cuda" else x
        with t.no_grad():
            d = self.m(pixel_values=x).predicted_depth.float()
        d = t.nn.functional.interpolate(d[:, None], (f.shape[0], f.shape[1]), mode="bilinear")[0, 0]
        return d.cpu().numpy()                                   # relative disparity, larger = closer


def occlusion_depth(boxes, disp):
    """max fraction of a box covered by boxes that are nearer (higher median disparity)"""
    if len(boxes) < 2:
        return 0.0
    H, W = disp.shape
    med = []
    for b in boxes:
        x0, y0, x1, y1 = [int(round(v)) for v in b]
        r = disp[max(y0, 0):max(min(y1, H), y0 + 1), max(x0, 0):max(min(x1, W), x0 + 1)]
        med.append(float(np.median(r)) if r.size else 0.0)
    best = 0.0
    for i, b in enumerate(boxes):
        x0, y0, x1, y1 = [int(round(v)) for v in b]
        w, h = max(x1 - x0, 1), max(y1 - y0, 1)
        m = np.zeros((h, w), bool)
        for j, c in enumerate(boxes):
            # only a distinct box (not a duplicate of the same object) that is clearly nearer can occlude
            if j != i and iou_xyxy(b, c) < 0.5 and med[j] > med[i] + 0.1 * (np.ptp(disp) + 1e-6):
                m[max(int(c[1]) - y0, 0):max(min(int(c[3]) - y0, h), 0), max(int(c[0]) - x0, 0):max(min(int(c[2]) - x0, w), 0)] = True
        best = max(best, float(m.mean()))
    return best


def track_array(tracker, frames):
    tracker.reset()
    rows = []
    for i, f in enumerate(frames):
        for d in tracker.update(f, i):
            rows.append([i, d.track_id, d.cls, d.conf, *d.xyxy])
    return np.array(rows, dtype=np.float64).reshape(-1, 8)


def ego_flow(frames, step=3):
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    out, prev = [], None
    for i in range(0, len(frames), step):
        g = cv2.cvtColor(cv2.resize(frames[i], (320, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        if prev is not None:
            fl = dis.calc(prev, g, None)
            out.append([i, float(np.median(fl[..., 0])), float(np.median(fl[..., 1])), float(np.median(np.hypot(fl[..., 0], fl[..., 1])))])
        prev = g
    return out


def hazard(tr, fps, W, H, light):
    """Auxiliary hazard descriptor from tracks only (scale-expansion TTC proxy, cut-in). NOT part of the K3 protocol."""
    per = defaultdict(list)
    for r in tr:
        if r[1] >= 0:
            per[int(r[1])].append(r)
    win = max(int(round(0.5 * fps)), 5)
    events, tracks = [], {}
    for tid, rows in per.items():
        a = np.array(rows)
        if len(a) < win:
            continue
        f = a[:, 0]
        cx, by = (a[:, 4] + a[:, 6]) / 2 / W, a[:, 7] / H
        s = np.sqrt(np.maximum((a[:, 6] - a[:, 4]) * (a[:, 7] - a[:, 5]), 1.0))
        incor = (cx > CORRIDOR[0]) & (cx < CORRIDOR[1]) & (by > CORRIDOR[2])
        ttc = np.full(len(a), np.inf)
        for k in range(win - 1, len(a)):
            sl = slice(k - win + 1, k + 1)
            slope = np.polyfit(f[sl] / fps, s[sl], 1)[0]
            if slope > 1e-6:
                ttc[k] = s[k] / slope
        lat = np.polyfit(f / fps, cx, 1)[0]
        area_growth = np.polyfit(f / fps, np.log(s), 1)[0]
        cut = False
        if (~incor[: len(a) // 2]).mean() > 0.7 and incor[-win:].mean() > 0.7 and by[-1] > 0.5:
            cut = True
        crit = (incor & (ttc < TTC_YES)) | (cut & incor & (ttc < TTC_CUTIN))
        run, first = 0, None
        for k, c in enumerate(crit):
            run = run + 1 if c else 0
            if run >= SUSTAIN and first is None:
                first = int(f[k - SUSTAIN + 1])
        cls = int(Counter(a[:, 2].astype(int)).most_common(1)[0][0])
        direction = "approaching" if area_growth > 0.15 else ("receding" if area_growth < -0.15 else "stable")
        if abs(lat) > 0.08:
            direction += "+" + ("moving_right" if lat > 0 else "moving_left")
        fin = ttc[np.isfinite(ttc)]
        tracks[tid] = {"class": cls, "frames": [int(f[0]), int(f[-1])], "in_corridor_frac": round(float(incor.mean()), 2),
                       "min_ttc_s": round(float(np.quantile(fin, 0.2)), 2) if len(fin) else None,   # robust minimum (20th percentile)
                       "direction": direction, "cut_in": cut}
        if first is not None:
            events.append({"track_id": tid, "first_frame": first, "type": "cut_in" if cut else "closing_lead"})
    if events:
        e = min(events, key=lambda x: x["first_frame"])
        return "YES", e, tracks
    corr = [t for t in tracks.values() if t["in_corridor_frac"] > 0.3]
    if light != "very_low" and all((t["min_ttc_s"] is None or t["min_ttc_s"] > TTC_NO) for t in corr):
        return "NO", None, tracks
    return "UNCERTAIN", None, tracks


def scene_graph(boxes, classes, disp, W, H, max_n=8):
    """pairwise spatial relations among the largest road users at the target frame (2-D boxes + relative depth)"""
    idx = sorted(range(len(boxes)), key=lambda i: -(boxes[i][2] - boxes[i][0]) * (boxes[i][3] - boxes[i][1]))[:max_n]
    med = []
    for i in idx:
        x0, y0, x1, y1 = [int(round(v)) for v in boxes[i]]
        r = disp[max(y0, 0):max(y1, y0 + 1), max(x0, 0):max(x1, x0 + 1)] if disp is not None else np.zeros(1)
        med.append(float(np.median(r)) if r.size else 0.0)
    nodes = []
    for k, i in enumerate(idx):
        b = boxes[i]
        cx = (b[0] + b[2]) / 2 / W
        lane = "ego_lane" if CORRIDOR[0] < cx < CORRIDOR[1] and b[3] / H > CORRIDOR[2] else ("left" if cx < 0.5 else "right")
        nodes.append({"id": k, "class": classes[i], "box": [round(v, 1) for v in b], "lane": lane, "rel_disparity": round(med[k], 3)})
    edges = []
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            ba, bb = boxes[idx[a]], boxes[idx[b]]
            rel = ["left_of" if (ba[0] + ba[2]) < (bb[0] + bb[2]) else "right_of"]
            if disp is not None:
                rel.append("nearer_than" if med[a] > med[b] else "farther_than")
            if ioa_xyxy(ba, bb) > 0.1:
                rel.append("overlaps")
            edges.append({"a": a, "b": b, "rel": rel})
    return {"nodes": nodes, "edges": edges}


def merge_cat(field, a, b, na, nb, method, ev):
    if a is None or b is None:
        return label(None, "UNKNOWN", 0.0, method, ev, "không đọc được khung cần đánh giá")
    if a == b:
        conf = 0.6 if (na or nb) else 0.8
        return label(a, "AI_PROPOSED", conf, method, ev, f"hai cấu hình máy cùng đề xuất '{a}'" + (" (gần ngưỡng)" if na or nb else ""))
    return label(None, "UNCERTAIN", 0.3, method, ev, f"hai cấu hình máy bất đồng: A='{a}', B='{b}'", candidates=[a, b])


def merge_diff(a, b, method, ev):
    if a is None or b is None:
        return label(None, "UNKNOWN", 0.0, method, ev, "không đọc được khung cần đánh giá")
    d = abs(a - b)
    if d == 0:
        return label(str(a), "AI_PROPOSED", 0.75, method, ev, f"hai cấu hình máy cùng đề xuất độ khó {a}")
    if d == 1:
        return label(str(max(a, b)), "AI_PROPOSED", 0.5, method, ev, f"A={a}, B={b} lệch 1 bậc; đề xuất bậc khó hơn", candidates=[str(a), str(b)])
    return label(None, "UNCERTAIN", 0.25, method, ev, f"A={a}, B={b} lệch {d} bậc", candidates=[str(a), str(b)])


def k3(limit=None):
    from src.detection.detector import COCO_ROAD
    from src.tracking.tracker import Tracker, track_statistics
    from night_detector_ideas import detect, fuse
    from src.detection.detector import Detector
    for sub in ("k3_ai_proposals", "tracking", "motion_analysis"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    dev = device()
    trA = Tracker(str(weights("yolov8n")), conf=0.25, device=dev)
    trB = Tracker(str(weights("yolo11m")), conf=0.25, device=dev)
    d11 = Detector(str(weights("yolo11m")), conf=0.05, iou=0.5, device=dev, imgsz=640)
    depth = Depth()
    clips = sorted(K3_CLIPS.glob("*.mp4"))[: limit or None]
    out, setA, setB, timing = {}, [], [], []
    for n, p in enumerate(clips):
        t0 = time.perf_counter()
        cid = p.stem
        fr, fps = read_clip(p)
        red = red_frames(fr)
        base = {"video_id": cid, "source_file": str(p.relative_to(ROOT)), "source_sha256": sha_file(p), "fps": round(fps, 2),
                "n_frames": len(fr), "duration_s": round(len(fr) / fps, 3)}
        if len(fr) < 30 or not red:
            rec = {**base, "target_frame": None, "fields": {f: label(None, "UNKNOWN", 0, "none", {}, "clip lỗi hoặc không thấy khung viền đỏ") for f in K3_FIELDS},
                   "auxiliary": {}}
            out[cid] = rec
            continue
        ti = red[len(red) // 2]
        f = fr[ti]
        H, W = f.shape[:2]
        A = track_array(trA, fr)
        B = track_array(trB, fr)
        np.savez_compressed(OUT / "tracking" / f"{cid}.npz", A=A, B=B, columns=np.array(["frame", "track_id", "cls", "conf", "x1", "y1", "x2", "y2"]))
        flow = ego_flow(fr)
        disp = depth(f)
        # --- config A: luma / Laplacian / yolov8n+ByteTrack boxes / box IoA
        la, eva, nla = light_A(f)
        lv = sharp_lap(f)
        ba = bucket3(lv, *BLUR_A)
        boxA = [tuple(r[4:8]) for r in A if r[0] == ti]
        sa = count_bucket(sum(1 for b in boxA if b[3] - b[1] < SMALL_H))
        oa_v = max((ioa_xyxy(boxA[i], boxA[j]) for i in range(len(boxA)) for j in range(i + 1, len(boxA))), default=0.0)
        oa = occ_bucket(oa_v, OCC_A)
        da = int(np.clip(1 + round(LIGHT_PEN[la] + BLUR_PEN[ba] + SMALL_PEN[sa] + OCC_PEN[oa]), 1, 5))
        # --- config B: HSV-V / relative sharpness in clip / yolo11m+flip WBF / depth-ordered occlusion / confidence-based difficulty
        lb, evb, nlb = light_B(f)
        ten = [sharp_ten(x) for x in fr]
        k = max(int(round(0.5 * fps)), 3)
        rel = ten[ti] / (float(np.median(ten[max(ti - k, 0): ti + k + 1])) + 1e-9)
        bb = bucket3(rel, *BLUR_B)
        fused = [d for d in fuse([detect(d11, f, False), detect(d11, f, True)], 2)]
        strong = []
        for d_ in sorted((d for d in fused if d["conf"] >= 0.3), key=lambda d: -d["conf"]):
            if all(iou_xyxy(xywh2xyxy(d_["box"]), xywh2xyxy(e["box"])) < 0.6 for e in strong):
                strong.append(d_)
        boxB = [xywh2xyxy(d["box"]) for d in strong]
        sb = count_bucket(sum(1 for d in strong if d["box"][2] * d["box"][3] < SMALL_AREA))
        ob_v = occlusion_depth(boxB, disp)
        ob = occ_bucket(ob_v, OCC_B)
        weak = [d for d in fused if 0.1 <= d["conf"] < 0.3]
        low_frac = len(weak) / max(len(weak) + len(strong), 1)
        st = track_statistics(B[:, [0, 1, 2, 3, 4, 5, 6, 7]]) if len(B) else {"mean_length": 0}
        churn = 1.0 if (len(B) and st.get("mean_length", 0) < 0.25 * len(fr)) else 0.0
        db = int(np.clip(1 + round(LIGHT_PEN[lb] + BLUR_PEN[bb] + 1.5 * low_frac + 0.5 * churn + 0.5 * SMALL_PEN[sb] + 0.5 * OCC_PEN[ob]), 1, 5))
        mA, mB = "pipeline_A: luma+Laplacian+yolov8n/ByteTrack+IoA", "pipeline_B: HSV-V+relative Tenengrad+yolo11m/flip-WBF+DepthAnything"
        meth = f"rule-based machine proposal; {mA} | {mB}"
        fields = {
            "lighting": merge_cat("lighting", la, lb, nla, nlb, meth, {"A": eva, "B": evb}),
            "motion_blur": merge_cat("motion_blur", ba, bb, near(lv, BLUR_A), near(rel, BLUR_B), meth,
                                     {"A_lap_norm": round(lv, 1), "B_rel_sharpness": round(rel, 3)}),
            "small_objects": merge_cat("small_objects", sa, sb, False, False, meth,
                                       {"A_small_boxes": sum(1 for b in boxA if b[3] - b[1] < SMALL_H), "B_small_boxes": sum(1 for d in strong if d["box"][2] * d["box"][3] < SMALL_AREA)}),
            "occlusion": merge_cat("occlusion", oa, ob, near(oa_v, OCC_A), near(ob_v, OCC_B), meth,
                                   {"A_max_ioa": round(oa_v, 3), "B_max_depth_cover": round(ob_v, 3)}),
        }
        fields["difficulty"] = merge_diff(da, db, meth, {"A": da, "B": db, "B_low_conf_frac": round(low_frac, 2), "B_track_churn": churn})
        for v in fields.values():
            v.update(frame_id=ti, timestamp_s=round(ti / fps, 3))
        # auxiliary hazard (outside the K3 protocol)
        hzA, eA, tkA = hazard(A, fps, W, H, la)
        hzB, eB, tkB = hazard(B, fps, W, H, lb)
        evh = {"A": {"decision": hzA, "event": eA}, "B": {"decision": hzB, "event": eB}}
        nodet = (len(A) == 0 and len(B) == 0)
        if la == "very_low" and lb == "very_low" and nodet:
            hz = label("UNKNOWN", "UNKNOWN", 0.0, "track-based TTC proxy (A: yolov8n, B: yolo11m)", evh, "quá tối, không phát hiện được đối tượng")
        elif hzA == hzB and hzA in ("YES", "NO"):
            hz = label(hzA, "AI_PROPOSED", 0.6 if hzA == "YES" else 0.55, "track-based TTC proxy (A: yolov8n, B: yolo11m)", evh,
                       "cả hai cấu hình: " + ("có đối tượng trong làn xe tiến lại nhanh (TTC thô < 1,5 s) hoặc cắt làn" if hzA == "YES"
                                              else "không có đối tượng tiến lại nhanh trong làn xe"))
        else:
            hz = label("UNCERTAIN", "UNCERTAIN", 0.3, "track-based TTC proxy (A: yolov8n, B: yolo11m)", evh, f"A={hzA}, B={hzB}")
        ev = eA if (hz["label"] == "YES" and eA) else None
        first_t = None
        if hz["label"] == "YES" and eA and eB:
            first_t = round(min(eA["first_frame"], eB["first_frame"]) / fps, 3)
        involved = []
        for key, tk, e in (("A", tkA, eA), ("B", tkB, eB)):
            if e:
                t = tk[e["track_id"]]
                involved.append({"pipeline": key, "track_id": e["track_id"], "class": COCO_ROAD.get(t["class"], str(t["class"])),
                                 "direction": t["direction"], "min_ttc_s": t["min_ttc_s"], "cut_in": t["cut_in"]})
        clsB = [d["cls"] for d in strong]
        aux = {"note": "AUXILIARY, outside the locked K3 protocol (K3 asks perception difficulty, not hazard). Machine-made.",
               "hazard_signal": hz, "first_hazard_time_s": first_t, "situation_type": (ev or eB or {}).get("type") if hz["label"] == "YES" else None,
               "vehicles_involved": involved if hz["label"] == "YES" else [],
               "tracks_A": {str(k): v for k, v in tkA.items()}, "tracks_B": {str(k): v for k, v in tkB.items()},
               "scene_graph_target_frame": scene_graph(boxB, clsB, disp, W, H)}
        rec = {**base, "target_frame": ti, "target_time_s": round(ti / fps, 3), "fields": fields, "auxiliary": aux,
               "pipeline_values": {"A": {"lighting": la, "motion_blur": ba, "small_objects": sa, "occlusion": oa, "difficulty": str(da)},
                                   "B": {"lighting": lb, "motion_blur": bb, "small_objects": sb, "occlusion": ob, "difficulty": str(db)}}}
        out[cid] = rec
        (OUT / "motion_analysis" / f"{cid}.json").write_text(json.dumps(
            {"video_id": cid, "ego_flow_median_px": flow, "tracks_A": aux["tracks_A"], "tracks_B": aux["tracks_B"],
             "sharpness_tenengrad": [round(x, 5) for x in ten]}, ensure_ascii=False), encoding="utf-8")
        for S, key in ((setA, "A"), (setB, "B")):
            S.append({"task_id": cid, "frame_index": ti, **rec["pipeline_values"][key], "status": "AI_PROPOSED", "labeler": f"machine_pipeline_{key}"})
        timing.append(time.perf_counter() - t0)
        if n % 10 == 0:
            print(f"k3 {n + 1}/{len(clips)} {cid} {timing[-1]:.1f}s", flush=True)
    d = OUT / "k3_ai_proposals"
    (d / "k3_proposals.json").write_text(json.dumps({"version": VERSION, "created": datetime.now().isoformat(timespec="seconds"),
                                                      "warning": "MACHINE PROPOSALS. Not human labels. Never use as K3 study data; never show to K3 annotators before their sheets are returned.",
                                                      "clips": out}, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    for S, key in ((setA, "A"), (setB, "B")):
        with (d / f"machine_set_{key}.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, ["task_id", "frame_index", *K3_FIELDS, "status", "labeler"])
            w.writeheader()
            w.writerows(S)
    (d / "timing.json").write_text(json.dumps({"clips": len(timing), "total_s": round(sum(timing), 1), "per_clip_s": round(float(np.mean(timing)), 2) if timing else None}))
    print("K3DONE", len(out), round(sum(timing), 1))


# ------------------------------------------------------------------ night
def night_detect(frames):
    from night_round2_pipeline import detections
    return detections(frames)


def night_proposals(img, d8, d11, thr):
    """per image: compare yolov8n@0.25 with yolo11m+flip@thr; every box gets a status"""
    a = [x for x in d8 if x["conf"] >= 0.25]
    b = [x for x in d11 if x["conf"] >= thr]
    b_low = [x for x in d11 if 0.05 <= x["conf"] < thr]
    used, props = set(), []
    for x in b:
        j, v = max(((k, iou_xyxy(xywh2xyxy(x["box"]), xywh2xyxy(y["box"]))) for k, y in enumerate(a) if k not in used), key=lambda t: t[1], default=(None, 0))
        if v >= 0.5:
            used.add(j)
            y = a[j]
            if y["cls"] == x["cls"]:
                props.append(dict(cls=x["cls"], box=x["box"], conf=(x["conf"] + y["conf"]) / 2, status="AI_PROPOSED", flags=["both_detectors"]))
            else:
                props.append(dict(cls=x["cls"], box=x["box"], conf=x["conf"], status="UNCERTAIN", flags=["class_conflict"], alt_class=y["cls"]))
        else:
            st = "AI_PROPOSED" if x["conf"] >= thr + NIGHT_STRONG else "UNCERTAIN"
            props.append(dict(cls=x["cls"], box=x["box"], conf=x["conf"], status=st, flags=["only_yolo11m", "possible_miss_of_yolov8n"]))
    for k, y in enumerate(a):
        if k in used:
            continue
        lowmatch = any(iou_xyxy(xywh2xyxy(y["box"]), xywh2xyxy(z["box"])) >= 0.5 for z in b_low)
        props.append(dict(cls=y["cls"], box=y["box"], conf=y["conf"], status="UNCERTAIN",
                          flags=["only_yolov8n", "weak_yolo11m_support" if lowmatch else "possible_false_detection"]))
    H, W = img.shape[:2]
    for i, p in enumerate(props):
        x, y, w, h = p["box"]
        if w * h < NIGHT_MIN_AREA:
            p["flags"].append("small_below_consensus_rule")
            if p["status"] == "AI_PROPOSED":
                p["status"] = "UNCERTAIN"
        if x <= 2 or y <= 2 or x + w >= W - 2 or y + h >= H - 2:
            p["flags"].append("truncated_at_border")
        if any(j != i and ioa_xyxy(xywh2xyxy(p["box"]), xywh2xyxy(q["box"])) > 0.3 for j, q in enumerate(props)):
            p["flags"].append("possibly_occluded")
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    quality = {"median_luma": float(np.median(g)), "saturated_frac": float((g >= 250).mean()),
               "lap_var_norm": float(cv2.Laplacian(g.astype(np.float32), cv2.CV_32F).var() / (g.std() ** 2 + 1) * 1000),
               "n_yolov8n": len(a), "n_yolo11m": len(b), "agreement_f1": round(2 * len(used) / max(len(a) + len(b), 1), 3)}
    return props, quality


def night():
    from night_detector_sweep import GRID, counts, f1
    from night_round2_pipeline import round1
    t0 = time.perf_counter()
    d = OUT / "night_r2_ai_proposals"
    d.mkdir(parents=True, exist_ok=True)
    n1, g1, u1, v1, fr1 = round1()                                   # round-1 human consensus (already complete, 4 annotators)
    det1 = night_detect(fr1)
    thr = max(GRID, key=lambda t: f1(*np.sum([counts(det1["yolo11m+flip"][i], g1[i], u1[i], t) for i in range(len(n1))], 0)))
    # validate the proposal procedure on round 1 against the human consensus (optimistic: thr was chosen on round 1)
    val = Counter()
    for i in range(len(n1)):
        props, _ = night_proposals(fr1[i], det1["yolov8n"][i], det1["yolo11m+flip"][i], thr)
        gts = [xywh2xyxy(x["box"]) for x in g1[i] if x["box"][2] * x["box"][3] >= NIGHT_MIN_AREA]
        unc = [xywh2xyxy(x["box"]) for x in u1[i]]
        for stset, key in ((("AI_PROPOSED",), "proposed"), (("AI_PROPOSED", "UNCERTAIN"), "proposed+uncertain")):
            P = [xywh2xyxy(p["box"]) for p in props if p["status"] in stset and p["box"][2] * p["box"][3] >= NIGHT_MIN_AREA]
            used = set()
            for gb in gts:
                j, v = max(((k, iou_xyxy(gb, pb)) for k, pb in enumerate(P) if k not in used), key=lambda t: t[1], default=(None, 0))
                if v >= 0.5:
                    used.add(j)
                    val[key + "_tp"] += 1
                else:
                    val[key + "_fn"] += 1
            val[key + "_fp"] += sum(1 for k, pb in enumerate(P) if k not in used and not any(iou_xyxy(pb, ub) >= 0.5 for ub in unc))
    vres = {}
    for key in ("proposed", "proposed+uncertain"):
        tp, fp, fn = val[key + "_tp"], val[key + "_fp"], val[key + "_fn"]
        vres[key] = {"tp": tp, "fp": fp, "fn": fn, "precision": round(tp / max(tp + fp, 1), 3), "recall": round(tp / max(tp + fn, 1), 3),
                     "f1": round(2 * tp / max(2 * tp + fp + fn, 1), 3)}
    # round 2
    names = sorted(p.name for p in (R2 / "anh").glob("*.jpg"))
    fr2 = [cv2.imread(str(R2 / "anh" / n)) for n in names]
    det2 = night_detect(fr2)
    images, coco_imgs, coco_anns = {}, [], []
    for i, n in enumerate(names):
        props, q = night_proposals(fr2[i], det2["yolov8n"][i], det2["yolo11m+flip"][i], thr)
        boxes = []
        for k, p in enumerate(props):
            boxes.append(label(p["cls"], p["status"], p["conf"], f"yolov8n@0.25 vs yolo11m+flip(WBF)@{thr}",
                               {"flags": p["flags"], **({"alt_class": p["alt_class"]} if "alt_class" in p else {})},
                               ", ".join(p["flags"]), box_xywh=[round(v, 1) for v in p["box"]], box_id=k))
            coco_anns.append({"id": len(coco_anns) + 1, "image_id": i + 1, "category_id": NIGHT_CLASSES.index(p["cls"]) + 1,
                              "bbox": [round(v, 1) for v in p["box"]], "area": round(p["box"][2] * p["box"][3], 1), "iscrowd": 0,
                              "score": round(p["conf"], 3), "attributes": {"status": p["status"], "flags": ",".join(p["flags"])}})
        quality_status = "UNCERTAIN" if q["agreement_f1"] < 0.5 or q["median_luma"] < 20 else "AI_PROPOSED"
        images[n] = {"video_id": n, "frame_id": n, "source_sha256": sha_file(R2 / "anh" / n), "boxes": boxes,
                     "image_quality": {**{k: round(v, 4) if isinstance(v, float) else v for k, v in q.items()}, "status": quality_status}}
        coco_imgs.append({"id": i + 1, "file_name": n, "width": fr2[i].shape[1], "height": fr2[i].shape[0]})
    meta = {"version": VERSION, "created": datetime.now().isoformat(timespec="seconds"), "yolo11m_threshold_from_round1": thr,
            "warning": "MACHINE PROPOSALS. Not the 4-annotator consensus. Do NOT pre-load into the round-2 CVAT task (would bias the detector comparison).",
            "validation_on_round1_vs_human_consensus": vres,
            "validation_note": "same procedure applied to round-1 images (N001-N050) and compared with the >=3-annotator consensus; "
                               "optimistic because the yolo11m threshold was chosen on round 1"}
    (d / "night_r2_proposals.json").write_text(json.dumps({**meta, "images": images}, ensure_ascii=False, indent=1), encoding="utf-8")
    (d / "coco_ai_proposals.json").write_text(json.dumps({"info": meta, "images": coco_imgs, "annotations": coco_anns,
                                                          "categories": [{"id": k + 1, "name": c} for k, c in enumerate(NIGHT_CLASSES)]}), encoding="utf-8")
    (d / "timing.json").write_text(json.dumps({"images_r2": len(names), "images_r1_validation": len(n1), "total_s": round(time.perf_counter() - t0, 1)}))
    print("NIGHTDONE", len(names), thr, json.dumps(vres))


# ------------------------------------------------------------------ QC, review queue, manifest
def kappa(a, b, cats):
    a, b = list(a), list(b)
    if not a:
        return None
    po = np.mean([x == y for x, y in zip(a, b)])
    pe = sum((a.count(c) / len(a)) * (b.count(c) / len(b)) for c in cats)
    return round(float((po - pe) / (1 - pe)), 3) if pe < 1 else None


def qc():
    t0 = time.perf_counter()
    errs, review = [], []
    K = json.loads((OUT / "k3_ai_proposals/k3_proposals.json").read_text(encoding="utf-8"))["clips"]
    N = json.loads((OUT / "night_r2_ai_proposals/night_r2_proposals.json").read_text(encoding="utf-8"))
    rep = {"created": datetime.now().isoformat(timespec="seconds")}
    # --- K3
    st_count, agree = Counter(), {}
    for f, cats in K3_FIELDS.items():
        a = [c["pipeline_values"]["A"][f] for c in K.values() if "pipeline_values" in c]
        b = [c["pipeline_values"]["B"][f] for c in K.values() if "pipeline_values" in c]
        agree[f] = {"exact_agreement_A_B": round(float(np.mean([x == y for x, y in zip(a, b)])), 3) if a else None,
                    "cohen_kappa_A_B": kappa(a, b, cats), "dist_A": dict(Counter(a)), "dist_B": dict(Counter(b))}
    for cid, c in K.items():
        for f, v in c["fields"].items():
            st_count[v["status"]] += 1
            if v["label"] is not None and v["label"] not in K3_FIELDS[f]:
                errs.append({"item": cid, "field": f, "error": "label outside allowed values"})
            if v["status"] in ("UNCERTAIN", "UNKNOWN"):
                review.append({"dataset": "K3", "item_id": cid, "field": f, "status": v["status"], "proposal": v["label"] or "",
                               "candidates": "|".join(v.get("candidates", [])), "reason": v["reason"]})
        if c.get("target_frame") is None:
            errs.append({"item": cid, "error": "no target frame"})
            continue
        if not (0 <= c["target_frame"] < c["n_frames"]):
            errs.append({"item": cid, "error": "target frame outside clip"})
        F = c["fields"]
        if F["lighting"]["label"] == "very_low" and F["difficulty"]["label"] == "1":
            errs.append({"item": cid, "error": "contradiction: very_low light but difficulty 1"})
        aux = c["auxiliary"]
        hz = aux["hazard_signal"]
        st_count["aux_hazard_" + hz["status"]] += 1
        if hz["label"] == "YES" and not aux["vehicles_involved"]:
            errs.append({"item": cid, "error": "hazard YES without involved vehicle"})
        t = aux.get("first_hazard_time_s")
        if t is not None and not (0 <= t <= c["duration_s"]):
            errs.append({"item": cid, "error": "hazard time outside clip"})
        if hz["label"] != "YES" and t is not None:
            errs.append({"item": cid, "error": "hazard time without hazard"})
        # tracking checks
        tp = OUT / "tracking" / f"{cid}.npz"
        if tp.exists():
            z = np.load(tp)
            for key in ("A", "B"):
                T = z[key]
                if len(T) == 0:
                    continue
                bad = (T[:, 6] <= T[:, 4]) | (T[:, 7] <= T[:, 5]) | (T[:, 4] < -2) | (T[:, 5] < -2) | (T[:, 6] > 1282) | (T[:, 7] > 722)
                if bad.any():
                    errs.append({"item": cid, "error": f"{key}: {int(bad.sum())} invalid boxes"})
                ids = T[T[:, 1] >= 0][:, :2]
                if len(ids) != len({(int(a), int(b)) for a, b in ids}):
                    errs.append({"item": cid, "error": f"{key}: duplicate track id within a frame"})
                if (np.diff(T[:, 0]) < 0).any():
                    errs.append({"item": cid, "error": f"{key}: non-monotonic frame index"})
                grp = defaultdict(set)
                for r in T[T[:, 1] >= 0]:
                    grp[int(r[1])].add("v" if int(r[2]) in (2, 5, 7) else ("t" if int(r[2]) in (1, 3) else "p"))
                rep.setdefault("tracking_cross_group_flip_tracks", Counter())[key] += sum(len(s) > 1 for s in grp.values())
    rep["k3"] = {"clips": len(K), "status_counts": dict(st_count), "agreement_between_machine_pipelines": agree,
                 "hazard_auxiliary": dict(Counter(c["auxiliary"]["hazard_signal"]["label"] for c in K.values() if c["auxiliary"]))}
    if "tracking_cross_group_flip_tracks" in rep:
        rep["tracking_cross_group_flip_tracks"] = dict(rep["tracking_cross_group_flip_tracks"])
    # --- night
    nst, flags = Counter(), Counter()
    for n, im in N["images"].items():
        for b in im["boxes"]:
            nst[b["status"]] += 1
            for fl in b["evidence"]["flags"]:
                flags[fl] += 1
            x, y, w, h = b["box_xywh"]
            if w <= 0 or h <= 0 or x < -2 or y < -2 or x + w > 1282 or y + h > 722:
                errs.append({"item": n, "box": b["box_id"], "error": "invalid box"})
            if b["label"] not in NIGHT_CLASSES:
                errs.append({"item": n, "box": b["box_id"], "error": "class outside guideline"})
            if b["status"] in ("UNCERTAIN", "UNKNOWN"):
                review.append({"dataset": "night_r2", "item_id": n, "field": f"box{b['box_id']}", "status": b["status"], "proposal": b["label"],
                               "candidates": b["evidence"].get("alt_class", ""), "reason": b["reason"], "box_xywh": ",".join(map(str, b["box_xywh"]))})
        if im["image_quality"]["status"] != "AI_PROPOSED":
            review.append({"dataset": "night_r2", "item_id": n, "field": "image_quality", "status": "UNCERTAIN", "proposal": "",
                           "candidates": "", "reason": f"agreement_f1={im['image_quality']['agreement_f1']}, luma={im['image_quality']['median_luma']}"})
    rep["night_r2"] = {"images": len(N["images"]), "boxes": sum(nst.values()), "status_counts": dict(nst), "flags": dict(flags),
                       "yolo11m_threshold": N["yolo11m_threshold_from_round1"], "validation_round1": N["validation_on_round1_vs_human_consensus"],
                       "mean_agreement_f1_between_detectors": round(float(np.mean([im["image_quality"]["agreement_f1"] for im in N["images"].values()])), 3)}
    audit_p = OUT / "audit.json"
    if audit_p.exists():
        A = json.loads(audit_p.read_text(encoding="utf-8"))
        rep["duplicates"] = {"k3_md5": A["k3"]["md5_duplicates"], "k3_near_dup_target_frames": A["k3"]["near_duplicate_target_frames"],
                             "night_md5": A["night_r2"]["md5_duplicates"], "night_near_dup": A["night_r2"]["near_duplicates_within_r2"],
                             "night_r2_vs_r1": A["night_r2"]["near_duplicates_vs_round1"]}
        for pair in A["k3"]["near_duplicate_target_frames"]:
            errs.append({"item": "|".join(pair), "error": "near-duplicate K3 target frames (aHash <= 6 bits)", "severity": "warning"})
    # leakage guard: proposals must not be inside the annotator packages
    for pkg in ("goi_A", "goi_B"):
        leaked = [str(p) for p in (K3 / pkg).rglob("*") if "proposal" in p.name.lower() or "machine_set" in p.name.lower()]
        if leaked:
            errs.append({"item": pkg, "error": f"machine proposals found inside annotator package: {leaked}", "severity": "critical"})
    rep["errors"] = errs
    rep["n_errors"] = {"critical": sum(e.get("severity") == "critical" for e in errs), "warning": sum(e.get("severity") == "warning" for e in errs),
                       "error": sum("severity" not in e for e in errs)}
    rep["human_review_queue"] = len(review)
    (OUT / "quality_report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    # review queue + uncertain cases
    for sub in ("human_review_queue", "uncertain_cases"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    cols = ["dataset", "item_id", "field", "status", "proposal", "candidates", "reason", "box_xywh"]
    with (OUT / "human_review_queue/queue.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        w.writerows(review)
    unc = defaultdict(list)
    for r in review:
        unc[(r["dataset"], r["item_id"])].append(r["field"])
    (OUT / "uncertain_cases/uncertain_cases.json").write_text(json.dumps([{"dataset": k[0], "item_id": k[1], "fields": v} for k, v in unc.items()],
                                                                         indent=1, ensure_ascii=False), encoding="utf-8")
    review_html(K, N)
    manifest(time.perf_counter() - t0, rep)
    print("QCDONE", json.dumps({"errors": rep["n_errors"], "review": len(review), "k3": rep["k3"]["status_counts"], "night": rep["night_r2"]["status_counts"]}))


def thumb(img, w=480):
    h = int(img.shape[0] * w / img.shape[1])
    ok, buf = cv2.imencode(".jpg", cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 70])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def review_html(K, N):
    """Offline review tool. Shows machine proposals (never model risk scores). Reviewer name required; exports decisions CSV for `ingest`."""
    rows = []
    for cid, c in K.items():
        if c.get("target_frame") is None:
            continue
        need = [f for f, v in c["fields"].items() if v["status"] != "AI_PROPOSED"]
        fr, _ = read_clip(K3_CLIPS / f"{cid}.mp4")
        rows.append({"ds": "K3", "id": cid, "img": thumb(fr[c["target_frame"]]), "video": f"../../n3_k3/goi_A/clips/{cid}.mp4",
                     "items": [{"field": f, "status": v["status"], "proposal": v["label"] or "", "reason": v["reason"],
                                "options": list(K3_FIELDS[f]), "priority": f in need} for f, v in c["fields"].items()]})
    colors = {"AI_PROPOSED": (0, 200, 0), "UNCERTAIN": (0, 200, 255), "UNKNOWN": (128, 128, 128)}
    for n, im in N["images"].items():
        img = cv2.imread(str(R2 / "anh" / n))
        for b in im["boxes"]:
            x, y, w, h = map(int, b["box_xywh"])
            cv2.rectangle(img, (x, y), (x + w, y + h), colors[b["status"]], 2)
            cv2.putText(img, str(b["box_id"]), (x, max(y - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colors[b["status"]], 2)
        rows.append({"ds": "night_r2", "id": n, "img": thumb(img, 640), "video": "",
                     "items": [{"field": f"box{b['box_id']}", "status": b["status"], "proposal": b["label"], "reason": b["reason"],
                                "options": NIGHT_CLASSES + ["NOT_AN_OBJECT"], "priority": b["status"] != "AI_PROPOSED"} for b in im["boxes"]]})
    page = REVIEW_TEMPLATE.replace("__DATA__", json.dumps(rows, ensure_ascii=False))
    (OUT / "human_review_queue/review.html").write_text(page, encoding="utf-8")


REVIEW_TEMPLATE = """<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8"><title>Duyệt nhãn máy đề xuất</title>
<style>body{font-family:system-ui,sans-serif;margin:0;background:#f4f4f4}header{background:#222;color:#fff;padding:10px 16px;position:sticky;top:0;z-index:2}
.warn{background:#fff3cd;border:1px solid #e0b000;padding:10px;margin:10px 16px}.card{background:#fff;margin:10px 16px;padding:10px;border-radius:6px;display:flex;gap:14px}
.card img{max-width:640px}table{border-collapse:collapse}td,th{border-bottom:1px solid #ddd;padding:3px 6px;font-size:13px;text-align:left}
.UNCERTAIN{color:#b36b00;font-weight:bold}.UNKNOWN{color:#777;font-weight:bold}.AI_PROPOSED{color:#087f23}.done{background:#e8f5e9}button{margin:0 2px}</style></head><body>
<header>Duyệt nhãn MÁY đề xuất · người duyệt: <input id="rev" placeholder="họ tên (bắt buộc)"> · lọc: <select id="flt"><option value="all">tất cả</option>
<option value="priority">chỉ mục cần duyệt</option><option value="K3">K3</option><option value="night_r2">ảnh đêm vòng 2</option></select>
<button onclick="exportCsv()">Xuất quyết định (CSV)</button> <span id="cnt"></span></header>
<div class="warn"><b>Lưu ý:</b> đây là nhãn do máy đề xuất (AI_PROPOSED / UNCERTAIN / UNKNOWN), không phải nhãn người.
<b>Người gán nhãn K3 và người gán nhãn ảnh đêm vòng 2 không được mở trang này trước khi nộp phiếu của mình</b> (sẽ làm lệch nhãn nghiên cứu).
Chỉ những mục bạn bấm Xác nhận hoặc Sửa mới thành HUMAN_VERIFIED sau khi điều phối viên nhập tệp CSV. Lịch sử thao tác được lưu trong trình duyệt và trong tệp xuất.</div>
<div id="list"></div><script>
const DATA=__DATA__;const KEY='auto_review_v1';let st=JSON.parse(localStorage.getItem(KEY)||'{"dec":{},"hist":[]}');
function save(){localStorage.setItem(KEY,JSON.stringify(st));count()}
function count(){document.getElementById('cnt').textContent=Object.keys(st.dec).length+' quyết định'}
function decide(ds,id,field,action,value){const r=document.getElementById('rev').value.trim();if(!r){alert('Nhập họ tên người duyệt trước');return}
const k=ds+'|'+id+'|'+field;const e={dataset:ds,item_id:id,field:field,action:action,value:value,reviewer:r,time:new Date().toISOString()};
st.dec[k]=e;st.hist.push(e);save();render()}
function render(){const f=document.getElementById('flt').value;const L=document.getElementById('list');L.innerHTML='';
for(const row of DATA){if((f==='K3'||f==='night_r2')&&row.ds!==f)continue;const items=row.items.filter(i=>f!=='priority'||i.priority);if(!items.length)continue;
const c=document.createElement('div');c.className='card';let h='<div><div><b>'+row.ds+' · '+row.id+'</b></div><img src="'+row.img+'">'+(row.video?'<br><a href="'+row.video+'" target="_blank">mở clip</a>':'')+'</div><table><tr><th>trường</th><th>trạng thái</th><th>máy đề xuất</th><th>lý do</th><th>quyết định</th></tr>';
for(const it of items){const k=row.ds+'|'+row.id+'|'+it.field;const d=st.dec[k];const sel='<select id="s_'+k+'">'+it.options.map(o=>'<option'+(o===(d?d.value:it.proposal)?' selected':'')+'>'+o+'</option>').join('')+'</select>';
h+='<tr class="'+(d?'done':'')+'"><td>'+it.field+'</td><td class="'+it.status+'">'+it.status+'</td><td>'+(it.proposal||'—')+'</td><td>'+it.reason+'</td><td>'+
(it.proposal?'<button onclick="decide(\\''+row.ds+'\\',\\''+row.id+'\\',\\''+it.field+'\\',\\'accept\\',\\''+it.proposal+'\\')">Xác nhận</button>':'')+sel+
'<button onclick="decide(\\''+row.ds+'\\',\\''+row.id+'\\',\\''+it.field+'\\',\\'edit\\',document.getElementById(\\'s_'+k+'\\').value)">Sửa</button>'+
'<button onclick="decide(\\''+row.ds+'\\',\\''+row.id+'\\',\\''+it.field+'\\',\\'reject\\',\\'\\')">Từ chối</button>'+(d?' ✓ '+d.action+(d.value?' = '+d.value:''):'')+'</td></tr>'}
c.innerHTML=h+'</table>';L.appendChild(c)}}
function exportCsv(){const rows=[['dataset','item_id','field','action','value','reviewer','time']];for(const e of Object.values(st.dec))rows.push([e.dataset,e.item_id,e.field,e.action,e.value,e.reviewer,e.time]);
const csv=rows.map(r=>r.map(x=>'"'+String(x).replace(/"/g,'""')+'"').join(',')).join('\\n');const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));
a.download='review_decisions.csv';a.click();const h=document.createElement('a');h.href=URL.createObjectURL(new Blob([JSON.stringify(st.hist,null,1)],{type:'application/json'}));h.download='review_history.json';h.click()}
document.getElementById('flt').onchange=render;render();count();</script></body></html>"""


def manifest(qc_seconds, rep):
    code = ["scripts/auto_annotate.py", "scripts/night_detector_ideas.py", "scripts/night_round2_pipeline.py", "src/tracking/tracker.py", "src/detection/detector.py"]
    tim = {}
    for sub in ("k3_ai_proposals", "night_r2_ai_proposals"):
        p = OUT / sub / "timing.json"
        if p.exists():
            tim[sub] = json.loads(p.read_text())
    tim["qc_s"] = round(qc_seconds, 1)
    outputs = {}
    for p in sorted(OUT.rglob("*")):
        if p.is_file() and p.suffix in (".json", ".csv", ".html") and p.name != "annotation_manifest.json":
            outputs[str(p.relative_to(OUT))] = sha_file(p)
    m = {"version": VERSION, "created": datetime.now().isoformat(timespec="seconds"),
         "statuses": {"AI_PROPOSED": "machine proposal, two machine configurations agree (or a single strong detector box)",
                      "UNCERTAIN": "machine configurations disagree / near a threshold / weak evidence -> needs a person",
                      "UNKNOWN": "not enough information in the video or image",
                      "HUMAN_VERIFIED": "set ONLY by `ingest` from a named reviewer's decision file; never by the machine"},
         "integrity": ["machine sets A/B are configurations, not annotators", "K3 proposals use no V3/rel2/risk score and not the coordinator key",
                       "proposals are never copied into K3 annotator packages (checked in QC)", "night proposals must not be pre-loaded for round-2 annotators",
                       "raw data is read only", "held-out is not loaded"],
         "inputs": {"k3_clips_sha256": {p.stem: sha_file(p) for p in sorted(K3_CLIPS.glob("*.mp4"))},
                    "night_r2_images_sha256": {p.name: sha_file(p) for p in sorted((R2 / "anh").glob("*.jpg"))}},
         "rule_constants": {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float, tuple)) and k not in ("BORDER",)} | {"BORDER": BORDER},
         "models_env": models_info(), "code_sha256": {c: sha_file(ROOT / c) for c in code}, "outputs_sha256": outputs, "timing": tim,
         "summary": {"k3": rep.get("k3", {}).get("status_counts"), "night": rep.get("night_r2", {}).get("status_counts"),
                     "review_queue": rep.get("human_review_queue")},
         "reproduce": "python -m scripts.auto_annotate all  (GPU optional; yolo weights in models/, Depth Anything from HF cache)"}
    (OUT / "annotation_manifest.json").write_text(json.dumps(m, indent=1, ensure_ascii=False, default=list), encoding="utf-8")


# ------------------------------------------------------------------ ingest reviewer decisions
def ingest(path):
    dec = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    K_p, N_p = OUT / "k3_ai_proposals/k3_proposals.json", OUT / "night_r2_ai_proposals/night_r2_proposals.json"
    K, N = json.loads(K_p.read_text(encoding="utf-8")), json.loads(N_p.read_text(encoding="utf-8"))
    hist = OUT / "human_review_queue/history.jsonl"
    n = Counter()
    for d in dec:
        if not d.get("reviewer", "").strip():
            n["skipped_no_reviewer"] += 1
            continue
        if d["dataset"] == "K3":
            lab = K["clips"][d["item_id"]]["fields"][d["field"]]
            allowed = K3_FIELDS[d["field"]]
        else:
            lab = N["images"][d["item_id"]]["boxes"][int(d["field"][3:])]
            allowed = NIGHT_CLASSES + ["NOT_AN_OBJECT"]
        before = {k: lab[k] for k in ("label", "status", "review_status")}
        if d["action"] in ("accept", "edit"):
            if d["value"] not in allowed:
                n["skipped_bad_value"] += 1
                continue
            lab.update(label=d["value"], status="HUMAN_VERIFIED", review_status="accepted" if d["action"] == "accept" else "edited",
                       reviewer=d["reviewer"], reviewed_at=d["time"], machine_label=before["label"])
        elif d["action"] == "reject":
            lab.update(status="UNKNOWN", review_status="rejected", reviewer=d["reviewer"], reviewed_at=d["time"], machine_label=before["label"])
        n[d["action"]] += 1
        with hist.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"dataset": d["dataset"], "item_id": d["item_id"], "field": d["field"], "before": before,
                                 "after": {k: lab[k] for k in ("label", "status", "review_status")}, "reviewer": d["reviewer"], "time": d["time"],
                                 "source_file": str(path)}, ensure_ascii=False) + "\n")
    K_p.write_text(json.dumps(K, ensure_ascii=False, indent=1), encoding="utf-8")
    N_p.write_text(json.dumps(N, ensure_ascii=False, indent=1), encoding="utf-8")
    print("INGESTED", dict(n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["audit", "k3", "night", "qc", "all", "ingest"])
    ap.add_argument("path", nargs="?")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    if a.cmd in ("audit", "all"):
        audit()
    if a.cmd in ("k3", "all"):
        k3(a.limit)
    if a.cmd in ("night", "all"):
        night()
    if a.cmd in ("qc", "all"):
        qc()
    if a.cmd == "ingest":
        ingest(a.path)


if __name__ == "__main__":
    main()
