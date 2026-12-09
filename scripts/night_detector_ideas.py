"""Dev-only experiments to lift night detection: bigger pretrained YOLO, flip TTA, ensembles (weighted box fusion), brightness-aware threshold.

  python -m scripts.night_detector_ideas

Same protocol as night_detector_sweep: provisional consensus GT (50 night images / 30 dev videos), score threshold picked by
leave-one-VIDEO-out CV, paired bootstrap over videos against the product baseline (yolov8n, 640, 0.25). Many variants are compared,
so a single positive CI is weak evidence; nothing here changes the product or touches held-out data.
"""
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.night_detector_eval import IMAGES, NAME, ROOT, consensus, iou, xywh
from scripts.night_detector_sweep import GRID, counts, f1
from scripts.night_pairwise_report import SOURCES, load_coco, load_xml
from src.detection.detector import Detector

MODELS = ["yolov8n", "yolo11n", "yolo11s", "yolo11m"]
W = 1280


def fetch(name):
    p = ROOT / f"models/{name}.pt"
    if not p.exists():
        from ultralytics.utils.downloads import attempt_download_asset
        attempt_download_asset(str(p))
    if not p.exists():
        raise SystemExit(f"cannot obtain {name}.pt")
    return p


def detect(det, frame, flip):
    img = frame[:, ::-1].copy() if flip else frame
    out = []
    for d in det.detect(img):
        x, y, w, h = xywh(d.xyxy)
        out.append(dict(cls=NAME[d.name], conf=d.conf, box=((W - x - w) if flip else x, y, w, h)))
    return out


def fuse(lists, n_sources, thr=0.55):
    """Weighted box fusion: same-class boxes with IoU >= thr are merged (confidence-weighted), score = sum(conf) / n_sources."""
    allb = sorted((d for l in lists for d in l), key=lambda d: -d["conf"])
    clusters = []
    for d in allb:
        for c in clusters:
            if c["cls"] == d["cls"] and iou(d["box"], c["box"]) >= thr:
                c["members"].append(d)
                ws = np.array([m["conf"] for m in c["members"]])
                c["box"] = tuple(float(np.dot(ws, [m["box"][k] for m in c["members"]]) / ws.sum()) for k in range(4))
                break
        else:
            clusters.append(dict(cls=d["cls"], box=d["box"], members=[d]))
    return [dict(cls=c["cls"], box=c["box"], conf=min(1.0, sum(m["conf"] for m in c["members"]) / n_sources)) for c in clusters]


def main():
    data = {w: (load_coco(p) if k == "coco" else load_xml(p)) for w, (k, p) in SOURCES.items()}
    names = sorted(set.intersection(*(set(d) for d in data.values())))
    gts, uncs = zip(*(consensus(data, n) for n in names))
    key = {r["task_id"] + ".jpg": r["video_id"] for r in csv.DictReader((ROOT / "data/n3_night/coordinator/key.csv").open(encoding="utf-8-sig"))}
    vids = np.array([key[n] for n in names])
    uv = sorted(set(vids))
    frames = [cv2.imread(str(IMAGES / n)) for n in names]
    lum = np.array([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)[60:600].mean() for f in frames])
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    raw = {}
    for m in MODELS:
        det = Detector(str(fetch(m)), conf=0.05, iou=0.5, device=dev, imgsz=640)
        raw[(m, False)] = [detect(det, f, False) for f in frames]
        raw[(m, True)] = [detect(det, f, True) for f in frames]
        print(m, "detected", flush=True)

    variants = {}
    for m in MODELS:
        variants[m] = lambda i, m=m: raw[(m, False)][i]
        variants[m + "+flip"] = lambda i, m=m: fuse([raw[(m, False)][i], raw[(m, True)][i]], 2)
    for combo in (("yolov8n", "yolo11n"), ("yolo11n", "yolo11s"), ("yolo11s", "yolo11m"), ("yolov8n", "yolo11n", "yolo11s", "yolo11m")):
        variants["ens(" + ",".join(combo) + ")"] = lambda i, c=combo: fuse([raw[(m, False)][i] for m in c], len(c))
        variants["ens+flip(" + ",".join(combo) + ")"] = lambda i, c=combo: fuse([raw[(m, fl)][i] for m in c for fl in (False, True)], 2 * len(c))
    table = {k: {t: np.array([counts(fn(i), gts[i], uncs[i], t) for i in range(len(names))]) for t in GRID} for k, fn in variants.items()}

    base_t = {v: table["yolov8n"][0.25][vids == v].sum(0) for v in uv}
    rng = np.random.default_rng(0)
    boots = [rng.choice(len(uv), len(uv)) for _ in range(2000)]

    def cv(var, split=None):
        """Leave-one-video-out threshold choice; with `split` (bool mask) a separate threshold per image group."""
        tot = np.zeros(3)
        per = {}
        for v in uv:
            tr = vids != v
            sel = np.zeros((len(names), 3))
            for g in ([None] if split is None else [split, ~split]):
                m_tr = tr if g is None else tr & g
                best = max(GRID, key=lambda t: f1(*table[var][t][m_tr].sum(0)))
                m_te = vids == v if g is None else (vids == v) & g
                sel[m_te] = table[var][best][m_te]
            per[v] = sel[vids == v].sum(0)
            tot += per[v]
        return tot, per

    def report(name, var, split=None):
        tot, per = cv(var, split)
        diffs = [f1(*sum(per[uv[i]] for i in b)) - f1(*sum(base_t[uv[i]] for i in b)) for b in boots]
        return dict(name=name, recall=round(tot[0] / (tot[0] + tot[2]), 3), precision=round(tot[0] / max(tot[0] + tot[1], 1), 3), cv_f1=round(f1(*tot), 3),
                    diff_vs_baseline=round(f1(*tot) - f1(*sum(base_t.values())), 3),
                    ci95=[round(float(np.percentile(diffs, 2.5)), 3), round(float(np.percentile(diffs, 97.5)), 3)])

    rows = [report(k, k) for k in variants]
    dark = lum < np.median(lum)
    for k in ("yolo11n", "yolo11s", "yolo11m", "ens(yolov8n,yolo11n,yolo11s,yolo11m)"):
        rows.append(report(k + " | brightness-split threshold", k, dark))
    rows.sort(key=lambda r: -r["cv_f1"])
    print("baseline yolov8n@0.25 F1 =", round(f1(*sum(base_t.values())), 3))
    for r in rows:
        print(json.dumps(r, ensure_ascii=False))
    (ROOT / "data/n3_night/coordinator/detector_ideas.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
