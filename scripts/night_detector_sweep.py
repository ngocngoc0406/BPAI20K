"""Dev-only sweep on the 50 night images: detector weights x input size x score threshold, against the provisional consensus GT.

  python -m scripts.night_detector_sweep

Selection is honest about the tiny sample: the threshold of each configuration is picked by leave-one-VIDEO-out CV (30 videos), and
the CV F1 is compared with the product baseline (yolov8n, 640, 0.25) by a paired bootstrap over videos. Nothing here touches held-out
data or the frozen V3 pipeline; it only measures whether a detector change is worth a later full dev re-evaluation.
"""
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.night_detector_eval import IMAGES, MIN_AREA, NAME, ROOT, consensus, iou, xywh
from scripts.night_pairwise_report import SOURCES, load_coco, load_xml
from src.detection.detector import Detector

GRID = [round(x, 2) for x in np.arange(0.05, 0.51, 0.025)]
CONFIGS = [("yolov8n", 640), ("yolov8n", 960), ("yolov8n", 1280), ("yolo11n", 640), ("yolo11n", 960), ("yolo11n", 1280)]
BASE = ("yolov8n", 640)


def counts(dets, gt, unc, conf):
    d = [x for x in dets if x["conf"] >= conf and x["box"][2] * x["box"][3] >= MIN_AREA]
    used, tp = set(), 0
    for g in sorted(gt, key=lambda x: -x["box"][2] * x["box"][3]):
        v, i = max(((iou(x["box"], g["box"]), k) for k, x in enumerate(d) if k not in used), default=(0, None))
        if v >= .5:
            used.add(i)
            tp += 1
    fp = sum(1 for k, x in enumerate(d) if k not in used and not any(iou(x["box"], u["box"]) >= .5 for u in unc))
    return tp, fp, len(gt) - tp


def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def main():
    data = {w: (load_coco(p) if k == "coco" else load_xml(p)) for w, (k, p) in SOURCES.items()}
    names = sorted(set.intersection(*(set(d) for d in data.values())))
    gts, uncs = zip(*(consensus(data, n) for n in names))
    key = {r["task_id"] + ".jpg": r["video_id"] for r in csv.DictReader((ROOT / "data/n3_night/coordinator/key.csv").open(encoding="utf-8-sig"))}
    vids = np.array([key[n] for n in names])
    uv = sorted(set(vids))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    frames = [cv2.imread(str(IMAGES / n)) for n in names]
    table = {}                      # config -> thr -> array [n_images, 3] (tp, fp, fn)
    for wname, sz in CONFIGS:
        det = Detector(str(ROOT / f"models/{wname}.pt"), conf=0.05, iou=0.5, device=dev, imgsz=sz)
        dets = [[dict(cls=NAME[d.name], conf=d.conf, box=xywh(d.xyxy)) for d in det.detect(f)] for f in frames]
        table[(wname, sz)] = {t: np.array([counts(dets[i], gts[i], uncs[i], t) for i in range(len(names))]) for t in GRID}
        print(wname, sz, "done", flush=True)

    def pooled(cfg, t, mask=None):
        a = table[cfg][t] if mask is None else table[cfg][t][mask]
        return a.sum(0)

    def cv_choice(cfg):
        """Leave-one-video-out: pick the F1-best threshold on the other videos, apply it to the held video."""
        per_video = {}
        for v in uv:
            tr = vids != v
            best = max(GRID, key=lambda t: f1(*pooled(cfg, t, tr)))
            per_video[v] = (best, table[cfg][best][vids == v].sum(0))
        return per_video

    base_t = {v: table[BASE][0.25][vids == v].sum(0) for v in uv}
    rng = np.random.default_rng(0)
    out = {}
    for cfg in CONFIGS:
        cv = cv_choice(cfg)
        cv_tot = sum(x[1] for x in cv.values())
        bt = f1(*sum(base_t.values()))
        full = {t: f1(*pooled(cfg, t)) for t in GRID}
        t_best = max(full, key=full.get)
        diffs = []
        for _ in range(2000):
            pick = rng.choice(len(uv), len(uv))
            a = sum(cv[uv[i]][1] for i in pick)
            b = sum(base_t[uv[i]] for i in pick)
            diffs.append(f1(*a) - f1(*b))
        tp, fp, fn = pooled(cfg, t_best)
        out["_".join(map(str, cfg))] = dict(
            best_threshold_all_data=t_best, f1_all_data=round(full[t_best], 3), recall=round(tp / (tp + fn), 3), precision=round(tp / (tp + fp), 3),
            cv_f1=round(f1(*cv_tot), 3), baseline_f1=round(bt, 3), cv_minus_baseline=round(f1(*cv_tot) - bt, 3),
            ci95=[round(float(np.percentile(diffs, 2.5)), 3), round(float(np.percentile(diffs, 97.5)), 3)],
            cv_thresholds_chosen=sorted({round(v[0], 3) for v in cv.values()}))
        print(json.dumps({"_".join(map(str, cfg)): out["_".join(map(str, cfg))]}, ensure_ascii=False))
    (ROOT / "data/n3_night/coordinator/detector_sweep.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
