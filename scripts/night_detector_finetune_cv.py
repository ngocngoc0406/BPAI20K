"""Feasibility check (dev only): does a light fine-tune of YOLO on the night consensus labels help? 5-fold CV GROUPED BY VIDEO.

  python -m scripts.night_detector_finetune_cv --weights yolo11n --epochs 40

For each fold: train on images of the other folds (only images with >= 1 consensus box; backbone layers frozen), evaluate the
LAST checkpoint (no best-epoch selection) on the held fold against the same consensus GT, and compare with the pretrained model at
the same score thresholds. Paired bootstrap over videos. Only 50 images / 30 videos: a negative or null result is expected to be
inconclusive, not proof. Held-out and V3 are untouched.
"""
import argparse
import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.night_detector_eval import IMAGES, MIN_AREA, NAME, ROOT, consensus, iou, xywh
from scripts.night_detector_sweep import counts, f1
from scripts.night_pairwise_report import SOURCES, load_coco, load_xml
from src.detection.detector import Detector

if not hasattr(np, "trapz"):          # ultralytics 8.3 still calls np.trapz, removed in numpy 2
    np.trapz = np.trapezoid

YOLO_ID = {"Pedestrian": 0, "Bicycle": 1, "Car": 2, "Motorcycle": 3, "Bus": 5, "Truck": 7}
WORK = ROOT / "data/n3_night/finetune_cv"
THRS = (0.25, 0.15)


def write_split(items, folder):
    (folder / "images").mkdir(parents=True, exist_ok=True)
    (folder / "labels").mkdir(parents=True, exist_ok=True)
    for n, gt in items:
        shutil.copy(IMAGES / n, folder / "images" / n)
        lines = [f"{YOLO_ID[g['cls']]} {(g['box'][0] + g['box'][2] / 2) / 1280:.6f} {(g['box'][1] + g['box'][3] / 2) / 720:.6f} "
                 f"{g['box'][2] / 1280:.6f} {g['box'][3] / 720:.6f}" for g in gt]
        (folder / "labels" / (n[:-4] + ".txt")).write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yolo11n")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--freeze", type=int, default=10)
    ap.add_argument("--lr0", type=float, default=0.0005)
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()
    from ultralytics import YOLO

    data = {w: (load_coco(p) if k == "coco" else load_xml(p)) for w, (k, p) in SOURCES.items()}
    names = sorted(set.intersection(*(set(d) for d in data.values())))
    cons = [consensus(data, n) for n in names]
    gts, uncs = [c[0] for c in cons], [c[1] for c in cons]
    key = {r["task_id"] + ".jpg": r["video_id"] for r in csv.DictReader((ROOT / "data/n3_night/coordinator/key.csv").open(encoding="utf-8-sig"))}
    vids = np.array([key[n] for n in names])
    uv = sorted(set(vids))
    rng = np.random.default_rng(0)
    fold_of = {v: i % args.folds for i, v in enumerate(rng.permutation(uv))}
    frames = [cv2.imread(str(IMAGES / n)) for n in names]
    dev = 0 if torch.cuda.is_available() else "cpu"
    if WORK.exists():
        shutil.rmtree(WORK)

    def run(model, conf):
        det = Detector.__new__(Detector)
        det.model, det.conf, det.iou, det.device, det.imgsz, det.classes = model, conf, 0.5, dev, 640, list(YOLO_ID.values())
        return det

    base_counts = {t: np.zeros((len(names), 3)) for t in THRS}
    tuned_counts = {t: np.zeros((len(names), 3)) for t in THRS}
    base_model = YOLO(str(ROOT / f"models/{args.weights}.pt"))
    for f in range(args.folds):
        te = np.array([fold_of[v] == f for v in vids])
        tr_items = [(names[i], gts[i]) for i in range(len(names)) if not te[i] and gts[i]]
        te_items = [(names[i], gts[i]) for i in range(len(names)) if te[i] and gts[i]]
        fd = WORK / f"fold{f}"
        write_split(tr_items, fd / "train")
        write_split(te_items, fd / "val")
        yaml = fd / "data.yaml"
        yaml.write_text(f"path: {fd.as_posix()}\ntrain: train/images\nval: val/images\nnames:\n" +
                        "".join(f"  {i}: {n}\n" for i, n in base_model.names.items()), encoding="utf-8")
        m = YOLO(str(ROOT / f"models/{args.weights}.pt"))
        m.train(data=str(yaml), epochs=args.epochs, imgsz=640, batch=8, freeze=args.freeze, lr0=args.lr0, lrf=1.0, warmup_epochs=0,
                device=dev, workers=0, project=str(fd / "runs"), name="t", exist_ok=True, verbose=False, plots=False, seed=0, patience=args.epochs + 5,
                amp=True, val=False)
        tuned = YOLO(str(fd / "runs/t/weights/last.pt"))
        for t in THRS:
            for model, store in ((base_model, base_counts), (tuned, tuned_counts)):
                d = run(model, 0.05)
                for i in np.where(te)[0]:
                    dets = [dict(cls=NAME[x.name], conf=x.conf, box=xywh(x.xyxy)) for x in d.detect(frames[i])]
                    store[t][i] = counts(dets, gts[i], uncs[i], t)
        print("fold", f, "done", flush=True)

    out = {}
    for t in THRS:
        b, u = base_counts[t], tuned_counts[t]
        diffs = []
        for _ in range(2000):
            pick = rng.choice(len(uv), len(uv))
            idx = np.concatenate([np.where(vids == uv[k])[0] for k in pick])
            diffs.append(f1(*u[idx].sum(0)) - f1(*b[idx].sum(0)))
        tb, tt = b.sum(0), u.sum(0)
        out[str(t)] = dict(base=dict(recall=round(tb[0] / (tb[0] + tb[2]), 3), precision=round(tb[0] / max(tb[0] + tb[1], 1), 3), f1=round(f1(*tb), 3)),
                           tuned=dict(recall=round(tt[0] / (tt[0] + tt[2]), 3), precision=round(tt[0] / max(tt[0] + tt[1], 1), 3), f1=round(f1(*tt), 3)),
                           f1_diff=round(f1(*tt) - f1(*tb), 3), ci95=[round(float(np.percentile(diffs, 2.5)), 3), round(float(np.percentile(diffs, 97.5)), 3)])
        print(t, json.dumps(out[str(t)]))
    (ROOT / "data/n3_night/coordinator/finetune_cv.json").write_text(json.dumps(dict(weights=args.weights, epochs=args.epochs, freeze=args.freeze, lr0=args.lr0,
                                                                                       results=out), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
