"""Provisional night detector evaluation on dev images, against a majority consensus of the four annotators.

  python -m scripts.night_detector_eval

Consensus (provisional, NOT human-adjudicated): boxes matched across annotators (IoU >= .5); a group with >= 3 of 4 annotators
and mean area >= MIN_AREA becomes ground truth (mean box, majority class). Groups with 1-2 supporters are "uncertain": a
detection overlapping one is ignored (neither TP nor FP). Detections smaller than MIN_AREA are ignored as well, matching the rule
that such objects are not labelled. Dev only; the images come from the 30-video dev package.
"""
import collections
import json
from pathlib import Path

import cv2

from scripts.night_pairwise_report import SOURCES, load_coco, load_xml, iou
from src.detection.detector import Detector

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "data/n3_night/goi_A1/images"
MIN_AREA = 1000
NAME = {"person": "Pedestrian", "bicycle": "Bicycle", "car": "Car", "motorcycle": "Motorcycle", "bus": "Bus", "truck": "Truck"}
BUCKETS = [("1000-2500", 1000, 2500), ("2500-10000", 2500, 10000), (">=10000", 10000, 1e12)]


def xywh(xyxy):
    return (xyxy[0], xyxy[1], xyxy[2] - xyxy[0], xyxy[3] - xyxy[1])


def consensus(data, name, min_support=3):
    groups = []
    for who, d in data.items():
        for cls, box in d[name]:
            best, bi = 0.5, None
            for gi, g in enumerate(groups):
                if who in g["who"]:
                    continue
                v = iou(box, g["mean"])
                if v >= best:
                    best, bi = v, gi
            if bi is None:
                groups.append(dict(who=[who], boxes=[box], cls=[cls], mean=box))
            else:
                g = groups[bi]
                g["who"].append(who)
                g["boxes"].append(box)
                g["cls"].append(cls)
                g["mean"] = tuple(sum(b[k] for b in g["boxes"]) / len(g["boxes"]) for k in range(4))
    gt, unc = [], []
    for g in groups:
        item = dict(box=g["mean"], cls=collections.Counter(g["cls"]).most_common(1)[0][0], support=len(g["who"]))
        (gt if item["support"] >= min_support and g["mean"][2] * g["mean"][3] >= MIN_AREA else unc).append(item)
    return gt, unc


def evaluate(dets_by_image, gts, uncs, conf):
    tp = fp = fn = cls_ok = 0
    by_bucket = {b[0]: [0, 0] for b in BUCKETS}          # [found, total]
    by_class = collections.defaultdict(lambda: [0, 0])
    missed = []
    for n, gt in gts.items():
        dets = [d for d in dets_by_image[n] if d["conf"] >= conf and d["box"][2] * d["box"][3] >= MIN_AREA]
        used = set()
        for g in sorted(gt, key=lambda x: -x["box"][2] * x["box"][3]):
            cand = [(iou(d["box"], g["box"]), i) for i, d in enumerate(dets) if i not in used]
            v, i = max(cand, default=(0, None))
            area = g["box"][2] * g["box"][3]
            bk = next(b[0] for b in BUCKETS if b[1] <= area < b[2])
            by_bucket[bk][1] += 1
            by_class[g["cls"]][1] += 1
            if v >= 0.5:
                used.add(i)
                tp += 1
                by_bucket[bk][0] += 1
                by_class[g["cls"]][0] += 1
                cls_ok += dets[i]["cls"] == g["cls"]
            else:
                fn += 1
                missed.append((n[:-4], g["cls"], round(area)))
        for i, d in enumerate(dets):
            if i in used or any(iou(d["box"], u["box"]) >= 0.5 for u in uncs[n]):
                continue
            fp += 1
    return dict(conf=conf, tp=tp, fp=fp, fn=fn, recall=round(tp / (tp + fn), 3), precision=round(tp / (tp + fp), 3) if tp + fp else None,
                class_accuracy_on_matched=round(cls_ok / tp, 3) if tp else None,
                recall_by_area={k: (round(f / t, 3) if t else None, t) for k, (f, t) in by_bucket.items()},
                recall_by_class={k: (round(f / t, 3), t) for k, (f, t) in by_class.items()}), missed


def main():
    data = {w: (load_coco(p) if k == "coco" else load_xml(p)) for w, (k, p) in SOURCES.items()}
    names = sorted(set.intersection(*(set(d) for d in data.values())))
    gts, uncs = {}, {}
    for n in names:
        gts[n], uncs[n] = consensus(data, n)
    print(f"consensus ground truth: {sum(map(len, gts.values()))} boxes ({collections.Counter(g['cls'] for v in gts.values() for g in v)}), "
          f"uncertain groups ignored: {sum(map(len, uncs.values()))}, images with 0 GT: {sum(1 for v in gts.values() if not v)}")
    det = Detector(str(ROOT / "models/yolov8n.pt"), conf=0.05, iou=0.5, device="cpu", imgsz=640)
    dets = {}
    for n in names:
        frame = cv2.imread(str(IMAGES / n))
        dets[n] = [dict(cls=NAME[d.name], conf=d.conf, box=xywh(d.xyxy)) for d in det.detect(frame)]
    out = {}
    for conf in (0.25, 0.15, 0.05):
        r, missed = evaluate(dets, gts, uncs, conf)
        out[str(conf)] = r
        print(json.dumps(r, ensure_ascii=False))
        if conf == 0.25:
            print("missed at product threshold (image, class, area):", sorted(missed, key=lambda x: -x[2])[:12])
    (ROOT / "data/n3_night/coordinator/detector_eval_provisional.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
