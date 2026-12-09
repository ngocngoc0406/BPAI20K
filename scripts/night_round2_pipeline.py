"""Night detector, round 2 (N051–N100): confirmation of the round-1 finding with one command.

  python -m scripts.night_round2_pipeline

Returned labels go in data/n3_night_r2/returned/<Name>/ (a CVAT export: annotations/instances_default.json for COCO 1.0 or
annotations.xml for CVAT 1.1; detected automatically). Status is BLOCKED_BY_HUMAN_LABELS until >= 3 annotators returned.
Pre-declared confirmation (round 1 must not be re-tuned on round 2):
  * consensus = same rule as round 1 (>= 3 annotators agree, IoU >= 0.5, mean area >= 1000 px^2),
  * detectors: product yolov8n @ 0.25 and the round-1 winner yolo11m + flip (WBF); the yolo11m threshold is the F1-best threshold
    on ALL round-1 images, fixed before round-2 labels are read,
  * primary: F1 difference (yolo11m+flip - yolov8n) on round 2 with a video bootstrap CI; secondary: pooled rounds 1+2.
Output: data/n3_night_r2/coordinator/round2_report.json / .md
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
R2 = ROOT / "data/n3_night_r2"
R1_IMAGES = ROOT / "data/n3_night/goi_A1/images"


def load_returned(base=R2 / "returned"):
    from scripts.night_pairwise_report import load_coco, load_xml
    out = {}
    for d in sorted(p for p in base.glob("*") if p.is_dir()):
        js = list(d.rglob("instances_default.json")) or list(d.rglob("*.json"))
        xml = list(d.rglob("annotations.xml"))
        if js:
            out[d.name] = load_coco(js[0])
        elif xml:
            out[d.name] = load_xml(xml[0])
    return out


def detections(frames):
    import torch

    from scripts.night_detector_ideas import detect, fetch, fuse
    from src.detection.detector import Detector
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    res = {}
    d8 = Detector(str(fetch("yolov8n")), conf=0.05, iou=0.5, device=dev, imgsz=640)
    res["yolov8n"] = [detect(d8, f, False) for f in frames]
    d11 = Detector(str(fetch("yolo11m")), conf=0.05, iou=0.5, device=dev, imgsz=640)
    res["yolo11m+flip"] = [fuse([detect(d11, f, False), detect(d11, f, True)], 2) for f in frames]
    return res


def round1():
    from scripts.night_detector_eval import consensus
    from scripts.night_pairwise_report import SOURCES, load_coco, load_xml
    data = {w: (load_coco(p) if k == "coco" else load_xml(p)) for w, (k, p) in SOURCES.items()}
    names = sorted(set.intersection(*(set(d) for d in data.values())))
    gts, uncs = zip(*(consensus(data, n) for n in names))
    key = {r["task_id"] + ".jpg": r["video_id"] for r in csv.DictReader((ROOT / "data/n3_night/coordinator/key.csv").open(encoding="utf-8-sig"))}
    return names, list(gts), list(uncs), [key[n] for n in names], [cv2.imread(str(R1_IMAGES / n)) for n in names]


def run():
    from scripts.night_detector_eval import consensus
    from scripts.night_detector_sweep import GRID, counts, f1
    out_dir = R2 / "coordinator"
    ret = load_returned()
    res = {"returned": sorted(ret)}
    if len(ret) < 3:
        res.update(status="BLOCKED_BY_HUMAN_LABELS", reason=f"need >= 3 returned annotators, have {len(ret)}")
    else:
        n1, g1, u1, v1, f1r = round1()
        det1 = detections(f1r)
        thr = {"yolov8n": 0.25}
        thr["yolo11m+flip"] = max(GRID, key=lambda t: f1(*np.sum([counts(det1["yolo11m+flip"][i], g1[i], u1[i], t) for i in range(len(n1))], 0)))
        names = sorted(set.intersection(*(set(d) for d in ret.values())))
        names = [n for n in names if (R2 / "anh" / n).exists()]
        g2, u2 = zip(*(consensus(ret, n) for n in names))
        key = {r["task_id"] + ".jpg": r["video_id"] for r in csv.DictReader((out_dir / "key.csv").open(encoding="utf-8-sig"))}
        v2 = [key[n] for n in names]
        det2 = detections([cv2.imread(str(R2 / "anh" / n)) for n in names])

        def table(det, gts, uncs):
            return {m: np.array([counts(det[m][i], gts[i], uncs[i], thr[m]) for i in range(len(gts))]) for m in det}

        def summary(T, vids, seed=0):
            vids = np.array(vids)
            uv = sorted(set(vids))
            per = {m: {v: T[m][vids == v].sum(0) for v in uv} for m in T}
            rng = np.random.default_rng(seed)
            diffs = []
            for _ in range(2000):
                b = [uv[i] for i in rng.integers(0, len(uv), len(uv))]
                diffs.append(f1(*sum(per["yolo11m+flip"][v] for v in b)) - f1(*sum(per["yolov8n"][v] for v in b)))
            s = {m: dict(zip(("tp", "fp", "fn"), map(int, T[m].sum(0))), f1=round(f1(*T[m].sum(0)), 3)) for m in T}
            s["diff_f1"] = round(s["yolo11m+flip"]["f1"] - s["yolov8n"]["f1"], 3)
            s["ci95"] = [round(float(np.quantile(diffs, q)), 3) for q in (.025, .975)]
            s["n_images"], s["n_videos"], s["n_gt"] = len(vids), len(uv), int(sum(T["yolov8n"].sum(0)[[0, 2]]))
            return s
        T2 = table(det2, g2, u2)
        T1 = table(det1, g1, u1)
        res.update(status="ANALYSED", thresholds=thr, annotators=len(ret), round2=summary(T2, v2),
                   pooled=summary({m: np.r_[T1[m], T2[m]] for m in T2}, v1 + v2))
        res["confirmed"] = res["round2"]["ci95"][0] > 0
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "round2_report.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    md = [f"# Ảnh đêm vòng 2 — trạng thái: **{res['status']}**", "", res.get("reason", "")]
    if res["status"] == "ANALYSED":
        r = res["round2"]
        md += [f"- Người gán nhãn: {res['annotators']}; ngưỡng cố định từ vòng 1: {res['thresholds']}",
               f"- Vòng 2: F1 yolov8n {r['yolov8n']['f1']} · yolo11m+flip {r['yolo11m+flip']['f1']} · hiệu {r['diff_f1']} {r['ci95']} "
               f"({r['n_images']} ảnh, {r['n_videos']} video, {r['n_gt']} hộp chuẩn)",
               f"- Gộp 2 vòng: hiệu {res['pooled']['diff_f1']} {res['pooled']['ci95']}",
               f"- Xác nhận phát hiện của vòng 1: **{'có' if res['confirmed'] else 'không'}**"]
    (out_dir / "round2_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return res


if __name__ == "__main__":
    r = run()
    print(r["status"], r.get("reason", ""), r.get("round2", ""))
