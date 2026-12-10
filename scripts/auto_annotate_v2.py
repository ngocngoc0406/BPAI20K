"""N3-07A-AI v1: fully automated (AI-only) annotation with an ensemble of independent sources. Protocol:
docs/N3_07A_AI_ONLY_PROTOCOL.md (declared before the run). Machine labels only: statuses ACCEPT / UNCERTAIN / UNKNOWN,
never HUMAN_VERIFIED. The locked N3-07A protocol and data/auto_annotation/ (v1) are not modified.

  python -m scripts.auto_annotate_v2 night        # 4 detectors, pseudo-GT = RT-DETR + Faster R-CNN, validated on round-1 humans
  python -m scripts.auto_annotate_v2 k3           # 200 clips, 3 voters per field, temporal stability, difficulty O/M
  python -m scripts.auto_annotate_v2 collision    # 1,276 dev videos from cached tracks + V3 OOF; validated vs Nexar time_of_alert
  python -m scripts.auto_annotate_v2 downstream   # pre-declared H-DS sample-weighting experiment (dev OOF, 5 seeds)
  python -m scripts.auto_annotate_v2 export       # datasets, quality_report.json, provenance_manifest.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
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
import auto_annotate as V1  # noqa: E402

OUT = ROOT / "data/auto_annotation_v2"
PROTOCOL = "N3-07A-AI v1 (docs/N3_07A_AI_ONLY_PROTOCOL.md)"
STATUSES = ("ACCEPT", "UNCERTAIN", "UNKNOWN")
ROAD = {"person": "Pedestrian", "bicycle": "Bicycle", "car": "Car", "motorcycle": "Motorcycle", "bus": "Bus", "truck": "Truck"}
TV_COCO = {1: "Pedestrian", 2: "Bicycle", 3: "Car", 4: "Motorcycle", 6: "Bus", 8: "Truck"}
DET_CONF = {"yolo11m": 0.4, "rtdetr": 0.5, "frcnn": 0.5}       # fixed defaults, not tuned on any human label
K3_DT = 6                                                      # +-6 frames (~0.2 s) for temporal stability
SIG_PROMPTS = {
    "lighting": {"good": "a dashcam photo taken in bright daylight", "low": "a dashcam photo taken at dusk or in dim light",
                 "very_low": "a dashcam photo taken at night in darkness", "glare": "a dashcam photo with strong glare from the sun or headlights"},
    "motion_blur": {"none": "a sharp, clear dashcam photo", "mild": "a slightly blurry dashcam photo", "severe": "a very blurry dashcam photo with motion blur"},
    "complexity": {"simple": "a simple traffic scene that is easy to understand", "complex": "a complex, confusing traffic scene"},
}
_HASH: dict = {}


def sha_file(p) -> str:
    p = Path(p)
    if p not in _HASH:
        _HASH[p] = V1.sha_file(p)
    return _HASH[p]


def weight_hashes():
    import torch
    out = {}
    for m in ("yolov8n", "yolo11m", "rtdetr-l"):
        p = ROOT / f"models/{m}.pt"
        out[m] = sha_file(p) if p.exists() else None
    p = Path(torch.hub.get_dir()) / "checkpoints/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth"
    out["fasterrcnn_resnet50_fpn_v2"] = sha_file(p) if p.exists() else None
    out["siglip2"] = "google/siglip2-base-patch16-224 (HF cache)"
    out["depth"] = "depth-anything/Depth-Anything-V2-Small-hf (HF cache)"
    return out


def ann(value, status, conf, method, evidence, ptype, uncertainty, **kw):
    assert status in STATUSES, status            # HUMAN_VERIFIED is impossible in this protocol
    return {"label": value, "status": status, "confidence": round(float(conf), 3), "uncertainty": uncertainty,
            "annotation_method": method, "evidence": evidence, "property_type": ptype, "protocol_version": PROTOCOL, **kw}


# ------------------------------------------------------------------ independent sources
class Detectors:
    def __init__(self, names=("yolo11m", "rtdetr", "frcnn", "yolov8n")):
        import torch
        from ultralytics import RTDETR, YOLO
        self.torch, self.dev = torch, "cuda" if torch.cuda.is_available() else "cpu"
        self.m = {}
        if "yolo11m" in names:
            self.m["yolo11m"] = YOLO(str(ROOT / "models/yolo11m.pt"))
        if "yolov8n" in names:
            self.m["yolov8n"] = YOLO(str(ROOT / "models/yolov8n.pt"))
        if "rtdetr" in names:
            self.m["rtdetr"] = RTDETR(str(ROOT / "models/rtdetr-l.pt"))
        if "frcnn" in names:
            from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2
            self.m["frcnn"] = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1, box_score_thresh=0.05, min_size=720, max_size=1280).to(self.dev).eval()

    def __call__(self, name, img, conf=0.05):
        """-> list of dict(cls, box=(x,y,w,h) px, conf)"""
        out = []
        if name == "frcnn":
            t = self.torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float().div(255).to(self.dev)
            with self.torch.inference_mode(), self.torch.autocast("cuda", dtype=self.torch.float16, enabled=self.dev == "cuda"):
                r = self.m["frcnn"]([t])[0]
            r = {k: v.float() if v.is_floating_point() else v for k, v in r.items()}
            for b, l, s in zip(r["boxes"].cpu().numpy(), r["labels"].cpu().numpy(), r["scores"].cpu().numpy()):
                if int(l) in TV_COCO and s >= conf:
                    out.append(dict(cls=TV_COCO[int(l)], box=(float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])), conf=float(s)))
            return out
        res = self.m[name].predict(img, conf=conf, iou=0.5, device=self.dev, imgsz=640, verbose=False)[0]
        names = res.names
        for b, c, s in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.cls.cpu().numpy().astype(int), res.boxes.conf.cpu().numpy()):
            n = ROAD.get(names[c])
            if n:
                out.append(dict(cls=n, box=(float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])), conf=float(s)))
        return out


class Siglip:
    def __init__(self):
        import torch
        from transformers import AutoImageProcessor, AutoModel, AutoTokenizer
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        mid = "google/siglip2-base-patch16-224"
        self.tok, self.imp = AutoTokenizer.from_pretrained(mid), AutoImageProcessor.from_pretrained(mid)   # Gemma fast tokenizer
        self.m = AutoModel.from_pretrained(mid, torch_dtype=torch.float16 if self.dev == "cuda" else torch.float32).to(self.dev).eval()
        self.text = {}
        for k, d in SIG_PROMPTS.items():
            enc = self.tok(list(d.values()), padding="max_length", max_length=64, return_tensors="pt").to(self.dev)
            with torch.no_grad():
                e = self.m.get_text_features(**enc)
            e = e.float()
            self.text[k] = (list(d), e / e.norm(dim=-1, keepdim=True))

    def embed(self, imgs):
        x = self.imp(images=[cv2.cvtColor(i, cv2.COLOR_BGR2RGB) for i in imgs], return_tensors="pt").to(self.dev)
        with self.torch.no_grad():
            e = self.m.get_image_features(pixel_values=x["pixel_values"].to(self.m.dtype)).float()
        return e / e.norm(dim=-1, keepdim=True)

    def classify(self, emb):
        """-> {task: (labels, probs (N, K))} softmax over the prompts of each task"""
        out = {}
        for k, (labs, t) in self.text.items():
            logits = (emb @ t.T) * self.m.logit_scale.float().exp() + self.m.logit_bias.float()
            out[k] = (labs, logits.softmax(-1).detach().cpu().numpy())
        return out


def clusters(dets_by_src, thr=0.5):
    """cross-detector clusters (class-agnostic IoU >= thr); each cluster records which sources support it"""
    allb = sorted(((s, d) for s, L in dets_by_src.items() for d in L), key=lambda x: -x[1]["conf"])
    cl = []
    for s, d in allb:
        bx = V1.xywh2xyxy(d["box"])
        for c in cl:
            if s not in c["src"] and V1.iou_xyxy(bx, V1.xywh2xyxy(c["box"])) >= thr:
                c["src"][s] = d
                break
        else:
            cl.append({"box": d["box"], "src": {s: d}})
    for c in cl:
        best = max(c["src"].values(), key=lambda d: d["conf"])
        c["cls"] = best["cls"]
        c["classes"] = sorted({d["cls"] for d in c["src"].values()})
        c["conf"] = float(np.mean([d["conf"] for d in c["src"].values()]))
    return cl


def visibility(box, others, disp, img):
    x, y, w, h = box
    H, W = img.shape[:2]
    cover = V1.occlusion_depth([V1.xywh2xyxy(box)] + [V1.xywh2xyxy(o) for o in others], disp) if others else 0.0
    # occlusion_depth returns the max over all boxes; recompute for this box only
    if others:
        bx = V1.xywh2xyxy(box)
        x0, y0, x1, y1 = [int(round(v)) for v in bx]
        sub = disp[max(y0, 0):max(min(y1, H), y0 + 1), max(x0, 0):max(min(x1, W), x0 + 1)]
        me = float(np.median(sub)) if sub.size else 0.0
        m = np.zeros((max(y1 - y0, 1), max(x1 - x0, 1)), bool)
        rng_ = np.ptp(disp) + 1e-6
        for o in others:
            ob = V1.xywh2xyxy(o)
            if V1.iou_xyxy(bx, ob) >= 0.5:
                continue
            oy0, oy1, ox0, ox1 = int(ob[1]), int(ob[3]), int(ob[0]), int(ob[2])
            s2 = disp[max(oy0, 0):max(min(oy1, H), oy0 + 1), max(ox0, 0):max(min(ox1, W), ox0 + 1)]
            if s2.size and float(np.median(s2)) > me + 0.1 * rng_:
                m[max(oy0 - y0, 0):max(min(oy1 - y0, m.shape[0]), 0), max(ox0 - x0, 0):max(min(ox1 - x0, m.shape[1]), 0)] = True
        cover = float(m.mean())
    trunc = x <= 2 or y <= 2 or x + w >= W - 2 or y + h >= H - 2
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    xi, yi = int(max(x, 0)), int(max(y, 0))
    patch = g[yi:int(y + h), xi:int(x + w)]
    contrast = float(patch.std()) if patch.size else 0.0
    vis = "visible" if cover < 0.15 else ("partially_occluded" if cover < 0.5 else "heavily_occluded")
    return {"visibility": vis, "occluded_fraction": round(cover, 3), "truncated": bool(trunc), "low_contrast": contrast < 12.0,
            "patch_contrast": round(contrast, 1)}


# ------------------------------------------------------------------ night
def night():
    from night_detector_sweep import GRID, counts, f1  # noqa: F401
    from night_round2_pipeline import detections, round1
    t0 = time.perf_counter()
    d = OUT / "night"
    d.mkdir(parents=True, exist_ok=True)
    n1, g1, u1, v1, fr1 = round1()
    names2 = sorted(p.name for p in (V1.R2 / "anh").glob("*.jpg"))
    fr2 = [cv2.imread(str(V1.R2 / "anh" / n)) for n in names2]
    D = Detectors(("rtdetr", "frcnn"))
    depth = V1.Depth()

    def pseudo(img):
        dets = {s: [x for x in D(s, img) if x["conf"] >= DET_CONF[s]] for s in ("rtdetr", "frcnn")}
        disp = depth(img)
        cl = clusters(dets)
        out = []
        for c in cl:
            area = c["box"][2] * c["box"][3]
            both = len(c["src"]) == 2
            flags = []
            if both and len(c["classes"]) > 1:
                flags.append("class_conflict")
            if area < V1.NIGHT_MIN_AREA:
                flags.append("small_below_consensus_rule")
            if not both:
                flags.append("only_" + next(iter(c["src"])))
            st = "ACCEPT" if both and not flags else "UNCERTAIN"
            others = [o["box"] for o in cl if o is not c]
            out.append(dict(cls=c["cls"], box=c["box"], conf=c["conf"], status=st, flags=flags, support=sorted(c["src"]),
                            classes=c["classes"], vis=visibility(c["box"], others, disp, img)))
        return out, dets

    P1 = [pseudo(f) for f in fr1]
    P2 = [pseudo(f) for f in fr2]
    # (a) pseudo-label quality against the >=3-annotator human consensus of round 1 (a ground-truth metric of the pseudo-labels)
    def match(pred, gts, uncs):
        P = [V1.xywh2xyxy(p) for p in pred if p[2] * p[3] >= V1.NIGHT_MIN_AREA]
        G = [V1.xywh2xyxy(g["box"]) for g in gts if g["box"][2] * g["box"][3] >= V1.NIGHT_MIN_AREA]
        U = [V1.xywh2xyxy(u["box"]) for u in uncs]
        used, tp = set(), 0
        for gb in sorted(G, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1])):
            j, v = max(((k, V1.iou_xyxy(gb, pb)) for k, pb in enumerate(P) if k not in used), key=lambda t: t[1], default=(None, 0))
            if v >= 0.5:
                used.add(j)
                tp += 1
        fp = sum(1 for k, pb in enumerate(P) if k not in used and not any(V1.iou_xyxy(pb, ub) >= 0.5 for ub in U))
        return np.array([tp, fp, len(G) - tp])

    def prf(c):
        tp, fp, fn = map(int, c)
        return {"tp": tp, "fp": fp, "fn": fn, "precision": round(tp / max(tp + fp, 1), 3), "recall": round(tp / max(tp + fn, 1), 3),
                "f1": round(2 * tp / max(2 * tp + fp + fn, 1), 3)}

    val = {}
    for key, stset in (("accept", ("ACCEPT",)), ("accept+uncertain", ("ACCEPT", "UNCERTAIN"))):
        val[key] = prf(sum(match([p["box"] for p in P1[i][0] if p["status"] in stset], g1[i], u1[i]) for i in range(len(n1))))
    # (b) does the pseudo-GT reproduce the human ranking yolov8n vs yolo11m on round 1? (pseudo-GT excludes both YOLOs)
    det1, det2 = detections(fr1), detections(fr2)
    thr = {"yolov8n": 0.25, "yolo11m+flip": max(GRID, key=lambda t: f1(*np.sum([counts(det1["yolo11m+flip"][i], g1[i], u1[i], t) for i in range(len(n1))], 0)))}

    def eval_vs(det, refs, uncs_list):
        return {m: prf(sum(match([x["box"] for x in det[m][i] if x["conf"] >= thr[m]], refs[i], uncs_list[i]) for i in range(len(refs)))) for m in det}

    ps1_gt = [[{"box": p["box"]} for p in P1[i][0] if p["status"] == "ACCEPT"] for i in range(len(n1))]
    ps1_unc = [[{"box": p["box"]} for p in P1[i][0] if p["status"] != "ACCEPT"] for i in range(len(n1))]
    ps2_gt = [[{"box": p["box"]} for p in P2[i][0] if p["status"] == "ACCEPT"] for i in range(len(names2))]
    ps2_unc = [[{"box": p["box"]} for p in P2[i][0] if p["status"] != "ACCEPT"] for i in range(len(names2))]
    rank = {"round1_vs_human_consensus (GROUND TRUTH)": eval_vs(det1, list(g1), list(u1)),
            "round1_vs_pseudo_GT (AI-only)": eval_vs(det1, ps1_gt, ps1_unc),
            "round2_vs_pseudo_GT (AI-only, NOT a ground-truth metric)": eval_vs(det2, ps2_gt, ps2_unc)}
    for k, v in rank.items():
        v["f1_gap_yolo11m_minus_yolov8n"] = round(v["yolo11m+flip"]["f1"] - v["yolov8n"]["f1"], 3)
    # missed-detection analysis: pseudo-GT ACCEPT boxes missed by each YOLO on round 2
    miss = Counter()
    for i in range(len(names2)):
        for p in P2[i][0]:
            if p["status"] != "ACCEPT":
                continue
            for m in det2:
                if not any(V1.iou_xyxy(V1.xywh2xyxy(p["box"]), V1.xywh2xyxy(x["box"])) >= 0.5 for x in det2[m][i] if x["conf"] >= thr[m]):
                    miss[m] += 1
    recs = []
    wh = weight_hashes()
    for i, n in enumerate(names2):
        for k, p in enumerate(P2[i][0]):
            recs.append({"dataset": "night_r2", "video_id": n, "frame_id": n, "timestamp_s": None, "input_sha256": sha_file(V1.R2 / "anh" / n),
                         "box_id": k, "box_xywh": [round(v, 1) for v in p["box"]],
                         "model_version": "RT-DETR-L (ultralytics) + Faster R-CNN R50-FPN v2 (torchvision)",
                         "model_weight_sha256": {"rtdetr-l": wh["rtdetr-l"], "frcnn": wh["fasterrcnn_resnet50_fpn_v2"]},
                         "field": "object", **ann(p["cls"], p["status"], p["conf"], "two-family detector consensus (YOLOs excluded)",
                                                  {"support": p["support"], "classes": p["classes"], "flags": p["flags"], **p["vis"]},
                                                  "observable", "low" if p["status"] == "ACCEPT" else "high")})
    (d / "night_records.json").write_text(json.dumps(recs, ensure_ascii=False, indent=1), encoding="utf-8")
    res = {"pseudo_label_quality_round1_vs_humans": val, "detector_ranking": rank, "yolo_thresholds_round1": thr,
           "round2_accept_boxes_missed": dict(miss), "n_round2_records": len(recs),
           "status_counts": dict(Counter(r["status"] for r in recs)), "seconds": round(time.perf_counter() - t0, 1)}
    (d / "night_eval.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("NIGHT2DONE", json.dumps(res))


# ------------------------------------------------------------------ K3
def k3():
    t0 = time.perf_counter()
    d = OUT / "k3"
    d.mkdir(parents=True, exist_ok=True)
    D = Detectors(("yolo11m", "rtdetr", "frcnn"))
    S = Siglip()
    depth = V1.Depth()
    v1 = json.loads((V1.OUT / "k3_ai_proposals/k3_proposals.json").read_text(encoding="utf-8"))["clips"]
    rows = {}
    for n, p in enumerate(sorted(V1.K3_CLIPS.glob("*.mp4"))):
        cid = p.stem
        fr, fps = V1.read_clip(p)
        red = V1.red_frames(fr)
        if len(fr) < 30 or not red:
            rows[cid] = {"error": "unreadable or no red frame"}
            continue
        ti = red[len(red) // 2]
        idx = [max(ti - K3_DT, 0), ti, min(ti + K3_DT, len(fr) - 1)]
        ten = [V1.sharp_ten(x) for x in fr]
        k = max(int(round(0.5 * fps)), 3)
        emb = S.embed([fr[i] for i in idx])
        sig = S.classify(emb)
        per_t = []
        for j, i in enumerate(idx):
            f = fr[i]
            la, eva, _ = V1.light_A(f)
            lb, evb, _ = V1.light_B(f)
            ls = sig["lighting"][0][int(sig["lighting"][1][j].argmax())]
            ba = V1.bucket3(V1.sharp_lap(f), *V1.BLUR_A)
            bb = V1.bucket3(ten[i] / (float(np.median(ten[max(i - k, 0): i + k + 1])) + 1e-9), *V1.BLUR_B)
            bs = sig["motion_blur"][0][int(sig["motion_blur"][1][j].argmax())]
            dets = {s: [x for x in D(s, f) if x["conf"] >= DET_CONF[s]] for s in ("yolo11m", "rtdetr", "frcnn")}
            disp = depth(f) if i == ti else None
            small = {s: V1.count_bucket(sum(1 for x in L if x["box"][3] < V1.SMALL_H)) for s, L in dets.items()}
            occ = {}
            if disp is not None:
                for s, L in dets.items():
                    bx = []
                    for x in sorted(L, key=lambda x: -x["conf"]):
                        b = V1.xywh2xyxy(x["box"])
                        if all(V1.iou_xyxy(b, e) < 0.6 for e in bx):
                            bx.append(b)
                    occ[s] = V1.occ_bucket(V1.occlusion_depth(bx, disp), V1.OCC_B)
            per_t.append({"lighting": {"luma": la, "hsv": lb, "siglip": ls}, "motion_blur": {"laplacian": ba, "tenengrad_rel": bb, "siglip": bs},
                          "small_objects": small, "occlusion": occ, "dets": dets, "ev": {"A": eva, "B": evb}})
        tgt = per_t[1]
        cl = clusters(tgt["dets"])
        disagree = float(np.mean([len(c["src"]) == 1 for c in cl])) if cl else 0.0
        mconf = float(np.mean([c["conf"] for c in cl])) if cl else 0.0
        churn = v1[cid]["fields"]["difficulty"]["evidence"].get("B_track_churn", 0.0) if cid in v1 else 0.0
        complex_p = float(sig["complexity"][1][1][1])
        rows[cid] = {"fps": fps, "n_frames": len(fr), "target": ti, "idx": idx, "per_t": [{k2: v for k2, v in t.items() if k2 != "dets"} for t in per_t],
                     "n_det": {s: len(L) for s, L in tgt["dets"].items()}, "clusters": len(cl), "disagree": disagree, "mean_conf": mconf,
                     "churn": churn, "complex_p": complex_p, "emb": emb[1].cpu().numpy().tolist(), "sha": sha_file(p),
                     "v1_hazard": v1.get(cid, {}).get("auxiliary", {}).get("hazard_signal")}
        if n % 20 == 0:
            print(f"k3v2 {n + 1}/200 {time.perf_counter() - t0:.0f}s", flush=True)
    (d / "k3_raw.json").write_text(json.dumps(rows), encoding="utf-8")
    (d / "timing.json").write_text(json.dumps({"seconds": round(time.perf_counter() - t0, 1), "clips": len(rows)}))
    print("K3RAWDONE", len(rows))


def ood_reference(n=400, seed=5):
    """SigLIP embeddings of one mid frame from n random dev videos (held-out not loaded)"""
    p = OUT / "ood_reference.npy"
    if p.exists():
        return np.load(p)
    from compare_y11m_v3 import make_study
    st = make_study("data/processed/features")
    assert not st.test and not st.test_ext
    ids = sorted(np.random.default_rng(seed).choice(sorted(st.dev), n, replace=False))
    S, frames = Siglip(), []
    for v in ids:
        c = cv2.VideoCapture(str(st.recs[v].path))
        c.set(cv2.CAP_PROP_POS_FRAMES, int(c.get(cv2.CAP_PROP_FRAME_COUNT) // 2))
        ok, f = c.read()
        if ok:
            frames.append(f)
    E = np.concatenate([S.embed(frames[i:i + 16]).cpu().numpy() for i in range(0, len(frames), 16)])
    np.save(p, E)
    return E


def ood_scores(emb, ref, k=5):
    sim = emb @ ref.T
    dist = 1 - np.sort(sim, 1)[:, -k:].mean(1)
    rs = ref @ ref.T
    np.fill_diagonal(rs, -1)
    rdist = 1 - np.sort(rs, 1)[:, -k:].mean(1)
    return dist, float(np.quantile(rdist, 0.95))


def quintile(x):
    r = np.argsort(np.argsort(x, kind="stable"), kind="stable")
    return (r * 5 // len(x)) + 1


def wkappa(a, b, k=5):
    a, b = np.asarray(a) - 1, np.asarray(b) - 1
    O = np.zeros((k, k))
    for x, y in zip(a, b):
        O[x, y] += 1
    Wm = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / (k - 1) ** 2
    Ex = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return float(1 - (Wm * O).sum() / (Wm * Ex).sum())


def k3_labels():
    from scipy.stats import spearmanr
    raw = json.loads((OUT / "k3/k3_raw.json").read_text(encoding="utf-8"))
    ids = [c for c in sorted(raw) if "error" not in raw[c]]
    ref = ood_reference()
    emb = np.array([raw[c]["emb"] for c in ids])
    od, othr = ood_scores(emb, ref)
    wh = weight_hashes()
    recs, stats = [], defaultdict(Counter)
    voters_all = {}
    O_pen, M_parts = [], []
    for c, ood_v in zip(ids, od):
        R = raw[c]
        F = {}
        for field in ("lighting", "motion_blur", "small_objects", "occlusion"):
            votes_t = [R["per_t"][j][field] for j in range(3)]
            tv = votes_t[1]
            if not tv:
                F[field] = (None, "UNKNOWN", {}, False)
                continue
            cnt = Counter(tv.values())
            val, nv = cnt.most_common(1)[0]
            maj = val if nv >= 2 else None
            # temporal stability over the times that HAVE votes (occlusion: depth only at the target frame -> not measured;
            # recorded as a deviation from the declared protocol)
            others = [Counter(v.values()).most_common(1)[0] for v in (votes_t[0], votes_t[2]) if v]
            stable = all(o[1] >= 2 and o[0] == maj for o in others)
            st = "ACCEPT" if maj is not None and stable else "UNCERTAIN"
            F[field] = (maj, st, {"votes_target": tv, "votes_t-0.2s": votes_t[0], "votes_t+0.2s": votes_t[2], "temporally_stable": stable,
                                  "temporal_check": "measured" if others else "not_measured (target frame only)"}, stable)
            stats[field][st] += 1
            voters_all.setdefault(field, []).append(tv)
        pen = 0.0
        for field, table, wgt in (("lighting", V1.LIGHT_PEN, 1.0), ("motion_blur", V1.BLUR_PEN, 1.0), ("small_objects", V1.SMALL_PEN, 1.0), ("occlusion", V1.OCC_PEN, 1.0)):
            v = F[field][2].get("votes_target", {})
            pen += wgt * float(np.mean([table[x] for x in v.values()])) if v else 0.0
        O_pen.append(pen)
        M_parts.append([R["disagree"], 1 - R["mean_conf"], R["churn"], R["complex_p"]])
        for field in ("lighting", "motion_blur", "small_objects", "occlusion"):
            maj, st, ev, _ = F[field]
            recs.append(base_rec(c, R, wh, field, ann(maj, st, 0.8 if st == "ACCEPT" else 0.35, "3-voter majority + temporal stability (+-0.2 s)", ev,
                                                      "observable", "low" if st == "ACCEPT" else "high")))
    O = quintile(np.array(O_pen))
    Mz = np.array(M_parts)
    Mz = (Mz - Mz.mean(0)) / (Mz.std(0) + 1e-9)
    M = quintile(Mz.mean(1))
    for k_, (c, ood_v) in enumerate(zip(ids, od)):
        R = raw[c]
        diff = abs(int(O[k_]) - int(M[k_]))
        val = int(np.floor((O[k_] + M[k_]) / 2 + 0.5))
        is_ood = bool(ood_v > othr)
        st = "ACCEPT" if diff <= 1 and not is_ood else "UNCERTAIN"
        stats["difficulty"][st] += 1
        recs.append(base_rec(c, R, wh, "difficulty", ann(str(val), st, 0.6 if st == "ACCEPT" else 0.3,
                                                         "relative difficulty (quintile within K3): mean of O (observable conditions) and M (model behaviour)",
                                                         {"O_bin": int(O[k_]), "M_bin": int(M[k_]), "O_penalty": round(O_pen[k_], 3),
                                                          "M_components": dict(zip(["detector_disagreement", "1-mean_conf", "track_churn", "siglip_complex_p"],
                                                                                   [round(x, 3) for x in M_parts[k_]])),
                                                          "ood_distance": round(float(ood_v), 4), "ood_threshold": round(othr, 4), "ood": is_ood},
                                                         "subjective_estimate", "high" if st != "ACCEPT" else "medium")))
        hz = R.get("v1_hazard") or {}
        hst = "ACCEPT" if hz.get("status") == "AI_PROPOSED" else ("UNKNOWN" if hz.get("status") == "UNKNOWN" else "UNCERTAIN")
        stats["risk_indicator"][hst] += 1
        recs.append(base_rec(c, R, wh, "risk_indicator", ann(hz.get("label"), hst, hz.get("confidence", 0.0),
                                                             "track TTC proxy from 2 trackers (v1 run, yolov8n & yolo11m ByteTrack)",
                                                             hz.get("evidence", {}), "model_derived", "medium" if hst == "ACCEPT" else "high")))
    # agreement between voters (pairwise Cohen kappa), convergent validity of difficulty
    agree = {}
    for field, vs in voters_all.items():
        srcs = sorted(vs[0])
        pk = {}
        for i in range(len(srcs)):
            for j in range(i + 1, len(srcs)):
                a = [v.get(srcs[i]) for v in vs]
                b = [v.get(srcs[j]) for v in vs]
                cats = sorted(set(a) | set(b))
                pk[f"{srcs[i]}~{srcs[j]}"] = V1.kappa(a, b, cats)
        agree[field] = {"pairwise_cohen_kappa": pk, "all_three_agree": round(float(np.mean([len(set(v.values())) == 1 for v in vs])), 3),
                        "majority_exists": round(float(np.mean([Counter(v.values()).most_common(1)[0][1] >= 2 for v in vs])), 3)}
    rho = spearmanr(O_pen, Mz.mean(1))
    diffv = {"weighted_kappa_O_M": round(wkappa(O, M), 3), "spearman_O_M": round(float(rho.correlation), 3), "spearman_p": float(rho.pvalue),
             "exact_bin_agreement": round(float(np.mean(O == M)), 3), "within_1_bin": round(float(np.mean(np.abs(O - M) <= 1)), 3),
             "previous_v1_kappa_A_B": 0.098, "ood_clips": int((od > othr).sum())}
    (OUT / "k3/k3_records.json").write_text(json.dumps(recs, ensure_ascii=False, indent=1), encoding="utf-8")
    res = {"status_counts": {k: dict(v) for k, v in stats.items()}, "voter_agreement": agree, "difficulty_validity": diffv}
    (OUT / "k3/k3_eval.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print("K3LABELSDONE", json.dumps(res, default=float)[:2500])


def base_rec(c, R, wh, field, a):
    return {"dataset": "K3", "video_id": c, "frame_id": R["target"], "timestamp_s": round(R["target"] / R["fps"], 3), "input_sha256": R["sha"],
            "field": field, "model_version": "pixel rules (auto_annotate 1.0) + SigLIP2-base + YOLO11m/RT-DETR-L/FasterRCNN-v2 + DepthAnythingV2-S",
            "model_weight_sha256": {k: wh[k] for k in ("yolo11m", "rtdetr-l", "fasterrcnn_resnet50_fpn_v2")}, **a}


# ------------------------------------------------------------------ collision anticipation (dev)
def track_series(tracks, hz=10.0):
    per = defaultdict(list)
    for r in tracks:
        if r[1] >= 0:
            per[int(r[1])].append(r)
    return {k: np.array(v) for k, v in per.items()}


def first_danger(tracks, t_limit, hz=10.0, sustain_s=0.3):
    """earliest time (s) the TTC-proxy criterion holds for >= sustain_s within [0, t_limit]; also track summaries"""
    win, need = 5, int(round(sustain_s * hz))
    first, summ, phys_bad, phys_n = None, [], 0, 0
    for tid, a in track_series(tracks).items():
        a = a[np.argsort(a[:, 0])]
        t = a[:, 0] / hz
        cx, by = (a[:, 4] + a[:, 6]) / 2, a[:, 7]
        s = np.sqrt(np.maximum((a[:, 6] - a[:, 4]) * (a[:, 7] - a[:, 5]), 1e-6))
        if len(a) > 1:
            jump = np.hypot(np.diff(cx), np.diff((a[:, 5] + a[:, 7]) / 2)) / np.maximum(np.diff(a[:, 0]), 1)
            ratio = s[1:] / s[:-1]
            phys_bad += int(((jump > 0.25) | (ratio < 0.6) | (ratio > 1.6)).sum())
            phys_n += len(jump)
        if len(a) < win:
            continue
        incor = (cx > 0.30) & (cx < 0.70) & (by > 0.45)
        ttc = np.full(len(a), np.inf)
        for k in range(win - 1, len(a)):
            sl = slice(k - win + 1, k + 1)
            if t[k] - t[k - win + 1] > 1.0:
                continue
            slope = np.polyfit(t[sl], s[sl], 1)[0]
            if slope > 1e-6:
                ttc[k] = s[k] / slope
        cut = bool((~incor[: max(len(a) // 2, 1)]).mean() > 0.7 and incor[-win:].mean() > 0.7)
        crit = incor & ((ttc < 1.5) | (cut & (ttc < 3.0))) & (t <= t_limit)
        run = 0
        for k in range(len(a)):
            run = run + 1 if crit[k] else 0
            if run >= need:
                ft = float(t[k - need + 1])
                first = ft if first is None else min(first, ft)
                break
        fin = ttc[np.isfinite(ttc) & (t <= t_limit)]
        summ.append({"track_id": tid, "class": int(Counter(a[:, 2].astype(int)).most_common(1)[0][0]), "t_start": round(float(t[0]), 1),
                     "t_end": round(float(t[-1]), 1), "in_corridor_frac": round(float(incor.mean()), 2), "mean_conf": round(float(a[:, 3].mean()), 2),
                     "approach_rate": round(float(np.polyfit(t, np.log(s), 1)[0]), 3) if len(a) > 2 else None,
                     "lateral_rate": round(float(np.polyfit(t, cx, 1)[0]), 3) if len(a) > 2 else None,
                     "ttc_p20_s": round(float(np.quantile(fin, 0.2)), 2) if len(fin) else None, "cut_in": cut})
    return first, summ, phys_bad, phys_n


def collision():
    from compare_y11m_v3 import make_study
    from safedrive_v4.temporal import evaluate as E
    t0 = time.perf_counter()
    d = OUT / "collision"
    d.mkdir(parents=True, exist_ok=True)
    st = make_study("data/processed/features")
    assert not st.test and not st.test_ext, "held-out must not be loaded"
    ids = sorted(st.dev)
    oof = pickle.loads((ROOT / "experiments/v4/newinfo/streams_all_rdd_bag5.pkl").read_bytes())["v3"]
    tab = E.video_table(oof, st.recs, ids)
    neg = ~tab["is_pos"]
    fah = tab["fa"][neg].sum(0) / tab["hours"][neg].sum()
    thr10 = float(tab["grid"][np.where(fah <= 10)[0][0]])
    recs, val = [], defaultdict(list)
    phys = [0, 0]
    for v in ids:
        r, f = st.recs[v], st.feats[v]
        dur = float(f.times[-1])
        limit = r.time_of_event if (r.label == 1 and r.time_of_event is not None) else dur
        fd, summ, pb, pn = first_danger(f.tracks, limit)
        phys[0] += pb
        phys[1] += pn
        dark = float(np.median(f.motion[:, 26])) if f.motion.shape[1] > 26 else None
        conf_ok = any(s["mean_conf"] >= 0.4 and (s["t_end"] - s["t_start"]) >= 1.0 for s in summ)
        if fd is None:
            fst = "UNKNOWN"
        else:
            fst = "ACCEPT" if conf_ok else "UNCERTAIN"
        ttc_all = [s["ttc_p20_s"] for s in summ if s["ttc_p20_s"] is not None and s["in_corridor_frac"] > 0.3]
        mt = min(ttc_all) if ttc_all else None
        if not summ:
            risk, rst = None, "UNKNOWN"
        else:
            risk = "high" if (mt is not None and mt < 1.5) else ("medium" if (mt is not None and mt < 3.0) else "low")
            rst = "ACCEPT" if conf_ok else "UNCERTAIN"
        s3 = oof[v]
        cross = np.where(np.asarray(s3["score"]) >= thr10)[0]
        v3_first = float(np.asarray(s3["times"])[cross[0]]) if len(cross) else None
        human = {"event_occurrence": bool(r.label), "event_timestamp_s": r.time_of_event, "earliest_alert_timestamp_s": r.time_of_alert,
                 "source": "Nexar dataset annotation (HUMAN, carried over, not generated)"}
        recs.append({"dataset": "dev_collision", "video_id": v, "frame_id": None, "timestamp_s": None, "input_sha256": None,
                     "input_cache": f"data/processed/features/clean/{v}.npz", "duration_s": round(dur, 2), "dataset_labels": human,
                     "model_version": "cached yolov8n+ByteTrack tracks (feature cache v3, 10 Hz) + V3 OOF (5-seed bag, run_newinfo_study all_rdd_bag5)",
                     "model_weight_sha256": {"yolov8n": weight_hashes()["yolov8n"]},
                     "first_observable_danger_signal": ann(None if fd is None else round(fd, 2), fst, 0.6 if fst == "ACCEPT" else (0.3 if fst == "UNCERTAIN" else 0.0),
                                                           "TTC proxy (box scale expansion) in ego corridor, sustained 0.3 s, before the event",
                                                           {"limit_s": round(limit, 2)}, "model_derived", "medium" if fst == "ACCEPT" else "high"),
                     "collision_risk": ann(risk, rst, 0.5, "min robust (p20) TTC proxy of corridor tracks", {"min_ttc_p20_s": mt}, "model_derived",
                                           "medium" if rst == "ACCEPT" else "high"),
                     "trajectories": summ[:30], "n_tracks": len(summ), "median_brightness": dark,
                     "v3_prediction": {"source": "V3 OOF (model never trained on this video)", "max_score": round(float(np.max(s3["score"])), 4),
                                       "first_cross_10FAh_s": v3_first, "threshold_10FAh": round(thr10, 4)}})
        if r.label == 1 and r.time_of_alert is not None:
            val["pos_ai"].append(fd)
            val["pos_v3"].append(v3_first if (v3_first is not None and v3_first <= r.time_of_event) else None)
            val["alert"].append(r.time_of_alert)
            val["event"].append(r.time_of_event)
        elif r.label == 0:
            val["neg_ai"].append(fd)
            val["neg_hours"].append(dur / 3600)

    def timing(first):
        a = np.array([x if x is not None else np.nan for x in first], float)
        al, ev = np.array(val["alert"]), np.array(val["event"])
        ok = ~np.isnan(a)
        err = a[ok] - al[ok]
        return {"coverage_before_event": round(float(ok.mean()), 3), "median_minus_alert_s": round(float(np.median(err)), 2) if ok.any() else None,
                "within_1s_of_alert": round(float((np.abs(err) <= 1).mean()), 3) if ok.any() else None,
                "earlier_than_alert": round(float((err < 0).mean()), 3) if ok.any() else None,
                "median_lead_before_event_s": round(float(np.median(ev[ok] - a[ok])), 2) if ok.any() else None}

    nn = np.array([x is not None for x in val["neg_ai"]])
    res = {"videos": len(ids), "positives_with_alert": len(val["alert"]),
           "ai_first_danger_vs_human_alert (GROUND-TRUTH check)": timing(val["pos_ai"]),
           "v3_first_cross_vs_human_alert (reference)": timing(val["pos_v3"]),
           "ai_signal_on_negative_videos": {"fraction_videos": round(float(nn.mean()), 3), "per_hour": round(float(nn.sum() / sum(val["neg_hours"])), 2)},
           "status_counts_first_danger": dict(Counter(r["first_observable_danger_signal"]["status"] for r in recs)),
           "status_counts_risk": dict(Counter(r["collision_risk"]["status"] for r in recs)),
           "physical_consistency": {"implausible_steps": phys[0], "steps": phys[1], "fraction": round(phys[0] / max(phys[1], 1), 4)},
           "seconds": round(time.perf_counter() - t0, 1)}
    (d / "collision_records.json").write_text(json.dumps(recs, ensure_ascii=False, default=float), encoding="utf-8")
    (d / "collision_eval.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print("COLLISIONDONE", json.dumps(res, default=float))


# ------------------------------------------------------------------ downstream (pre-declared H-DS)
def downstream(seeds=(42, 43, 44, 45, 46)):
    import run_newinfo_study as NI
    from compare_y11m_v3 import GROUPS as V3G, LABELS, W, make_study
    from safedrive_v4.temporal import evaluate as E
    from src.features.window_features import build_matrix, video_window_matrix
    from src.prediction.windows import train_samples
    t0 = time.perf_counter()
    st = make_study("data/processed/features")
    assert not st.test and not st.test_ext
    ids = sorted(st.dev)
    fd = {r["video_id"]: r["first_observable_danger_signal"]["label"]
          for r in json.loads((OUT / "collision/collision_records.json").read_text(encoding="utf-8"))}
    cfg = st.cfg_for(LABELS)
    arms = {"v3": {}, "v3_hds_weighted": {}}
    nw = Counter()
    for k in range(5):
        tr = [v for v in ids if st.fold[v] != k]
        te = [v for v in ids if st.fold[v] == k]
        r2 = np.random.default_rng(600 + k)
        smp = sum((train_samples([st.recs[v] for v in tr], st.feats, cfg, r2) for _ in range(3)), [])
        X, y = build_matrix(smp, st.feats, W, V3G)
        w = np.ones(len(y))
        for i, s in enumerate(smp):
            if s.label == 1:
                f = fd.get(s.video_id)
                if f is None or f > s.t_end:
                    w[i] = 0.5
                    nw["down"] += 1
                else:
                    nw["kept"] += 1
        times = {v: st.feats[v].times[np.arange(0, len(st.feats[v].times), st.stride)] for v in te}
        Sx = {v: video_window_matrix(st.feats[v], times[v], W, V3G) for v in te}
        base = [NI.lgbm(s).fit(X, y) for s in seeds]
        wtd = [NI.lgbm(s).fit(X, y, sample_weight=w) for s in seeds]
        for v in te:
            arms["v3"][v] = {"times": times[v], "score": np.mean([m.predict_proba(Sx[v])[:, 1] for m in base], 0)}
            arms["v3_hds_weighted"][v] = {"times": times[v], "score": np.mean([m.predict_proba(Sx[v])[:, 1] for m in wtd], 0)}
        print(f"downstream fold {k} {time.perf_counter() - t0:.0f}s", flush=True)
    res, tabs = NI.evaluate(st, ids, arms)
    out = {"hypothesis": "H-DS (pre-declared in docs/N3_07A_AI_ONLY_PROTOCOL.md)", "seeds": list(seeds), "positive_windows": dict(nw),
           "arms": res, "criterion": "CI95 of delta S excludes 0", "seconds": round(time.perf_counter() - t0, 1)}
    d = OUT / "downstream"
    d.mkdir(parents=True, exist_ok=True)
    (d / "downstream_result.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print("DOWNSTREAMDONE", json.dumps(out, default=float)[:1500])


# ------------------------------------------------------------------ export
def export():
    night_r = json.loads((OUT / "night/night_records.json").read_text(encoding="utf-8"))
    k3_r = json.loads((OUT / "k3/k3_records.json").read_text(encoding="utf-8"))
    col = json.loads((OUT / "collision/collision_records.json").read_text(encoding="utf-8"))
    # QC gate (validation against the HUMAN Nexar labels): a machine field that does not discriminate positive from negative
    # videos (rate on positives - rate on negatives <= 0.20) cannot be ACCEPT; it is demoted to UNCERTAIN and the reason recorded.
    gate = {}
    pos = [r for r in col if r["dataset_labels"]["event_occurrence"]]
    negs = [r for r in col if not r["dataset_labels"]["event_occurrence"]]
    for fld, hit in (("first_observable_danger_signal", lambda r: r["first_observable_danger_signal"]["label"] is not None),
                     ("collision_risk", lambda r: r["collision_risk"]["label"] == "high")):
        rp, rn = float(np.mean([hit(r) for r in pos])), float(np.mean([hit(r) for r in negs]))
        gate[fld] = {"rate_positive_videos": round(rp, 3), "rate_negative_videos": round(rn, 3), "discrimination": round(rp - rn, 3),
                     "passed": rp - rn > 0.20}
        if not gate[fld]["passed"]:
            for r in col:
                if r[fld]["status"] == "ACCEPT":
                    r[fld]["status"] = "UNCERTAIN"
                    r[fld]["qc_gate"] = f"demoted: field fails the human-label discrimination check (pos {rp:.2f} vs neg {rn:.2f})"
    if not gate["first_observable_danger_signal"]["passed"]:      # the K3 risk indicator uses the same TTC-proxy method
        for r in k3_r:
            if r["field"] == "risk_indicator" and r["status"] == "ACCEPT":
                r["status"] = "UNCERTAIN"
                r["qc_gate"] = "demoted: same TTC-proxy method failed the human-label discrimination check on dev"
    col_r = []
    for r in col:
        for fld in ("first_observable_danger_signal", "collision_risk"):
            col_r.append({k: v for k, v in r.items() if k not in ("first_observable_danger_signal", "collision_risk", "trajectories")} | {"field": fld, **r[fld]})
    allr = night_r + k3_r + col_r
    for r in allr:
        assert r["status"] in STATUSES and r["status"] != "HUMAN_VERIFIED"
    sets = {"pseudo_labels": allr, "consensus_accept": [r for r in allr if r["status"] == "ACCEPT"],
            "uncertain_unknown": [r for r in allr if r["status"] != "ACCEPT"]}
    dis = []
    for r in k3_r:
        v = r["evidence"].get("votes_target") if isinstance(r["evidence"], dict) else None
        if v and len(set(v.values())) > 1:
            dis.append({"dataset": "K3", "video_id": r["video_id"], "field": r["field"], "votes": v, "status": r["status"]})
        if r["field"] == "difficulty" and r["evidence"]["O_bin"] != r["evidence"]["M_bin"]:
            dis.append({"dataset": "K3", "video_id": r["video_id"], "field": "difficulty", "votes": {"O": r["evidence"]["O_bin"], "M": r["evidence"]["M_bin"]}, "status": r["status"]})
    for r in night_r:
        if r["status"] != "ACCEPT":
            dis.append({"dataset": "night_r2", "video_id": r["video_id"], "field": f"box{r['box_id']}", "votes": r["evidence"]["support"],
                        "classes": r["evidence"]["classes"], "status": r["status"]})
    sets["model_disagreement"] = dis
    dd = OUT / "datasets"
    dd.mkdir(parents=True, exist_ok=True)
    for k, v in sets.items():
        with (dd / f"{k}.jsonl").open("w", encoding="utf-8") as fh:
            for r in v:
                fh.write(json.dumps(r, ensure_ascii=False, default=float) + "\n")
    ev = {n: json.loads((OUT / p).read_text()) for n, p in (("night", "night/night_eval.json"), ("k3", "k3/k3_eval.json"),
                                                            ("collision", "collision/collision_eval.json"))}
    dsp = OUT / "downstream/downstream_result.json"
    ev["downstream"] = json.loads(dsp.read_text()) if dsp.exists() else None
    v1a = json.loads((V1.OUT / "audit.json").read_text(encoding="utf-8")) if (V1.OUT / "audit.json").exists() else {}
    qr = {"protocol": PROTOCOL, "created": datetime.now().isoformat(timespec="seconds"),
          "counts": {k: len(v) for k, v in sets.items()},
          "status_share": {ds: {s: round(c / max(n, 1), 3) for s, c in Counter(r["status"] for r in allr if r["dataset"] == ds).items()}
                           for ds in sorted({r["dataset"] for r in allr}) for n in [sum(1 for r in allr if r["dataset"] == ds)]},
          "duplicates_from_audit": {"k3_near_dup_target_frames": v1a.get("k3", {}).get("near_duplicate_target_frames"),
                                    "night_r2_near_dup": v1a.get("night_r2", {}).get("near_duplicates_within_r2"),
                                    "night_r2_vs_r1": v1a.get("night_r2", {}).get("near_duplicates_vs_round1")},
          "evaluations": ev, "qc_gate_collision_fields": gate,
          "not_claimable": ["model agreement is not human agreement", "metrics against pseudo-GT are not ground-truth metrics",
                            "machine difficulty is not human-perceived difficulty (needs K3 with people)",
                            "no machine label is HUMAN_VERIFIED"]}
    (OUT / "quality_report.json").write_text(json.dumps(qr, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    code = ["scripts/auto_annotate_v2.py", "scripts/auto_annotate.py", "scripts/night_round2_pipeline.py", "scripts/run_newinfo_study.py",
            "docs/N3_07A_AI_ONLY_PROTOCOL.md"]
    man = {"protocol": PROTOCOL, "created": qr["created"], "weights_sha256": weight_hashes(), "env": V1.models_info(),
           "code_sha256": {c: sha_file(ROOT / c) for c in code},
           "constants": {"DET_CONF": DET_CONF, "K3_DT": K3_DT, "SIG_PROMPTS": SIG_PROMPTS},
           "inputs": {"k3_clips": len(list(V1.K3_CLIPS.glob("*.mp4"))), "night_r2_images": len(list((V1.R2 / "anh").glob("*.jpg"))),
                      "dev_videos": len(col), "held_out_loaded": False},
           "outputs_sha256": {str(p.relative_to(OUT)): sha_file(p) for p in sorted(OUT.rglob("*")) if p.is_file() and p.suffix in (".json", ".jsonl")
                              and p.name not in ("provenance_manifest.json",)},
           "reproduce": "python -m scripts.auto_annotate_v2 night && ... k3 && ... k3_labels && ... collision && ... downstream && ... export"}
    (OUT / "provenance_manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print("EXPORTDONE", json.dumps(qr["counts"]), json.dumps(qr["status_share"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["night", "k3", "k3_labels", "collision", "downstream", "export"])
    a = ap.parse_args()
    {"night": night, "k3": k3, "k3_labels": k3_labels, "collision": collision, "downstream": downstream, "export": export}[a.cmd]()


if __name__ == "__main__":
    main()
