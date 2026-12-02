"""AI-core P2c (diagnostic only): lateral motion on the road plane from the bounding-box ground-contact point.
Pre-registered in docs/AI_CORE_P1_P2C_P3_PREREGISTRATION.md (its SHA-256 is stored in the output).

    python -m safedrive_v4.evaluation.p2c_ground_lateral --tag p2c_ground_lateral [--workers 10]

Compared quantities (no product code is changed):
  R0  builder vx, no camera transform, with the builder's own CUTTING_IN_FRONT_OF / CROSSING_PATH rules
  R1  builder vx with the current full compensation (v3 estimator emulated: est_urban, est_open), builder rules
  G1  X/h = (x_c - 0.5) * (16/9) / (y_b - y_h) of the bottom-centre contact point (square pixels: the focal length cancels;
      assumed horizon y_h = 0.5, camera height h = 1.3 m); lateral speed = causal least-squares slope over the past 0.5 s
      (>= 4 points), ego frame
  G2  G1 minus the ego-yaw part: horizontal shift of (0.5, y_h) under each step-to-step homography, converted to the object's
      depth (primary H: est_urban; est_open reported)
  G3  contact point at s-3 warped by the accumulated EXISTING homography; (X/h now - X/h warped) * h / 0.3 s
  Contact point invalid: bottom truncated (y_b > 0.995), y_b - y_h < 0.02, or occluded by a box with a lower bottom (IoU >= 0.2).
Physical rules (G* and ground truth; persistence: hit now and >= 2 of the last 3 steps): ego lane |X| < 1.8 m, adjacent
1.8 <= |X| < 5.4 m, Z <= 30 m; CUTTING_IN: vehicle in the adjacent lane, inward lateral speed >= 0.5 m/s and
(|X| - 1.8) / speed <= 1.5 s; CROSSING_PATH: pedestrian, |X| < 5.4 m, |lateral speed| >= 0.5 m/s, and (|X| < 1.8 or inward).
Truth uses the object's true ego-frame position and its OWN lateral velocity (lat_own, P2b).
Synthetic scenes: P2 geometry (camera 1.3 m, 90 deg, 10 Hz), 20 seeds per scene, lateral motion starts at t = 1.0 s (0.5 s
ramp); box noise level 1 = M3 dev (sigma log w = log h = 0.012, sigma centre = 0.008 sqrt(area)), level 2 = double;
sensitivity: horizon assumption +-1 deg (y_h +- 0.0155), bottom 25 % occluded, est_open homography.
Dev (1,276 videos, no ground truth): contact-distance vs height-distance consistency for cars (car height 1.5 m assumed),
invalid contact share, negative-video onsets per minute and flicker of G2 relations vs the current builder relations.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from safedrive_v4.evaluation.p2_motion_semantics import (DT, FX, FY, H_CAM, SIZES, H_est, Ry, background, ego_pose,  # noqa: E402
                                                         project, to_cam)

OUT_DIR = "experiments/v4/ai_core_benchmark"
PREREG = "docs/AI_CORE_P1_P2C_P3_PREREGISTRATION.md"
ASPECT = 16.0 / 9.0
Y_H, H_ASSUMED = 0.5, 1.3
LANE, ADJ, ZMAX, VMIN, TTL = 1.8, 5.4, 30.0, 0.5, 1.5
STEPS, T_ON, RAMP = 30, 1.0, 0.5
RELS = ("CUTTING_IN_FRONT_OF", "CROSSING_PATH")
_OPENED: list = []


def _init(held):
    hs = set(held)

    def hook(ev, args):
        if ev == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
            n = os.fsdecode(os.fspath(args[0])).replace("\\", "/").rsplit("/", 1)[-1]
            if n.split(".")[0] in hs and n.endswith((".npz", ".mp4")):
                _OPENED.append(n)
    sys.addaudithook(hook)


# ------------------------------------------------------------------ synthetic world
def ramp_int(t: float) -> float:
    if t <= T_ON:
        return 0.0
    if t <= T_ON + RAMP:
        return (t - T_ON) ** 2 / (2 * RAMP)
    return RAMP / 2 + (t - T_ON - RAMP)


def ramp(t: float) -> float:
    return float(np.clip((t - T_ON) / RAMP, 0, 1))


def state(o: dict, t: float) -> tuple[np.ndarray, np.ndarray]:
    """World centre (on the road) and world velocity."""
    pos = np.array([o["x"] + o["vx"] * t + o["lat"] * ramp_int(t), H_CAM, o["z"] + o["vz"] * t])
    vel = np.array([o["vx"] + o["lat"] * ramp(t), 0.0, o["vz"]])
    return pos, vel


def box_of(o: dict, t: float, ego: dict) -> np.ndarray:
    c, v = state(o, t)
    psi = float(np.arctan2(v[0], v[2])) if abs(v[2]) > 0.3 or abs(v[0]) > 0.3 else 0.0
    w, h, l = SIZES[o["kind"]]
    pts = np.array([[sx * w / 2, -sy * h, sz * l / 2] for sx in (-1, 1) for sy in (0, 1) for sz in (-1, 1)])
    P = (Ry(psi) @ pts.T).T + c
    p, a = ego_pose(t, ego["v"], ego["yaw_rate"])
    Xc = to_cam(P, p, a)
    if (Xc[:, 2] < 1.0).any():
        return np.array([np.nan] * 4)
    uv = project(Xc)
    return np.array([uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()])


def truth(o: dict, t: float, ego: dict) -> dict:
    c, v = state(o, t)
    p, a = ego_pose(t, ego["v"], ego["yaw_rate"])
    Xc = to_cam(c, p, a)[0]
    lat_own = float(v @ (Ry(a) @ np.array([1.0, 0, 0])))
    return {"X": float(Xc[0]), "Z": float(Xc[2]), "lat_own": lat_own}


def phys_hit(kind: str, X: float, Z: float, v: float) -> dict:
    ax = abs(X)
    inward = -np.sign(X) * v if ax > 1e-6 else abs(v)
    cut = kind == "car" and LANE <= ax < ADJ and Z <= ZMAX and inward >= VMIN and (ax - LANE) / max(inward, 1e-6) <= TTL
    cross = kind == "pedestrian" and ax < ADJ and Z <= ZMAX and abs(v) >= VMIN and (ax < LANE or inward > 0)
    return {"CUTTING_IN_FRONT_OF": bool(cut), "CROSSING_PATH": bool(cross)}


def persist(h: list[bool]) -> list[bool]:
    return [bool(h[i] and sum(h[max(0, i - 2):i + 1]) >= 2) for i in range(len(h))]


# ------------------------------------------------------------------ ground-plane estimators
def contact(b: np.ndarray, y_h: float) -> tuple[float, float] | None:
    if not np.all(np.isfinite(b)) or b[3] > 0.995 or b[3] - y_h < 0.02:
        return None
    xc = (b[0] + b[2]) / 2
    Xh = (xc - 0.5) * ASPECT / (b[3] - y_h)
    Zh = FY / (b[3] - y_h)                       # Z / h with the synthetic focal length (dev: assumed 90 deg field of view)
    return Xh * H_ASSUMED, Zh * H_ASSUMED


def lsq_slope(ts: list, xs: list) -> float | None:
    if len(ts) < 4:
        return None
    t = np.array(ts) - ts[-1]
    return float(np.polyfit(t, np.array(xs), 1)[0])


def ground_series(boxes: list, Hs: list, y_h: float) -> dict:
    """Per step G1, G2, G3 (m/s), X (m), Z (m) from boxes and step-to-step homographies (Hs[s] maps s-1 -> s)."""
    out = {"X": [], "Z": [], "G1": [], "G2": [], "G3": []}
    cps = [contact(b, y_h) for b in boxes]
    for s in range(len(boxes)):
        cp = cps[s]
        if cp is None:
            for k in out:
                out[k].append(None)
            continue
        X, Z = cp
        out["X"].append(X)
        out["Z"].append(Z)
        idx = [i for i in range(max(0, s - 5), s + 1) if cps[i] is not None]
        g1 = lsq_slope([i * DT for i in idx], [cps[i][0] for i in idx])
        out["G1"].append(g1)
        if g1 is not None:
            yb = boxes[s][3]
            shifts = []
            for i in range(max(1, s - 4), s + 1):
                q = Hs[i] @ np.array([0.5, y_h, 1.0])
                shifts.append((q[0] / q[2] - 0.5) * ASPECT * H_ASSUMED / (yb - y_h))
            out["G2"].append(g1 - float(np.mean(shifts)) / DT)
        else:
            out["G2"].append(None)
        if s >= 3 and cps[s - 3] is not None:
            b0 = boxes[s - 3]
            A = np.eye(3)
            for i in range(s - 2, s + 1):
                A = Hs[i] @ A
            q = A @ np.array([(b0[0] + b0[2]) / 2, b0[3], 1.0])
            qx, qy = q[0] / q[2], q[1] / q[2]
            if qy - y_h >= 0.02:
                Xw = (qx - 0.5) * ASPECT / (qy - y_h) * H_ASSUMED
                out["G3"].append((X - Xw) / (3 * DT))
            else:
                out["G3"].append(None)
        else:
            out["G3"].append(None)
    return out


# ------------------------------------------------------------------ scenes
def scenes() -> list[tuple[str, dict, dict]]:
    out = []
    egos = {"still": {"v": 0.0, "yaw_rate": 0.0}, "straight": {"v": 10.0, "yaw_rate": 0.0}, "turning": {"v": 8.0, "yaw_rate": 0.15}}
    for D in (8, 15, 25):
        for en, ego in egos.items():
            rv = ego["v"]

            def z0(vz):
                return D - (vz - rv) * 2.0          # object at about D m ahead at t = 2 s
            out.append((f"static car adjacent lane | ego {en} | D{D}", ego, {"kind": "car", "x": 3.5, "z": z0(0), "vx": 0, "vz": 0, "lat": 0}))
            out.append((f"static pedestrian roadside | ego {en} | D{D}", ego, {"kind": "pedestrian", "x": -2.6, "z": z0(0), "vx": 0, "vz": 0, "lat": 0}))
            out.append((f"pedestrian crossing 1.5 m/s | ego {en} | D{D}", ego, {"kind": "pedestrian", "x": -4.0, "z": z0(0), "vx": 0, "vz": 0, "lat": 1.5}))
            out.append((f"car approaching in ego lane | ego {en} | D{D}", ego, {"kind": "car", "x": 0.0, "z": z0(rv - 6 if rv else -6), "vx": 0,
                                                                                 "vz": (rv - 6 if rv else -6), "lat": 0}))
        for en, ego in (("still", egos["still"]), ("straight", egos["straight"])):
            rv = ego["v"]
            for nm, dv in (("faster", 3.0), ("same speed", 0.0), ("slower", -4.0)):
                if en == "still" and nm != "faster":
                    continue
                vz = rv + dv
                out.append((f"car cutting in 1.5 m/s, {nm} | ego {en} | D{D}", ego,
                            {"kind": "car", "x": 3.6, "z": D - dv * 2.0, "vx": 0, "vz": vz, "lat": -1.5}))
        out.append((f"adjacent car same speed, no lane change | ego straight | D{D}", egos["straight"],
                    {"kind": "car", "x": 3.5, "z": D, "vx": 0, "vz": 10.0, "lat": 0}))
    return out


def run_scene(args) -> list[dict]:
    """One scene x seed: all methods and sensitivities."""
    name, ego, o, seed = args
    from safedrive_v4.config import load_config
    from safedrive_v4.scene_graph.builder import SceneGraphBuilder
    cfg = load_config()
    rng = np.random.default_rng(1000 + seed)
    true_boxes = [box_of(o, s * DT, ego) for s in range(STEPS)]
    tr = [truth(o, s * DT, ego) for s in range(STEPS)]
    # homographies (emulated v3 estimator), objects masked
    Hs = {}
    for var in ("est_urban", "est_open"):
        r2 = np.random.default_rng(seed)
        Xw = background(var, r2)
        H = [np.eye(3)]
        for s in range(1, STEPS):
            H.append(_hest(var, s, ego, true_boxes, r2, Xw))
        Hs[var] = H
    rows = []
    for noise in (1, 2):
        nb = []
        for b in true_boxes:
            if not np.all(np.isfinite(b)):
                nb.append(b)
                continue
            area = max((b[2] - b[0]) * (b[3] - b[1]), 1e-6)
            cx, cy = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]) + rng.normal(0, 0.008 * noise * np.sqrt(area), 2)
            w = (b[2] - b[0]) * np.exp(rng.normal(0, 0.012 * noise))
            h = (b[3] - b[1]) * np.exp(rng.normal(0, 0.012 * noise))
            nb.append(np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]))
        variants = [("main", nb, Y_H, "est_urban")]
        if noise == 1:
            occl = [np.array([b[0], b[1], b[2], b[3] - 0.25 * (b[3] - b[1])]) if np.all(np.isfinite(b)) else b for b in nb]
            variants += [("horizon_+1deg", nb, Y_H + 0.0155, "est_urban"), ("horizon_-1deg", nb, Y_H - 0.0155, "est_urban"),
                         ("bottom_occluded_25pct", occl, Y_H, "est_urban"), ("est_open_homography", nb, Y_H, "est_open")]
        for vname, boxes, y_h, hv in variants:
            g = ground_series(boxes, Hs[hv], y_h)
            rec = {"scene": name, "seed": seed, "noise": noise, "variant": vname, "kind": o["kind"],
                   "ego": name.split("| ego ")[1].split(" |")[0], "D": int(name.split("| D")[1]), "steps": []}
            # builder relations (R0, R1) only for the main variant
            bset = {}
            if vname == "main":
                for bname, M in (("R0", None), ("R1u", "est_urban"), ("R1o", "est_open")):
                    b = SceneGraphBuilder(cfg, 10.0)
                    rels, vxs = [], []
                    for s in range(STEPS):
                        bb = boxes[s]
                        dets = np.zeros((0, 7)) if not np.all(np.isfinite(bb)) else np.array([[1, 0 if o["kind"] == "pedestrian" else 2, 0.9, *bb]])
                        snap = b.update(s, s * DT, dets, None if (M is None or s == 0) else Hs[M][s],
                                        {"flow_mag_mean": 0.03 if ego["v"] else 0.0, "flow_dx_median": 0.0, "brightness": 0.5, "mean_det_conf": 0.9})
                        rels.append({e.relation_type for e in snap.edges if e.source_node == "obj:1" and e.relation_type in RELS})
                        n = snap.nodes.get("obj:1")
                        vxs.append(None if n is None or n.velocity_estimate is None else n.velocity_estimate[0])
                    bset[bname] = (rels, vxs)
            hits = {m: {r: [] for r in RELS} for m in ("G1", "G2", "G3")}
            thit = {r: [] for r in RELS}
            for s in range(STEPS):
                t = tr[s]
                vis = np.all(np.isfinite(true_boxes[s])) and 0 <= true_boxes[s][0] and true_boxes[s][2] <= 1 and true_boxes[s][3] <= 0.995
                th = phys_hit(o["kind"], t["X"], t["Z"], t["lat_own"]) if vis else {r: False for r in RELS}
                for r in RELS:
                    thit[r].append(th[r])
                for m in ("G1", "G2", "G3"):
                    v = g[m][s]
                    hm = phys_hit(o["kind"], g["X"][s], g["Z"][s], v) if (v is not None and g["X"][s] is not None) else {r: False for r in RELS}
                    for r in RELS:
                        hits[m][r].append(hm[r])
                st = {"t": s * DT, "visible": bool(vis), "X_true": t["X"], "Z_true": t["Z"], "lat_own": t["lat_own"],
                      "X_est": g["X"][s], "G1": g["G1"][s], "G2": g["G2"][s], "G3": g["G3"][s]}
                for bname, (rels, vxs) in bset.items():
                    st[bname + "_vx_mps"] = None if vxs[s] is None else vxs[s] * t["Z"] / FX     # image units -> m/s at TRUE depth
                    for r in RELS:
                        st[f"{bname}:{r}"] = r in rels[s]
                rec["steps"].append(st)
            for r in RELS:
                tv = persist(thit[r])
                for s in range(STEPS):
                    rec["steps"][s][f"truth:{r}"] = tv[s]
                for m in ("G1", "G2", "G3"):
                    pv = persist(hits[m][r])
                    for s in range(STEPS):
                        rec["steps"][s][f"{m}:{r}"] = pv[s]
            rows.append(rec)
    return rows


def _hest(var, s, ego, true_boxes, rng, Xw):
    """Emulated v3 estimator between s-1 and s with the object's true boxes masked (padded 10 %)."""
    import cv2
    out = []
    for tt, b in ((s - 1, true_boxes[s - 1]), (s, true_boxes[s])):
        p, a = ego_pose(tt * DT, ego["v"], ego["yaw_rate"])
        Xc = to_cam(Xw, p, a)
        uv = project(Xc)
        ok = (Xc[:, 2] > 0.5) & (uv[:, 0] > 0) & (uv[:, 0] < 1) & (uv[:, 1] > 0) & (uv[:, 1] < 0.88)
        if np.all(np.isfinite(b)):
            pw, ph = 0.1 * (b[2] - b[0]), 0.1 * (b[3] - b[1])
            ok &= ~((uv[:, 0] > b[0] - pw) & (uv[:, 0] < b[2] + pw) & (uv[:, 1] > b[1] - ph) & (uv[:, 1] < b[3] + ph))
        out.append((uv, ok))
    sel = out[0][1] & out[1][1]
    if sel.sum() < 12:
        return np.eye(3)
    S = np.diag([320.0, 180.0, 1.0])
    a_ = out[0][0][sel] * [320, 180] + rng.normal(0, 0.3, (sel.sum(), 2))
    b_ = out[1][0][sel] * [320, 180] + rng.normal(0, 0.3, (sel.sum(), 2))
    H, _ = cv2.findHomography(a_.astype(np.float32), b_.astype(np.float32), cv2.RANSAC, 2.0)
    if H is None or abs(np.linalg.det(H[:2, :2]) - 1) >= 0.5:
        return np.eye(3)
    M = np.linalg.inv(S) @ H @ S
    return M / M[2, 2]


# ------------------------------------------------------------------ synthetic metrics
def prf(recs: list[dict], method: str, rel: str) -> dict:
    tp = fp = fn = 0
    for r in recs:
        for st in r["steps"]:
            if not st["visible"] or st["t"] < 0.6:
                continue
            p, t = st.get(f"{method}:{rel}", False), st[f"truth:{rel}"]
            tp += p and t
            fp += p and not t
            fn += t and not p
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    f1 = 2 * prec * rec / (prec + rec) if prec and rec else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec, "f1": f1}


def segs(x: list[bool]) -> int:
    return sum(1 for i, v in enumerate(x) if v and (i == 0 or not x[i - 1]))


def latency_and_segments(recs: list[dict], method: str, rel: str) -> dict:
    lat, missed, pred_seg, true_seg, false_seg_runs = [], 0, 0, 0, 0
    for r in recs:
        vis = [st["visible"] and st["t"] >= 0.6 for st in r["steps"]]
        tv = [st[f"truth:{rel}"] and v for st, v in zip(r["steps"], vis)]
        pv = [st.get(f"{method}:{rel}", False) and v for st, v in zip(r["steps"], vis)]
        ts, ps = segs(tv), segs(pv)
        true_seg += ts
        pred_seg += ps
        if ts == 0 and ps > 0:
            false_seg_runs += 1
        if ts:
            on = next(i for i, v in enumerate(tv) if v)
            det = next((i for i, v in enumerate(pv) if v and i >= on - 5), None)
            if det is None:
                missed += 1
            else:
                lat.append(max(det - on, 0) * DT)
    return {"median_latency_s": float(np.median(lat)) if lat else None, "events": len(lat) + missed, "missed_events": missed,
            "predicted_segments": pred_seg, "true_segments": true_seg,
            "segments_ratio": pred_seg / true_seg if true_seg else None, "runs_with_false_segments": false_seg_runs}


def vel_err(recs: list[dict], method: str, zmax: float | None = None) -> dict:
    err, sign_ok, sign_n, pos = [], 0, 0, []
    for r in recs:
        for st in r["steps"]:
            if not st["visible"] or st["t"] < 0.6 or (zmax is not None and st["Z_true"] > zmax):
                continue
            key = method if method.startswith("G") else method + "_vx_mps"
            v = st.get(key)
            if v is None:
                continue
            err.append(abs(v - st["lat_own"]))
            if abs(st["lat_own"]) >= VMIN:
                sign_n += 1
                sign_ok += np.sign(v) == np.sign(st["lat_own"])
            if method.startswith("G") and st["X_est"] is not None:
                pos.append(abs(st["X_est"] - st["X_true"]))
    return {"lateral_speed_mae_mps": float(np.mean(err)) if err else None, "n_steps": len(err),
            "sign_accuracy_abs_v_ge_0.5": sign_ok / sign_n if sign_n else None, "sign_n": sign_n,
            "lateral_position_mae_m": float(np.mean(pos)) if pos else None}


# ------------------------------------------------------------------ dev (no ground truth)
def dev_work(args) -> dict:
    vid, cache, label = args
    from safedrive_v4.config import load_config
    from safedrive_v4.evaluation.tracker_audit_m3 import iou, split_tracks
    from safedrive_v4.scene_graph.builder import build_video
    from src.features.ego_motion import EGO_LAYOUT
    from src.preprocessing.feature_cache import load_features
    cfg = load_config()
    f = load_features(cache)
    n = len(f.times)
    Hs = [np.eye(3)] + [f.ego[s, EGO_LAYOUT["H"]].astype(float).reshape(3, 3) if f.ego is not None else np.eye(3) for s in range(1, n)]
    T = split_tracks(f.tracks)
    by_step = defaultdict(list)
    for tid, d in T.items():
        for i, s in enumerate(d["steps"]):
            by_step[int(s)].append((tid, d["box"][i]))
    cnt = Counter()
    ratios_ok = ratios_n = 0
    ratio_vals = []
    onsets = Counter()
    flick = Counter()
    seg = Counter()
    for tid, d in T.items():
        cls = int(np.bincount(d["cls"]).argmax())
        kind = "pedestrian" if cls == 0 else "car" if cls in (2, 5, 7) else None
        boxes = [None] * n
        for i, s in enumerate(d["steps"]):
            b = d["box"][i]
            occl = any(t2 != tid and iou(b, b2) >= 0.2 and b2[3] > b[3] for t2, b2 in by_step[int(s)])
            cnt["object_steps"] += 1
            if occl:
                cnt["invalid_occluded"] += 1
                continue
            if b[3] > 0.995:
                cnt["invalid_truncated_bottom"] += 1
                continue
            if b[3] - Y_H < 0.02:
                cnt["invalid_above_or_near_horizon"] += 1
                continue
            boxes[int(s)] = b
            if kind == "car":
                ratios_n += 1
                r = H_ASSUMED * (b[3] - b[1]) / (1.5 * (b[3] - Y_H))
                ratios_ok += 0.8 <= r <= 1.25
                if ratios_n % 10 == 1:
                    ratio_vals.append(float(r))
        if kind is None:
            continue
        s0, s1 = int(d["steps"][0]), int(d["steps"][-1])
        bx = [boxes[s] if boxes[s] is not None else np.array([np.nan] * 4) for s in range(s0, s1 + 1)]
        g = ground_series(bx, Hs[s0:s1 + 1], Y_H)
        for rel in RELS:
            hit = [False if g["G2"][i] is None or g["X"][i] is None else
                   phys_hit(kind, g["X"][i], g["Z"][i], g["G2"][i])[rel] for i in range(len(bx))]
            v = persist(hit)
            last_off = None
            for i in range(len(v)):
                if v[i] and (i == 0 or not v[i - 1]):
                    onsets[rel] += 1
                    if last_off is not None and i - last_off <= 3:
                        flick[rel] += 1
                if not v[i] and i > 0 and v[i - 1]:
                    seg[rel] += 1
                    last_off = i
    # current builder relations (default config, unchanged)
    on, last, bon, bfl, bseg = {}, {}, Counter(), Counter(), Counter()
    for snap in build_video(f, cfg):
        keys = {(e.source_node, e.relation_type) for e in snap.edges if e.relation_type in RELS}
        for k in keys - set(on):
            bon[k[1]] += 1
            if k in last and snap.step - last[k] <= 3:
                bfl[k[1]] += 1
            on[k] = snap.step
        for k in list(on):
            if k not in keys:
                on.pop(k)
                bseg[k[1]] += 1
                last[k] = snap.step
    return {"vid": vid, "label": label, "minutes": float(f.times[-1]) / 60.0, "counts": dict(cnt),
            "car_ratio_ok": ratios_ok, "car_ratio_n": ratios_n, "car_ratio_sample": ratio_vals, "g2_onsets": dict(onsets), "g2_flicker": dict(flick),
            "g2_segments": dict(seg), "builder_onsets": dict(bon), "builder_flicker": dict(bfl), "builder_segments": dict(bseg),
            "heldout_opened": len(_OPENED)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--dev-limit", type=int, default=0)
    a = ap.parse_args(argv)
    from safedrive_v4.evaluation import regression_benchmark as RB
    from safedrive_v4.evaluation.tracker_audit_m3 import boot_ratio
    from src.data.dataset_loader import load_dataset
    from src.preprocessing.feature_cache import cache_path
    from src.utils.config import load_config, resolve
    t0 = time.perf_counter()
    sp = json.loads((ROOT / "data/processed/splits_full.json").read_text(encoding="utf-8"))
    held = set(sp["test"]) | set(sp.get("test_ext", []))
    RB._install_heldout_audit(held)
    out = ROOT / OUT_DIR / f"{a.tag}.json"
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    jobs = [(n, e, o, s) for n, e, o in scenes() for s in range(a.seeds)]
    recs = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(run_scene, jobs, chunksize=4):
            recs.extend(r)
    print(f"synthetic {len(jobs)} runs {time.perf_counter() - t0:.0f}s", flush=True)
    syn = {}
    main_ = [r for r in recs if r["variant"] == "main" and r["noise"] == 1]
    for m in ("R0", "R1u", "R1o", "G1", "G2", "G3"):
        syn[m] = {"velocity": vel_err(main_, m), "velocity_Z_le_15m": vel_err(main_, m, 15.0),
                  **{rel: {**prf(main_, m, rel), **latency_and_segments(main_, m, rel)} for rel in RELS}}
    sens = {}
    for vname, noise in (("main", 2), ("horizon_+1deg", 1), ("horizon_-1deg", 1), ("bottom_occluded_25pct", 1), ("est_open_homography", 1)):
        rr = [r for r in recs if r["variant"] == vname and r["noise"] == noise]
        sens[f"{vname}|noise{noise}"] = {m: {"velocity_Z_le_15m": vel_err(rr, m, 15.0),
                                             **{rel: prf(rr, m, rel) for rel in RELS}}
                                         for m in (("G1", "G2", "G3", "R0", "R1u", "R1o") if vname == "main" else ("G1", "G2", "G3"))}
    by = {}
    for key in ("D", "ego"):
        for val in sorted({r[key] for r in main_}):
            rr = [r for r in main_ if r[key] == val]
            by[f"{key}={val}"] = {m: {"velocity": vel_err(rr, m), **{rel: prf(rr, m, rel) for rel in RELS}} for m in ("R0", "R1u", "G2")}
    g2 = syn["G2"]
    crit = {"P2c-a_mae_le_0.30_Z_le_15": g2["velocity_Z_le_15m"]["lateral_speed_mae_mps"] is not None and g2["velocity_Z_le_15m"]["lateral_speed_mae_mps"] <= 0.30,
            "P2c-b_sign_ge_0.90": (g2["velocity"]["sign_accuracy_abs_v_ge_0.5"] or 0) >= 0.90}
    for tag_, rel in (("c", "CUTTING_IN_FRONT_OF"), ("d", "CROSSING_PATH")):
        x = g2[rel]
        crit[f"P2c-{tag_}_{rel}_prec_ge_0.85_rec_ge_0.80_f1_gt_R0_R1"] = bool(
            (x["precision"] or 0) >= 0.85 and (x["recall"] or 0) >= 0.80 and x["f1"] > syn["R0"][rel]["f1"]
            and x["f1"] > max(syn["R1u"][rel]["f1"], syn["R1o"][rel]["f1"]))
    lats = [g2[rel]["median_latency_s"] for rel in RELS if g2[rel]["median_latency_s"] is not None]
    crit["P2c-e_median_latency_le_0.6s"] = bool(lats) and max(lats) <= 0.6
    crit["P2c-f_segments_ratio_le_1.5"] = all((g2[rel]["segments_ratio"] or 99) <= 1.5 for rel in RELS)
    # dev
    c = load_config()
    fdir = resolve(c["paths"]["features_dir"])
    dev = sorted(v for v in sp["train"] + sp["val"] + sp.get("dev_new", []) if cache_path(fdir, v).exists())
    assert not (set(dev) & held)
    if a.dev_limit:
        dev = dev[: a.dev_limit]
    labs = {r.video_id: int(r.label) for r in load_dataset(resolve(c["paths"]["annotations"]), resolve(c["paths"]["raw_dir"])) if r.video_id in set(dev)}
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(sorted(held),)) as ex:
        D = list(ex.map(dev_work, [(v, str(cache_path(fdir, v)), labs[v]) for v in dev], chunksize=4))
    mins = np.array([r["minutes"] for r in D])
    neg = np.array([r["label"] == 0 for r in D])
    tot = sum((Counter(r["counts"]) for r in D), Counter())
    devres = {"videos": len(D), "negative_videos": int(neg.sum()),
              "contact_point_invalid_share": {k: v / max(tot["object_steps"], 1) for k, v in tot.items() if k != "object_steps"},
              "object_steps": tot["object_steps"],
              "car_contact_vs_height_distance_ratio_in_0.8_1.25": boot_ratio([r["car_ratio_ok"] for r in D], [r["car_ratio_n"] for r in D]),
              "car_contact_vs_height_distance_ratio_quantiles_p10_p50_p90 (every 10th car step)": [float(np.percentile(np.concatenate([r["car_ratio_sample"] for r in D]), q)) for q in (10, 50, 90)]}
    for rel in RELS:
        devres[rel] = {
            "negative_onsets_per_min_G2": boot_ratio([r["g2_onsets"].get(rel, 0) * ng for r, ng in zip(D, neg)], mins * neg),
            "negative_onsets_per_min_builder": boot_ratio([r["builder_onsets"].get(rel, 0) * ng for r, ng in zip(D, neg)], mins * neg),
            "flicker_share_G2": boot_ratio([r["g2_flicker"].get(rel, 0) for r in D], [r["g2_onsets"].get(rel, 0) for r in D]),
            "flicker_share_builder": boot_ratio([r["builder_flicker"].get(rel, 0) for r in D], [r["builder_onsets"].get(rel, 0) for r in D])}
    devres["conclusion_rule"] = "no lateral ground truth on dev: accuracy on real data is UNVERIFIED regardless of these plausibility numbers"
    resj = {"tag": a.tag, "created": datetime.now().isoformat(timespec="seconds"), "definitions": __doc__,
            "preregistration": {"file": PREREG, "sha256": hashlib.sha256((ROOT / PREREG).read_bytes()).hexdigest()},
            "synthetic": {"runs": len(jobs), "scenes": len(scenes()), "seeds": a.seeds, "main_noise1": syn, "sensitivity": sens,
                          "by_distance_and_ego": by, "criteria_G2": crit,
                          "verdict_G2_synthetic": "PASS (synthetic only)" if all(crit.values()) else "FAIL"},
            "dev": devres,
            "provenance": {"code_sha256": {p: RB._sha_file(ROOT / p) for p in (
                "safedrive_v4/evaluation/p2c_ground_lateral.py", "safedrive_v4/evaluation/p2_motion_semantics.py",
                "safedrive_v4/scene_graph/builder.py", "safedrive_v4/configs/v4_default.json", "data/processed/splits_full.json")},
                "videos_digest": RB._sha(dev), "python": sys.version.split()[0]},
            "heldout_files_opened": len(RB._heldout_opened) + sum(r["heldout_opened"] for r in D)}
    resj["seconds"] = round(time.perf_counter() - t0, 1)
    out.write_text(json.dumps(resj, indent=1, default=lambda x: x.item() if hasattr(x, "item") else float(x)), encoding="utf-8")
    print(json.dumps({"out": str(out), "criteria_G2": {k: bool(v) for k, v in crit.items()}, "verdict": resj["synthetic"]["verdict_G2_synthetic"],
                      "heldout": resj["heldout_files_opened"], "seconds": resj["seconds"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
