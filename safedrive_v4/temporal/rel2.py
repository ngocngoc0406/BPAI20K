"""Enhanced relational channels ("rel2") from the cached tracks + cached camera homography (no new perception, causal).

Differences from the frozen `rel_*` channels (2-point differences over 0.3 s): every track is fitted by least squares over the last
0.5 s and 1.0 s after mapping its past positions into the current frame with the accumulated homography (camera motion removed),
so velocities, scale-expansion rate (1 / time-to-contact), its acceleration and the fit residual (tracking uncertainty) are
estimated robustly. From these: predicted entry into the ego corridor (cut-in / crossing), motion direction relative to the
radial (expansion) direction, reliability-weighted approach risk, and tracking-quality channels. Image-based quantities only: no
metric distance is claimed.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from src.features.ego_motion import EGO_LAYOUT

CAP = 10.0
VP = np.array([0.5, 0.42])          # approximate vanishing point (normalised)
CORR_HALF = 0.2
NAMES_ONE = ["tau_min_corr", "tau_min_all", "cross_risk", "t_enter_corr", "near_approach", "radial_dev",
             "lead_rate", "lead_accel", "lead_resid", "rel_weighted_risk", "n_approaching", "risk_track_age"]
SCALES = (5, 10)
REL2_NAMES = [f"{n}@{s}" for s in SCALES for n in NAMES_ONE] + ["frac_short_tracks", "mean_fit_resid"]


def _cum_h(ego, T):
    C = [np.eye(3)]
    for t in range(1, T):
        H = ego[t, EGO_LAYOUT["H"]].astype(np.float64).reshape(3, 3) if ego is not None and ego[t, EGO_LAYOUT["h_valid"]] > 0 else np.eye(3)
        C.append(H @ C[-1])
    return C


def _map(M, p):
    q = M @ np.array([p[0], p[1], 1.0])
    return q[:2] / (q[2] if abs(q[2]) > 1e-9 else 1e-9)


def derive_rel2(times, tracks, ego, fps=10.0, min_area=0.002):
    T = len(times)
    out = np.zeros((T, len(REL2_NAMES)), np.float32)
    for s in SCALES:
        for n in ("tau_min_corr", "tau_min_all", "t_enter_corr"):
            out[:, REL2_NAMES.index(f"{n}@{s}")] = CAP
    if len(tracks) == 0:
        return out
    C = _cum_h(ego, T)
    Cinv = [np.linalg.inv(c) for c in C]
    hist = defaultdict(dict)                     # id -> {step: box}
    by_step = defaultdict(list)
    for r in tracks:
        if r[1] >= 0:
            hist[int(r[1])][int(r[0])] = r[4:8].astype(np.float64)
            by_step[int(r[0])].append(int(r[1]))
    first_seen = {i: min(h) for i, h in hist.items()}
    for t in range(T):
        ids = by_step.get(t, [])
        if not ids:
            continue
        row = {}
        short = 0
        resids = []
        for s in SCALES:
            objs = []
            for i in ids:
                pts = [(j, hist[i][j]) for j in range(t - s + 1, t + 1) if j in hist[i]]
                b = hist[i][t]
                area = max(b[2] - b[0], 1e-4) * max(b[3] - b[1], 1e-4)
                if s == SCALES[0] and len(pts) < 4:
                    short += 1
                if len(pts) < 4 or area < min_area:
                    continue
                M = [C[t] @ Cinv[j] for j, _ in pts]           # frame j -> frame t
                cs, ls = [], []
                for (j, bb), Mj in zip(pts, M):
                    corners = [_map(Mj, (bb[0], bb[1])), _map(Mj, (bb[2], bb[1])), _map(Mj, (bb[2], bb[3])), _map(Mj, (bb[0], bb[3]))]
                    q = np.array(corners)
                    cs.append(q.mean(0))
                    ar = 0.5 * abs(np.dot(q[:, 0], np.roll(q[:, 1], 1)) - np.dot(q[:, 1], np.roll(q[:, 0], 1)))
                    ls.append(0.5 * np.log(max(ar, 1e-8)))
                tt = (np.array([j for j, _ in pts]) - t) / fps
                cs, ls = np.array(cs), np.array(ls)
                A = np.c_[np.ones_like(tt), tt]
                coef, *_ = np.linalg.lstsq(A, np.c_[cs, ls], rcond=None)
                vx, vy, g = coef[1]
                res = float(np.sqrt(np.mean((A @ coef - np.c_[cs, ls]) ** 2)))
                acc = 0.0
                if len(pts) >= 6:
                    A2 = np.c_[A, tt ** 2]
                    acc = float(2 * np.linalg.lstsq(A2, ls, rcond=None)[0][2])
                c = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
                objs.append(dict(c=c, v=np.array([vx, vy]), g=float(np.clip(g, -5, 5)), acc=float(np.clip(acc, -50, 50)), res=res,
                                 area=area, y2=b[3], conf=1.0, age=(t - first_seen[i]) / fps))
                if s == SCALES[-1]:
                    resids.append(res)
            f = {"tau_min_corr": CAP, "tau_min_all": CAP, "cross_risk": 0.0, "t_enter_corr": CAP, "near_approach": 0.0, "radial_dev": 0.0,
                 "lead_rate": 0.0, "lead_accel": 0.0, "lead_resid": 0.0, "rel_weighted_risk": 0.0, "n_approaching": 0.0, "risk_track_age": 0.0}
            best_risk = 0.0
            for o in objs:
                dx = abs(o["c"][0] - 0.5)
                inside = dx < CORR_HALF and o["c"][1] > 0.35
                if o["g"] > 1 / CAP:
                    tau = 1 / o["g"]
                    f["tau_min_all"] = min(f["tau_min_all"], tau)
                    if inside:
                        f["tau_min_corr"] = min(f["tau_min_corr"], tau)
                if o["g"] > 0.2:
                    f["n_approaching"] += 1
                lat_in = -np.sign(o["c"][0] - 0.5) * o["v"][0]
                if not inside and lat_in > 0.01 and o["c"][1] > 0.3:
                    te = (dx - CORR_HALF) / lat_in
                    f["t_enter_corr"] = min(f["t_enter_corr"], te)
                    if te < 1.5:
                        f["cross_risk"] = max(f["cross_risk"], np.sqrt(o["area"]) * (1 + max(o["g"], 0)) / max(te, 0.1))
                y2_1s = o["y2"] + o["v"][1] * 1.0
                if inside and y2_1s > 0.95:
                    f["near_approach"] = max(f["near_approach"], max(o["g"], 0) + max(o["v"][1], 0))
                rad = o["c"] - VP
                sp = np.linalg.norm(o["v"])
                if sp > 1e-3 and np.linalg.norm(rad) > 1e-3:
                    sin = abs(rad[0] * o["v"][1] - rad[1] * o["v"][0]) / (np.linalg.norm(rad) * sp)
                    f["radial_dev"] = max(f["radial_dev"], sin * sp * np.sqrt(o["area"]))
                rel = min(o["age"] / 1.0, 1.0) / (1 + 20 * o["res"])
                risk = max(o["g"], 0) * rel
                if risk > best_risk:
                    best_risk, f["rel_weighted_risk"], f["risk_track_age"] = risk, risk, min(o["age"], CAP)
            cor = [o for o in objs if abs(o["c"][0] - 0.5) < CORR_HALF and o["c"][1] > 0.35]
            if cor:
                lead = max(cor, key=lambda o: o["y2"])
                f["lead_rate"], f["lead_accel"], f["lead_resid"] = lead["g"], lead["acc"], lead["res"]
            row.update({f"{k}@{s}": v for k, v in f.items()})
        row["frac_short_tracks"] = short / max(len(ids), 1)
        row["mean_fit_resid"] = float(np.mean(resids)) if resids else 0.0
        out[t] = [row[n] for n in REL2_NAMES]
    return out
