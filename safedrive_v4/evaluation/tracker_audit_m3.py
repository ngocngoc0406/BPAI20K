"""AI-core audit M3: tracker quality on DEV and its effect on the scene graph (analysis only; no code under audit is changed).

    python -m safedrive_v4.evaluation.tracker_audit_m3 --tag m3_tracker_audit [--workers 10] [--limit N]

Data: the 1,276 dev videos with a v3 feature cache (train + val + dev_new of data/processed/splits_full.json). Held-out caches
are never opened (audit hook counts any open of a held-out .npz / .mp4 in the main process and in every worker); annotation
rows of held-out videos are dropped right after parsing. No model, tracker, threshold, policy, C2 or E10 artefact is changed:
the cached v3 tracks are read, the UNCHANGED default scene-graph builder (configs/v4_default.json, two_point) is run on them.

What the cached tracks are (verified on the code and on the caches, see the report): YOLOv8n conf >= 0.25 -> ByteTrack
(ultralytics 8.3, bytetrack.yaml: track_high_thresh 0.25, track_low_thresh 0.1, new_track_thresh 0.25, track_buffer 30,
match_thresh 0.8) run on the 10 Hz grid frames; boxes are the Kalman posterior (xyah) of matched, activated tracks; a track
that is not matched at a step is not output (gap); track_id = -1 rows appear only at steps where the tracker output no track.
No ground truth for boxes or identities exists (Nexar: clip labels only): every tracker metric is a PROXY, defined below.

Metric definitions (all per video, then pooled; confidence intervals = cluster bootstrap over videos, 2,000 resamples, 95 %):
  fragmentation  track = one track_id; length = number of output steps; within-track gap = the same id re-appears after >= 1
                 missing step (ByteTrack re-found the lost track); fragment link = a track B whose first box continues a track A
                 that ended before B started (same class group, 1 <= start_B - end_A <= 30 steps = track_buffer, B's first box has
                 IoU >= 0.3 with A's last box propagated at A's last image velocity, or - for gaps <= 3 steps only - centre
                 distance <= 0.5 sqrt(area) and size ratio in [0.67, 1.5]; one-to-one, greedy by gap then IoU). Gap 1 step = "ID switch (no gap)", gap >= 2 =
                 "re-identification failure after loss". strict links: IoU >= 0.5 and gap <= 10.
  ID swap        track A at step s has IoU < 0.2 with its own box at s-1 and IoU >= 0.5 with another track's box at s-1.
  duplicate      two concurrent tracks of the same class group with IoU > 0.6 for >= 2 consecutive steps.
  track end      cause with precedence: video_end (last 2 steps, excluded from loss) > fragment (linked) > border (box touches
                 the image edge) > small (area < 0.002 = scene-graph min_area) > occluded (IoU >= 0.3 with a track whose bottom
                 edge is lower, at the end step or the next) > low_conf (mean conf of the last 3 steps <= 0.35) > unexplained.
                 "loss" = every end except video_end; "mid-frame loss" = fragment + occluded + low_conf + unexplained.
  bbox jitter    on runs of >= 11 consecutive untruncated steps: noise sigma of x = 1.4826 MAD(x[t+1] - 2x[t] + x[t-1]) / sqrt(6)
                 (and, because the boxes are Kalman-filtered and their noise is correlated in time, the noise of the 3-step
                 difference of the residual around the Savitzky-Golay fit: s_ls_lag3 = 1.4826 MAD(r[t] - r[t-3]))
                 (second difference: removes constant-velocity motion; = sigma for white measurement noise) for centre x, y
                 (image units, and relative to sqrt(area)), log w, log h, log sqrt(area). Real motion = slope of a centred
                 Savitzky-Golay fit (11 steps, order 2; non-causal, evaluation only). Lag-1 autocorrelation of first
                 differences: -0.5 for pure white noise, -> +1 for smooth motion. Camera shake = per-step median SG residual over
                 the tracks of that step (common mode); share of residual variance it explains.
  g noise        two-point scale growth of the builder: g = (sqrt(A_t / A_{t-3}) - 1) / 0.3 ~= d log sqrt(A) / 0.3, so white box
                 noise sigma_s gives sd(g) ~= sqrt(2) sigma_s / 0.3; predicted false APPROACHING / MOVING_AWAY crossing on a
                 static object = P(|N(0, sd)| > 0.15). Observed: builder g on gated corridor / adjacent node-steps whose
                 non-causal reference |g_ref| < 0.05 (reference = C2's wide-baseline estimate).
  gate toggles   per present object, the builder gates conf >= 0.3, area >= 0.002, region (corridor / adjacent / none),
                 velocity available, g > 0.15, g < -0.15: transitions per track-minute; chatter = reverted within <= 3 steps;
                 near-threshold = at the transition the value is within conf +-0.05, area +-25 %, 0.02 of a region boundary,
                 g +-0.10.
  SG flicker     relation segment = consecutive valid steps of one (source, target, relation); flicker = re-appears <= 3 steps
                 after disappearing (audit A2 / C2 definition); flicker share = flicker / segment ends.
  attribution    the builder is deterministic, so for every segment end (edge valid at s-1, not valid at s) the failing
                 condition at s is identified exactly (precedence: track absent > no velocity (step s-3 missing) > conf gate >
                 area gate > region > lead change > kinematic condition). Track absence is split into same-id gap / fragment
                 (new id) / track ended. Kinematic drops of APPROACHING / MOVING_AWAY are split by the non-causal reference:
                 "noise" = the reference still satisfies the condition, "real/borderline" = it does not.
  hidden flicker a relation on track A ends because A is lost and the SAME relation re-appears on A's linked fragment B within
                 1 s (invisible to the per-key flicker metric because the key changes).
  camera comp.   g bias = builder g (boxes at s-3 warped by the accumulated homography) - the same formula on raw boxes;
                 variant no_ego_comp = the unchanged builder fed with no camera transform (diagnostic only, not a repair).
  interventions  counterfactual repairs of the cached tracks, the unchanged builder re-run, paired difference vs original:
                 gapfill (same-id gaps <= 10 steps linearly interpolated), merge (fragment links relabelled to one id + gap
                 interpolated), smooth (Savitzky-Golay boxes per run: oracle denoising), conf (track-median confidence),
                 all (merge + gapfill + smooth + conf). Repairs use the future (non-causal): they estimate how much of the flicker
                 each error type CAUSES in the builder (upper bound of what a fix could give), not a deployable method.
Subgroups: short track (< 1 s since first output), lost track (a gap of that id in the last 1 s), ego turning
(|flow_dx_median| > 0.02), lateral motion (|reference lateral speed| >= 0.1 / s), light (Nexar label), rain.
"""
from __future__ import annotations

import argparse
import dataclasses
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

OUT_DIR = "experiments/v4/ai_core_benchmark"
KIN = ("APPROACHING", "MOVING_AWAY", "CUTTING_IN_FRONT_OF", "CROSSING_PATH", "POTENTIAL_CONFLICT", "INTERACTING_WITH",
       "SAME_DIRECTION", "FOLLOWING")
FOCUS = ("APPROACHING", "MOVING_AWAY", "POTENTIAL_CONFLICT")
VARIANTS = ("original", "gapfill", "merge", "smooth", "conf", "all", "no_ego_comp")
LIFE_BINS = 61                     # lifetime histogram in steps, last bin = >= 60
LINK_MAX_GAP, FILL_MAX_GAP, SHORT_STEPS, FLICK_STEPS, HIDDEN_STEPS = 30, 10, 10, 3, 10
TURN, LAT, G_THR = 0.02, 0.10, 0.15
VEH, TWO, PERSON = {2, 5, 7}, {1, 3}, {0}
GATES = ("conf", "area", "region", "velocity", "g_app", "g_away")


def group_of(c: int) -> str:
    return "vehicle" if c in VEH else "two_wheeler" if c in TWO else "person" if c in PERSON else "other"


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return float(i / u) if u > 0 else 0.0


def border(b) -> bool:
    return bool(b[0] < 0.02 or b[2] > 0.98 or b[3] > 0.98)


def truncated(b) -> bool:
    return bool(b[0] < 0.01 or b[2] > 0.99 or b[3] > 0.995)


def area(b) -> float:
    return max(b[2] - b[0], 1e-4) * max(b[3] - b[1], 1e-4)


# ------------------------------------------------------------------ tracks
def split_tracks(tr: np.ndarray) -> dict:
    by = defaultdict(list)
    for r in tr:
        if r[1] >= 0:
            by[int(r[1])].append(r)
    out = {}
    for tid, rows in by.items():
        a = np.array(sorted(rows, key=lambda r: r[0]), float)
        out[tid] = {"steps": a[:, 0].astype(int), "cls": a[:, 2].astype(int), "conf": a[:, 3], "box": a[:, 4:8]}
    return out


def fragment_links(T: dict, n_steps: int) -> list[dict]:
    """A -> B continuation candidates (see module doc); one-to-one, greedy by gap then IoU."""
    ends, starts = [], []
    for tid, d in T.items():
        st = d["steps"]
        b = d["box"]
        if st[-1] < n_steps - 2:
            k = min(3, len(st) - 1)
            v = ((b[-1] - b[-1 - k]) / max(st[-1] - st[-1 - k], 1)) if k > 0 else np.zeros(4)
            ends.append((tid, int(st[-1]), b[-1], v, group_of(int(np.bincount(d["cls"]).argmax()))))
        if st[0] > 0:
            starts.append((tid, int(st[0]), b[0], group_of(int(np.bincount(d["cls"]).argmax()))))
    cand = []
    for ta, ea, ba, va, ga in ends:
        for tb, sb, bb, gb in starts:
            gap = sb - ea
            if tb == ta or not (1 <= gap <= LINK_MAX_GAP) or ga != gb:
                continue
            pred = ba + va * min(gap, 10)
            ov = iou(pred, bb)
            ca, cb = np.array([(pred[0] + pred[2]) / 2, (pred[1] + pred[3]) / 2]), np.array([(bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2])
            sa, sbz = np.sqrt(area(ba)), np.sqrt(area(bb))
            near = np.linalg.norm(ca - cb) <= 0.5 * max(sa, sbz) and 0.67 <= sbz / sa <= 1.5
            if ov >= 0.3 or (near and gap <= 3):
                cand.append((gap, -ov, ta, tb, ov))
    cand.sort()
    used_a, used_b, links = set(), set(), []
    for gap, _, ta, tb, ov in cand:
        if ta in used_a or tb in used_b:
            continue
        used_a.add(ta)
        used_b.add(tb)
        links.append({"a": ta, "b": tb, "gap": gap, "iou": ov, "strict": ov >= 0.5 and gap <= 10})
    return links


def track_stats(T: dict, n_steps: int, links: list[dict]) -> dict:
    lab = {lk["a"]: lk for lk in links}
    by_step = defaultdict(list)
    for tid, d in T.items():
        for i, s in enumerate(d["steps"]):
            by_step[int(s)].append((tid, d["box"][i]))
    out = {"n_tracks": len(T), "track_steps": 0, "short10": 0, "short3": 0, "len": [], "gaps": 0, "gap_len": Counter(),
           "gap_cause": Counter(), "links_switch": sum(lk["gap"] == 1 for lk in links),
           "links_reid": sum(lk["gap"] >= 2 for lk in links), "links_strict": sum(lk["strict"] for lk in links),
           "swaps": 0, "duplicates": 0, "class_flips": 0, "class_flips_cross_group": 0, "ends": Counter(),
           "ends_by_group": defaultdict(Counter), "tracks_by_group": Counter(), "track_steps_by_group": Counter(),
           "loss_age": Counter(), "exposure_age": Counter()}

    def occluded_at(tid, s, b):
        for s2 in (s, s + 1):
            for t2, b2 in by_step.get(s2, []):
                if t2 != tid and iou(b, b2) >= 0.3 and b2[3] > b[3]:
                    return True
        return False

    for tid, d in T.items():
        st, b, cf, cl = d["steps"], d["box"], d["conf"], d["cls"]
        g = group_of(int(np.bincount(cl).argmax()))
        n = len(st)
        out["track_steps"] += n
        out["len"].append(n)
        out["short10"] += n < SHORT_STEPS
        out["short3"] += n < 3
        out["tracks_by_group"][g] += 1
        out["track_steps_by_group"][g] += n
        out["class_flips"] += int(np.sum(np.diff(cl) != 0))
        out["class_flips_cross_group"] += int(sum(group_of(int(x)) != group_of(int(y)) for x, y in zip(cl[:-1], cl[1:])))
        for i in range(1, n):
            gl = int(st[i] - st[i - 1] - 1)
            if gl > 0:
                out["gaps"] += 1
                out["gap_len"][min(gl, 31)] += 1
                pb = b[i - 1]
                cause = ("border" if border(pb) else "occluded" if occluded_at(tid, int(st[i - 1]), pb) else
                         "low_conf" if cf[max(0, i - 3):i].mean() <= 0.35 else "unexplained")
                out["gap_cause"][cause] += 1
        for s in range(st[0], st[-1] + 1):
            out["exposure_age"][min((s - st[0]) // 10, 3)] += 1       # age bins 0-1 s, 1-2 s, 2-3 s, >= 3 s
        e, lb = int(st[-1]), b[-1]
        if e >= n_steps - 2:
            cause = "video_end"
        elif tid in lab:
            cause = "fragment"
        elif border(lb):
            cause = "border"
        elif area(lb) < 0.002:
            cause = "small"
        elif occluded_at(tid, e, lb):
            cause = "occluded"
        elif cf[-3:].mean() <= 0.35:
            cause = "low_conf"
        else:
            cause = "unexplained"
        out["ends"][cause] += 1
        out["ends_by_group"][g][cause] += 1
        if cause != "video_end":
            out["loss_age"][(min((e - st[0]) // 10, 3), cause)] += 1
    # swaps and duplicates
    pos = {tid: {int(s): d["box"][i] for i, s in enumerate(d["steps"])} for tid, d in T.items()}
    grp = {tid: group_of(int(np.bincount(d["cls"]).argmax())) for tid, d in T.items()}
    for tid, d in T.items():
        for s in d["steps"][1:]:
            s = int(s)
            if s - 1 not in pos[tid]:
                continue
            bs = pos[tid][s]
            if iou(bs, pos[tid][s - 1]) < 0.2 and any(iou(bs, b2) >= 0.5 for t2, b2 in by_step.get(s - 1, []) if t2 != tid):
                out["swaps"] += 1
    dup = Counter()
    dup_diff = set()
    for s, lst in by_step.items():
        for i, (ta, ba) in enumerate(lst):
            for tb, bb in lst[i + 1:]:
                if grp[ta] == grp[tb] and iou(ba, bb) > 0.6:
                    key = (min(ta, tb), max(ta, tb))
                    if (s - 1) in pos[ta] and (s - 1) in pos[tb] and iou(pos[ta][s - 1], pos[tb][s - 1]) > 0.6:
                        dup[key] += 1
                        if int(np.bincount(T[ta]["cls"]).argmax()) != int(np.bincount(T[tb]["cls"]).argmax()):
                            dup_diff.add(key)
    out["duplicates"] = len(dup)
    out["duplicates_different_class"] = len(dup_diff)
    out["len"] = np.bincount(np.minimum(np.asarray(out["len"], dtype=int), 100), minlength=101).tolist()
    for k in ("gap_len", "gap_cause", "ends", "tracks_by_group", "track_steps_by_group", "exposure_age"):
        out[k] = {str(a): b for a, b in out[k].items()}
    out["loss_age"] = {f"{a}|{c}": v for (a, c), v in out["loss_age"].items()}
    out["ends_by_group"] = {g: dict(c) for g, c in out["ends_by_group"].items()}
    return out


def mad_sigma_d2(x: np.ndarray) -> float:
    d2 = x[2:] - 2 * x[1:-1] + x[:-2]
    return float(1.4826 * np.median(np.abs(d2 - np.median(d2))) / np.sqrt(6.0))


def r1_diff(x: np.ndarray) -> float:
    d = np.diff(x)
    if len(d) < 4 or np.std(d) < 1e-12:
        return float("nan")
    return float(np.corrcoef(d[:-1], d[1:])[0, 1])


def runs(steps: np.ndarray, ok: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    """Index ranges [i, j) of consecutive steps where ok is True."""
    out, i, n = [], 0, len(steps)
    while i < n:
        if not ok[i]:
            i += 1
            continue
        j = i + 1
        while j < n and ok[j] and steps[j] == steps[j - 1] + 1:
            j += 1
        if j - i >= min_len:
            out.append((i, j))
        i = j
    return out


def jitter(T: dict, light: str) -> tuple[list, dict, dict]:
    from scipy.signal import savgol_filter
    rows, sigma_s = [], {}
    resid = defaultdict(list)                     # step -> [(rx, ry)]
    for tid, d in T.items():
        b, st, cf = d["box"], d["steps"], d["conf"]
        ok = np.array([not truncated(x) for x in b])
        g = group_of(int(np.bincount(d["cls"]).argmax()))
        sig_track = []
        for i, j in runs(st, ok, 11):
            bb = b[i:j]
            cx, cy = (bb[:, 0] + bb[:, 2]) / 2, (bb[:, 1] + bb[:, 3]) / 2
            lw, lh = np.log(np.maximum(bb[:, 2] - bb[:, 0], 1e-4)), np.log(np.maximum(bb[:, 3] - bb[:, 1], 1e-4))
            ls = 0.5 * (lw + lh)
            size = float(np.median(np.exp(ls)))
            sm = {k: savgol_filter(x, 11, 2) for k, x in (("cx", cx), ("cy", cy), ("ls", ls))}
            slope = {k: savgol_filter(x, 11, 2, deriv=1) * 10.0 for k, x in (("cx", cx), ("ls", ls))}
            s_cx, s_cy, s_lw, s_lh, s_ls = (mad_sigma_d2(x) for x in (cx, cy, lw, lh, ls))
            rl = ls - sm["ls"]
            d3 = rl[3:] - rl[:-3]
            s_ls3 = float(1.4826 * np.median(np.abs(d3 - np.median(d3))))     # noise of d log sqrt(A) over 3 steps
            rows.append([g, float(np.median(cf[i:j])), size, j - i, s_cx, s_cy, s_cx / size, s_cy / size, s_lw, s_lh, s_ls,
                         r1_diff(ls), r1_diff(cx), float(np.median(np.abs(slope["cx"]))), float(np.median(np.abs(slope["ls"]))),
                         light, s_ls3])
            sig_track.append((j - i, s_ls3))
            for k in range(j - i):
                resid[int(st[i + k])].append((cx[k] - sm["cx"][k], cy[k] - sm["cy"][k]))
        if sig_track:
            w = np.array([x[0] for x in sig_track], float)
            sigma_s[tid] = float(np.sum(w * np.array([x[1] for x in sig_track])) / w.sum())
    shake = {"var_x": 0.0, "var_x_minus_common": 0.0, "var_y": 0.0, "var_y_minus_common": 0.0, "n": 0}
    for s, lst in resid.items():
        if len(lst) < 2:
            continue
        a = np.array(lst)
        cm = np.median(a, axis=0)
        shake["var_x"] += float(np.sum(a[:, 0] ** 2))
        shake["var_y"] += float(np.sum(a[:, 1] ** 2))
        shake["var_x_minus_common"] += float(np.sum((a[:, 0] - cm[0]) ** 2))
        shake["var_y_minus_common"] += float(np.sum((a[:, 1] - cm[1]) ** 2))
        shake["n"] += len(a)
    return rows, sigma_s, shake


# ------------------------------------------------------------------ counterfactual repairs (non-causal, analysis only)
def _interp_rows(tid, s0, s1, r0, r1):
    out = []
    for s in range(s0 + 1, s1):
        w = (s - s0) / (s1 - s0)
        out.append([s, tid, r0[2], min(r0[3], r1[3]), *((1 - w) * r0[4:8] + w * r1[4:8])])
    return out


def repair(tr: np.ndarray, links: list[dict], kind: str) -> np.ndarray:
    from scipy.signal import savgol_filter
    keep_neg = tr[tr[:, 1] < 0]
    a = tr[tr[:, 1] >= 0].astype(float).copy()
    a = np.c_[a, a[:, 1]]                            # column 8 = original track id
    if kind in ("merge", "all"):
        root = {}
        for lk in sorted(links, key=lambda x: x["gap"]):
            root[lk["b"]] = lk["a"]

        def find(x):
            while x in root:
                x = root[x]
            return x
        a[:, 1] = [find(int(t)) for t in a[:, 1]]
    rows = [r for r in a]
    if kind in ("merge", "gapfill", "all"):
        add = []
        by = defaultdict(list)
        for r in rows:
            by[int(r[1])].append(r)
        for tid, rr in by.items():
            rr.sort(key=lambda r: r[0])
            for r0, r1 in zip(rr[:-1], rr[1:]):
                gl = int(r1[0] - r0[0])
                if gl <= 1:
                    continue
                junction = kind in ("merge", "all") and int(r0[8]) != int(r1[8])     # gap between two linked fragments
                within = kind in ("gapfill", "all") and int(r0[8]) == int(r1[8]) and gl - 1 <= FILL_MAX_GAP
                if junction or within:
                    add += [x + [r0[8]] for x in _interp_rows(tid, int(r0[0]), int(r1[0]), r0, r1)]
        rows += [np.array(x, float) for x in add]
    a = np.array(rows, float).reshape(-1, 9)[:, :8]
    # a merge can put two rows of the same id on one step (overlapping fragments): keep the higher-confidence one
    a = a[np.lexsort((-a[:, 3], a[:, 1], a[:, 0]))]
    _, first = np.unique(a[:, :2], axis=0, return_index=True)
    a = a[np.sort(first)]
    if kind in ("smooth", "all"):
        for tid in np.unique(a[:, 1]):
            idx = np.where(a[:, 1] == tid)[0]
            idx = idx[np.argsort(a[idx, 0])]
            st = a[idx, 0].astype(int)
            for i, j in runs(st, np.ones(len(st), bool), 5):
                seg = idx[i:j]
                w = min(11, (j - i) if (j - i) % 2 else (j - i - 1))
                b = a[seg, 4:8]
                cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
                lw, lh = np.log(np.maximum(b[:, 2] - b[:, 0], 1e-4)), np.log(np.maximum(b[:, 3] - b[:, 1], 1e-4))
                cx, cy, lw, lh = (savgol_filter(x, w, 2) for x in (cx, cy, lw, lh))
                W, H = np.exp(lw), np.exp(lh)
                a[seg, 4:8] = np.c_[cx - W / 2, cy - H / 2, cx + W / 2, cy + H / 2]
    if kind in ("conf", "all"):
        for tid in np.unique(a[:, 1]):
            m = a[:, 1] == tid
            a[m, 3] = np.median(a[m, 3])
    return np.vstack([a, keep_neg]) if len(keep_neg) else a


# ------------------------------------------------------------------ scene graph run + attribution
def sg_run(feat, tracks, cfg, ref, links, T_orig, attribute: bool, no_ego: bool = False) -> dict:
    from safedrive_v4.scene_graph.builder import build_video
    from safedrive_v4.scene_graph.schema import REGION_IDS
    c = cfg["scene_graph"]
    f2 = dataclasses.replace(feat, tracks=tracks.astype(np.float32), derived={}, **({"ego": None} if no_ego else {}))
    mf = feat.meta.get("motion_features", [])
    flow_col = mf.index("flow_mag_mean") if "flow_mag_mean" in mf else None
    T = split_tracks(tracks)
    first = {tid: int(d["steps"][0]) for tid, d in T.items()}
    present = {tid: set(int(s) for s in d["steps"]) for tid, d in T.items()}
    last = {tid: int(d["steps"][-1]) for tid, d in T.items()}
    link_of = {lk["a"]: lk["b"] for lk in links}
    turn_col = feat.meta.get("motion_features", []).index("flow_dx_median") if "flow_dx_median" in feat.meta.get("motion_features", []) else None
    rel = {r: {"steps": 0, "segments": 0, "flicker": 0, "life": np.zeros(LIFE_BINS, int)} for r in KIN}
    on, last_off, pending = {}, {}, {}
    off_events, flick_events = Counter(), Counter()
    hidden_wait, hidden = {}, Counter()
    identity_ends = Counter()
    toggles = {g: {"trans": 0, "chatter": 0, "near": 0} for g in GATES}
    gstate = {}                       # tid -> {gate: (value, step_of_last_transition, previous_value)}
    present_steps = 0
    gnoise = {"n": 0, "app": 0, "away": 0, "n_raw": 0, "app_raw": 0, "away_raw": 0, "diff_sum": 0.0, "diff_n": 0,
              "diff_sum_moving": 0.0, "diff_n_moving": 0, "diff_sum_still": 0.0, "diff_n_still": 0}
    boxat = {(tid, int(st_)): d["box"][i] for tid, d in T.items() for i, st_ in enumerate(d["steps"])}
    app_steps = []
    prev_nodes = {}
    for snap in build_video(f2, cfg):
        s = snap.step
        nodes = {n.object_id: n for n in snap.nodes.values() if n.object_id is not None}
        present_steps += len(nodes)
        corridor = [n for n in nodes.values() if n.region == REGION_IDS[0]]
        lead = max(corridor, key=lambda o: o.attrs["y2"]).object_id if corridor else None
        # gate toggles
        for tid, n in nodes.items():
            g = n.scale_growth
            val = {"conf": (n.confidence or 0) >= c["min_conf"], "area": n.attrs["area"] >= c["min_area"],
                   "region": n.region or "none", "velocity": n.velocity_estimate is not None,
                   "g_app": g is not None and g > c["approach_growth_min"], "g_away": g is not None and g < -c["away_growth_min"]}
            st = gstate.setdefault(tid, {})
            for gate, v in val.items():
                if gate not in st:
                    st[gate] = (v, None, None, s)
                    continue
                v0, t_last, v_prev, s_seen = st[gate]
                if s_seen != s - 1:                       # object was absent: do not count a toggle across the gap
                    st[gate] = (v, None, None, s)
                    continue
                if v != v0:
                    toggles[gate]["trans"] += 1
                    if t_last is not None and s - t_last <= FLICK_STEPS and v == v_prev:
                        toggles[gate]["chatter"] += 1
                    cx, cy = n.center_point
                    dx = abs(cx - 0.5)
                    near = {"conf": abs((n.confidence or 0) - c["min_conf"]) < 0.05,
                            "area": abs(n.attrs["area"] / c["min_area"] - 1) < 0.25,
                            "region": min(abs(dx - c["corridor_half_width"]), abs(dx - c["adjacent_outer"]),
                                          abs(cy - c["corridor_top_y"]), abs(cy - (c["corridor_top_y"] - 0.05))) < 0.02,
                            "velocity": False,
                            "g_app": g is not None and abs(g - c["approach_growth_min"]) < 0.10,
                            "g_away": g is not None and abs(g + c["away_growth_min"]) < 0.10}[gate]
                    toggles[gate]["near"] += bool(near)
                    st[gate] = (v, s, v0, s)
                else:
                    st[gate] = (v0, t_last, v_prev, s)
            if g is not None and n.velocity_estimate is not None and (n.confidence or 0) >= c["min_conf"] \
                    and n.attrs["area"] >= c["min_area"] and n.region is not None:
                r = ref.get((tid, s))
                pb = boxat.get((tid, s - int(c["k_steps"])))
                g_raw = None
                if pb is not None:                       # same two-point formula without the camera transform
                    g_raw = float(np.clip((np.sqrt(n.attrs["area"] / area(pb)) - 1.0) / (int(c["k_steps"]) / feat.fps), -5, 5))
                    dg = g - g_raw
                    moving = flow_col is not None and float(feat.motion[s, flow_col]) > c.get("ego_moving_flow_min", 0.01)
                    gnoise["diff_sum"] += dg
                    gnoise["diff_n"] += 1
                    gnoise["diff_sum_moving" if moving else "diff_sum_still"] += dg
                    gnoise["diff_n_moving" if moving else "diff_n_still"] += 1
                if r is not None and abs(r[0]) < 0.05:
                    gnoise["n"] += 1
                    gnoise["app"] += g > c["approach_growth_min"]
                    gnoise["away"] += g < -c["away_growth_min"]
                    if g_raw is not None:
                        gnoise["n_raw"] += 1
                        gnoise["app_raw"] += g_raw > c["approach_growth_min"]
                        gnoise["away_raw"] += g_raw < -c["away_growth_min"]
        # edges
        keys = set()
        for e in snap.edges:
            if e.relation_type in KIN:
                keys.add((e.source_node, e.target_node, e.relation_type))
                rel[e.relation_type]["steps"] += 1
        if any(k[2] == "APPROACHING" and k[1] == "ego" for k in keys):
            app_steps.append(float(snap.timestamp))
        for k in keys - set(on):
            if k in last_off and s - last_off[k] <= FLICK_STEPS:
                rel[k[2]]["flicker"] += 1
                if attribute and k in pending:
                    flick_events[pending[k]] += 1
            if attribute:
                objs = [int(x.split(":")[1]) for x in k[:2] if x.startswith("obj:")]
                for o in objs:
                    w = hidden_wait.get((o, k[2]))
                    if w is not None and s - w <= HIDDEN_STEPS:
                        hidden[k[2]] += 1
                        hidden_wait.pop((o, k[2]), None)
            on[k] = s
        for k in list(on):
            if k in keys:
                continue
            L = s - on.pop(k)
            rel[k[2]]["segments"] += 1
            rel[k[2]]["life"][min(L, LIFE_BINS - 1)] += 1
            last_off[k] = s
            if not attribute:
                continue
            objs = [int(x.split(":")[1]) for x in k[:2] if x.startswith("obj:")]
            cause, sub = "kinematic", ""
            for o in objs:
                n = nodes.get(o)
                if n is None:
                    if s in present.get(o, ()):
                        cause = "track_absent"       # filtered by the builder (class) - should not happen
                        sub = "filtered"
                    elif last.get(o, -1) > s:
                        cause, sub = "track_absent", "same_id_gap"
                    elif o in link_of:
                        cause, sub = "track_absent", "fragment_new_id"
                        hidden_wait[(link_of[o], k[2])] = s
                        identity_ends[k[2]] += 1
                    else:
                        cause, sub = "track_absent", "track_ended"
                    break
                if n.velocity_estimate is None:
                    cause = "no_velocity"
                    break
                if (n.confidence or 0) < c["min_conf"]:
                    cause = "conf_gate"
                    break
                if n.attrs["area"] < c["min_area"]:
                    cause = "area_gate"
                    break
                if k[2] in ("APPROACHING", "MOVING_AWAY", "CUTTING_IN_FRONT_OF", "CROSSING_PATH", "POTENTIAL_CONFLICT") \
                        and n.region is None:
                    cause = "region_exit"
                    break
                if k[2] in ("FOLLOWING", "SAME_DIRECTION") and lead != o:
                    cause = "lead_change"
                    break
            if cause == "kinematic" and k[2] in ("APPROACHING", "MOVING_AWAY") and objs:
                r = ref.get((objs[0], s))
                if r is None:
                    sub = "no_reference"
                elif (k[2] == "APPROACHING" and r[0] > G_THR) or (k[2] == "MOVING_AWAY" and r[0] < -G_THR):
                    sub = "noise"
                else:
                    sub = "real_or_borderline"
            o0 = objs[0] if objs else None
            short = o0 is not None and o0 in first and s - first[o0] < SHORT_STEPS
            lost = o0 is not None and o0 in first and any((x not in present[o0]) for x in range(max(first[o0], s - 10), s))
            turn = turn_col is not None and abs(float(feat.motion[s, turn_col])) > TURN
            r = ref.get((o0, s)) if o0 is not None else None
            if r is None:
                r = ref.get((o0, s - 1)) if o0 is not None else None
            lateral = r is not None and abs(r[1]) >= LAT
            ev = (k[2], cause, sub, bool(short), bool(lost), bool(turn), bool(lateral))
            off_events[ev] += 1
            pending[k] = ev
        prev_nodes = nodes
    del prev_nodes
    minutes = float(feat.times[-1]) / 60.0
    out = {"minutes": minutes, "present_steps": present_steps,
           "rel": {r: {"steps": v["steps"], "segments": v["segments"], "flicker": v["flicker"], "life": v["life"].tolist()}
                   for r, v in rel.items()},
           "toggles": toggles, "app_times": app_steps}
    if attribute:
        out.update(off_events=[[*k, v] for k, v in off_events.items()], flick_events=[[*k, v] for k, v in flick_events.items()],
                   hidden=dict(hidden), identity_ends=dict(identity_ends))
    out["gnoise"] = gnoise
    return out


# ------------------------------------------------------------------ worker
_HELD: set = set()
_OPENED: list = []


def _init_worker(held: list) -> None:
    global _HELD
    _HELD = set(held)

    def hook(event, args):
        if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
            name = os.fsdecode(os.fspath(args[0])).replace("\\", "/").rsplit("/", 1)[-1]
            if name.split(".")[0] in _HELD and name.endswith((".npz", ".mp4")):
                _OPENED.append(name)
    sys.addaudithook(hook)


def analyse(args) -> dict:
    vid, cache, meta, label, tev = args
    from safedrive_v4.config import load_config
    from safedrive_v4.evaluation.core_audit import perception
    from safedrive_v4.evaluation.scene_graph_c2 import reference
    from src.preprocessing.feature_cache import load_features
    cfg = load_config()
    f = load_features(cache)
    n = len(f.times)
    T = split_tracks(f.tracks)
    links = fragment_links(T, n)

    class _R:                                   # minimal record for core_audit.perception (A1 reproduction)
        pass
    rec = _R()
    rec.meta = meta
    a1 = perception({vid: f}, {vid: rec}, [vid])["all"]
    light = str(meta.get("light_conditions"))
    jrows, sig, shake = jitter(T, light)
    ref = reference(f)
    gpred = {"n": 0, "p": 0.0}
    for tid, s_ls in sig.items():
        sd = s_ls / 0.3                          # s_ls = noise of d log sqrt(A) over the 3-step baseline (correlated noise kept)
        from math import erf, sqrt
        p = 1.0 - erf(G_THR / (sd * sqrt(2.0))) if sd > 0 else 0.0
        m = len(T[tid]["steps"])
        gpred["n"] += m
        gpred["p"] += p * m
    sg = {}
    for kind in VARIANTS:
        tr = f.tracks if kind in ("original", "no_ego_comp") else repair(f.tracks, links, kind)
        r = sg_run(f, tr, cfg, ref, links, T, attribute=(kind == "original"), no_ego=(kind == "no_ego_comp"))
        if label == 1 and tev is not None:
            r["early_app"] = any(tev - 5.0 <= t < tev for t in r["app_times"])
        r.pop("app_times")
        sg[kind] = r
    return {"vid": vid, "light": light, "weather": str(meta.get("weather")), "scene": str(meta.get("scene")), "label": label,
            "has_event": label == 1 and tev is not None, "minutes": float(f.times[-1]) / 60.0, "steps": n,
            "a1": {k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in a1.items()},
            "trk": track_stats(T, n, links), "jitter": jrows, "shake": shake, "gpred": gpred, "sg": sg,
            "heldout_opened_in_worker": len(_OPENED)}


# ------------------------------------------------------------------ aggregation helpers
B_BOOT = 2000


def boot_ratio(num: np.ndarray, den: np.ndarray, seed: int = 0) -> dict:
    num, den = np.asarray(num, float), np.asarray(den, float)
    est = float(num.sum() / den.sum()) if den.sum() > 0 else None
    if est is None:
        return {"estimate": None, "ci95": None, "num": float(num.sum()), "den": float(den.sum())}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), (B_BOOT, len(num)))
    bs = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1e-12)
    return {"estimate": est, "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "num": float(num.sum()), "den": float(den.sum())}


def boot_diff(n1, d1, n0, d0, seed: int = 0) -> dict:
    """Paired (same videos) difference of pooled ratios n1/d1 - n0/d0."""
    n1, d1, n0, d0 = (np.asarray(x, float) for x in (n1, d1, n0, d0))
    est = float(n1.sum() / max(d1.sum(), 1e-12) - n0.sum() / max(d0.sum(), 1e-12))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(n1), (B_BOOT, len(n1)))
    bs = n1[idx].sum(1) / np.maximum(d1[idx].sum(1), 1e-12) - n0[idx].sum(1) / np.maximum(d0[idx].sum(1), 1e-12)
    return {"estimate": est, "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}


def boot_median_hist(H: np.ndarray, seed: int = 0) -> dict:
    """H: (videos, bins) lifetime counts; median in seconds of the pooled histogram, bootstrap CI over videos."""
    def med(h):
        c = np.cumsum(h)
        return float(np.searchsorted(c, c[-1] / 2.0)) / 10.0 if c[-1] > 0 else None
    est = med(H.sum(0))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(H), (B_BOOT, len(H)))
    bs = [med(H[i].sum(0)) for i in idx[:500]]
    bs = [b for b in bs if b is not None]
    return {"estimate": est, "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))] if bs else None,
            "n_segments": int(H.sum())}


def aggregate(rows: list[dict]) -> dict:
    V = len(rows)
    mins = np.array([r["minutes"] for r in rows])
    out = {"n_videos": V, "minutes": float(mins.sum())}
    # --- A1 reproduction (median over videos, same code as the audit)
    import pandas as pd
    a1 = pd.DataFrame([r["a1"] for r in rows]).astype(float)
    out["a1_reproduction"] = {"median_over_videos": a1.median().to_dict(),
                              "audit_A1_reported": {"dets_per_frame": 2.74, "conf_mean": 0.58, "conf_lt_0_4": 0.20,
                                                    "track_len_median": 8, "short_tracks_share": 0.23,
                                                    "id_switch_proxy_per_min": 3.0, "midframe_loss_per_min": 9.1,
                                                    "class_changes_per_track": 0.27}}
    # --- fragmentation
    t = [r["trk"] for r in rows]
    ntr = np.array([x["n_tracks"] for x in t], float)
    L = np.array([x["len"] for x in t]).sum(0)
    cum = np.cumsum(L)
    frag = {"tracks": int(ntr.sum()), "tracks_per_min": boot_ratio(ntr, mins),
            "track_length_steps": {"median": int(np.searchsorted(cum, cum[-1] / 2)), "p25": int(np.searchsorted(cum, cum[-1] * .25)),
                                   "p75": int(np.searchsorted(cum, cum[-1] * .75))},
            "short_lt_1s_share": boot_ratio([x["short10"] for x in t], ntr),
            "short_lt_3steps_share": boot_ratio([x["short3"] for x in t], ntr),
            "within_track_gaps_per_min": boot_ratio([x["gaps"] for x in t], mins),
            "within_track_gaps_per_track": boot_ratio([x["gaps"] for x in t], ntr),
            "within_track_gap_length_steps": dict(sum((Counter(x["gap_len"]) for x in t), Counter())),
            "within_track_gap_cause": dict(sum((Counter(x["gap_cause"]) for x in t), Counter())),
            "fragment_links_per_min": boot_ratio([x["links_switch"] + x["links_reid"] for x in t], mins),
            "id_switch_no_gap_per_min": boot_ratio([x["links_switch"] for x in t], mins),
            "reid_failure_after_loss_per_min": boot_ratio([x["links_reid"] for x in t], mins),
            "strict_links_per_min": boot_ratio([x["links_strict"] for x in t], mins),
            "fragment_links_per_track": boot_ratio([x["links_switch"] + x["links_reid"] for x in t], ntr),
            "id_swaps_per_min": boot_ratio([x["swaps"] for x in t], mins),
            "duplicate_pairs_per_min": boot_ratio([x["duplicates"] for x in t], mins),
            "duplicate_pairs_different_class_share": boot_ratio([x["duplicates_different_class"] for x in t], [x["duplicates"] for x in t]),
            "class_flips_per_track": boot_ratio([x["class_flips"] for x in t], ntr),
            "cross_group_class_flips_per_track": boot_ratio([x["class_flips_cross_group"] for x in t], ntr)}
    out["fragmentation"] = frag
    # --- track loss
    causes = ("fragment", "border", "small", "occluded", "low_conf", "unexplained", "video_end")
    ends = {c: np.array([x["ends"].get(c, 0) for x in t], float) for c in causes}
    loss = sum(ends[c] for c in causes if c != "video_end")
    mid = sum(ends[c] for c in ("fragment", "occluded", "low_conf", "unexplained"))
    tl = {"track_ends_by_cause": {c: int(ends[c].sum()) for c in causes},
          "loss_share_by_cause": {c: boot_ratio(ends[c], loss) for c in causes if c != "video_end"},
          "losses_per_min": boot_ratio(loss, mins), "midframe_losses_per_min": boot_ratio(mid, mins),
          "unexplained_losses_per_min": boot_ratio(ends["unexplained"], mins)}
    # hazard by track age (losses per track-second)
    age_lbl = {"0": "0-1 s", "1": "1-2 s", "2": "2-3 s", "3": ">= 3 s"}
    hz = {}
    for a, lbl in age_lbl.items():
        expo = np.array([x["exposure_age"].get(a, 0) for x in t], float) / 10.0
        allc = np.array([sum(v for k, v in x["loss_age"].items() if k.split("|")[0] == a) for x in t], float)
        midc = np.array([sum(v for k, v in x["loss_age"].items() if k.split("|")[0] == a and
                             k.split("|")[1] in ("fragment", "occluded", "low_conf", "unexplained")) for x in t], float)
        hz[lbl] = {"losses_per_track_s": boot_ratio(allc, expo), "midframe_losses_per_track_s": boot_ratio(midc, expo),
                   "track_seconds": float(expo.sum())}
    tl["hazard_by_track_age"] = hz
    byg = {}
    for g in ("vehicle", "person", "two_wheeler"):
        e = {c: np.array([x["ends_by_group"].get(g, {}).get(c, 0) for x in t], float) for c in causes}
        n_g = np.array([x["tracks_by_group"].get(g, 0) for x in t], float)
        st_g = np.array([x["track_steps_by_group"].get(g, 0) for x in t], float) / 600.0
        lg = sum(e[c] for c in causes if c != "video_end")
        mg = sum(e[c] for c in ("fragment", "occluded", "low_conf", "unexplained"))
        byg[g] = {"tracks": int(n_g.sum()), "losses_per_track": boot_ratio(lg, n_g),
                  "midframe_losses_per_track_min": boot_ratio(mg, st_g),
                  "fragment_share_of_losses": boot_ratio(e["fragment"], lg),
                  "short_or_unexplained_share": boot_ratio(e["unexplained"], lg)}
    tl["by_class_group"] = byg

    def by_cond(key, vals):
        res = {}
        for val in vals:
            m = np.array([r[key] == val for r in rows])
            if m.sum() == 0:
                continue
            tt = [x for x, k in zip(t, m) if k]
            mm = mins[m]
            res[val] = {"videos": int(m.sum()),
                        "midframe_losses_per_min": boot_ratio([sum(x["ends"].get(c, 0) for c in ("fragment", "occluded", "low_conf", "unexplained")) for x in tt], mm),
                        "fragment_links_per_min": boot_ratio([x["links_switch"] + x["links_reid"] for x in tt], mm),
                        "within_track_gaps_per_min": boot_ratio([x["gaps"] for x in tt], mm),
                        "short_lt_1s_share": boot_ratio([x["short10"] for x in tt], [x["n_tracks"] for x in tt]),
                        "tracks_per_min": boot_ratio([x["n_tracks"] for x in tt], mm)}
        return res
    tl["by_light"] = by_cond("light", ("Normal", "Twilight", "Dark", "Bright"))
    tl["by_weather"] = by_cond("weather", ("Clear", "Cloudy", "Rain", "Snow"))
    tl["by_scene"] = by_cond("scene", ("Urban", "Highway", "Sub-urban", "Rural", "Industrial", "Other"))
    out["track_loss"] = tl
    # --- jitter
    cols = ["group", "conf_med", "size", "len", "s_cx", "s_cy", "s_cx_rel", "s_cy_rel", "s_lw", "s_lh", "s_ls", "r1_dls", "r1_dcx",
            "speed_cx", "g_abs", "light", "s_ls_lag3"]
    J = pd.DataFrame([j + [i] for i, r in enumerate(rows) for j in r["jitter"]], columns=cols + ["vi"])

    def jsum(df):
        if len(df) == 0:
            return {"segments": 0}
        w = df["len"].to_numpy(float)
        res = {"segments": int(len(df)), "steps": int(w.sum())}
        for k in ("s_cx", "s_cy", "s_cx_rel", "s_cy_rel", "s_lw", "s_lh", "s_ls", "r1_dls", "r1_dcx", "speed_cx", "g_abs", "s_ls_lag3"):
            x = df[k].to_numpy(float)
            ok = np.isfinite(x)
            res[k + "_median"] = float(np.median(x[ok])) if ok.any() else None
        # bootstrap CI of the median of s_ls over videos
        vi = df["vi"].to_numpy()
        uv = np.unique(vi)
        rng = np.random.default_rng(1)
        meds = []
        groups = {v: df["s_ls"].to_numpy(float)[vi == v] for v in uv}
        for _ in range(300):
            pick = rng.choice(uv, len(uv))
            meds.append(np.median(np.concatenate([groups[p] for p in pick])))
        res["s_ls_median_ci95"] = [float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))]
        res["predicted_sd_g_two_point_white_noise_median"] = float(np.sqrt(2) * res["s_ls_median"] / 0.3)
        res["predicted_sd_g_two_point_lag3_median"] = float(res["s_ls_lag3_median"] / 0.3)
        res["noise_dominated_share"] = float(np.mean(df["r1_dls"].dropna() < -0.25))
        return res
    jit = {"all": jsum(J)}
    for g in ("vehicle", "person", "two_wheeler"):
        jit[g] = jsum(J[J.group == g])
    for lbl in ("Normal", "Twilight", "Dark"):
        jit["light_" + lbl] = jsum(J[J.light == lbl])
    for name, m in (("conf_lt_0.4", J.conf_med < 0.4), ("conf_0.4_0.6", (J.conf_med >= 0.4) & (J.conf_med < 0.6)),
                    ("conf_ge_0.6", J.conf_med >= 0.6), ("size_lt_0.05", J["size"] < 0.05),
                    ("size_0.05_0.15", (J["size"] >= 0.05) & (J["size"] < 0.15)), ("size_ge_0.15", J["size"] >= 0.15)):
        jit[name] = jsum(J[m])
    sh = {k: sum(r["shake"][k] for r in rows) for k in rows[0]["shake"]}
    jit["camera_shake_common_mode"] = {
        "share_of_residual_variance_x": 1 - sh["var_x_minus_common"] / max(sh["var_x"], 1e-12),
        "share_of_residual_variance_y": 1 - sh["var_y_minus_common"] / max(sh["var_y"], 1e-12), "object_steps": sh["n"],
        "note": "median over the tracks of a step; with 2 tracks the median removes half of each object's own residual, so "
                "this is an upper bound of the camera-shake share"}
    gp = (sum(r["gpred"]["p"] for r in rows), sum(r["gpred"]["n"] for r in rows))
    gn = {k: np.array([r["sg"]["original"]["gnoise"][k] for r in rows], float) for k in ("n", "app", "away")}
    G = {kind: {k: np.array([r["sg"][kind]["gnoise"][k] for r in rows], float) for k in rows[0]["sg"][kind]["gnoise"]}
         for kind in ("original", "no_ego_comp")}
    go = G["original"]
    jit["g_bias_camera_compensation"] = {
        "definition": "builder two-point g (homography-compensated) minus the same formula on raw boxes, on gated corridor / "
                      "adjacent node-steps; moving = flow_mag_mean > ego_moving_flow_min",
        "mean_g_minus_g_raw": boot_ratio(go["diff_sum"], go["diff_n"]),
        "mean_g_minus_g_raw_ego_moving": boot_ratio(go["diff_sum_moving"], go["diff_n_moving"]),
        "mean_g_minus_g_raw_ego_still": boot_ratio(go["diff_sum_still"], go["diff_n_still"]),
        "static_reference_crossing_raw_g": {"approaching": boot_ratio(go["app_raw"], go["n_raw"]),
                                            "moving_away": boot_ratio(go["away_raw"], go["n_raw"])},
        "static_reference_crossing_no_ego_comp_variant": {"approaching": boot_ratio(G["no_ego_comp"]["app"], G["no_ego_comp"]["n"]),
                                                          "moving_away": boot_ratio(G["no_ego_comp"]["away"], G["no_ego_comp"]["n"])}}
    jit["g_threshold_crossing_from_noise"] = {
        "predicted_share_per_object_step": gp[0] / max(gp[1], 1),
        "observed_on_static_reference": {"approaching": boot_ratio(gn["app"], gn["n"]), "moving_away": boot_ratio(gn["away"], gn["n"]),
                                         "either": boot_ratio(gn["app"] + gn["away"], gn["n"])},
        "definition": "predicted from each track's measured noise of the 3-step difference of log sqrt(area) around a centred "
                      "Savitzky-Golay fit (two-point k=3, Gaussian); observed "
                      "on gated corridor/adjacent node-steps whose non-causal reference |g_ref| < 0.05"}
    out["bbox_jitter"] = jit
    # --- gate toggles (original and repaired)
    tog = {}
    for kind in VARIANTS:
        ps = np.array([r["sg"][kind]["present_steps"] for r in rows], float) / 600.0
        tog[kind] = {}
        for g in GATES:
            tr_ = np.array([r["sg"][kind]["toggles"][g]["trans"] for r in rows], float)
            ch = np.array([r["sg"][kind]["toggles"][g]["chatter"] for r in rows], float)
            nr = np.array([r["sg"][kind]["toggles"][g]["near"] for r in rows], float)
            tog[kind][g] = {"transitions_per_object_min": boot_ratio(tr_, ps), "chatter_share": boot_ratio(ch, tr_),
                            "near_threshold_share": boot_ratio(nr, tr_)}
    out["gate_toggles"] = tog
    # --- scene graph flicker per variant and paired differences
    sgv = {}
    for kind in VARIANTS:
        d = {}
        for rl in KIN + ("KINEMATIC_ALL",):
            rels = KIN if rl == "KINEMATIC_ALL" else (rl,)
            seg = np.array([sum(r["sg"][kind]["rel"][x]["segments"] for x in rels) for r in rows], float)
            fl = np.array([sum(r["sg"][kind]["rel"][x]["flicker"] for x in rels) for r in rows], float)
            stp = np.array([sum(r["sg"][kind]["rel"][x]["steps"] for x in rels) for r in rows], float)
            H = np.array([np.sum([r["sg"][kind]["rel"][x]["life"] for x in rels], axis=0) for r in rows])
            d[rl] = {"flicker_share": boot_ratio(fl, seg), "segments": int(seg.sum()), "valid_edge_steps_per_min":
                     boot_ratio(stp, mins), "lifetime_median_s": boot_median_hist(H),
                     "_n": (fl, seg)}
            if kind != "original":
                f0, s0 = sgv["original"][rl]["_n"]
                d[rl]["flicker_share_diff_vs_original"] = boot_diff(fl, seg, f0, s0)
        sgv[kind] = d
        ev = [r["sg"][kind].get("early_app") for r in rows if r["has_event"]]
        sgv[kind]["early_approaching_in_last_5s"] = {"positives_with_event": len(ev), "share": float(np.mean(ev)) if ev else None}
    for kind in VARIANTS:
        for rl in sgv[kind]:
            if isinstance(sgv[kind][rl], dict):
                sgv[kind][rl].pop("_n", None)
    out["scene_graph_by_variant"] = sgv
    # --- attribution (original)
    offs = Counter()
    fls = Counter()
    for r in rows:
        for *k, v in r["sg"]["original"]["off_events"]:
            offs[tuple(k)] += v
        for *k, v in r["sg"]["original"]["flick_events"]:
            fls[tuple(k)] += v
    att = {}
    for rl in KIN:
        o = {k: v for k, v in offs.items() if k[0] == rl}
        fl = {k: v for k, v in fls.items() if k[0] == rl}
        tot_o, tot_f = sum(o.values()), sum(fl.values())
        by_cause = Counter()
        by_cause_f = Counter()
        for k, v in o.items():
            by_cause[k[1] + (":" + k[2] if k[2] else "")] += v
        for k, v in fl.items():
            by_cause_f[k[1] + (":" + k[2] if k[2] else "")] += v
        sub = {}
        for name, idx in (("short_track", 3), ("lost_track", 4), ("ego_turning", 5), ("lateral_motion", 6)):
            for flag in (True, False):
                oo = sum(v for k, v in o.items() if k[idx] == flag)
                ff = sum(v for k, v in fl.items() if k[idx] == flag)
                sub[f"{name}={flag}"] = {"segment_ends": oo, "flicker": ff, "flicker_share": ff / oo if oo else None}
        att[rl] = {"segment_ends": tot_o, "flicker_events": tot_f,
                   "segment_end_cause_share": {k: v / tot_o for k, v in by_cause.most_common()} if tot_o else {},
                   "flicker_cause_share": {k: v / tot_f for k, v in by_cause_f.most_common()} if tot_f else {},
                   "flicker_cause_counts": dict(by_cause_f.most_common()), "subgroups": sub}
    # per-video bootstrap for the tracking-caused share of flicker in the focus relations
    tracking_causes = ("track_absent", "no_velocity")
    for rl in FOCUS + ("KINEMATIC_ALL",):
        rels = KIN if rl == "KINEMATIC_ALL" else (rl,)
        num, den, numc, numg, numn = [], [], [], [], []
        for r in rows:
            fe = [(k, v) for *k, v in r["sg"]["original"]["flick_events"] if k[0] in rels]
            den.append(sum(v for k, v in fe))
            num.append(sum(v for k, v in fe if k[1] in tracking_causes))
            numc.append(sum(v for k, v in fe if k[1] in ("conf_gate", "area_gate", "region_exit", "lead_change")))
            numg.append(sum(v for k, v in fe if k[1] == "kinematic"))
            numn.append(sum(v for k, v in fe if k[1] == "kinematic" and k[2] == "noise"))
        att.setdefault(rl, {})["flicker_share_caused_by"] = {
            "track_absent_or_no_velocity (tracker gaps / fragments)": boot_ratio(num, den),
            "gate_toggle (conf / area / region / lead)": boot_ratio(numc, den),
            "kinematic_condition": boot_ratio(numg, den),
            "kinematic_noise (reference still satisfies the condition)": boot_ratio(numn, den)}
    hidden = Counter()
    idend = Counter()
    for r in rows:
        hidden.update(r["sg"]["original"]["hidden"])
        idend.update(r["sg"]["original"]["identity_ends"])
    att["hidden_flicker_identity_break"] = {rl: {"segment_ends_by_fragment": idend.get(rl, 0),
                                                 "reappeared_on_new_id_within_1s": hidden.get(rl, 0),
                                                 "visible_flicker_events": att[rl]["flicker_events"]} for rl in KIN}
    out["flicker_attribution"] = att
    return out


# ------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    from safedrive_v4.evaluation import regression_benchmark as RB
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
    c = load_config()
    fdir = resolve(c["paths"]["features_dir"])
    dev = sorted(v for v in sp["train"] + sp["val"] + sp.get("dev_new", []) if cache_path(fdir, v).exists())
    assert not (set(dev) & held)
    if a.limit:
        dev = dev[: a.limit]
    keep = set(dev)
    recs = {r.video_id: r for r in load_dataset(resolve(c["paths"]["annotations"]), resolve(c["paths"]["raw_dir"]))
            if r.video_id in keep}
    jobs = [(v, str(cache_path(fdir, v)), dict(recs[v].meta), int(recs[v].label),
             None if recs[v].time_of_event is None or (isinstance(recs[v].time_of_event, float) and np.isnan(recs[v].time_of_event))
             else float(recs[v].time_of_event)) for v in dev]
    rows = []
    with ProcessPoolExecutor(a.workers, initializer=_init_worker, initargs=(sorted(held),)) as ex:
        for i, r in enumerate(ex.map(analyse, jobs, chunksize=4)):
            rows.append(r)
            if i % 100 == 0:
                print(f"{i}/{len(jobs)} {time.perf_counter() - t0:.0f}s", flush=True)
    agg = aggregate(rows)
    from safedrive_v4.config import config_hash
    from safedrive_v4.config import load_config as v4cfg
    files = ("safedrive_v4/evaluation/tracker_audit_m3.py", "safedrive_v4/scene_graph/builder.py",
             "safedrive_v4/configs/v4_default.json", "safedrive_v4/evaluation/core_audit.py",
             "safedrive_v4/evaluation/scene_graph_c2.py", "src/tracking/tracker.py", "src/features/extractor.py",
             "configs/default.yaml", "data/processed/splits_full.json")
    import ultralytics
    res = {"tag": a.tag, "created": datetime.now().isoformat(timespec="seconds"),
           "data": f"dev only: {len(dev)} videos with a v3 feature cache (train + val + dev_new)",
           "scope": "analysis only; tracker, detector, v3, thresholds, warning policy, C2 and E10 unchanged; the default "
                    "scene-graph config (two_point) is run unchanged on original and counterfactually repaired cached tracks",
           "definitions": __doc__, "scene_graph_config_hash": config_hash(v4cfg()),
           "tracker_facts": {"detector_conf": c["detection"]["conf"], "tracker": c["tracking"]["tracker"],
                             "ultralytics": ultralytics.__version__, "frames": "10 Hz grid (target_fps)",
                             "detect_width": c["preprocessing"]["detect_width"]},
           **agg,
           "provenance": {"code_sha256": {p: RB._sha_file(ROOT / p) for p in files}, "videos_digest": RB._sha(dev),
                          "python": sys.version.split()[0], "numpy": np.__version__},
           "heldout_files_opened": len(RB._heldout_opened) + sum(r["heldout_opened_in_worker"] for r in rows)}
    res["seconds"] = round(time.perf_counter() - t0, 1)
    out.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(json.dumps({"out": str(out), "videos": len(dev), "heldout_files_opened": res["heldout_files_opened"],
                      "seconds": res["seconds"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
