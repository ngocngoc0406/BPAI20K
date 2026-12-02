"""AI-core P3 (evaluation only, dev): per-track noise-adaptive threshold for APPROACHING / MOVING_AWAY.
Pre-registered in docs/AI_CORE_P1_P2C_P3_PREREGISTRATION.md (its SHA-256 is stored in the output).

    python -m safedrive_v4.evaluation.p3_adaptive_threshold --tag p3_adaptive_threshold [--workers 10]

One pass of the UNCHANGED default builder over the 1,276 dev videos stores, per node-step: gates (velocity available, conf >=
min_conf, area >= min_area, corridor / adjacent region), builder g (camera-compensated), raw two-point g (same formula, no camera
transform; P2: the obj->ego semantics), the past-only noise estimate sd_g, the non-causal reference g_ref (C2 definition,
evaluation only). The APPROACHING / MOVING_AWAY rule (gates, threshold, persistence: hit now and >= 2 of the last 3 steps, an
absent step counts as a miss) is re-evaluated OUTSIDE the builder for three methods:
  B0 fixed 0.15 | BF fixed t chosen on the training folds at B0's false-positive budget | AD max(0.15, z * sd_g), z chosen the same way.
5 folds by video (rng 2026); thresholds chosen on 4 folds, metrics on the held-out fold (cross-fit). Nothing is tuned on the
evaluated fold. Held-out videos are never opened.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

OUT_DIR = "experiments/v4/ai_core_benchmark"
PREREG = "docs/AI_CORE_P1_P2C_P3_PREREGISTRATION.md"
T_GRID = np.round(np.arange(0.15, 0.4001, 0.01), 2)
Z_GRID = np.round(np.arange(0.50, 4.0001, 0.25), 2)
G_MIN, STATIC, CLEAR, FLICK = 0.15, 0.05, 0.15, 3
_OPENED: list = []


def _init(held):
    hs = set(held)

    def hook(ev, args):
        if ev == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
            n = os.fsdecode(os.fspath(args[0])).replace("\\", "/").rsplit("/", 1)[-1]
            if n.split(".")[0] in hs and n.endswith((".npz", ".mp4")):
                _OPENED.append(n)
    sys.addaudithook(hook)


def collect(args) -> dict:
    """Per node-step arrays of one dev video (default builder, unchanged)."""
    vid, cache, label, tev = args
    from safedrive_v4.config import load_config
    from safedrive_v4.evaluation.scene_graph_c2 import reference
    from safedrive_v4.evaluation.tracker_audit_m3 import split_tracks
    from safedrive_v4.scene_graph.builder import build_video
    from safedrive_v4.scene_graph.schema import REGION_IDS
    from src.preprocessing.feature_cache import load_features
    cfg = load_config()
    c = cfg["scene_graph"]
    f = load_features(cache)
    ref = reference(f)
    T = split_tracks(f.tracks)
    boxat = {(tid, int(s)): d["box"][i] for tid, d in T.items() for i, s in enumerate(d["steps"])}
    lsq = {tid: {int(s): 0.5 * np.log(max((d["box"][i][2] - d["box"][i][0]) * (d["box"][i][3] - d["box"][i][1]), 1e-8))
                 for i, s in enumerate(d["steps"])} for tid, d in T.items()}
    k = int(c["k_steps"])
    rows = []
    for snap in build_video(f, cfg):
        s = snap.step
        for n in snap.nodes.values():
            if n.object_id is None:
                continue
            tid = n.object_id
            gate = (n.velocity_estimate is not None and (n.confidence or 0) >= c["min_conf"] and n.attrs["area"] >= c["min_area"]
                    and n.region in REGION_IDS[:3])
            pb = boxat.get((tid, s - k))
            g_raw = np.nan
            if pb is not None:
                a0 = max(pb[2] - pb[0], 1e-4) * max(pb[3] - pb[1], 1e-4)
                g_raw = float(np.clip((np.sqrt(n.attrs["area"] / a0) - 1.0) / (k / f.fps), -5, 5))
            # past-only noise: MAD of 3-step differences of log sqrt(area) over <= 20 past observed steps
            hist = [x for x in range(s - 19, s + 1) if x in lsq[tid]]
            d3 = [lsq[tid][x] - lsq[tid][x - 3] for x in hist if (x - 3) in lsq[tid]]
            sd = float(1.4826 * np.median(np.abs(np.array(d3) - np.median(d3))) / 0.3) if len(d3) >= 6 else np.nan
            r = ref.get((tid, s))
            rows.append((tid, s, gate, np.nan if n.scale_growth is None else n.scale_growth, g_raw, sd,
                         np.nan if r is None else r[0]))
    a = np.array(rows, float).reshape(-1, 7)
    return {"vid": vid, "label": label, "tev": tev, "minutes": float(f.times[-1]) / 60.0, "times": f.times.astype(float),
            "data": a, "heldout_opened": len(_OPENED)}


# ------------------------------------------------------------------ vectorised rule evaluation
class Dense:
    """Dense per-(video, track) timelines from first to last observed step + 2 (absent step = no hit)."""

    def __init__(self, vids: list[dict]):
        rec = []
        for vi, v in enumerate(vids):
            a = v["data"]
            if len(a) == 0:
                continue
            for tid in np.unique(a[:, 0]):
                b = a[a[:, 0] == tid]
                b = b[np.argsort(b[:, 1])]
                s0, s1 = int(b[0, 1]), int(b[-1, 1]) + 2
                L = s1 - s0 + 1
                arr = np.full((L, 5), np.nan)
                arr[:, 0] = 0.0
                idx = b[:, 1].astype(int) - s0
                arr[idx, 0] = b[:, 2]           # gate (0 for absent)
                arr[idx, 1:] = b[:, 3:7]
                rec.append((vi, s0, arr))
        self.vi = np.concatenate([np.full(len(r[2]), r[0]) for r in rec]).astype(int)
        self.step = np.concatenate([np.arange(r[1], r[1] + len(r[2])) for r in rec]).astype(int)
        self.first = np.concatenate([np.r_[1, np.zeros(len(r[2]) - 1)] for r in rec]).astype(bool)
        X = np.vstack([r[2] for r in rec])
        self.gate = X[:, 0] > 0.5
        self.g = {"builder": X[:, 1], "raw": X[:, 2]}
        self.sd = X[:, 3]
        self.gref = X[:, 4]
        self.track_id = np.cumsum(self.first) - 1

    def valid(self, hit: np.ndarray) -> np.ndarray:
        h = hit.astype(int)
        p1 = np.r_[0, h[:-1]]
        p2 = np.r_[0, 0, h[:-2]]
        same1 = np.r_[False, self.track_id[1:] == self.track_id[:-1]]
        same2 = np.r_[False, False, self.track_id[2:] == self.track_id[:-2]]
        return hit & ((h + p1 * same1 + p2 * same2) >= 2)

    def segments(self, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Onset mask and flicker-onset mask (re-appears <= 3 steps after an end on the same track)."""
        same1 = np.r_[False, self.track_id[1:] == self.track_id[:-1]]
        prev = np.r_[False, v[:-1]] & same1
        onset = v & ~prev
        flick = np.zeros(len(v), bool)
        idx = np.where(onset)[0]
        for i in idx:
            j0 = max(i - FLICK_STEPS_BACK, 0)
            seg = v[j0:i]
            tids = self.track_id[j0:i]
            ok = (tids == self.track_id[i]) & seg
            if ok.any():
                flick[i] = True
        return onset, flick


FLICK_STEPS_BACK = FLICK + 1    # an end at step e means valid at e-1; re-onset at e' with e' - e <= 3 -> previous valid within 4 steps


def thresholds(d: Dense, method: str, param: float, sd_default: float) -> np.ndarray:
    if method in ("B0", "BF"):
        return np.full(len(d.gate), param)
    sd = np.where(np.isfinite(d.sd), d.sd, sd_default)
    return np.maximum(G_MIN, param * sd)


def emit(d: Dense, gname: str, thr: np.ndarray, rel: str) -> np.ndarray:
    g = d.g[gname]
    ok = d.gate & np.isfinite(g)
    hit = ok & ((g > thr) if rel == "APPROACHING" else (g < -thr))
    return d.valid(hit)


def fp_tp(d: Dense, v: np.ndarray, rel: str, mask: np.ndarray, gname: str) -> tuple[float, float, float, float]:
    ok = d.gate & np.isfinite(d.gref) & mask & np.isfinite(d.g[gname])
    st = ok & (np.abs(d.gref) < STATIC)
    cl = ok & ((d.gref > CLEAR) if rel == "APPROACHING" else (d.gref < -CLEAR))
    return float((v & st).sum()), float(st.sum()), float((v & cl).sum()), float(cl.sum())


def boot(num, den, seed=0, B=2000):
    num, den = np.asarray(num, float), np.asarray(den, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), (B, len(num)))
    bs = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1e-12)
    return {"estimate": float(num.sum() / max(den.sum(), 1e-12)), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "num": float(num.sum()), "den": float(den.sum())}


def boot_diff(n1, d1, n0, d0, seed=0, B=2000):
    n1, d1, n0, d0 = (np.asarray(x, float) for x in (n1, d1, n0, d0))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(n1), (B, len(n1)))
    bs = n1[idx].sum(1) / np.maximum(d1[idx].sum(1), 1e-12) - n0[idx].sum(1) / np.maximum(d0[idx].sum(1), 1e-12)
    return {"estimate": float(n1.sum() / max(d1.sum(), 1e-12) - n0.sum() / max(d0.sum(), 1e-12)),
            "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}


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
    recs = {r.video_id: r for r in load_dataset(resolve(c["paths"]["annotations"]), resolve(c["paths"]["raw_dir"])) if r.video_id in keep}

    def tev(r):
        x = r.time_of_event
        return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)
    jobs = [(v, str(cache_path(fdir, v)), int(recs[v].label), tev(recs[v])) for v in dev]
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(sorted(held),)) as ex:
        vids = list(ex.map(collect, jobs, chunksize=4))
    print(f"collected {len(vids)} videos {time.perf_counter() - t0:.0f}s", flush=True)
    d = Dense(vids)
    V = len(vids)
    fold = np.empty(V, int)
    fold[np.random.default_rng(2026).permutation(V)] = np.arange(V) % 5
    vfold = fold[d.vi]
    minutes = np.array([v["minutes"] for v in vids])
    neg = np.array([v["label"] == 0 for v in vids])
    pos_ev = [i for i, v in enumerate(vids) if v["label"] == 1 and v["tev"] is not None]
    times = [v["times"] for v in vids]
    res = {}
    # (g, FP-budget fraction of B0, key). Only ("raw", 1.0) is the pre-registered analysis. Because AD = max(0.15, z sd_g) and
    # BF = t >= 0.15 can never exceed B0's false positives, the pre-registered "smallest parameter within B0's budget" rule
    # collapses both onto B0; the lower budgets below are an EXPLORATORY (not pre-registered) matched-FP comparison.
    for gname, frac, key in (("raw", 1.0, "raw"), ("builder", 1.0, "builder"), ("raw", 0.75, "exploratory_raw_budget_0.75xB0"),
                             ("raw", 0.5, "exploratory_raw_budget_0.50xB0")):
        chosen = {"BF": {}, "AD": {}}
        # cross-fit: per fold choose t / z on the other folds at B0's FP budget, then emit on the held-out fold
        valid = {m: {rel: np.zeros(len(d.gate), bool) for rel in ("APPROACHING", "MOVING_AWAY")} for m in ("B0", "BF", "AD")}
        for k in range(5):
            tr = vfold != k
            te = vfold == k
            sd_def = float(np.nanmedian(d.sd[tr & d.gate]))
            for rel in ("APPROACHING", "MOVING_AWAY"):
                vb = emit(d, gname, thresholds(d, "B0", G_MIN, sd_def), rel)
                f0, n0, _, _ = fp_tp(d, vb, rel, tr, gname)
                budget = frac * f0 / max(n0, 1)
                pick = {}
                for m, grid in (("BF", T_GRID), ("AD", Z_GRID)):
                    sel = grid[-1]
                    for p in grid:
                        vv = emit(d, gname, thresholds(d, m, p, sd_def), rel)
                        f, n, _, _ = fp_tp(d, vv, rel, tr, gname)
                        if f / max(n, 1) <= budget + 1e-12:
                            sel = p
                            break
                    pick[m] = float(sel)
                    chosen[m].setdefault(rel, []).append(float(sel))
                for m, p in (("B0", G_MIN), ("BF", pick["BF"]), ("AD", pick["AD"])):
                    vv = emit(d, gname, thresholds(d, m, p, sd_def), rel)
                    valid[m][rel][te] = vv[te]
        # metrics on the cross-fitted emissions
        per = {}
        for m in ("B0", "BF", "AD"):
            pm = {}
            fl_n = np.zeros(V)
            fl_d = np.zeros(V)
            onset_neg = np.zeros(V)
            steps_neg = np.zeros(V)
            for rel in ("APPROACHING", "MOVING_AWAY"):
                v = valid[m][rel]
                ok = d.gate & np.isfinite(d.gref) & np.isfinite(d.g[gname])
                st = ok & (np.abs(d.gref) < STATIC)
                cl = ok & ((d.gref > CLEAR) if rel == "APPROACHING" else (d.gref < -CLEAR))
                fn, fd_, tn, td = (np.bincount(d.vi[x], minlength=V).astype(float) for x in (v & st, st, v & cl, cl))
                onset, flick = d.segments(v)
                on_v = np.bincount(d.vi[onset], minlength=V).astype(float)
                fl_v = np.bincount(d.vi[flick], minlength=V).astype(float)
                fl_n += fl_v
                fl_d += on_v
                st_v = np.bincount(d.vi[v], minlength=V).astype(float)
                onset_neg += on_v * neg
                steps_neg += st_v * neg
                pm[rel] = {"fp_static_reference": boot(fn, fd_), "tp_clear_reference": boot(tn, td),
                           "_fp": (fn, fd_), "_tp": (tn, td), "_fl": (fl_v, on_v)}
            pm["flicker_share_A_plus_M"] = boot(fl_n, fl_d)
            pm["_fl"] = (fl_n, fl_d)
            pm["negative_onsets_per_min"] = boot(onset_neg, minutes * neg)
            pm["negative_edge_steps_per_min"] = boot(steps_neg, minutes * neg)
            pm["_neg"] = (onset_neg, minutes * neg)
            # early APPROACHING evidence on positives
            va = valid[m]["APPROACHING"]
            ev, onsets = [], {}
            for vi in pos_ev:
                mk = (d.vi == vi) & va
                tt = times[vi][np.clip(d.step[mk], 0, len(times[vi]) - 1)]
                te_ = vids[vi]["tev"]
                w = tt[(tt >= te_ - 5.0) & (tt < te_)]
                ev.append(len(w) > 0)
                if len(w):
                    onsets[vi] = float(w.min())
            pm["early_approaching_share"] = float(np.mean(ev)) if ev else None
            pm["_onsets"] = onsets
            pm["_ev"] = np.array(ev, float)
            per[m] = pm
        # comparisons AD vs BF (pre-registered) and AD vs B0 (reference)
        def cmp(m1, m0):
            out = {}
            fl1, fl0 = per[m1]["_fl"], per[m0]["_fl"]
            out["flicker_diff"] = boot_diff(fl1[0], fl1[1], fl0[0], fl0[1])
            for rel in ("APPROACHING", "MOVING_AWAY"):
                t1, t0_ = per[m1][rel]["_tp"], per[m0][rel]["_tp"]
                out[f"tp_diff_{rel}"] = boot_diff(t1[0], t1[1], t0_[0], t0_[1])
            n1, n0 = per[m1]["_neg"], per[m0]["_neg"]
            r1, r0 = n1[0].sum() / max(n1[1].sum(), 1e-9), n0[0].sum() / max(n0[1].sum(), 1e-9)
            out["negative_onsets_relative_change"] = float(r1 / r0 - 1) if r0 > 0 else None
            out["early_share_diff"] = float(np.mean(per[m1]["_ev"]) - np.mean(per[m0]["_ev"])) if len(pos_ev) else None
            both = sorted(set(per[m1]["_onsets"]) & set(per[m0]["_onsets"]))
            dl = [per[m1]["_onsets"][i] - per[m0]["_onsets"][i] for i in both]
            out["early_onset_delay_median_s"] = float(np.median(dl)) if dl else None
            out["early_onset_paired_videos"] = len(both)
            return out
        c_ad_bf, c_ad_b0, c_bf_b0 = cmp("AD", "BF"), cmp("AD", "B0"), cmp("BF", "B0")
        b0fp = {rel: per["B0"][rel]["fp_static_reference"]["estimate"] for rel in ("APPROACHING", "MOVING_AWAY")}
        crit = {
            "P3-a_fp_within_B0_plus_0.5pp": all(per["AD"][rel]["fp_static_reference"]["estimate"] <= b0fp[rel] + 0.005
                                                for rel in ("APPROACHING", "MOVING_AWAY")),
            "P3-b_flicker_AD_minus_BF_le_-2pp_ci_upper_lt_0": c_ad_bf["flicker_diff"]["estimate"] <= -0.02 and c_ad_bf["flicker_diff"]["ci95"][1] < 0,
            "P3-c_tp_AD_minus_BF_ge_-1pp": all(c_ad_bf[f"tp_diff_{rel}"]["estimate"] >= -0.01 for rel in ("APPROACHING", "MOVING_AWAY")),
            "P3-d_negative_onsets_not_up_5pct": c_ad_bf["negative_onsets_relative_change"] is not None and c_ad_bf["negative_onsets_relative_change"] <= 0.05,
            "P3-e_early_share_ge_BF_minus_1pp_and_delay_le_0.1s": (c_ad_bf["early_share_diff"] is not None and c_ad_bf["early_share_diff"] >= -0.01
                                                                    and (c_ad_bf["early_onset_delay_median_s"] or 0.0) <= 0.1)}
        for m in per:
            for k in [k for k in per[m] if k.startswith("_")]:
                per[m].pop(k)
            for rel in ("APPROACHING", "MOVING_AWAY"):
                for k in [k for k in per[m][rel] if k.startswith("_")]:
                    per[m][rel].pop(k)
        res[key] = {"fp_budget_fraction_of_B0": frac, "chosen_parameters_per_fold": chosen, "methods": per, "AD_vs_BF": c_ad_bf, "AD_vs_B0": c_ad_b0,
                      "BF_vs_B0": c_bf_b0, "criteria": crit,
                      "verdict": ("PASS" if all(crit.values()) else "FAIL") if key == "raw" else
                                 ("reference only (not pre-registered)" if key == "builder" else "EXPLORATORY (not pre-registered): no verdict")}
    prereg_sha = hashlib.sha256((ROOT / PREREG).read_bytes()).hexdigest()
    resj = {"tag": a.tag, "created": datetime.now().isoformat(timespec="seconds"), "definitions": __doc__,
            "preregistration": {"file": PREREG, "sha256": prereg_sha},
            "data": {"videos": V, "negative_videos": int(neg.sum()), "positive_videos_with_event": len(pos_ev),
                     "node_steps_dense": int(len(d.gate)), "minutes": float(minutes.sum())},
            "results": res,
            "provenance": {"code_sha256": {p: RB._sha_file(ROOT / p) for p in (
                "safedrive_v4/evaluation/p3_adaptive_threshold.py", "safedrive_v4/scene_graph/builder.py",
                "safedrive_v4/configs/v4_default.json", "safedrive_v4/evaluation/scene_graph_c2.py", "data/processed/splits_full.json")},
                "videos_digest": RB._sha(dev), "python": sys.version.split()[0]},
            "heldout_files_opened": len(RB._heldout_opened) + sum(v["heldout_opened"] for v in vids)}
    resj["seconds"] = round(time.perf_counter() - t0, 1)
    out.write_text(json.dumps(resj, indent=1, default=float), encoding="utf-8")
    print(json.dumps({"out": str(out), "verdict_raw": res["raw"]["verdict"], "criteria_raw": res["raw"]["criteria"],
                      "heldout": resj["heldout_files_opened"], "seconds": resj["seconds"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
