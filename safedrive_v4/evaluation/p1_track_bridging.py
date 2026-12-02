"""AI-core P1 (evaluation only, dev): causal track bridging by past-only prediction, V4-side on a COPY of the cached tracks.
Pre-registered in docs/AI_CORE_P1_P2C_P3_PREREGISTRATION.md (its SHA-256 is stored in the output).

    python -m safedrive_v4.evaluation.p1_track_bridging --tag p1_track_bridging [--workers 10]

Bridging (decided causally, never with future information): a track absent at step s that has >= 3 observed steps, whose last
observed box does not touch the image border, and that has been bridged < N consecutive steps gets a predicted box: linear
least-squares extrapolation of cx, cy, log w, log h over its <= 5 most recent OBSERVED steps; conf = last observed conf. No
bridge if the predicted box has IoU >= 0.5 with another observed track at that step ("blocked"). The unchanged default builder
receives predicted boxes like detections. N = 2 is the primary setting; N = 1 and 3 are sensitivity only.
Evaluation (future information allowed here only): each bridge episode is classified reconnected_correct (same id returns right
after the episode and the extrapolated box has IoU >= 0.5 with it) / reconnected_inconsistent (returns, IoU < 0.5) /
returns_later (returns within 30 steps but after the bridge window) / phantom (does not return within 30 steps and has no M3
fragment link). Injection test on the audit A2 sample (300 dev videos): delete L in {1, 2, 3} consecutive steps from
continuous untruncated runs (>= 15 steps; one deletion per 15-step block; rng 11) and measure recovery and relation effects.
P6 raw detections (72 dev videos) are used as a CONTROL only (not ground truth).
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

from safedrive_v4.evaluation.tracker_audit_m3 import (KIN, boot_diff, boot_ratio, border, fragment_links, iou,  # noqa: E402
                                                      split_tracks, truncated)

OUT_DIR = "experiments/v4/ai_core_benchmark"
PREREG = "docs/AI_CORE_P1_P2C_P3_PREREGISTRATION.md"
P6_DIR = "data/processed/v4_diag_p6/p6_detector_tracker_diag"
NS = (1, 2, 3)
RADIAL = ("APPROACHING", "MOVING_AWAY")
ONSET_RELS = ("APPROACHING", "MOVING_AWAY", "POTENTIAL_CONFLICT")
_OPENED: list = []


def _init(held):
    hs = set(held)

    def hook(ev, args):
        if ev == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
            n = os.fsdecode(os.fspath(args[0])).replace("\\", "/").rsplit("/", 1)[-1]
            if n.split(".")[0] in hs and n.endswith((".npz", ".mp4")):
                _OPENED.append(n)
    sys.addaudithook(hook)


# ------------------------------------------------------------------ causal bridging
def _predict(hist: list, s: int) -> np.ndarray:
    """hist: [(step, box)] of the <= 5 most recent OBSERVED steps; LSQ line of cx, cy, log w, log h evaluated at s."""
    st = np.array([h[0] for h in hist], float)
    b = np.array([h[1] for h in hist], float)
    feats = np.c_[(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, np.log(np.maximum(b[:, 2] - b[:, 0], 1e-4)),
                  np.log(np.maximum(b[:, 3] - b[:, 1], 1e-4))]
    if len(st) >= 2 and np.ptp(st) > 0:
        A = np.c_[st - st[-1], np.ones(len(st))]
        coef, *_ = np.linalg.lstsq(A, feats, rcond=None)
        p = coef[1] + coef[0] * (s - st[-1])
    else:
        p = feats[-1]
    w, h = np.exp(p[2]), np.exp(p[3])
    return np.array([p[0] - w / 2, p[1] - h / 2, p[0] + w / 2, p[1] + h / 2])


def bridge(tracks: np.ndarray, n_steps: int, N: int) -> tuple[np.ndarray, list[dict], int]:
    """Causal bridging on a copy. Returns (tracks + predicted rows, episodes, blocked attempts)."""
    obs = tracks[tracks[:, 1] >= 0]
    by_step = defaultdict(list)
    for r in obs:
        by_step[int(r[0])].append(r)
    hist: dict[int, list] = defaultdict(list)          # observed history per tid
    bridged: dict[int, int] = {}                        # consecutive bridged steps
    last_conf, last_cls = {}, {}
    added, episodes, cur, blocked = [], [], {}, 0
    for s in range(n_steps):
        present = {int(r[1]): r for r in by_step.get(s, [])}
        # bridge candidates: tracks continuous (observed or bridged) up to s-1, absent at s
        for tid, h in list(hist.items()):
            if tid in present:
                continue
            last_obs = h[-1][0]
            nb = bridged.get(tid, 0)
            if last_obs + nb != s - 1 or nb >= N or len(h) < 3 or border(h[-1][1]):
                if tid in cur and last_obs + nb != s - 1:
                    pass
                continue
            pred = _predict(h[-5:], s)
            if any(iou(pred, r[4:8]) >= 0.5 for r in present.values()):
                blocked += 1
                bridged[tid] = N                       # stop this episode
                continue
            added.append([s, tid, last_cls[tid], last_conf[tid], *pred])
            bridged[tid] = nb + 1
            ep = cur.get(tid)
            if ep is None:
                ep = {"tid": tid, "steps": [], "model": [(x[0], x[1].copy()) for x in h[-5:]]}
                cur[tid] = ep
                episodes.append(ep)
            ep["steps"].append(s)
        for tid, r in present.items():
            hist[tid].append((s, r[4:8].astype(float)))
            hist[tid] = hist[tid][-20:]
            last_conf[tid], last_cls[tid] = float(r[3]), float(r[2])
            bridged[tid] = 0
            cur.pop(tid, None)
        for tid in [t for t, e in cur.items() if e["steps"][-1] < s]:
            cur.pop(tid, None)
    out = np.vstack([tracks, np.array(added, float).reshape(-1, 8)]) if added else tracks.copy()
    return out.astype(np.float32), episodes, blocked


def classify(episodes: list[dict], T: dict, links: list[dict]) -> Counter:
    linked = {lk["a"] for lk in links}
    out = Counter()
    for ep in episodes:
        d = T.get(ep["tid"])
        end = ep["steps"][-1]
        nxt = d["steps"][d["steps"] > end] if d is not None else np.array([])
        if len(nxt) and nxt[0] == end + 1:
            i = int(np.where(d["steps"] == nxt[0])[0][0])
            ok = iou(_predict(ep["model"], int(nxt[0])), d["box"][i]) >= 0.5
            cat = "reconnected_correct" if ok else "reconnected_inconsistent"
        elif len(nxt) and nxt[0] - end <= 30:
            cat = "returns_later"
        elif ep["tid"] in linked:
            cat = "lost_new_id_fragment"
        else:
            cat = "phantom"
        ep["category"] = cat
        out[cat] += len(ep["steps"])
    return out


# ------------------------------------------------------------------ builder run with bookkeeping
def run_sg(f, tracks, cfg, pred_steps: set, phantom_steps: set, ref: dict) -> dict:
    from safedrive_v4.scene_graph.builder import build_video
    from safedrive_v4.scene_graph.schema import REGION_IDS
    c = cfg["scene_graph"]
    f2 = dataclasses.replace(f, tracks=tracks.astype(np.float32), derived={})
    on, last_off = {}, {}
    seg = flick = steps = by_pred = by_phantom = 0
    onsets = Counter()
    st_n = st_r = 0
    app_t = []
    edges_by_step = {}
    for snap in build_video(f2, cfg):
        s = snap.step
        keys = set()
        for e in snap.edges:
            if e.relation_type not in KIN:
                continue
            keys.add((e.source_node, e.target_node, e.relation_type))
        for k in keys:
            objs = [int(x.split(":")[1]) for x in k[:2] if x.startswith("obj:")]
            steps += 1
            if any((o, s) in pred_steps for o in objs):
                by_pred += 1
            if any((o, s) in phantom_steps for o in objs):
                by_phantom += 1
        edges_by_step[s] = keys
        if any(k[2] == "APPROACHING" for k in keys):
            app_t.append(float(snap.timestamp))
        for k in keys - set(on):
            if k in last_off and s - last_off[k] <= 3:
                flick += 1
            if k[2] in ONSET_RELS:
                onsets[k[2]] += 1
            on[k] = s
        for k in list(on):
            if k not in keys:
                on.pop(k)
                seg += 1
                last_off[k] = s
        radial_nodes = {k[0] for k in keys if k[2] in RADIAL}
        for n in snap.nodes.values():
            if n.object_id is None:
                continue
            if n.velocity_estimate is None or (n.confidence or 0) < c["min_conf"] or n.attrs["area"] < c["min_area"] \
                    or n.region not in REGION_IDS[:3]:
                continue
            r = ref.get((n.object_id, s))
            if r is not None and abs(r[0]) < 0.05:
                st_n += 1
                st_r += n.node_id in radial_nodes
    return {"segments": seg, "flicker": flick, "edge_steps": steps, "edge_steps_by_predicted": by_pred,
            "edge_steps_by_phantom": by_phantom, "onsets": dict(onsets), "static_ref_steps": st_n, "static_ref_radial": st_r,
            "app_times": app_t, "_edges": edges_by_step}


# ------------------------------------------------------------------ injection
def inject(tracks: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    """Delete L consecutive steps from continuous untruncated runs (one per full 15-step block). Returns (tracks, deletions)."""
    T = split_tracks(tracks)
    dels = []
    keep = np.ones(len(tracks), bool)
    row_of = {(int(r[1]), int(r[0])): i for i, r in enumerate(tracks) if r[1] >= 0}
    for tid, d in T.items():
        st = d["steps"]
        ok = np.array([not truncated(b) and not border(b) for b in d["box"]])
        i = 0
        while i < len(st):
            if not ok[i]:
                i += 1
                continue
            j = i + 1
            while j < len(st) and ok[j] and st[j] == st[j - 1] + 1:
                j += 1
            if j - i >= 15:
                for b0 in range(i, j - 14, 15):
                    L = int(rng.integers(1, 4))
                    start = b0 + int(rng.integers(5, 15 - L))
                    if start + L <= j - 1:
                        for q in range(start, start + L):
                            keep[row_of[(tid, int(st[q]))]] = False
                        dels.append((tid, int(st[start]), L))
            i = j
    return tracks[keep], dels


def obj_edges(keys: set, tid: int) -> set:
    node = f"obj:{tid}"
    return {(k[2], k[1] if k[0] == node else k[0]) for k in keys if node in k[:2]}


# ------------------------------------------------------------------ workers
def work(args) -> dict:
    vid, cache, label, tev, mode, p6 = args
    from safedrive_v4.config import load_config
    from safedrive_v4.evaluation.scene_graph_c2 import reference
    from src.preprocessing.feature_cache import load_features
    cfg = load_config()
    f = load_features(cache)
    n = len(f.times)
    T = split_tracks(f.tracks)
    links = fragment_links(T, n)
    ref = reference(f)
    out = {"vid": vid, "label": label, "tev": tev, "minutes": float(f.times[-1]) / 60.0, "mode": mode}
    if mode == "dev":
        base = run_sg(f, f.tracks, cfg, set(), set(), ref)
        base.pop("_edges")
        out["original"] = base
        raw = None
        if p6 and (ROOT / P6_DIR / f"{vid}.npz").exists():
            with np.load(ROOT / P6_DIR / f"{vid}.npz") as z:
                raw = z["raw_detections_conf010"]
        for N in NS:
            tb, eps, blocked = bridge(f.tracks, n, N)
            cats = classify(eps, T, links)
            pred = {(ep["tid"], s) for ep in eps for s in ep["steps"]}
            phantom = {(ep["tid"], s) for ep in eps if ep["category"] == "phantom" for s in ep["steps"]}
            r = run_sg(f, tb, cfg, pred, phantom, ref)
            r.pop("_edges")
            r.update(bridged_steps=len(pred), episodes=len(eps), blocked=blocked, step_categories=dict(cats))
            if raw is not None:
                sup = 0
                rs = defaultdict(list)
                for x in raw:
                    rs[int(x[0])].append(x[3:7])
                pbox = {(int(x[1]), int(x[0])): x[4:8] for x in tb[len(f.tracks):]}
                for (tid, s), b in pbox.items():
                    sup += any(iou(b, rb) >= 0.5 for rb in rs.get(s, []))
                r["p6_supported"] = sup
                r["p6_bridged"] = len(pbox)
            out[f"N{N}"] = r
    else:                                                      # injection
        rng = np.random.default_rng(11 + int(vid) if vid.isdigit() else 11)
        td, dels = inject(f.tracks, rng)
        orig = run_sg(f, f.tracks, cfg, set(), set(), ref)["_edges"]
        dele = run_sg(f, td, cfg, set(), set(), ref)["_edges"]
        Td = split_tracks(f.tracks)
        boxat = {(tid, int(s)): d["box"][i] for tid, d in Td.items() for i, s in enumerate(d["steps"])}
        res = {}
        for N in NS:
            tb, eps, _ = bridge(td, n, N)
            pbox = {(int(x[1]), int(x[0])): x[4:8] for x in tb[len(td):]}
            br = run_sg(f, tb, cfg, set(), set(), ref)["_edges"]
            rec = Counter()
            rel = Counter()
            for tid, s0, L in dels:
                for q in range(s0, s0 + L):
                    p = pbox.get((tid, q))
                    key = f"L{L}"
                    if p is None:
                        rec[key + ":not_recovered"] += 1
                    elif iou(p, boxat[(tid, q)]) >= 0.5:
                        rec[key + ":correct"] += 1
                    else:
                        rec[key + ":wrong"] += 1
                for q in range(s0, s0 + L + 4):
                    eo, ed, eb = (obj_edges(x.get(q, set()), tid) for x in (orig, dele, br))
                    rel["lost_by_deletion"] += len(eo - ed)
                    rel["recovered"] += len((eo & eb) - ed)
                    rel["wrong_added"] += len(eb - eo)
            res[f"N{N}"] = {"steps": dict(rec), "relations": dict(rel)}
        out["injection"] = res
        out["deletions"] = Counter(f"L{L}" for _, _, L in dels)
    out["heldout_opened"] = len(_OPENED)
    return out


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
    a2 = sorted(np.random.default_rng(3).choice(dev, 300, replace=False).tolist())      # audit A2 sample
    if a.limit:
        dev = dev[: a.limit]
        a2 = a2[: max(a.limit // 4, 2)]
    keep = set(dev) | set(a2)
    recs = {r.video_id: r for r in load_dataset(resolve(c["paths"]["annotations"]), resolve(c["paths"]["raw_dir"])) if r.video_id in keep}
    p6 = set()
    p6j = ROOT / OUT_DIR / "p6_detector_tracker_diag.json"
    if p6j.exists():
        p6 = {v for vs in json.loads(p6j.read_text(encoding="utf-8"))["strata"].values() for v in vs}

    def tev(r):
        x = r.time_of_event
        return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)
    jobs = [(v, str(cache_path(fdir, v)), int(recs[v].label), tev(recs[v]), "dev", v in p6) for v in dev] + \
           [(v, str(cache_path(fdir, v)), int(recs[v].label), tev(recs[v]), "inject", False) for v in a2]
    rows = []
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(sorted(held),)) as ex:
        for i, r in enumerate(ex.map(work, jobs, chunksize=4)):
            rows.append(r)
            if i % 200 == 0:
                print(f"{i}/{len(jobs)} {time.perf_counter() - t0:.0f}s", flush=True)
    D = [r for r in rows if r["mode"] == "dev"]
    I = [r for r in rows if r["mode"] == "inject"]
    mins = np.array([r["minutes"] for r in D])
    neg = np.array([r["label"] == 0 for r in D])
    res = {"injection": {}, "dev": {}}
    # injection
    for N in NS:
        st = Counter()
        rl = Counter()
        for r in I:
            st.update(r["injection"][f"N{N}"]["steps"])
            rl.update(r["injection"][f"N{N}"]["relations"])
        byL = {}
        for L in (1, 2, 3):
            tot = sum(v for k, v in st.items() if k.startswith(f"L{L}:"))
            byL[f"L{L}"] = {k.split(":")[1]: v / tot for k, v in st.items() if k.startswith(f"L{L}:")} | {"deleted_steps": tot}
        le2 = {k: sum(v for kk, v in st.items() if kk.split(":")[0] in ("L1", "L2") and kk.endswith(":" + k))
               for k in ("correct", "wrong", "not_recovered")}
        tot2 = sum(le2.values())
        cv = np.array([sum(v for k, v in r["injection"][f"N{N}"]["steps"].items() if k.split(":")[0] in ("L1", "L2") and k.endswith(":correct")) for r in I], float)
        wv = np.array([sum(v for k, v in r["injection"][f"N{N}"]["steps"].items() if k.split(":")[0] in ("L1", "L2") and k.endswith(":wrong")) for r in I], float)
        dv = np.array([sum(v for k, v in r["injection"][f"N{N}"]["steps"].items() if k.split(":")[0] in ("L1", "L2")) for r in I], float)
        res["injection"][f"N{N}"] = {"by_L": byL, "L_le_2": {"correct": boot_ratio(cv, dv), "wrong": boot_ratio(wv, dv),
                                                             "not_recovered_share": le2["not_recovered"] / max(tot2, 1)},
                                     "relations": dict(rl),
                                     "wrong_over_recovered": rl["wrong_added"] / max(rl["recovered"], 1),
                                     "recovered_over_lost": rl["recovered"] / max(rl["lost_by_deletion"], 1)}
    res["injection"]["videos"] = len(I)
    res["injection"]["deletions"] = dict(sum((Counter(r["deletions"]) for r in I), Counter()))
    # dev
    o = [r["original"] for r in D]
    pos = [i for i, r in enumerate(D) if r["label"] == 1 and r["tev"] is not None]

    def early(rs):
        ev, on = [], {}
        for i in pos:
            te = D[i]["tev"]
            w = [t for t in rs[i]["app_times"] if te - 5.0 <= t < te]
            ev.append(bool(w))
            if w:
                on[i] = min(w)
        return np.array(ev, float), on
    e0, on0 = early(o)
    res["dev"]["original"] = {"flicker_share": boot_ratio([x["flicker"] for x in o], [x["segments"] for x in o]),
                              "static_ref_radial_share": boot_ratio([x["static_ref_radial"] for x in o], [x["static_ref_steps"] for x in o]),
                              "negative_onsets_per_min": boot_ratio([sum(x["onsets"].values()) for x in o], mins * neg),
                              "early_approaching_share": float(e0.mean()) if len(e0) else None}
    for N in NS:
        b = [r[f"N{N}"] for r in D]
        e1, on1 = early(b)
        both = sorted(set(on0) & set(on1))
        cats = sum((Counter(x["step_categories"]) for x in b), Counter())
        tb = sum(cats.values())
        n0 = sum(sum(x["onsets"].values()) for x, ng in zip(o, neg) if ng)
        n1 = sum(sum(x["onsets"].values()) for x, ng in zip(b, neg) if ng)
        sup = sum(x.get("p6_supported", 0) for x in b)
        pb = sum(x.get("p6_bridged", 0) for x in b)
        res["dev"][f"N{N}"] = {
            "bridged_steps_per_min": boot_ratio([x["bridged_steps"] for x in b], mins),
            "blocked_attempts": int(sum(x["blocked"] for x in b)),
            "bridged_step_category_share": {k: v / max(tb, 1) for k, v in cats.items()},
            "flicker_share": boot_ratio([x["flicker"] for x in b], [x["segments"] for x in b]),
            "flicker_diff_vs_original": boot_diff([x["flicker"] for x in b], [x["segments"] for x in b],
                                                  [x["flicker"] for x in o], [x["segments"] for x in o]),
            "edge_steps_by_predicted_share": boot_ratio([x["edge_steps_by_predicted"] for x in b], [x["edge_steps"] for x in b]),
            "edge_steps_by_phantom_share": boot_ratio([x["edge_steps_by_phantom"] for x in b], [x["edge_steps"] for x in b]),
            "static_ref_radial_diff": boot_diff([x["static_ref_radial"] for x in b], [x["static_ref_steps"] for x in b],
                                                [x["static_ref_radial"] for x in o], [x["static_ref_steps"] for x in o]),
            "negative_onsets_relative_change": (n1 / n0 - 1.0) if n0 > 0 else None,
            "early_approaching_share": float(e1.mean()) if len(e1) else None,
            "early_share_diff": float(e1.mean() - e0.mean()) if len(e1) else None,
            "early_onset_change_median_s": float(np.median([on1[i] - on0[i] for i in both])) if both else None,
            "p6_control": {"bridged_steps_in_p6_videos": pb, "supported_by_raw_detection_share": sup / pb if pb else None,
                           "note": "P6 raw detections (conf >= 0.10, IoU >= 0.5) are a control, not ground truth"}}
    inj, dv2 = res["injection"]["N2"], res["dev"]["N2"]
    crit = {"P1-a_injection_correct_ge_0.80": inj["L_le_2"]["correct"]["estimate"] >= 0.80,
            "P1-b_injection_wrong_le_0.10": inj["L_le_2"]["wrong"]["estimate"] <= 0.10,
            "P1-c_wrong_over_recovered_le_0.10_and_recovered_ge_0.5_of_lost": inj["wrong_over_recovered"] <= 0.10 and inj["recovered_over_lost"] >= 0.5,
            "P1-d_flicker_diff_le_-2pp_ci_upper_lt_0": dv2["flicker_diff_vs_original"]["estimate"] <= -0.02 and dv2["flicker_diff_vs_original"]["ci95"][1] < 0,
            "P1-e_predicted_only_edge_steps_le_5pct": dv2["edge_steps_by_predicted_share"]["estimate"] <= 0.05,
            "P1-f_phantom_edge_steps_le_2pct": dv2["edge_steps_by_phantom_share"]["estimate"] <= 0.02,
            "P1-g_static_ref_radial_ci_upper_le_+0.5pp": dv2["static_ref_radial_diff"]["ci95"][1] <= 0.005,
            "P1-h_negative_onsets_not_up_5pct": dv2["negative_onsets_relative_change"] is not None and dv2["negative_onsets_relative_change"] <= 0.05,
            "P1-i_early_share_ge_-1pp_and_onset_change_le_0": (dv2["early_share_diff"] is not None and dv2["early_share_diff"] >= -0.01
                                                               and (dv2["early_onset_change_median_s"] or 0.0) <= 0.0)}
    res["criteria_N2"] = crit
    res["verdict_N2"] = "PASS" if all(crit.values()) else "FAIL"
    resj = {"tag": a.tag, "created": datetime.now().isoformat(timespec="seconds"), "definitions": __doc__,
            "preregistration": {"file": PREREG, "sha256": hashlib.sha256((ROOT / PREREG).read_bytes()).hexdigest()},
            "data": {"dev_videos": len(D), "negative_videos": int(neg.sum()), "positive_with_event": len(pos),
                     "injection_videos": len(I), "p6_videos_used_as_control": len(p6 & set(dev))},
            "results": res,
            "provenance": {"code_sha256": {p: RB._sha_file(ROOT / p) for p in (
                "safedrive_v4/evaluation/p1_track_bridging.py", "safedrive_v4/evaluation/tracker_audit_m3.py",
                "safedrive_v4/scene_graph/builder.py", "safedrive_v4/configs/v4_default.json", "data/processed/splits_full.json")},
                "videos_digest": RB._sha(dev), "python": sys.version.split()[0]},
            "heldout_files_opened": len(RB._heldout_opened) + sum(r["heldout_opened"] for r in rows)}
    resj["seconds"] = round(time.perf_counter() - t0, 1)
    out.write_text(json.dumps(resj, indent=1, default=float), encoding="utf-8")
    print(json.dumps({"out": str(out), "verdict_N2": res["verdict_N2"], "criteria": crit, "heldout": resj["heldout_files_opened"],
                      "seconds": resj["seconds"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
