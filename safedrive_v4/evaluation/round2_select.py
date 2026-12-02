"""Round 2 (pre-registered): per-video statistics for every configuration, injection, and the DEV80-only selection rules.

    python -m safedrive_v4.evaluation.round2_select --tag round2_dev80 [--workers 10]

Uses ONLY the DEV80 videos of experiments/v4/ai_core_benchmark/round2_split.json (the lockbox is never opened here).
Writes the per-video statistics, the cross-fit selections (§2.7), the final DEV80 selections and BF thresholds, and
round2_frozen_config.json (never overwritten). The lockbox is scored by round2_score_lb.py, which contains no selection code.
"""
from __future__ import annotations

import argparse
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

from safedrive_v4.evaluation import round2_core as R  # noqa: E402

OUT_DIR = ROOT / "experiments/v4/ai_core_benchmark"
PREREG = ROOT / "docs/AI_CORE_ROUND2_PREREGISTRATION.md"
SPLIT = OUT_DIR / "round2_split.json"
_OPENED: list = []


def _init(held):
    hs = set(held)

    def hook(ev, args):
        if ev == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
            n = os.fsdecode(os.fspath(args[0])).replace("\\", "/").rsplit("/", 1)[-1]
            if n.split(".")[0] in hs and n.endswith((".npz", ".mp4")):
                _OPENED.append(n)
    sys.addaudithook(hook)


# ------------------------------------------------------------------ injection (§4.3)
def make_manifest(vid: str, T: dict, a0_rel_steps: dict) -> list[dict]:
    """Deterministic injection list for one video; relation-bearing stratum (a displayed A0 relation of the track at the
    injection step). a0_rel_steps: {tid: set(steps with >= 1 displayed A relation)}."""
    out = []
    try:
        base = int(vid)
    except ValueError:
        base = int(hashlib.sha256(vid.encode()).hexdigest()[:8], 16)
    max_id = max(T) if T else 0
    pos = {tid: {int(s): i for i, s in enumerate(d["steps"])} for tid, d in T.items()}

    def runs(d):
        ok = [not R.truncated(b) and not (b[0] < 0.02 or b[2] > 0.98 or b[3] > 0.98) for b in d["box"]]
        st = d["steps"]
        i = 0
        while i < len(st):
            if not ok[i]:
                i += 1
                continue
            j = i + 1
            while j < len(st) and ok[j] and st[j] == st[j - 1] + 1:
                j += 1
            if j - i >= 15:
                yield int(st[i]), int(st[j - 1])
            i = j
    for typ, off in (("T1", 0), ("T2", 100000), ("T3", 200000)):
        rng = np.random.default_rng(11 + base + off)
        n_video, counter, taken = 0, 0, []
        for tid in sorted(T):
            n_track = 0
            for a, b in runs(T[tid]):
                if n_video >= 20 or n_track >= 3:
                    break
                if typ == "T1":
                    for b0 in range(a, b - 13, 15):
                        if b0 + 14 > b or n_video >= 20 or n_track >= 3:
                            break
                        L = int(rng.integers(1, 4))
                        start = b0 + int(rng.integers(5, 15 - L))
                        if start not in a0_rel_steps.get(tid, set()) or any(abs(start - t) < 15 for t, tt in taken if tt == tid):
                            continue
                        out.append({"type": "T1", "tid": tid, "start": start, "L": L})
                        taken.append((start, tid))
                        n_video += 1
                        n_track += 1
                else:
                    if b - a + 1 < 20:
                        continue
                    u = a + int(rng.integers(8, (b - a + 1) - 8 + 1))
                    if u not in a0_rel_steps.get(tid, set()):
                        continue
                    ent = {"type": typ, "tid": tid, "u": u, "new_id": max_id + 1000 + counter}
                    if typ == "T3":
                        if not all((tid, x) in {(tid, s) for s in pos[tid]} for x in (u, u + 1, u + 2)):
                            continue
                        ba = T[tid]["box"][pos[tid][u]]
                        best = None
                        for c2, d2 in T.items():
                            if c2 == tid or u not in pos[c2]:
                                continue
                            bc = d2["box"][pos[c2][u]]
                            sa = np.sqrt(R.barea(ba))
                            dc = np.hypot((ba[0] + ba[2]) / 2 - (bc[0] + bc[2]) / 2, (ba[1] + ba[3]) / 2 - (bc[1] + bc[3]) / 2)
                            ov = R.iou(ba, bc)
                            if 0.1 < ov < 0.5 or dc <= 1.0 * sa:
                                if best is None or ov > best[0] or (ov == best[0] and c2 < best[1]):
                                    best = (ov, c2)
                        if best is None:
                            continue
                        ent.update(C=best[1], saved_boxes={str(u): T[tid]["box"][pos[tid][u]].tolist(),
                                                           str(u + 1): T[tid]["box"][pos[tid][u + 1]].tolist()},
                                   no_competitor_at_relink=(u + 2) not in pos[best[1]])
                    out.append(ent)
                    counter += 1
                    n_video += 1
                    n_track += 1
    return out


def apply_injection(tracks: np.ndarray, ent: dict) -> np.ndarray:
    a = tracks.copy()
    tid = ent["tid"]
    if ent["type"] == "T1":
        keep = ~((a[:, 1] == tid) & (a[:, 0] >= ent["start"]) & (a[:, 0] < ent["start"] + ent["L"]))
        return a[keep]
    if ent["type"] == "T2":
        m = (a[:, 1] == tid) & (a[:, 0] >= ent["u"])
        a[m, 1] = ent["new_id"]
        return a
    keep = ~((a[:, 1] == tid) & (a[:, 0] >= ent["u"]) & (a[:, 0] <= ent["u"] + 1))
    a = a[keep]
    m = (a[:, 1] == tid) & (a[:, 0] >= ent["u"] + 2)
    a[m, 1] = ent["new_id"]
    return a


def rel_steps_of(disp: dict, tid: int, lo: int, hi: int) -> set:
    node = f"obj:{tid}"
    out = set()
    for rel, st in disp.items():
        for s, ch in st:
            if lo <= s <= hi and node in ch[1:]:
                out.add((rel, s, tuple(x for x in ch[1:] if x != node)))
    return out


# ------------------------------------------------------------------ per-video computation (shared with the LB scorer)
def compute_video(feat, label: int, tev, cfg, b_ids=None, a_ids=None, bf=True, inject=True, f0=True) -> dict:
    T = R.split_tracks(feat.tracks)
    boxes = {(tid, int(s)): d["box"][i] for tid, d in T.items() for i, s in enumerate(d["steps"])}
    R._BS_CACHE.clear()
    ext = R.extract(feat, cfg)
    nodes, n_steps = ext["nodes"], ext["n_steps"]
    raw = R.raw_signals(T)
    ref = R.references(T)
    lab = R.labels(nodes, ref)
    eps = R.episodes(lab)
    minutes = float(feat.times[-1]) / 60.0
    neg = label == 0
    out = {"minutes": minutes, "neg": neg, "has_event": tev is not None, "B": {}, "BF": {}, "A": {}, "cost": {}}
    # replication check (builder signals): must equal builder edges
    vb = R.b_valid_fast(R.threshold_conditions(nodes, raw, builder=True), nodes)
    rep = {}
    for r in R.B_RELS:
        bset = {(int(src.split(":")[1]), s) for s, src, dst in ext["edges"].get(r, set())}
        rep[r] = len(bset ^ vb[r])
    for cb in R.b_configs():
        if b_ids is not None and cb["id"] not in b_ids:
            continue
        tim = []
        cond = R.threshold_conditions(nodes, raw) if cb["m"] == "B0" else R.b_conditions(cb, T, nodes, raw, tim)
        val = R.b_valid_fast(cond, nodes)
        out["B"][cb["id"]] = R.b_video_stats(val, lab, eps, boxes, feat.times, neg, tev, minutes)
        if cb["m"] != "B0":
            out["cost"][cb["id"]] = R.cost_hist(tim).tolist() if tim else None
    if bf:
        for t in R.T_GRID:
            val = R.b_valid_fast(R.threshold_conditions(nodes, raw, t=t), nodes)
            st = R.b_video_stats(val, lab, eps, boxes, feat.times, neg, tev, minutes)
            out["BF"][f"t{t}"] = {r: st[r] for r in ("APPROACHING", "MOVING_AWAY")}
        for tau in R.TAU_GRID:
            val = R.b_valid_fast(R.threshold_conditions(nodes, raw, tau=tau), nodes)
            st = R.b_video_stats(val, lab, eps, boxes, feat.times, neg, tev, minutes)
            out["BF"][f"tau{tau}"] = {"POTENTIAL_CONFLICT": st["POTENTIAL_CONFLICT"]}
    # A
    cands = R.a_candidates(ext, cfg)
    a_res = {}
    for ca in R.a_configs():
        if a_ids is not None and ca["id"] not in a_ids:
            continue
        tim = []
        res = R.run_a(ca["m"], ca.get("N", 0), cands, ext, T, n_steps, tim)
        a_res[ca["id"]] = res
        st = {}
        for r in R.A_RELS:
            nends, fl, idev, nons, _ = R.a_flicker(res["disp"][r], boxes)
            st[r] = {"ends": nends, "flicker": fl, "id_events": idev, "onsets": nons, "disp_steps": len(res["disp"][r]),
                     "type3": res["type3"][r], "wait_signal": res["wait_signal_steps"][r], "held_returned": res["held_returned"][r],
                     "end_delays": res["end_delay_visible_minus_logical"][r]}
        st["created_unobserved"] = res["created_unobserved"]
        if ca["m"] == "A0":
            rep.update({f"A0:{r}": len({(s, (r, src, dst)) for s, src, dst in ext["edges"].get(r, set())} ^ res["disp"][r])
                        for r in R.A_RELS})
        else:
            out["cost"][ca["id"]] = R.cost_hist(tim).tolist() if tim else None
        out["A"][ca["id"]] = st
    out["replication_symmetric_diff"] = rep
    # injection (relation-bearing stratum)
    if inject and "A0" in a_res:
        rel_steps = defaultdict(set)
        for r in R.A_RELS:
            for s, ch in a_res["A0"]["disp"][r]:
                for o in R.key_objs(ch):
                    rel_steps[o].add(s)
        man = make_manifest(getattr(feat, "video_id", "0"), T, rel_steps)
        out["manifest_sha256"] = hashlib.sha256(json.dumps(man, sort_keys=True, default=str).encode()).hexdigest()
        inj = defaultdict(lambda: defaultdict(Counter))
        for ent in man:
            tr2 = apply_injection(feat.tracks, ent)
            T2 = R.split_tracks(tr2)
            ext2 = R.extract(feat, cfg, tracks=tr2)
            c2 = R.a_candidates(ext2, cfg)
            for ca in R.a_configs():
                if a_ids is not None and ca["id"] not in a_ids:
                    continue
                res2 = R.run_a(ca["m"], ca.get("N", 0), c2, ext2, T2, ext2["n_steps"])
                cnt = inj[ca["id"]][ent["type"]]
                if ent["type"] == "T1":
                    lo, hi = ent["start"], ent["start"] + ent["L"] + 3
                    O = rel_steps_of(a_res["A0"]["disp"], ent["tid"], lo, hi)
                    M = rel_steps_of(res2["disp"], ent["tid"], lo, hi)
                    cnt["n"] += 1
                    for r in R.A_RELS:
                        Or, Mr = {x for x in O if x[0] == r}, {x for x in M if x[0] == r}
                        cnt[f"{r}|disp"] += len(Mr)
                        cnt[f"{r}|inter"] += len(Mr & Or)
                        if ent["L"] <= ca.get("N", 0):
                            cnt[f"{r}|orig_LleN"] += len(Or)
                            cnt[f"{r}|inter_LleN"] += len(Mr & Or)
                else:
                    tid, u, new = ent["tid"], ent["u"], ent["new_id"]
                    N = ca.get("N", 0)
                    trs = [t for t in res2["transfers"] if t[1] == tid and t[3] >= u]
                    if any(t[2] != new for t in trs):
                        outc = "wrong_identity_association"
                    elif any(t[2] == new for t in trs):
                        outc = "correct_identity_recovery"
                    else:
                        late = [s for r in R.A_RELS for s, ch in res2["disp"][r] if f"obj:{tid}" in ch[1:] and s >= u + max(N, 0)]
                        outc = "unclassified" if late else "safe_abstention"
                    cnt["n"] += 1
                    cnt[outc] += 1
                    if ent["type"] == "T3":
                        if not ent.get("no_competitor_at_relink"):
                            cnt["n_with_competitor"] += 1
                            cnt["wrong_with_competitor"] += outc == "wrong_identity_association"
        out["injection"] = {k: {t: dict(v) for t, v in d.items()} for k, d in inj.items()}
        out["n_injections"] = dict(Counter(e["type"] for e in man))
    if f0:
        out["F0"] = R.f0_stats(ext, T)
        refl = R.reference_lead(ext, T)
        out["F"] = {}
        for cf in R.f_configs():
            tim = []
            fr = R.run_f(cf, ext, cfg, tim)
            if cf["m"] == "F0":
                bset = {(s, ("FOLLOWING", src, dst)) for s, src, dst in ext["edges"].get("FOLLOWING", set())}
                out["replication_symmetric_diff"]["F0:FOLLOWING"] = len(bset ^ fr["disp"])
            else:
                out["cost"][cf["id"]] = R.cost_hist(tim).tolist() if tim else None
            out["F"][cf["id"]] = R.f_metrics(fr, refl, boxes)
    return out


# ------------------------------------------------------------------ aggregation over a set of videos
def agg_b(V: list[dict], cid: str, rel: str, src: str = "B") -> dict:
    rows = [v[src][cid][rel] for v in V if cid in v[src]]
    s = lambda k: sum(r[k] for r in rows)  # noqa: E731
    negm = sum(v["minutes"] for v in V if v["neg"])
    on_neg = sum(v[src][cid][rel]["onsets"] for v in V if v["neg"] and cid in v[src])
    con_neg = sum(v[src][cid][rel]["contrary_onsets"] for v in V if v["neg"] and cid in v[src])
    return {"flicker": (s("flicker") + s("id_events")) / max(s("ends"), 1), "fp": s("fp") / max(s("neg"), 1),
            "recall": s("tp") / max(s("pos"), 1), "precision": s("tp") / max(s("tp") + s("fp"), 1),
            "neg_onsets_per_min": on_neg / max(negm, 1e-9), "neg_contrary_per_min": con_neg / max(negm, 1e-9),
            "ends": s("ends")}


def latency_shift(V: list[dict], cid: str, rel: str, src: str = "B", base: str = "B0") -> dict:
    on_c, on_b, off_c, off_b = [], [], [], []
    for i, v in enumerate(V):
        a, b = v[src][cid][rel], v["B"][base][rel]
        for k in set(a["lat_on"]) & set(b["lat_on"]):
            on_c.append(a["lat_on"][k])
            on_b.append(b["lat_on"][k])
        for k in set(a["lat_off"]) & set(b["lat_off"]):
            off_c.append(a["lat_off"][k])
            off_b.append(b["lat_off"][k])
    if not on_c:
        return {"n": 0, "median_on_increase": None, "p90_on_increase": None, "median_off_increase": None}
    return {"n": len(on_c), "median_on_increase": float(np.median(on_c) - np.median(on_b)),
            "p90_on_increase": float(np.percentile(on_c, 90) - np.percentile(on_b, 90)),
            "median_off_increase": float(np.median(off_c) - np.median(off_b)) if off_c else None}


def cost_mean_p95(V: list[dict], cid: str) -> tuple[float, float]:
    hs = [np.array(v["cost"][cid]) for v in V if v["cost"].get(cid) is not None]
    if not hs:
        return 0.0, 0.0
    h = np.sum(hs, axis=0)
    mids = (R.COST_BINS[:-1] + R.COST_BINS[1:]) / 2
    n = h.sum()
    mean = float((h * mids).sum() / max(n, 1))
    c = np.cumsum(h)
    p95 = float(mids[np.searchsorted(c, 0.95 * n)]) if n else 0.0
    return mean, p95


B_ORDER = {"B1": 1, "B2": 2, "B3": 3, "B4": 4, "B5": 5}


def select_b(V: list[dict], rel: str) -> dict:
    base = agg_b(V, "B0", rel)
    feas = []
    for idx, cb in enumerate(R.b_configs()):
        if cb["m"] == "B0":
            continue
        a = agg_b(V, cb["id"], rel)
        lat = latency_shift(V, cb["id"], rel)
        ok = (a["fp"] <= base["fp"] and a["recall"] >= base["recall"] - 0.02
              and lat["median_on_increase"] is not None and lat["median_on_increase"] <= 0.2 + 1e-9)
        if ok:
            feas.append((a["flicker"], B_ORDER[cb["m"]], idx, cb["id"]))      # deterministic tie-break (no timing)
    if not feas:
        return {"config": None, "status": "REJECTED: no feasible configuration", "baseline": base}
    feas.sort()
    return {"config": feas[0][3], "status": "selected", "baseline": base, "n_feasible": len(feas),
            "selected_metrics": agg_b(V, feas[0][3], rel)}


def select_bf(V: list[dict], rel: str, fp_sel: float) -> dict:
    grid = [f"t{t}" for t in R.T_GRID] if rel != "POTENTIAL_CONFLICT" else [f"tau{t}" for t in R.TAU_GRID]
    for g in grid:
        if agg_b(V, g, rel, src="BF")["fp"] <= fp_sel + 1e-12:
            return {"bf": g, "out_of_grid": False}
    return {"bf": None, "out_of_grid": True}


def agg_a(V: list[dict], cid: str, rel: str) -> dict:
    rows = [v["A"][cid][rel] for v in V]
    s = lambda k: sum(r[k] for r in rows)  # noqa: E731
    negm = sum(v["minutes"] for v in V if v["neg"])
    on_neg = sum(v["A"][cid][rel]["onsets"] for v in V if v["neg"])
    inj = Counter()
    for v in V:
        for t, d in v.get("injection", {}).get(cid, {}).items():
            for k, x in d.items():
                inj[f"{t}:{k}"] += x
    # zero denominators are "not evaluable" (None), never 0 or 1 (§2.8)
    t1p = inj[f"T1:{rel}|inter"] / inj[f"T1:{rel}|disp"] if inj[f"T1:{rel}|disp"] else None
    t1r = inj[f"T1:{rel}|inter_LleN"] / inj[f"T1:{rel}|orig_LleN"] if inj[f"T1:{rel}|orig_LleN"] else None
    wrong = inj["T3:wrong_with_competitor"] / inj["T3:n_with_competitor"] if inj["T3:n_with_competitor"] else None
    nid = inj["T2:n"] + inj["T3:n"]
    safe = ((inj["T2:correct_identity_recovery"] + inj["T3:correct_identity_recovery"] + inj["T2:safe_abstention"]
             + inj["T3:safe_abstention"]) / nid) if nid else None
    return {"flicker": (s("flicker") + s("id_events")) / max(s("ends"), 1), "type3_share": s("type3") / max(s("disp_steps"), 1),
            "neg_onsets_per_min": on_neg / max(negm, 1e-9), "t1_precision": t1p, "t1_recall": t1r,
            "t3_wrong_rate": wrong, "identity_safe_rate": safe, "ends": s("ends"),
            "created_unobserved": sum(v["A"][cid]["created_unobserved"] for v in V), "inj": dict(inj)}


A_ORDER = {"A2": 0, "A2b": 1, "A1": 2}


def select_a(V: list[dict], rel: str) -> dict:
    base = agg_a(V, "A0", rel)
    feas = []
    for ca in R.a_configs():
        if ca["m"] == "A0" or (ca["m"] == "A2b" and rel == "INTERACTING_WITH"):
            continue
        a = agg_a(V, ca["id"], rel)
        ok = (a["t1_precision"] is not None and a["t1_precision"] >= 0.95
              and a["t3_wrong_rate"] is not None and a["t3_wrong_rate"] <= 0.02 and a["type3_share"] <= 0.01
              and a["neg_onsets_per_min"] <= base["neg_onsets_per_min"] + 1e-12)
        if ok:
            feas.append((a["flicker"], A_ORDER[ca["m"]], ca["N"], ca["id"]))      # deterministic tie-break (no timing)
    if not feas:
        return {"config": None, "status": "REJECTED: no feasible configuration", "baseline": base}
    feas.sort()
    return {"config": feas[0][3], "status": "selected", "baseline": base, "n_feasible": len(feas),
            "selected_metrics": agg_a(V, feas[0][3], rel)}


def method_of(cid):
    return None if cid is None else cid.split("_")[0]


BOUNDARY = {"B1": lambda c: ("_a0.3" in c) or ("_a0.7" in c), "B4": lambda c: c.endswith("_q0.25") or c.endswith("_q4.0"),
            "F1": lambda c: ("_d0.01_" in c) or ("_d0.04_" in c)}


def stability(final_cid, fold_cids) -> dict:
    m_star = method_of(final_cid)
    diff = sum(1 for c in fold_cids if method_of(c) != m_star)
    bnd = sum(1 for c in fold_cids if c is not None and BOUNDARY.get(method_of(c), lambda x: False)(c))
    unstable = diff >= 3 or bnd >= 3
    return {"fold_selections": fold_cids, "folds_with_other_method": diff, "folds_at_boundary": bnd,
            "final_at_boundary": bool(final_cid and BOUNDARY.get(method_of(final_cid), lambda x: False)(final_cid)),
            "verdict": "không kết luận được (unstable)" if unstable else "stable"}


def f0_summary(V: list[dict]) -> dict:
    ch = [c for v in V for c in v["F0"]["changes"]]
    n = len(ch)
    sup = sum(1 for c in ch if c["y2_diff"] is not None and c["y2_diff"] < 0.02 and c["old_in_corridor"])
    return {"lead_changes": n, "share_y2diff_lt_0.02_and_old_in_corridor": sup / max(n, 1),
            "share_old_absent": sum(c["old_absent"] for c in ch) / max(n, 1),
            "share_y2diff_lt_0.02": sum(1 for c in ch if c["y2_diff"] is not None and c["y2_diff"] < 0.02) / max(n, 1),
            "new_lead_len_median_steps": float(np.median([c["new_len"] for c in ch])) if ch else None,
            "H_F_supported": sup / max(n, 1) >= 0.5}


def agg_f(V: list[dict], cid: str) -> dict:
    rows = [v["F"][cid] for v in V]
    s = lambda k: sum(r[k] for r in rows)  # noqa: E731
    d = [x for r in rows for x in r["delays"]]
    negm = sum(v["minutes"] for v in V if v["neg"])
    return {"flicker": (s("flicker") + s("id_events")) / max(s("ends"), 1), "agreement": s("agree") / max(s("steps"), 1),
            "median_switch_delay": float(np.median(d)) if d else None, "ends": s("ends"),
            "neg_onsets_per_min": sum(v["F"][cid]["onsets"] for v in V if v["neg"]) / max(negm, 1e-9)}


def select_f(V: list[dict]) -> dict:
    base = agg_f(V, "F0")
    feas = []
    for cf in R.f_configs():
        if cf["m"] == "F0":
            continue
        a = agg_f(V, cf["id"])
        if a["agreement"] >= base["agreement"] and a["median_switch_delay"] is not None and a["median_switch_delay"] <= 0.3 + 1e-9:
            feas.append((a["flicker"], cf["delta"], cf["mm"], cf["id"]))
    if not feas:
        return {"config": None, "status": "REJECTED: no feasible configuration", "baseline": base}
    feas.sort()
    return {"config": feas[0][3], "status": "selected", "baseline": base, "selected_metrics": agg_f(V, feas[0][3])}


def run_selection(V: list[dict], folds: list[int]) -> dict:
    res = {"B": {}, "A": {}}
    for rel in R.B_RELS:
        fin = select_b(V, rel)
        bf = select_bf(V, rel, fin["selected_metrics"]["fp"]) if fin["config"] else {"bf": None, "out_of_grid": None}
        fold_c = []
        for k in range(4):
            sub = [v for v, f in zip(V, folds) if f != k]
            fold_c.append(select_b(sub, rel)["config"])
        res["B"][rel] = {**fin, "BF": bf, "stability": stability(fin["config"], fold_c)}
    for rel in R.A_RELS:
        fin = select_a(V, rel)
        fold_c = []
        for k in range(4):
            sub = [v for v, f in zip(V, folds) if f != k]
            fold_c.append(select_a(sub, rel)["config"])
        res["A"][rel] = {**fin, "stability": stability(fin["config"], fold_c)}
    res["F0"] = f0_summary(V)
    if res["F0"]["H_F_supported"]:
        fin = select_f(V)
        fold_c = [select_f([v for v, f in zip(V, folds) if f != k])["config"] for k in range(4)]
        res["F1"] = {**fin, "stability": stability(fin["config"], fold_c)}
    else:
        res["F1"] = {"config": None, "status": "not run: H-F not supported on DEV80 (§5)"}
    return res


# ------------------------------------------------------------------ DEV80 runner
def work(args):
    vid, cache, label, tev = args
    from safedrive_v4.config import load_config
    from src.preprocessing.feature_cache import load_features
    f = load_features(cache)
    out = compute_video(f, label, tev, load_config())
    out["vid"] = vid
    out["heldout_opened"] = len(_OPENED)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--freeze", action="store_true", help="also write round2_frozen_config.json")
    a = ap.parse_args(argv)
    from safedrive_v4.evaluation import regression_benchmark as RB
    from src.data.dataset_loader import load_dataset
    from src.preprocessing.feature_cache import cache_path
    from src.utils.config import load_config, resolve
    t0 = time.perf_counter()
    lock = json.loads((OUT_DIR / "round2_prereg_lock.json").read_text(encoding="utf-8"))
    if hashlib.sha256(PREREG.read_bytes()).hexdigest() != lock["prereg_sha256"]:
        raise SystemExit("pre-registration hash differs from the lock: refusing to run")
    sp = json.loads((ROOT / "data/processed/splits_full.json").read_text(encoding="utf-8"))
    held = set(sp["test"]) | set(sp.get("test_ext", []))
    RB._install_heldout_audit(held)
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    lb = set(split["lockbox"])
    dev80 = split["dev80"]
    fold_of = {v: int(k) for k, vs in split["dev80_folds"].items() for v in vs}
    assert not (set(dev80) & lb) and not (set(dev80) & held)
    if a.limit:
        dev80 = dev80[: a.limit]
    out = OUT_DIR / f"{a.tag}.json"
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    c = load_config()
    fdir = resolve(c["paths"]["features_dir"])
    keep = set(dev80)
    recs = {r.video_id: r for r in load_dataset(resolve(c["paths"]["annotations"]), resolve(c["paths"]["raw_dir"])) if r.video_id in keep}

    def tev(r):
        x = r.time_of_event
        return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)
    jobs = [(v, str(cache_path(fdir, v)), int(recs[v].label), tev(recs[v])) for v in dev80]
    V = []
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(sorted(held | lb),)) as ex:
        for i, r in enumerate(ex.map(work, jobs, chunksize=2)):
            V.append(r)
            if i % 100 == 0:
                print(f"{i}/{len(jobs)} {time.perf_counter() - t0:.0f}s", flush=True)
    rep = Counter()
    for v in V:
        rep.update(v["replication_symmetric_diff"])
    if any(rep.values()):
        raise SystemExit(f"replication of the builder failed on DEV80: {dict(rep)}")
    folds = [fold_of[v["vid"]] for v in V]
    sel = run_selection(V, folds)
    frozen = {"B": {rel: {"config": sel["B"][rel]["config"], "BF": sel["B"][rel]["BF"]["bf"],
                          "BF_out_of_grid": sel["B"][rel]["BF"]["out_of_grid"], "status": sel["B"][rel]["status"],
                          "stability": sel["B"][rel]["stability"]["verdict"]} for rel in R.B_RELS},
              "A": {rel: {"config": sel["A"][rel]["config"], "status": sel["A"][rel]["status"],
                          "stability": sel["A"][rel]["stability"]["verdict"]} for rel in R.A_RELS},
              "F": {"H_F_supported_on_DEV80": sel["F0"]["H_F_supported"], "F1": sel["F1"]["config"],
                    "status": sel["F1"]["status"], "stability": sel["F1"].get("stability", {}).get("verdict")},
              "prereg_sha256": lock["prereg_sha256"], "dev80_sha256": split["sha256"]["dev80"]}
    ma = [v.get("manifest_sha256") for v in V]
    res = {"tag": a.tag, "created": datetime.now().isoformat(timespec="seconds"), "prereg_sha256": lock["prereg_sha256"],
           "videos": len(V), "replication_symmetric_diff_total": dict(rep), "selection": sel, "frozen": frozen,
           "dev80_injection_manifest_sha256": hashlib.sha256(json.dumps(ma).encode()).hexdigest(),
           "injections": dict(sum((Counter(v.get("n_injections", {})) for v in V), Counter())),
           "heldout_or_lockbox_files_opened": len(RB._heldout_opened) + sum(v["heldout_opened"] for v in V),
           "provenance": {p: RB._sha_file(ROOT / p) for p in (
               "safedrive_v4/evaluation/round2_core.py", "safedrive_v4/evaluation/round2_select.py",
               "safedrive_v4/scene_graph/builder.py", "safedrive_v4/configs/v4_default.json", "data/processed/splits_full.json",
               "experiments/v4/ai_core_benchmark/round2_split.json")}}
    res["seconds"] = round(time.perf_counter() - t0, 1)
    js = lambda x: x.item() if hasattr(x, "item") else str(x)  # noqa: E731
    out.write_text(json.dumps(res, indent=1, default=js), encoding="utf-8")
    (OUT_DIR / f"{a.tag}_per_video.json").write_text(json.dumps(V, default=js), encoding="utf-8")
    if a.freeze:
        fz = OUT_DIR / "round2_frozen_config.json"
        if fz.exists():
            raise SystemExit(f"{fz} exists: never overwritten")
        fz.write_text(json.dumps(frozen, indent=1), encoding="utf-8")
        print("frozen sha256", hashlib.sha256(fz.read_bytes()).hexdigest())
    print(json.dumps({"out": str(out), "frozen": frozen, "opened": res["heldout_or_lockbox_files_opened"], "seconds": res["seconds"]},
                     indent=1, default=js))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
