"""Round 2 (pre-registered): score the frozen configurations ONCE on the lockbox (LB). Contains NO selection code.

    python -m safedrive_v4.evaluation.round2_score_lb --tag round2_lockbox            # the single LB scoring
    python -m safedrive_v4.evaluation.round2_score_lb --tag _repro --on dev80         # determinism check on DEV80 only

Reads round2_frozen_config.json (hash checked) and the locked pre-registration (hash checked). Computes, for the frozen B / BF /
A / F configurations and their controls, the criteria B-1..B-9, A-1..A-8, F-1a..e on the chosen video set, with cluster
bootstrap CIs over videos (2,000 resamples) and Holm correction across the relations of a branch for B-1 / A-1.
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
from safedrive_v4.evaluation.round2_select import compute_video, cost_mean_p95  # noqa: E402  (shared computation only)

OUT_DIR = ROOT / "experiments/v4/ai_core_benchmark"
PREREG = ROOT / "docs/AI_CORE_ROUND2_PREREGISTRATION.md"
FROZEN = OUT_DIR / "round2_frozen_config.json"
B_BOOT = 2000
_OPENED: list = []


def _init(held):
    hs = set(held)

    def hook(ev, args):
        if ev == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
            n = os.fsdecode(os.fspath(args[0])).replace("\\", "/").rsplit("/", 1)[-1]
            if n.split(".")[0] in hs and n.endswith((".npz", ".mp4")):
                _OPENED.append(n)
    sys.addaudithook(hook)


def boot_diff(n1, d1, n0, d0, seed=0):
    n1, d1, n0, d0 = (np.asarray(x, float) for x in (n1, d1, n0, d0))
    est = n1.sum() / max(d1.sum(), 1e-12) - n0.sum() / max(d0.sum(), 1e-12)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(n1), (B_BOOT, len(n1)))
    bs = n1[idx].sum(1) / np.maximum(d1[idx].sum(1), 1e-12) - n0[idx].sum(1) / np.maximum(d0[idx].sum(1), 1e-12)
    return {"estimate": float(est), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "p_one_sided_ge0": float(np.mean(bs >= 0))}


def boot_rel_change(n1, n0, den, seed=0):
    n1, n0, den = (np.asarray(x, float) for x in (n1, n0, den))
    r = lambda a, b: a / b - 1 if b > 0 else np.nan  # noqa: E731
    est = r(n1.sum(), n0.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(n1), (B_BOOT, len(n1)))
    bs = np.array([r(n1[i].sum(), n0[i].sum()) for i in idx])
    bs = bs[np.isfinite(bs)]
    return {"estimate": float(est) if np.isfinite(est) else None,
            "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))] if len(bs) else None}


def holm(ps: dict) -> dict:
    """Holm step-down, two-sided alpha 0.05 -> one-sided 0.025 per family."""
    items = sorted(ps.items(), key=lambda kv: kv[1])
    m = len(items)
    out, stop = {}, False
    for i, (k, p) in enumerate(items):
        ok = (not stop) and p < 0.025 / (m - i)
        if not ok:
            stop = True
        out[k] = bool(ok)
    return out


def work(args):
    vid, cache, label, tev, b_ids, a_ids, light = args
    from safedrive_v4.config import load_config
    from src.preprocessing.feature_cache import load_features
    f = load_features(cache)
    out = compute_video(f, label, tev, load_config(), b_ids=b_ids, a_ids=a_ids, bf=True, inject=True, f0=True)
    out["vid"] = vid
    out["light"] = light
    out["heldout_opened"] = len(_OPENED)
    return out


def score_b(V, rel, cid, bf, bf_oog, rel_holm_ok):
    g = lambda c, k, src="B": [v[src][c][rel][k] for v in V]  # noqa: E731
    fl = lambda c, src="B": [v[src][c][rel]["flicker"] + v[src][c][rel]["id_events"] for v in V]  # noqa: E731
    eps = sum(len(v["B"]["B0"][rel]["lat_on"]) + 0 for v in V)
    n_ref_eps = sum(1 for v in V for _ in v["B"]["B0"][rel]["lat_on"])
    res = {"config": cid, "BF": bf}
    d1 = boot_diff(fl(cid), g(cid, "ends"), fl("B0"), g("B0", "ends"))
    res["B-1_flicker_vs_B0"] = {**d1, "pass": d1["estimate"] <= -0.03 and rel_holm_ok}
    if bf_oog or bf is None:
        res["B-2_flicker_vs_BF"] = {"result": "không đánh giá được (BF ngoài lưới)"}
    else:
        d2 = boot_diff(fl(cid), g(cid, "ends"), fl(bf, "BF"), g(bf, "ends", "BF"))
        res["B-2_flicker_vs_BF"] = {**d2, "pass": d2["estimate"] <= -0.02 and d2["ci95"][1] < 0}
    d3 = boot_diff(g(cid, "fp"), g(cid, "neg"), g("B0", "fp"), g("B0", "neg"))
    res["B-3_fp"] = {**d3, "pass": d3["ci95"][1] <= 0.003}
    d4 = boot_diff(g(cid, "tp"), g(cid, "pos"), g("B0", "tp"), g("B0", "pos"))
    res["B-4_recall"] = {**d4, "pass": d4["estimate"] >= -0.02 and d4["ci95"][0] >= -0.03}
    p1 = sum(g(cid, "tp")) / max(sum(g(cid, "tp")) + sum(g(cid, "fp")), 1)
    p0 = sum(g("B0", "tp")) / max(sum(g("B0", "tp")) + sum(g("B0", "fp")), 1)
    res["B-5_precision"] = {"method": p1, "B0": p0, "pass": p1 >= p0 - 0.01}
    negv = [v for v in V if v["neg"]]
    mins = [v["minutes"] for v in negv]
    o1, o0 = [v["B"][cid][rel]["onsets"] for v in negv], [v["B"]["B0"][rel]["onsets"] for v in negv]
    c1, c0 = [v["B"][cid][rel]["contrary_onsets"] for v in negv], [v["B"]["B0"][rel]["contrary_onsets"] for v in negv]
    ro, rc = boot_rel_change(o1, o0, mins), boot_rel_change(c1, c0, mins)
    res["B-6_negative_onsets"] = {"onsets_relative": ro, "contrary_relative": rc,
                                  "pass": all(x["estimate"] is not None and x["estimate"] <= 0 and x["ci95"][1] <= 0.03 for x in (ro, rc))}
    on_c, on_b, off_c, off_b = [], [], [], []
    for v in V:
        a, b = v["B"][cid][rel], v["B"]["B0"][rel]
        for k in set(a["lat_on"]) & set(b["lat_on"]):
            on_c.append(a["lat_on"][k])
            on_b.append(b["lat_on"][k])
        for k in set(a["lat_off"]) & set(b["lat_off"]):
            off_c.append(a["lat_off"][k])
            off_b.append(b["lat_off"][k])
    if on_c:
        mi, pi = float(np.median(on_c) - np.median(on_b)), float(np.percentile(on_c, 90) - np.percentile(on_b, 90))
        res["B-7_onset_latency"] = {"median_increase": mi, "p90_increase": pi, "paired_episodes": len(on_c), "pass": mi <= 0.2 and pi <= 0.5}
    else:
        res["B-7_onset_latency"] = {"result": "không đủ dữ liệu"}
    if off_c:
        mo = float(np.median(off_c) - np.median(off_b))
        res["B-7b_offset_latency"] = {"median_increase": mo, "pass": mo <= 0.3}
    else:
        res["B-7b_offset_latency"] = {"result": "không đủ dữ liệu"}
    if rel == "APPROACHING":
        pos = [v for v in V if v["has_event"]]
        e1 = [v["B"][cid][rel]["early"] for v in pos]
        e0 = [v["B"]["B0"][rel]["early"] for v in pos]
        sh1, sh0 = np.mean([x is not None and x >= 0 for x in e1]), np.mean([x is not None and x >= 0 for x in e0])
        dl = [a - b for a, b in zip(e1, e0) if a is not None and b is not None and a >= 0 and b >= 0]
        res["B-8_early_evidence"] = {"share": float(sh1), "B0_share": float(sh0), "paired": len(dl),
                                     "median_delay": float(np.median(dl)) if dl else None, "p90_delay": float(np.percentile(dl, 90)) if dl else None,
                                     "pass": sh1 >= sh0 - 0.01 and dl != [] and np.median(dl) <= 0.1 and np.percentile(dl, 90) <= 0.5}
    mean, p95 = cost_mean_p95(V, cid)
    res["B-9_cost_ms"] = {"mean": mean, "p95": p95, "pass": mean <= 0.5 and p95 <= 1.0}
    res["reference_episodes_on_set"] = n_ref_eps
    crit = [k for k in res if k.startswith("B-")]
    passes = [res[k].get("pass") for k in crit]
    if n_ref_eps < 30:
        verdict = "không đủ dữ liệu để kết luận"
    elif any(p is False for p in passes):
        verdict = "BÁC BỎ"
    elif "không đánh giá được" in str(res["B-2_flicker_vs_BF"].get("result", "")):
        verdict = "đạt B-1, B-3…B-9 nhưng B-2 không đánh giá được: KHÔNG tuyên bố đạt toàn bộ"
    elif any(p is None for p in passes):
        verdict = "không đủ dữ liệu để kết luận"
    else:
        verdict = "ĐẠT"
    res["verdict"] = verdict
    return res


def score_a(V, rel, cid, N, rel_holm_ok):
    from safedrive_v4.evaluation.round2_select import agg_a
    g = lambda c, k: [v["A"][c][rel][k] for v in V]  # noqa: E731
    fl = lambda c: [v["A"][c][rel]["flicker"] + v["A"][c][rel]["id_events"] for v in V]  # noqa: E731
    res = {"config": cid}
    d1 = boot_diff(fl(cid), g(cid, "ends"), fl("A0"), g("A0", "ends"))
    res["A-1_flicker_vs_A0"] = {**d1, "pass": d1["estimate"] <= -0.03 and rel_holm_ok}
    cu = sum(v["A"][cid]["created_unobserved"] for v in V)
    res["A-2_created_unobserved"] = {"count": cu, "pass": cu == 0}
    t3 = sum(g(cid, "type3")) / max(sum(g(cid, "disp_steps")), 1)
    res["A-3_type3_share"] = {"value": t3, "pass": t3 <= 0.01}
    negv = [v for v in V if v["neg"]]
    ro = boot_rel_change([v["A"][cid][rel]["onsets"] for v in negv], [v["A"]["A0"][rel]["onsets"] for v in negv], [v["minutes"] for v in negv])
    res["A-4_negative_onsets"] = {**ro, "pass": ro["estimate"] is not None and ro["estimate"] <= 0 and ro["ci95"][1] <= 0.02}
    a = agg_a(V, cid, rel)
    if a["t1_precision"] is None or a["t1_recall"] is None:
        res["A-5_injection_T1"] = {"result": "không đủ dữ liệu để kết luận"}
    else:
        res["A-5_injection_T1"] = {"precision": a["t1_precision"], "recall": a["t1_recall"],
                                   "pass": a["t1_precision"] >= 0.95 and a["t1_recall"] >= 0.70}
    if a["identity_safe_rate"] is None or a["t3_wrong_rate"] is None:
        res["A-6_identity"] = {"result": "không đủ dữ liệu để kết luận"}
    else:
        res["A-6_identity"] = {"identity_safe_rate": a["identity_safe_rate"], "wrong_rate_T3": a["t3_wrong_rate"],
                               "correct_identity_recovery_counts": {k: v for k, v in a["inj"].items() if "correct_identity" in k},
                               "pass": a["identity_safe_rate"] >= 0.95 and a["t3_wrong_rate"] <= 0.02}
    if cid.startswith("A1"):
        delays = [N / R.FPS] * max(sum(g(cid, "ends")), 1)
    else:
        delays = [d for v in V for d in v["A"][cid][rel]["end_delays"]] + [0.0] * max(sum(g(cid, "ends")) - sum(len(v["A"][cid][rel]["end_delays"]) for v in V), 0)
    md = float(np.median(delays)) if delays else 0.0
    res["A-7_visible_minus_logical_end"] = {"median": md, "max": float(max(delays)) if delays else 0.0, "pass": md <= 0.3 and max(delays or [0]) <= N / R.FPS + 1e-9}
    mean, p95 = cost_mean_p95(V, cid)
    res["A-8_cost_ms"] = {"mean": mean, "p95": p95, "pass": mean <= 0.5 and p95 <= 1.0}
    a0_segments = sum(g("A0", "ends"))
    res["A0_segments_on_set"] = a0_segments
    passes = [res[k].get("pass") for k in res if k.startswith("A-")]
    if a0_segments < 30:
        verdict = "không đủ dữ liệu để kết luận"
    elif any(p is False for p in passes):
        verdict = "BÁC BỎ"
    elif any(p is None for p in passes):
        verdict = "không đủ dữ liệu để kết luận"
    else:
        verdict = "ĐẠT"
    res["verdict"] = verdict
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--on", choices=("lockbox", "dev80"), default="lockbox")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    from safedrive_v4.evaluation import regression_benchmark as RB
    from src.data.dataset_loader import load_dataset
    from src.preprocessing.feature_cache import cache_path
    from src.utils.config import load_config, resolve
    t0 = time.perf_counter()
    lock = json.loads((OUT_DIR / "round2_prereg_lock.json").read_text(encoding="utf-8"))
    if hashlib.sha256(PREREG.read_bytes()).hexdigest() != lock["prereg_sha256"]:
        raise SystemExit("pre-registration hash differs from the lock: refusing to run")
    frozen_sha = hashlib.sha256(FROZEN.read_bytes()).hexdigest()
    rec = OUT_DIR / "round2_frozen_config.sha256"
    if not rec.exists() or rec.read_text().strip() != frozen_sha:
        raise SystemExit("frozen configuration hash not recorded / differs: refusing to run")
    fz = json.loads(FROZEN.read_text(encoding="utf-8"))
    out = OUT_DIR / f"{a.tag}.json"
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    log = OUT_DIR / "round2_lb_run_log.txt"
    if a.on == "lockbox":
        if log.exists() and "METRICS_WRITTEN" in log.read_text(encoding="utf-8"):
            raise SystemExit("the lockbox has already been scored once: refusing to run again")
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(f"{datetime.now().isoformat(timespec='seconds')} START tag={a.tag} frozen={frozen_sha}\n")
    sp = json.loads((ROOT / "data/processed/splits_full.json").read_text(encoding="utf-8"))
    held = set(sp["test"]) | set(sp.get("test_ext", []))
    RB._install_heldout_audit(held)
    split = json.loads((OUT_DIR / "round2_split.json").read_text(encoding="utf-8"))
    vids = split["lockbox"] if a.on == "lockbox" else split["dev80"]
    other = set(split["dev80"]) if a.on == "lockbox" else set(split["lockbox"])
    if a.limit:
        vids = vids[: a.limit]
    c = load_config()
    fdir = resolve(c["paths"]["features_dir"])
    recs = {r.video_id: r for r in load_dataset(resolve(c["paths"]["annotations"]), resolve(c["paths"]["raw_dir"])) if r.video_id in set(vids)}

    def tev(r):
        x = r.time_of_event
        return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)
    b_ids = ["B0"] + [fz["B"][r]["config"] for r in R.B_RELS if fz["B"][r]["config"]]
    a_ids = ["A0"] + [fz["A"][r]["config"] for r in R.A_RELS if fz["A"][r]["config"]]
    jobs = [(v, str(cache_path(fdir, v)), int(recs[v].label), tev(recs[v]), sorted(set(b_ids)), sorted(set(a_ids)),
             str(recs[v].meta.get("light_conditions"))) for v in vids]
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(sorted(held | other),)) as ex:
        V = list(ex.map(work, jobs, chunksize=2))
    rep = Counter()
    for v in V:
        rep.update(v["replication_symmetric_diff"])
    res = {"tag": a.tag, "on": a.on, "videos": len(V), "created": datetime.now().isoformat(timespec="seconds"),
           "prereg_sha256": lock["prereg_sha256"], "frozen_config_sha256": frozen_sha, "frozen": fz,
           "replication_symmetric_diff_total": dict(rep), "B": {}, "A": {}, "F": {}}
    # Holm families (B-1 across the B relations with a selected config; A-1 likewise)
    for fam, cfgs, src in (("B", {r: fz["B"][r]["config"] for r in R.B_RELS}, "B"), ("A", {r: fz["A"][r]["config"] for r in R.A_RELS}, "A")):
        ps = {}
        for r, cid in cfgs.items():
            if cid:
                base = "B0" if fam == "B" else "A0"
                fl = lambda cc: [v[src][cc][r]["flicker"] + v[src][cc][r]["id_events"] for v in V]  # noqa: E731
                en = lambda cc: [v[src][cc][r]["ends"] for v in V]  # noqa: E731
                ps[r] = boot_diff(fl(cid), en(cid), fl(base), en(base))["p_one_sided_ge0"]
        hok = holm(ps)
        for r, cid in cfgs.items():
            if not cid:
                res[fam][r] = {"config": None, "verdict": fz[fam][r]["status"]}
                continue
            stab = fz[fam][r]["stability"]
            if fam == "B":
                sc = score_b(V, r, cid, fz["B"][r]["BF"], fz["B"][r]["BF_out_of_grid"], hok[r])
            else:
                sc = score_a(V, r, cid, int(cid.split("_N")[1]), hok[r])
            sc["dev80_stability"] = stab
            if stab and stab.startswith("không"):
                sc["verdict"] = "không kết luận được (lựa chọn không ổn định trên DEV80)"
            res[fam][r] = sc
    res["F"] = {"F1": fz["F"]["F1"], "status": fz["F"]["status"]}
    # descriptive subgroup (light), §2.9: only the video-level subgroup is computed (see the report); no verdict
    sub = {}
    for fam, src, base in (("B", "B", "B0"), ("A", "A", "A0")):
        for r in (R.B_RELS if fam == "B" else R.A_RELS):
            cid = fz[fam][r]["config"]
            if not cid:
                continue
            for light in ("Normal", "Twilight", "Dark"):
                vv = [v for v in V if v["light"] == light]
                if not vv:
                    continue
                f = lambda cc: sum(v[src][cc][r]["flicker"] + v[src][cc][r]["id_events"] for v in vv) / max(sum(v[src][cc][r]["ends"] for v in vv), 1)  # noqa: E731
                n_end = sum(v[src][base][r]["ends"] for v in vv)
                sub[f"{fam}|{r}|{light}"] = {"videos": len(vv), "baseline_segment_ends": n_end, "flicker_method": f(cid),
                                             "flicker_baseline": f(base), "note": "descriptive; < 30 segments not interpreted"}
    res["subgroups_light"] = sub
    res["heldout_or_other_partition_files_opened"] = len(RB._heldout_opened) + sum(v["heldout_opened"] for v in V)
    res["provenance"] = {p: RB._sha_file(ROOT / p) for p in (
        "safedrive_v4/evaluation/round2_core.py", "safedrive_v4/evaluation/round2_select.py", "safedrive_v4/evaluation/round2_score_lb.py",
        "safedrive_v4/scene_graph/builder.py", "safedrive_v4/configs/v4_default.json", "experiments/v4/ai_core_benchmark/round2_split.json")}
    res["manifest_sha256_per_video"] = hashlib.sha256(json.dumps([v.get("manifest_sha256") for v in V]).encode()).hexdigest()
    res["seconds"] = round(time.perf_counter() - t0, 1)
    js = lambda x: x.item() if hasattr(x, "item") else str(x)  # noqa: E731
    out.write_text(json.dumps(res, indent=1, default=js), encoding="utf-8")
    if a.on == "lockbox":
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(f"{datetime.now().isoformat(timespec='seconds')} METRICS_WRITTEN {out.name}\n")
    print(json.dumps({"out": str(out), "B": {r: res["B"][r].get("verdict") for r in R.B_RELS},
                      "A": {r: res["A"][r].get("verdict") for r in R.A_RELS}, "opened": res["heldout_or_other_partition_files_opened"],
                      "replication": res["replication_symmetric_diff_total"], "seconds": res["seconds"]}, indent=1, default=js))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
