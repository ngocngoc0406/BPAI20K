"""PRE-E10 diagnostic: does U-H order / select keyframes differently from Top-p_mean? (EXPLORATORY; NOT E10; no preregistration
is changed; nothing locked is modified; dev data only; held-out is never read).

Two levels per (fold, seed, round):
  paired      at the SAME state and the SAME model (the U-H arm's trajectory, and separately the Top-p arm's trajectory), rank the
              feasible candidates by U-H and by p_mean exactly as the locked sampler does (descending score, blake2b tie-break)
              -> overlap@K, Spearman / Kendall, #candidates whose rank differs, counterfactual Top-p batch vs the actual batch
              (only-Top-p / only-U-H frames), p_mean bins.
  realised    the two arms' own trajectories (r_runner, READINESS) -> per-round and cumulative selected-set overlap / Jaccard,
              dangerous frames selected, mAP per budget (descriptive only; no hypothesis test; NOT evidence for E10).
Also: the trace of the candidates with p_mean > 0.5 in the earlier readiness configuration (milestone 4), and the mathematical
check of U-H vs p_mean (monotonicity below 0.5, ties from clipping, float saturation near 0.5).

Seed keys are DIAGNOSTIC keys (seed_set 95000+100k+s, selection 96000+100k+s, model 97000+s): different from E9 and to be different
from E10. Oracle labels are read only to describe frames after selection; they never influence any ranking or selection.

    python -m safedrive_v4.frame_al.pre_e10_diagnostic [--folds 1,2,3,4] [--seeds 0,1,2] [--out experiments/v4/pre_e10_diagnostic]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from safedrive_v4.frame_al import r_runner as R  # noqa: E402
from safedrive_v4.frame_al import scoring as S  # noqa: E402
from safedrive_v4.frame_al.dev_pool import pool_candidates  # noqa: E402
from safedrive_v4.frame_al.selection import select_batch  # noqa: E402
from safedrive_v4.frame_al.stage import Stage, decide  # noqa: E402
from safedrive_v4.n3_07a.sampler import FrameSampler, tiebreak  # noqa: E402

LABEL = "PRE-E10 DIAGNOSTIC - exploratory, not E10, not evidence"
BUDGETS = (100, 200, 400, 800)
BINS = [(0.0, 0.1), (0.1, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 1.0000001)]
KS = (10, 50, 100)
READINESS_CFG = {"max_videos": 400, "fold": 1, "seed": 0, "keys": {"seed_set": 91001, "selection": 92001, "model": 93001},
                 "budgets": (50, 150, 400, 800), "trace_after": 400}


def diag_keys(k: int, s: int) -> dict:
    return {"seed_set": 95000 + 100 * k + s, "selection": 96000 + 100 * k + s, "model": 97000 + s}


def _sha(x) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()


def _order(score: np.ndarray, tb: np.ndarray) -> np.ndarray:
    return np.lexsort((tb, -score))                     # exactly the sampler's I2 ordering


def _ranks(order: np.ndarray, ok: np.ndarray) -> np.ndarray:
    r = np.full(len(ok), -1)
    f = order[ok[order]]
    r[f] = np.arange(1, len(f) + 1)
    return r


def _overlap(a, b) -> dict:
    A, B = set(a), set(b)
    return {"n_a": len(A), "n_b": len(B), "intersection": len(A & B), "only_a": len(A - B), "only_b": len(B - A),
            "jaccard": len(A & B) / len(A | B) if A | B else None, "identical_set": A == B}


def paired_round(cs, sc, state_ids: list, rnd: int, sel_seed: int, budget: int, stage, mv, actual_uh: list | None,
                 actual_tp: list | None = None) -> dict:
    """Both rankings at one state / one model. `actual_uh`: the batch the U-H rule selects at this state (recomputed if None)."""
    from scipy.stats import kendalltau, spearmanr
    s = FrameSampler(cs.table, seed=sel_seed)
    ok = s.feasible(s.init_state(state_ids))
    tb = tiebreak(sel_seed, rnd, s.ids)
    p, u = sc.table.p_mean.values, sc.table["U-H"].values
    o_p, o_u = _order(p, tb), _order(u, tb)
    r_p, r_u = _ranks(o_p, ok), _ranks(o_u, ok)
    f = np.flatnonzero(ok)
    rho = spearmanr(r_p[f], r_u[f]).statistic
    kt = kendalltau(r_p[f], r_u[f]).statistic
    top = {}
    fp, fu = o_p[ok[o_p]], o_u[ok[o_u]]
    for K in KS + (budget,):
        top[str(K)] = _overlap(s.ids[fp[:K]], s.ids[fu[:K]])
    # constrained batches (the sampler with its spacing / caps): counterfactual Top-p vs U-H at the same state
    # (in COLD_START the U-H arm itself ranks by p_mean, so both batches are identical by design)
    b_uh = select_batch(cs, stage, budget, rnd, sel_seed, state_ids, sc, "uh", frozenset(), mv).selected
    b_tp = select_batch(cs, stage, budget, rnd, sel_seed, state_ids, sc, "top_p", frozenset(), mv).selected
    if actual_uh is not None:
        assert b_uh == actual_uh, "paired replay does not reproduce the U-H arm's batch"
    if actual_tp is not None:
        assert b_tp == actual_tp, "paired replay does not reproduce the Top-p arm's batch"
    pos = {fid: i for i, fid in enumerate(s.ids)}
    bins = []
    for lo, hi in BINS:
        m = ok & (p >= lo) & (p < hi)
        ii = np.flatnonzero(m)
        in_tp = sum(1 for x in b_tp if lo <= p[pos[x]] < hi)
        in_uh = sum(1 for x in b_uh if lo <= p[pos[x]] < hi)
        both = sum(1 for x in set(b_tp) & set(b_uh) if lo <= p[pos[x]] < hi)
        q = lambda a: [float(np.quantile(a, x)) for x in (0, 0.25, 0.5, 0.75, 1)] if len(a) else None  # noqa: E731
        bins.append({"bin": [lo, min(hi, 1.0)], "n_feasible": int(m.sum()), "top_p_selected": in_tp, "uh_selected": in_uh,
                     "both_selected": both, "uh_quantiles": q(u[ii]),
                     "rank_top_p_mean": float(r_p[ii].mean()) if len(ii) else None,
                     "rank_top_p_sd": float(r_p[ii].std()) if len(ii) else None,
                     "rank_uh_mean": float(r_u[ii].mean()) if len(ii) else None,
                     "rank_uh_sd": float(r_u[ii].std()) if len(ii) else None})
    above = ok & (p > 0.5)
    return {"round": rnd, "stage": stage.name, "n_feasible": int(ok.sum()), "budget": budget,
            "spearman_rank": float(rho), "kendall_rank": float(kt),
            "n_rank_differs": int(np.sum(r_p[f] != r_u[f])), "share_rank_differs": float(np.mean(r_p[f] != r_u[f])),
            "n_feasible_p_above_0_5": int(above.sum()), "max_p_feasible": float(p[ok].max()),
            "topk_unconstrained": top, "batch_constrained": _overlap(b_tp, b_uh),
            "batch_identical_order": b_tp == b_uh, "bins": bins,
            "only_top_p_frames": [x for x in b_tp if x not in set(b_uh)][:50],
            "only_uh_frames": [x for x in b_uh if x not in set(b_tp)][:50]}


def replay_arm_paired(cs, oracle, unit: dict, arm: str, keys: dict) -> list[dict]:
    """Re-train along the arm's recorded trajectory (asserting the same model versions) and run paired_round at every round."""
    rec = unit["arms_results"][arm]
    vid = dict(zip(cs.table.frame_id, cs.table.video_id))
    sel = rec["selected"]
    out = []
    budgets = unit["budgets"]
    for r, b in enumerate(budgets[:-1]):
        lab = oracle.fork().reveal(sel[:b], 0)
        known = [(f, y) for f, y in lab.items() if y is not None]
        ts = S.TrainingSet([S.TrainingLabel(f, vid[f], y, "accepted", R.NEXAR_DEFINITION, "nexar_dev") for f, y in known])
        mv = S.train(ts, cs, seed=keys["model"], order=[f for f, _ in known])
        assert mv.version == rec["evals"][r]["model_version"], "replayed model differs from the recorded one"
        stg = decide(mv, ts)
        if stg.name not in (Stage.COLD_START, Stage.U_H):
            out.append({"round": r + 1, "stage": stg.name, "note": "no model ranking (fallback)"})
            continue
        sc = S.score(mv, cs, stg, ts)
        actual = rec["rounds"][r]["selected_ids"]
        out.append(paired_round(cs, sc, sel[:b], r + 1, keys["selection"], budgets[r + 1] - b, stg, mv,
                                actual if arm == "uh" else None, actual if arm == "top_p" else None))
    return out


def realised(unit: dict) -> dict:
    A = unit["arms_results"]
    rounds = []
    for a, b in zip(A["top_p"]["rounds"], A["uh"]["rounds"]):
        rounds.append({"round": a["round"], "stage_top_p_arm": a["stage"], "stage_uh_arm": b["stage"],
                       "batch": _overlap(a["selected_ids"], b["selected_ids"]),
                       "dangerous_top_p": a["dangerous_selected"], "dangerous_uh": b["dangerous_selected"]})
    ev = {arm: [{"budget": e["budget"], "mAP": e["mAP"], "train_positives": e["train_positives"],
                 "videos_covered": e["videos_covered"]} for e in r["evals"]] for arm, r in A.items()}
    return {"rounds": rounds, "cumulative": _overlap(A["top_p"]["selected"], A["uh"]["selected"]), "evals": ev}


def math_check(sc_tables: list) -> dict:
    """U-H vs p_mean on real score tables (all candidates)."""
    from safedrive_v4.n3_07a.uncertainty import EPS
    res = []
    for t in sc_tables:
        p, u = t.p_mean.values, t["U-H"].values
        lo = p < 0.5
        o = np.argsort(p[lo], kind="stable")
        pu, uu = p[lo][o], u[lo][o]
        dec = np.sum(np.diff(uu) < -1e-15)
        eq_u_diff_p = np.sum((np.diff(uu) == 0) & (np.diff(pu) > 0))
        res.append({"n": len(p), "n_below_0_5": int(lo.sum()), "monotone_violations_below_0_5": int(dec),
                    "pairs_equal_uh_distinct_p_below_0_5": int(eq_u_diff_p),
                    "n_p_below_eps_clipped": int(np.sum(p < EPS)), "n_p_above_1_minus_eps_clipped": int(np.sum(p > 1 - EPS)),
                    "n_uh_equal_1_float": int(np.sum(u == 1.0)), "n_distinct_p": int(len(np.unique(p))),
                    "n_distinct_uh": int(len(np.unique(u)))})
    return {"per_table": res, "analytic": "U-H(p) = H(p)/ln2 is strictly increasing on (0, 0.5) and symmetric about 0.5; with clipping "
            "to [1e-6, 1-1e-6] every p < 1e-6 has the same U-H (ties broken by blake2b, as for any tie); in float64 U-H rounds "
            "to exactly 1.0 when |p - 0.5| is below ~1e-8. Hence below 0.5 the U-H order equals the p_mean order except for "
            "those ties; the orders can differ only through candidates with p_mean > 0.5 (and clipped ties)."}


def trace_readiness(study_cls) -> dict:
    """The candidates with p_mean > 0.5 in the milestone-4 readiness configuration (U-H arm, model after `trace_after` labels)."""
    c = READINESS_CFG
    st = study_cls(max_videos=c["max_videos"])
    cs, orc, _ = pool_candidates(st, c["fold"], "S", check_features=False)
    u = R.run_unit(st, c["fold"], c["seed"], c["keys"], c["budgets"], arms=("uh",), prepared=(cs, orc, {}))
    sel = u["arms_results"]["uh"]["selected"][: c["trace_after"]]
    vid = dict(zip(cs.table.frame_id, cs.table.video_id))
    lab = orc.fork().reveal(sel, 0)
    known = [(f, y) for f, y in lab.items() if y is not None]
    ts = S.TrainingSet([S.TrainingLabel(f, vid[f], y, "accepted", R.NEXAR_DEFINITION, "nexar_dev") for f, y in known])
    mv = S.train(ts, cs, seed=c["keys"]["model"], order=[f for f, _ in known])
    stg = decide(mv, ts)
    sc = S.score(mv, cs, stg, ts)
    t = sc.table
    hi = t[t.p_mean > 0.5]
    labelled = set(sel)
    sel_videos = {vid[f] for f in sel}
    status = st.status_table(cs.table.set_index("frame_id").loc[hi.frame_id].reset_index())   # description only, after the fact
    rows = [{"frame_id": f, "video_id": vid[f], "p_mean": float(pm), "u_h": float(uh), "in_training_set": f in labelled,
             "video_has_selected_frame": vid[f] in sel_videos, "oracle_status": status[f]}
            for f, pm, uh in zip(hi.frame_id, hi.p_mean, hi["U-H"])]
    from collections import Counter
    return {"config": {**c, "budgets": list(c["budgets"])}, "stage": stg.name, "model_version": mv.version, "n_train": len(known),
            "n_pos": ts.n_pos, "n_candidates": len(t), "n_p_above_0_5": len(rows),
            "n_in_training_set": sum(r["in_training_set"] for r in rows),
            "n_unlabelled": sum(not r["in_training_set"] for r in rows),
            "n_unlabelled_in_video_with_selected_frame": sum((not r["in_training_set"]) and r["video_has_selected_frame"] for r in rows),
            "n_videos": len({r["video_id"] for r in rows}),
            "oracle_status_counts": dict(Counter(r["oracle_status"] for r in rows)),
            "oracle_status_counts_unlabelled": dict(Counter(r["oracle_status"] for r in rows if not r["in_training_set"])),
            "rows": rows, "math": math_check([t])}


def summarise(out_dir: str = "experiments/v4/pre_e10_diagnostic") -> dict:
    """Aggregate the unit files into summary.json (paired rounds, p_mean bins of U_H rounds on the U-H trajectory, realised
    overlaps, mAP / dangerous frames / videos per budget)."""
    import glob
    from collections import defaultdict
    from src.utils.config import resolve
    D = str(resolve(out_dir))
    units=[json.load(open(p)) for p in sorted(glob.glob(f"{D}/units/diag_k*_s*.json"))]
    rows=[]
    for u in units:
        for traj in ("paired_uh_trajectory","paired_top_p_trajectory"):
            for x in u[traj]:
                if "spearman_rank" not in x: rows.append((u["eval_fold"],u["seed"],traj,x["round"],x["stage"],None)); continue
                rows.append((u["eval_fold"],u["seed"],traj,x["round"],x["stage"],x))
    summ={"n_units":len(units),"paired":[], "realised":[], "bins":defaultdict(lambda: defaultdict(int)), "metrics":[]}
    for k,s,traj,r,stg,x in rows:
        if x is None: summ["paired"].append({"fold":k,"seed":s,"traj":traj,"round":r,"stage":stg}); continue
        summ["paired"].append({"fold":k,"seed":s,"traj":traj,"round":r,"stage":stg,"budget_batch":x["budget"],"n_feasible":x["n_feasible"],
          "spearman":round(x["spearman_rank"],4),"kendall":round(x["kendall_rank"],4),"n_rank_differs":x["n_rank_differs"],
          "p_above_0_5":x["n_feasible_p_above_0_5"],"max_p":round(x["max_p_feasible"],4),
          "ov10":x["topk_unconstrained"]["10"]["intersection"],"ov50":x["topk_unconstrained"]["50"]["intersection"],"ov100":x["topk_unconstrained"]["100"]["intersection"],
          "batch_jacc":x["batch_constrained"]["jaccard"],"only_tp":x["batch_constrained"]["only_a"],"only_uh":x["batch_constrained"]["only_b"],"same_order":x["batch_identical_order"]})
        if traj=="paired_uh_trajectory" and stg=="U_H":
            for b in x["bins"]:
                key=f"{b['bin'][0]}-{b['bin'][1]}"
                for f in ("n_feasible","top_p_selected","uh_selected","both_selected"): summ["bins"][key][f]+=b[f]
    for u in units:
        rl=u["realised"]
        summ["realised"].append({"fold":u["eval_fold"],"seed":u["seed"],"rounds":[(x["round"],x["stage_uh_arm"],x["batch"]["intersection"],x["batch"]["n_a"],x["dangerous_top_p"],x["dangerous_uh"]) for x in rl["rounds"]],
          "cum_jaccard":rl["cumulative"]["jaccard"],"cum_identical":rl["cumulative"]["identical_set"]})
        for b_i,b in enumerate([e["budget"] for e in rl["evals"]["uh"]]):
            m={a:rl["evals"][a][b_i]["mAP"] for a in rl["evals"]}
            summ["metrics"].append({"fold":u["eval_fold"],"seed":u["seed"],"budget":b,**{a:(round(v,4) if v is not None else None) for a,v in m.items()},
                "pos":{a:rl["evals"][a][b_i]["train_positives"] for a in rl["evals"]},"videos":{a:rl["evals"][a][b_i]["videos_covered"] for a in rl["evals"]}})
    summ["bins"]={k:dict(v) for k,v in summ["bins"].items()}
    P=[p for p in summ["paired"] if "spearman" in p]
    U=[p for p in P if p["stage"]=="U_H"]
    summ["overview"]={"paired_rounds":len(P),"paired_U_H_rounds":len(U),"U_H_batch_identical_set":sum(p["batch_jacc"]==1.0 for p in U),
     "U_H_batch_identical_order":sum(p["same_order"] for p in U),"U_H_rounds_with_feasible_p_above_0_5":sum(p["p_above_0_5"]>0 for p in U),
     "max_p_above_0_5":max(p["p_above_0_5"] for p in U) if U else None,"min_batch_jaccard_U_H":min(p["batch_jacc"] for p in U) if U else None,
     "total_only_tp":sum(p["only_tp"] for p in U),"total_only_uh":sum(p["only_uh"] for p in U),
     "spearman_U_H_min":min(p["spearman"] for p in U) if U else None,"spearman_U_H_median":float(np.median([p["spearman"] for p in U])) if U else None,
     "ov100_U_H_min":min(p["ov100"] for p in U) if U else None,
     "realised_cum_identical_units":sum(r["cum_identical"] for r in summ["realised"]),"realised_cum_jaccard_min":min(r["cum_jaccard"] for r in summ["realised"]),
     "metric_units_budget_top_p_eq_uh":sum(1 for m in summ["metrics"] if m["top_p"]==m["uh"]),"metric_rows":len(summ["metrics"])}
    summ["label"] = LABEL
    (Path(D) / "summary.json").write_text(json.dumps(summ, indent=1, default=float), encoding="utf-8")
    return summ


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="1,2,3,4")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", default="experiments/v4/pre_e10_diagnostic")
    ap.add_argument("--summarise", action="store_true", help="only (re)build summary.json from the unit files")
    a = ap.parse_args(argv)
    if a.summarise:
        print(json.dumps(summarise(a.out)["overview"], indent=1))
        return
    from safedrive_v4.n3_07a.data import FrameStudy
    from src.utils.config import resolve
    out = resolve(a.out)
    if "e9_main" in str(out).replace("\\", "/"):
        raise SystemExit("refusing to write into the E9 artifact directory")
    (out / "units").mkdir(parents=True, exist_ok=True)
    folds, seeds = [int(x) for x in a.folds.split(",")], [int(x) for x in a.seeds.split(",")]
    cfg = {"label": LABEL, "folds": folds, "seeds": seeds, "budgets": list(BUDGETS), "track": "S", "arms": list(R.ARMS),
           "seed_keys_rule": "seed_set 95000+100k+s, selection 96000+100k+s, model 97000+s", "bins": BINS, "ks": list(KS),
           "code_sha256": R.code_hashes()}
    (out / "config.json").write_text(json.dumps(cfg, indent=1, default=float), encoding="utf-8")
    t0 = time.perf_counter()
    tr = trace_readiness(FrameStudy)
    (out / "trace_p_above_0_5.json").write_text(json.dumps(tr, indent=1, default=float), encoding="utf-8")
    print("trace done", round(time.perf_counter() - t0), "s", flush=True)
    study = FrameStudy()
    for k in folds:
        cs, orc, chk = pool_candidates(study, k, "S", check_features=False)
        for s in seeds:
            p = out / "units" / f"diag_k{k}_s{s}.json"
            if p.exists():
                continue
            keys = diag_keys(k, s)
            u = R.run_unit(study, k, s, keys, BUDGETS, prepared=(cs, orc, chk))
            res = {"label": LABEL, "eval_fold": k, "seed": s, "keys": keys, "n_candidates": len(cs.table),
                   "candidate_digest": cs.digest(), "realised": realised(u),
                   "paired_uh_trajectory": replay_arm_paired(cs, orc, u, "uh", keys),
                   "paired_top_p_trajectory": replay_arm_paired(cs, orc, u, "top_p", keys),
                   "arm_selected_sha256": {arm: _sha(r["selected"]) for arm, r in u["arms_results"].items()}}
            p.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
            print(f"k{k} s{s} done {round(time.perf_counter() - t0)} s", flush=True)
    summarise(a.out)
    print("all done", round(time.perf_counter() - t0), "s")


if __name__ == "__main__":
    main()
