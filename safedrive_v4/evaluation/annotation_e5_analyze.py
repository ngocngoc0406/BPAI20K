"""E5 analysis (reads the artefacts of annotation_e5; never retrains, never touches held-out).

Per strategy vs random: final-budget mAP and area under the mAP curve per seed, mean +- SD (ddof=1), paired per-seed difference,
95 % t-interval over the 5 seeds (df = 4), exact sign-flip permutation p-value over seeds (2^5 = 32 sign patterns, two-sided),
and a paired video-level bootstrap of the final-budget mAP difference (eval videos resampled, the same resample for both
strategies, difference averaged over seeds; 2,000 resamples).
Selection diagnostics: positive share, condition coverage, condition distribution of the selected videos vs the pool, scoring
time (the compute cost of active selection), and annotation cost proxies (videos and video-seconds labelled).
Usage: python -m safedrive_v4.evaluation.annotation_e5_analyze <run_dir> [--boot 2000]
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

T975_DF4 = 2.7764451051977987


def _stats(d: np.ndarray) -> dict:
    n = len(d)
    sd = float(d.std(ddof=1)) if n > 1 else float("nan")
    half = T975_DF4 * sd / np.sqrt(n) if n == 5 else float("nan")
    signs = np.array(list(itertools.product([1, -1], repeat=n)))
    perm = np.abs((signs * d).mean(1))
    p = float((perm >= abs(d.mean()) - 1e-12).mean())
    return {"per_seed": d.tolist(), "mean": float(d.mean()), "sd": sd, "t95_ci": [float(d.mean() - half), float(d.mean() + half)],
            "seeds_positive": int((d > 0).sum()), "sign_flip_p_two_sided": p}


def video_bootstrap(run: Path, seeds: int, strat: str, boot: int, horizons) -> dict:
    from src.evaluation.metrics import nexar_map
    P = [np.load(run / f"preds_seed_{k}.npz") for k in range(seeds)]
    y, g, vids = P[0]["y"], P[0]["g"], P[0]["vids"]
    uv = np.unique(vids)
    idx_of = {v: np.flatnonzero(vids == v) for v in uv}
    rng = np.random.default_rng(20261129)
    diffs = []
    for _ in range(boot):
        sel = np.concatenate([idx_of[v] for v in rng.choice(uv, len(uv), replace=True)])
        ds = [nexar_map(y[sel], p[strat][sel], g[sel], horizons)["mAP"] - nexar_map(y[sel], p["random"][sel], g[sel], horizons)["mAP"]
              for p in P]
        diffs.append(np.mean(ds))
    diffs = np.array(diffs)
    point = np.mean([nexar_map(y, p[strat], g, horizons)["mAP"] - nexar_map(y, p["random"], g, horizons)["mAP"] for p in P])
    return {"point": float(point), "ci95": [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))],
            "share_resamples_above_0": float((diffs > 0).mean()), "resamples": boot, "eval_videos": len(uv)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    run = Path(a.run)
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    seeds = [json.loads((run / f"seed_{k}.json").read_text(encoding="utf-8")) for k in range(cfg["seeds"])]
    budgets = cfg["budgets"]
    strategies = cfg["strategies"]
    from src.data.dataset_loader import load_dataset
    from src.utils.config import load_config
    from src.utils.config import resolve as v3res
    c = load_config()
    recs = {r.video_id: r for r in load_dataset(v3res(c["paths"]["annotations"]), v3res(c["paths"]["raw_dir"]))}
    curves = {s: [sd["strategies"][s]["curve"] for sd in seeds] for s in strategies}
    final = {s: np.array([cv[-1]["map"] for cv in curves[s]]) for s in strategies}
    auc = {s: np.array([np.trapezoid([x["map"] for x in cv], budgets) / (budgets[-1] - budgets[0]) for cv in curves[s]]) for s in strategies}
    pool = sorted({v for sd in seeds for s in strategies for v in sd["strategies"][s]["final_labelled"]})
    out = {"run": str(run), "config": cfg, "strategies": {}}
    for s in strategies:
        sel = [v for sd in seeds for v in sd["strategies"][s]["final_labelled"]]
        light = Counter(recs[v].meta.get("light_conditions") for v in sel)
        weather = Counter(recs[v].meta.get("weather") for v in sel)
        scoring = [r["scoring_s"] for sd in seeds for r in sd["strategies"][s]["rounds"]]
        row = {"final_map": {"per_seed": final[s].tolist(), "mean": float(final[s].mean()), "sd": float(final[s].std(ddof=1))},
               "auc_map": {"per_seed": auc[s].tolist(), "mean": float(auc[s].mean()), "sd": float(auc[s].std(ddof=1))},
               "map_by_budget_mean": [float(np.mean([cv[i]["map"] for cv in curves[s]])) for i in range(len(budgets))],
               "map_by_budget_sd": [float(np.std([cv[i]["map"] for cv in curves[s]], ddof=1)) for i in range(len(budgets))],
               "final_positive_share_mean": float(np.mean([cv[-1]["positive_share"] for cv in curves[s]])),
               "final_positives_mean": float(np.mean([cv[-1]["positives"] for cv in curves[s]])),
               "final_condition_combos_mean": float(np.mean([cv[-1]["condition_combos"] for cv in curves[s]])),
               "final_video_seconds_mean": float(np.mean([cv[-1]["video_seconds"] for cv in curves[s]])),
               "final_train_windows_mean": float(np.mean([cv[-1]["train_windows"] for cv in curves[s]])),
               "selection_scoring_seconds_total_per_seed": float(np.sum(scoring) / len(seeds)),
               "strategy_wall_seconds_per_seed": float(np.mean([sd["strategies"][s]["seconds"] for sd in seeds])),
               "light_share": {k: round(v / len(sel), 3) for k, v in light.items()},
               "weather_share": {k: round(v / len(sel), 3) for k, v in weather.items()}}
        if s != "random":
            row["paired_final_map_diff_vs_random"] = _stats(final[s] - final["random"])
            row["paired_auc_diff_vs_random"] = _stats(auc[s] - auc["random"])
            row["video_bootstrap_final_map_diff_vs_random"] = video_bootstrap(run, len(seeds), s, a.boot, cfg["eval_horizons_s"])
            ov = [len(set(sd["strategies"][s]["final_labelled"]) & set(sd["strategies"]["random"]["final_labelled"])) for sd in seeds]
            row["overlap_with_random_final_set_mean"] = float(np.mean(ov))
        out["strategies"][s] = row
    allpool_light = Counter(recs[v].meta.get("light_conditions") for v in pool)
    out["note"] = ("light/weather shares are over the union of all selected sets; pool-level reference is in config "
                   f"(pool positives {cfg['pool_positives']}/{cfg['pool_videos']} = {cfg['pool_positives'] / cfg['pool_videos']:.3f})")
    out["union_selected_light"] = dict(allpool_light)
    (run / "analysis.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    for s in strategies:
        r = out["strategies"][s]
        line = f"{s:<12} final mAP {r['final_map']['mean']:.4f} +- {r['final_map']['sd']:.4f}  AUC {r['auc_map']['mean']:.4f} +- {r['auc_map']['sd']:.4f}"
        if s != "random":
            d = r["paired_final_map_diff_vs_random"]
            b = r["video_bootstrap_final_map_diff_vs_random"]
            line += (f" | dfinal {d['mean']:+.4f} t95 [{d['t95_ci'][0]:+.4f}, {d['t95_ci'][1]:+.4f}] p_sign {d['sign_flip_p_two_sided']:.3f}"
                     f" ({d['seeds_positive']}/5 >0) | boot95 [{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}]")
        print(line)
    print(f"written {run / 'analysis.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
