"""Phase A audit of E5 (post-hoc; reads E5 artefacts, dataset metadata and the feature caches; trains NO model, uses NO held-out,
changes nothing). Recomputes, per strategy / seed / budget, the composition of the training set exactly as E5 drew it
(train_samples with the same generator seeds), so normal-window coverage is measured, not estimated.

Outputs experiments/v4/e5_audit.json with, per strategy and budget (mean and SD over 5 seeds):
  event share of labelled videos; training windows by kind (positive / hard negative / dense negative);
  scene diversity (distinct light x weather x scene combos, Shannon entropy of combos); night (Dark) and twilight coverage;
  learning curve; cold-start change (mAP at budget 80 minus 40);
and across the 25 strategy x seed runs: the Spearman correlation between composition variables and final mAP / AUC
(observational association only; NOT causal).
Usage: python -m safedrive_v4.evaluation.e5_audit
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

RUN = "experiments/v4/annotation_e5_declared_20261129_094015"


def _entropy(c: Counter) -> float:
    p = np.array(list(c.values()), float)
    p /= p.sum()
    return float(-(p * np.log(p)).sum())


def _spearman(a, b) -> float:
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> int:
    from run_ew_study import Study
    from safedrive_v4.config import resolve
    from safedrive_v4.evaluation.ablation import LABELS
    from src.prediction.windows import train_samples
    run = resolve(RUN)
    cfg_run = json.loads((run / "config.json").read_text(encoding="utf-8"))
    seeds = [json.loads((run / f"seed_{k}.json").read_text(encoding="utf-8")) for k in range(cfg_run["seeds"])]
    st = Study("full", False)
    cfg = st.cfg_for(LABELS)
    budgets = cfg_run["budgets"]
    pool = [v for v in st.dev if st.fold[v] != 0]
    meta = lambda v: st.recs[v].meta  # noqa: E731
    combo = lambda v: (meta(v).get("light_conditions"), meta(v).get("weather"), meta(v).get("scene"))  # noqa: E731
    pool_ref = {"videos": len(pool), "event_share": float(np.mean([st.recs[v].label for v in pool])),
                "dark_share": float(np.mean([meta(v).get("light_conditions") == "Dark" for v in pool])),
                "twilight_share": float(np.mean([meta(v).get("light_conditions") == "Twilight" for v in pool])),
                "rain_share": float(np.mean([meta(v).get("weather") == "Rain" for v in pool])),
                "combos": len({combo(v) for v in pool}), "combo_entropy": _entropy(Counter(combo(v) for v in pool))}
    out = {"run": RUN, "note": "post-hoc audit; observational; no model trained", "pool_reference": pool_ref, "strategies": {}}
    runs = []
    for s in cfg_run["strategies"]:
        per_b = {b: [] for b in budgets}
        for sd in seeds:
            seed = sd["seed"]
            order = [list(sd["seed_set"])] + [r["selected"] for r in sd["strategies"][s]["rounds"]]
            labelled = []
            for i, b in enumerate(budgets):
                labelled += order[i]
                assert len(labelled) == b
                tr = sum((train_samples([st.recs[v] for v in labelled], st.feats, cfg, np.random.default_rng(600 + seed)) for _ in range(2)), [])
                assert len(tr) == sd["strategies"][s]["curve"][i]["train_windows"], "composition does not reproduce E5"
                kinds = Counter(x.group if x.label == 0 else "pos" for x in tr)
                c = Counter(combo(v) for v in labelled)
                per_b[b].append({"event_share": float(np.mean([st.recs[v].label for v in labelled])),
                                 "pos_windows": kinds.get("pos", 0), "hardneg_windows": kinds.get("hardneg", 0),
                                 "dense_neg_windows": kinds.get("neg", 0), "neg_share_windows": 1 - kinds.get("pos", 0) / len(tr),
                                 "combos": len(c), "combo_entropy": _entropy(c),
                                 "dark": sum(meta(v).get("light_conditions") == "Dark" for v in labelled),
                                 "twilight": sum(meta(v).get("light_conditions") == "Twilight" for v in labelled),
                                 "rain": sum(meta(v).get("weather") == "Rain" for v in labelled),
                                 "map": sd["strategies"][s]["curve"][i]["map"]})
            fin = per_b[budgets[-1]][-1]
            curve = [x["map"] for x in (per_b[b][-1] for b in budgets)]
            runs.append({"strategy": s, "seed": seed, "final_map": fin["map"],
                         "auc": float(np.trapezoid(curve, budgets) / (budgets[-1] - budgets[0])),
                         "event_share": fin["event_share"], "neg_share_windows": fin["neg_share_windows"],
                         "combos": fin["combos"], "combo_entropy": fin["combo_entropy"], "dark": fin["dark"],
                         "mean_event_share": float(np.mean([per_b[b][-1]["event_share"] for b in budgets])),
                         "mean_neg_share_windows": float(np.mean([per_b[b][-1]["neg_share_windows"] for b in budgets])),
                         "mean_combo_entropy": float(np.mean([per_b[b][-1]["combo_entropy"] for b in budgets]))})
        agg = {}
        for b in budgets:
            rows = per_b[b]
            agg[str(b)] = {k: {"mean": float(np.mean([r[k] for r in rows])), "sd": float(np.std([r[k] for r in rows], ddof=1))}
                           for k in rows[0]}
        maps = np.array([[r["map"] for r in per_b[b]] for b in budgets])     # budgets x seeds
        out["strategies"][s] = {"by_budget": agg,
                                "cold_start_delta_80_minus_40": {"per_seed": (maps[1] - maps[0]).tolist(), "mean": float((maps[1] - maps[0]).mean())},
                                "seeds_dropping_at_80": int(((maps[1] - maps[0]) < 0).sum())}
    keys = ["event_share", "neg_share_windows", "combos", "combo_entropy", "dark", "mean_event_share", "mean_neg_share_windows", "mean_combo_entropy"]
    out["association_25_runs"] = {k: {"spearman_with_final_map": _spearman([r[k] for r in runs], [r["final_map"] for r in runs]),
                                      "spearman_with_auc": _spearman([r[k] for r in runs], [r["auc"] for r in runs])} for k in keys}
    out["association_note"] = ("Spearman over 25 strategy x seed runs; runs of one strategy share its selection rule, so the runs "
                               "are not independent and strategy is a confounder. Descriptive only.")
    out["runs"] = runs
    resolve("experiments/v4/e5_audit.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    for s, r in out["strategies"].items():
        f = r["by_budget"][str(budgets[-1])]
        print(f"{s:<12} event {f['event_share']['mean']:.3f} negwin {f['neg_share_windows']['mean']:.3f} "
              f"dense_neg {f['dense_neg_windows']['mean']:.0f} pos {f['pos_windows']['mean']:.0f} hardneg {f['hardneg_windows']['mean']:.0f} "
              f"combos {f['combos']['mean']:.1f} H {f['combo_entropy']['mean']:.3f} dark {f['dark']['mean']:.1f} twi {f['twilight']['mean']:.1f} "
              f"rain {f['rain']['mean']:.1f} | cold80-40 {r['cold_start_delta_80_minus_40']['mean']:+.4f} drop {r['seeds_dropping_at_80']}/5")
    print("pool", pool_ref)
    for k, v in out["association_25_runs"].items():
        print(f"  {k:<24} rho(final) {v['spearman_with_final_map']:+.2f}  rho(auc) {v['spearman_with_auc']:+.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
