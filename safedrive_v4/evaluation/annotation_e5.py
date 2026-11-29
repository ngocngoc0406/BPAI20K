"""E5: active annotation vs random sampling under the same annotation budget (DEV only; the oracle is the EXISTING human Nexar
clip label; no new label is created and the held-out set is not used).

Setup: evaluation set = dev fold 0 (its v3-protocol evaluation windows); pool = dev folds 1-4. Each strategy starts from the same
random seed set (40 videos), then selects 40 videos per round up to 360, "annotates" them by revealing their existing Nexar label,
retrains a research LightGBM (3 bagged members, v3 features, v3 labels L7) and evaluates window mAP on fold 0.
Reported per strategy and budget (5 seeds): eval mAP, share of positive (event) videos selected, number of distinct condition
combinations covered; paired difference to random for the area under the mAP curve.

--sampler declared  (default; the protocol declared and run first): two training draws, each with a fresh generator seeded
                    600+seed, so the two draws are IDENTICAL (a deviation from the v3 recipe found on 2026-11-29; it applies to
                    every strategy equally)
--sampler v3        sensitivity run declared on 2026-11-29 before its results: three draws from ONE shared generator, as in v3
Outputs (never overwritten): <out>/config.json, <out>/seed_<k>.json (curves, selected ids per round, timings),
<out>/preds_seed_<k>.npz (final-budget eval predictions per strategy), <out>/summary.json.
Usage: python -m safedrive_v4.evaluation.annotation_e5 [--seeds 5] [--strategies random,uncertainty] [--sampler declared|v3]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from safedrive_v4.annotation.active import STRATEGIES, model_scores, rarity_scores, select  # noqa: E402
from safedrive_v4.config import resolve  # noqa: E402


def _git() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed-size", type=int, default=40)
    ap.add_argument("--batch", type=int, default=40)
    ap.add_argument("--budget", type=int, default=360)
    ap.add_argument("--strategies", default=",".join(STRATEGIES))
    ap.add_argument("--sampler", choices=("declared", "v3"), default="declared")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    strategies = [s for s in a.strategies.split(",") if s]
    assert strategies[0] == "random" and set(strategies) <= set(STRATEGIES), "random must be first (reference)"
    from safedrive_v4.evaluation.ablation import LABELS, V3_GROUPS, V4Study
    from safedrive_v4.evaluation.precompute import load_channels
    from safedrive_v4.features.graph_features import KG_FEATURES
    from src.evaluation.metrics import nexar_map
    from src.prediction.light_models import GBM_PARAMS, BaggedEnsemble
    from src.prediction.windows import train_samples
    out = Path(a.out) if a.out else resolve(f"experiments/v4/annotation_e5_{a.sampler}_{datetime.now():%Y%m%d_%H%M%S}")
    out.mkdir(parents=True, exist_ok=False)
    st = V4Study(False)
    cfg = st.cfg_for(LABELS)
    ev = st.oof_ev[0]
    Xe, ye = st.matrix(ev, 1.0, V3_GROUPS)
    ge = np.array([s.group for s in ev])
    ev_vids = sorted({s.video_id for s in ev})
    pool_all = [v for v in st.dev if st.fold[v] != 0]
    # leakage guards: pool, evaluation and held-out are disjoint
    held = set(st.test) | set(st.test_ext)
    assert not set(pool_all) & set(ev_vids), "evaluation video in the pool"
    assert not (set(pool_all) | set(ev_vids)) & held, "held-out video used"
    assert set(ev_vids) <= {v for v in st.dev if st.fold[v] == 0}
    times_of = {v: st.feats[v].times for v in pool_all}
    cols = [KG_FEATURES.index(f"kg_rule_{r}") for r in ("r01", "r04", "r05")]
    rule_rate = {v: float((load_channels(v, st.v4cfg)["kg"][:, cols] > 0).mean()) for v in pool_all}
    rar_all = rarity_scores(pool_all, st.recs, rule_rate)        # label-free: metadata + rule firing rates
    combo = {v: (st.recs[v].meta.get("light_conditions"), st.recs[v].meta.get("weather"), st.recs[v].meta.get("scene")) for v in pool_all}
    dur = {v: float(st.feats[v].times[-1]) for v in pool_all}
    budgets = list(range(a.seed_size, a.budget + 1, a.batch))
    config = {"argv": sys.argv, "sampler": a.sampler, "seeds": a.seeds, "seed_size": a.seed_size, "batch": a.batch, "budget": a.budget,
              "budgets": budgets, "strategies": strategies, "pool_videos": len(pool_all), "pool_positives": int(sum(st.recs[v].label for v in pool_all)),
              "eval_videos": len(ev_vids), "eval_windows": len(ev), "eval_positive_windows": int(ye.sum()), "held_out_videos_excluded": len(held),
              "labels": LABELS, "groups": V3_GROUPS, "model": {"kind": "lgbm", "members": 3, "params": GBM_PARAMS["lgbm"]},
              "train_draws": 2 if a.sampler == "declared" else 3, "uncertainty_stride_steps": 10, "eval_horizons_s": st.cfg["windows"]["eval_horizons_s"],
              "git_commit": _git(), "started": datetime.now().isoformat(timespec="seconds"),
              "pool_hash": hashlib.sha256(",".join(pool_all).encode()).hexdigest()[:16],
              "eval_hash": hashlib.sha256(",".join(ev_vids).encode()).hexdigest()[:16]}
    (out / "config.json").write_text(json.dumps(config, indent=1, default=str), encoding="utf-8")
    res = {s: [] for s in strategies}
    t0 = time.perf_counter()
    for seed in range(a.seeds):
        rng0 = np.random.default_rng(1000 + seed)
        seed_set = list(rng0.choice(pool_all, a.seed_size, replace=False))
        seed_out, preds = {"seed": seed, "seed_set": seed_set, "strategies": {}}, {}
        for strat in strategies:
            ts = time.perf_counter()
            rng = np.random.default_rng(2000 + seed)
            labelled = list(seed_set)
            curve, rounds = [], []
            while True:
                tr0 = time.perf_counter()
                recs = [st.recs[v] for v in labelled]
                if a.sampler == "declared":
                    tr = sum((train_samples(recs, st.feats, cfg, np.random.default_rng(600 + seed)) for _ in range(2)), [])
                else:
                    r2 = np.random.default_rng(600 + seed)
                    tr = sum((train_samples(recs, st.feats, cfg, r2) for _ in range(3)), [])
                X, y = st.matrix(tr, 1.0, V3_GROUPS)
                ens = BaggedEnsemble("lgbm", 3, seed=300 + seed).fit(X, y, np.array([s.video_id for s in tr]))
                pe = ens.predict_proba(Xe)
                m = nexar_map(ye, pe, ge, st.cfg["windows"]["eval_horizons_s"])["mAP"]
                curve.append({"budget": len(labelled), "map": float(m), "positive_share": float(np.mean([st.recs[v].label == 1 for v in labelled])),
                              "positives": int(sum(st.recs[v].label for v in labelled)), "condition_combos": len({combo[v] for v in labelled}),
                              "video_seconds": float(sum(dur[v] for v in labelled)), "train_windows": len(tr), "train_s": time.perf_counter() - tr0})
                if len(labelled) >= a.budget:
                    preds[strat] = pe
                    break
                pool = [v for v in pool_all if v not in set(labelled)]
                idx = [pool_all.index(v) for v in pool]
                unc = dis = None
                sc0 = time.perf_counter()
                if strat in ("uncertainty", "disagreement", "hybrid"):
                    unc, dis = model_scores(ens.members, lambda v, t: st.matrix_video(v, t, 1.0, V3_GROUPS), pool, times_of, stride=10)
                pick = select(strat, pool, a.batch, rng, unc, dis, rar_all[idx])
                assert not set(pick) & set(labelled) and len(pick) == a.batch
                rounds.append({"budget_before": len(labelled), "selected": pick, "scoring_s": time.perf_counter() - sc0})
                labelled += pick
            res[strat].append(curve)
            seed_out["strategies"][strat] = {"curve": curve, "rounds": rounds, "final_labelled": labelled, "seconds": time.perf_counter() - ts}
            print(f"seed {seed} {strat:<12} final mAP {curve[-1]['map']:.3f} pos {curve[-1]['positive_share']:.2f} "
                  f"combos {curve[-1]['condition_combos']}  {time.perf_counter() - t0:.0f}s", flush=True)
        (out / f"seed_{seed}.json").write_text(json.dumps(seed_out, indent=1, default=float), encoding="utf-8")
        np.savez_compressed(out / f"preds_seed_{seed}.npz", y=ye, g=ge, vids=np.array([s.video_id for s in ev]), **preds)
    auc = {s: np.array([np.trapezoid([c["map"] for c in cv], budgets) / (budgets[-1] - budgets[0]) for cv in res[s]]) for s in strategies}
    summ = {}
    for s in strategies:
        d = auc[s] - auc["random"]
        summ[s] = {"auc_map_mean": float(auc[s].mean()), "final_map_per_seed": [cv[-1]["map"] for cv in res[s]],
                   "final_map_mean": float(np.mean([cv[-1]["map"] for cv in res[s]])),
                   "final_positive_share_mean": float(np.mean([cv[-1]["positive_share"] for cv in res[s]])),
                   "final_condition_combos_mean": float(np.mean([cv[-1]["condition_combos"] for cv in res[s]])),
                   "auc_diff_vs_random_per_seed": d.tolist(), "seeds_better_than_random": int((d > 0).sum())}
    (out / "summary.json").write_text(json.dumps({"config": config, "summary": summ, "minutes": (time.perf_counter() - t0) / 60},
                                                 indent=1, default=float), encoding="utf-8")
    print(json.dumps(summ, indent=1))
    print(f"artefacts: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
