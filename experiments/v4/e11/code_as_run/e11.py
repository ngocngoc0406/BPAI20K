"""E11 (N3-07A step 2): epistemic uncertainty (U-MI) and a perception-hard quota vs Top-p and Random (dev only, simulation).

Preregistration: docs/N3_07A_E11_PREREGISTRATION.md (hashes in experiments/v4/e11/e11_lock.json, written BEFORE the run).

Unit = (evaluation fold 1-4, seed 0-4). Every arm of a unit shares the candidate pool (dev_pool track S, features bit-identical to
E9/E10), the seed set (100 random frames), budgets 100 -> 3200, the sampler constraints (spacing 1 s, <= 4 per video per batch,
<= 8 per video in total), the 5-member FrameEnsemble configuration and the evaluation windows. Each arm has its own oracle fork.

Arms (cold start = fewer than 10 revealed dangerous frames -> rank by p_mean, as in E9/E10; degenerate model -> random):
  random      I1_random
  top_p       rank by p_mean
  mi          rank by U-MI (BALD mutual information of the 5 members)
  hard_quota  ceil(B/2) of each batch from perception-hard frames (small_far | empty, K2 proxies of frame_al.hard_groups)
              ranked by p_mean, the rest ranked by p_mean over all frames
Locked code is only imported, never modified (FrameStudy, dev_pool, EvalSet, FrameEnsemble, FrameSampler, uncertainty, evaluate).
Held-out videos are never loaded (FrameStudy raises HeldOutAccess).
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from safedrive_v4.frame_al.hard_groups import HardGroups, raw_proxies

ARMS = ("random", "top_p", "mi", "hard_quota")
BUDGETS = (100, 200, 400, 800, 1600, 3200)
FOLDS = (1, 2, 3, 4)
SEEDS = (0, 1, 2, 3, 4)
N_MEMBERS = 5
HARD = ("small_far", "empty")
QUOTA = 1 / 2
FPR = 0.10
OUT = Path("experiments/v4/e11")


def seed_keys(fold: int, seed: int) -> dict:
    return {"seed_set": 21000 + 100 * fold + seed, "selection": 22000 + 100 * fold + seed, "model": 23000 + seed}


def fit_groups(study) -> HardGroups:
    """K2 thresholds fitted label-free on every dev keyframe with t >= 1 s (same as step 1)."""
    ref = study.frames(study.dev, min_step=10)
    return HardGroups.fit(raw_proxies(study, ref.video_id, ref.step))


def _sha(x) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def run_unit(study, hg: HardGroups, fold: int, seed: int) -> tuple[dict, dict]:
    from safedrive_v4.frame_al.dev_pool import pool_candidates
    from safedrive_v4.n3_07a.evaluation import EvalSet, evaluate
    from safedrive_v4.n3_07a.model import FrameEnsemble
    from safedrive_v4.n3_07a.sampler import COLD_START_MIN_POSITIVES, FrameSampler
    from safedrive_v4.n3_07a.uncertainty import metrics

    t0 = time.perf_counter()
    keys = seed_keys(fold, seed)
    cs, oracle, _ = pool_candidates(study, fold, "S", check_features=True)
    es = EvalSet(study, fold)
    assert not set(es.videos) & set(cs.table.video_id)
    tab = cs.table
    hard_pool = hg.assign(raw_proxies(study, tab.video_id, tab.step))[list(HARD)].any(axis=1).values
    eval_groups = hg.assign(raw_proxies(study, es.video, [int(round(t * 10)) for t in es.t_end]))
    eval_hard = eval_groups[list(HARD)].any(axis=1).values
    pos = {f: i for i, f in enumerate(tab.frame_id)}
    vids = tab.video_id.values

    base = FrameSampler(tab, seed=keys["selection"])
    seed_ids = base.seed_set(BUDGETS[0], keys["seed_set"], base.init_state([]))
    out = {"fold": fold, "seed": seed, "seed_keys": keys, "n_candidates": len(tab), "candidate_digest": cs.digest(),
           "eval_set_sha256": es.sha, "pool_hard_share": float(hard_pool.mean()), "eval_hard_windows": int(eval_hard.sum()),
           "seed_set_sha256": _sha(seed_ids), "arms": {}}
    preds = {"y": es.y.astype(np.int8), "g": es.g.astype(str), "video": es.video.astype(str), "hard": eval_hard}
    for arm in ARMS:
        orc = oracle.fork()
        lab = dict(orc.reveal(seed_ids, 0))
        smp = FrameSampler(tab, seed=keys["selection"])
        state = smp.init_state(seed_ids)
        evals, rounds = [], []
        for r, b in enumerate(BUDGETS):
            known = [(f, y) for f, y in lab.items() if y is not None]
            ii = np.array([pos[f] for f, _ in known], int)
            y = np.array([v for _, v in known], int)
            ens = FrameEnsemble(N_MEMBERS, keys["model"]).fit(cs.X[ii], y, vids[ii])
            pe = ens.predict_samples(es.X).mean(0)
            preds[f"{arm}|{b}"] = pe.astype(np.float32)
            ev = evaluate(pe, es, ens.degenerate)
            yy = es.y
            thr = np.quantile(pe[yy == 0], 1 - FPR)
            hp = eval_hard & (yy == 1)
            ev["recall_fpr10"] = float((pe[yy == 1] >= thr).mean())
            ev["recall_fpr10_hard"] = float((pe[hp] >= thr).mean()) if hp.any() else None
            ev.update({"budget": b, "n_train": len(known), "train_pos": int(y.sum()),
                       "train_hard": int(hard_pool[ii].sum()), "degenerate": bool(ens.degenerate)})
            evals.append(ev)
            if r == len(BUDGETS) - 1:
                break
            B = BUDGETS[r + 1] - len(state.selected)
            npos = int(y.sum())
            if arm == "random" or ens.degenerate:
                sel, info = smp.select("I1_random", B, state, r + 1)
                mode = "random" if arm == "random" else "fallback_random"
            else:
                P = ens.predict_samples(cs.X)
                M = metrics(P)
                q = M["p_mean"]
                cold = npos < COLD_START_MIN_POSITIVES
                if arm == "mi" and not cold:
                    sel, info = smp.select("I2_uncertainty", B, state, r + 1, {"U": M["U-MI"], "q": q}, npos)
                    mode = "U-MI"
                elif arm == "hard_quota" and not cold:
                    nq = math.ceil(B * QUOTA)
                    uq = np.where(hard_pool, q, -1.0)
                    s1, _ = smp.select("I2_uncertainty", nq, state, r + 1, {"U": uq, "q": q}, npos)
                    # frames from the -1 tail (non-hard) can only appear if hard frames are exhausted; recorded
                    s2, info = smp.select("I2_uncertainty", B - len(s1), state, 100 + r + 1, {"U": q, "q": q}, npos)
                    sel = s1 + s2
                    mode = "hard_quota"
                else:
                    sel, info = smp.select("I2_uncertainty", B, state, r + 1, {"U": q, "q": q}, npos)
                    mode = "top_p" if arm == "top_p" else "cold_start_p"
            new = orc.reveal(sel, r + 1)
            lab.update(new)
            rounds.append({"round": r + 1, "mode": mode, "n": len(sel), "dangerous": sum(1 for v in new.values() if v == 1),
                           "hard": int(sum(hard_pool[pos[f]] for f in sel)), "shortfall": B - len(sel)})
        out["arms"][arm] = {"evals": evals, "rounds": rounds, "selected_sha256": _sha(state.selected)}
    out["seconds"] = round(time.perf_counter() - t0, 1)
    return out, preds


def auc_map(evals) -> float | None:
    """AUC-mAP exactly as E9/E10 (n3_07a.analysis.auc_log2: trapezoid over log2(budget), normalised)."""
    from safedrive_v4.n3_07a.analysis import auc_log2
    if any(e["mAP"] is None for e in evals):
        return None
    return float(auc_log2([e["budget"] for e in evals], [e["mAP"] for e in evals]))
