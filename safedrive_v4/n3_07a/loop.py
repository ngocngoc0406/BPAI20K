"""One E9 unit = (evaluation fold, seed): the same pool, seed set and budgets for every strategy.

Order inside a round (label-reveal timing): train on REVEALED labels -> score every candidate -> select -> reveal the selected.
The sampler never sees the oracle; unknown labels (track R) are never used as negatives (they are dropped from training).
`evaluate=False` (pilot) computes no performance metric at all.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from safedrive_v4.n3_07a import features as F
from safedrive_v4.n3_07a import uncertainty as U
from safedrive_v4.n3_07a.model import FrameEnsemble
from safedrive_v4.n3_07a.sampler import STRATEGIES, FrameSampler, State, rk

BUDGETS = (100, 200, 400, 800, 1600, 3200)


def seeds_for(eval_fold: int, seed: int) -> dict:
    return {"seed_set": 11000 + 100 * eval_fold + seed, "selection": 12000 + 100 * eval_fold + seed, "model": 13000 + seed}


def prepare(study, eval_fold: int, track: str = "S", decoded: dict | None = None, mode: str = "e9",
            require_blur: bool = True) -> dict:
    """require_blur=True (main experiment, protocol lock §7): the decoded Laplacian variance must exist for EVERY candidate,
    otherwise an error is raised (never silently dropped). The resource pilot passes require_blur=False and reports it."""
    if decoded is None and require_blur:
        from safedrive_v4.n3_07a.decoded import load
        decoded = load()
    t0 = time.perf_counter()
    cand, oracle = study.candidate_pool(eval_fold, track, mode=mode)
    prev = cand.assign(step=cand.step - 5)
    has_prev = (prev.step.values >= 0) & (cand.t.values - 0.5 >= 1.0 - 1e-6)
    prev = prev[has_prev]
    t1 = time.perf_counter()
    Xc = F.frame_matrix(study, cand)
    Xp = F.frame_matrix(study, prev) if len(prev) else np.zeros((0, Xc.shape[1]), np.float32)
    t2 = time.perf_counter()
    emb = F.Embedding().fit(Xc)
    Z = emb.transform(Xc)
    t3 = time.perf_counter()
    prox = F.cache_proxies(study, cand)
    clip = F.clip_rarity(study, sorted(set(cand.video_id)))
    parts = [rk(np.array([clip[v] for v in cand.video_id])) * 0.5]
    frame_terms = [rk(-prox.brightness_cache.values), rk(prox.n_tracks.values), rk(-np.nan_to_num(prox.min_box_area.values, nan=1.0))]
    lap_cov = 0.0
    if decoded:
        lap = np.array([decoded.get(fid, (np.nan, np.nan, np.nan))[1] for fid in cand.frame_id])
        lap_cov = float(np.isfinite(lap).mean())
        if lap_cov == 1.0:
            frame_terms.append(rk(-lap))
    if require_blur and lap_cov < 1.0:
        raise RuntimeError(f"decoded blur proxy covers only {lap_cov:.3f} of the candidates (protocol requires 1.0)")
    R = parts[0] + 0.5 * np.mean(frame_terms, axis=0)
    t4 = time.perf_counter()
    return {"cand": cand, "oracle": oracle, "Xc": Xc, "Xp": Xp, "has_prev": has_prev, "Z": Z, "R": R, "proxies": prox,
            "blur_in_R": lap_cov == 1.0, "decoded_coverage": lap_cov,
            "timing_s": {"candidates": t1 - t0, "features": t2 - t1, "embedding": t3 - t2, "proxies_rarity": t4 - t3}}


MODEL_CONFIG = {"kind": "lgbm", "params": "src.prediction.light_models.GBM_PARAMS['lgbm'] (v3)", "class": "FrameEnsemble",
                "bootstrap": "videos, single-class redraw <= 50"}


def run_unit(study, eval_fold: int, seed: int, prep: dict, strategies=STRATEGIES, budgets=BUDGETS, primary_u: str = "U-H",
             n_members: int = 5, evaluate: bool = False, eval_set=None) -> dict:
    """At every budget point b: train on the revealed labels of the b labelled frames -> evaluate (if requested) -> score every
    candidate -> select up to the next budget point -> reveal. The model of the last budget point is trained after the last reveal.
    Exhaustion: the strategy stops; `exhausted_at` = first budget point not reached (the analysis drops that point and later ones
    for ALL strategies of the unit, protocol lock §2)."""
    if evaluate and eval_set is None:
        raise ValueError("evaluate=True needs the evaluation set of the fold (EvalSet)")
    if eval_set is not None:
        assert eval_set.eval_fold == eval_fold
        assert not set(eval_set.videos) & set(prep["cand"].video_id), "evaluation video in the candidate pool"
    cand, Xc, Xp, Z = prep["cand"], prep["Xc"], prep["Xp"], prep["Z"]
    hp = prep["has_prev"]
    sd = seeds_for(eval_fold, seed)
    sampler = FrameSampler(cand, seed=sd["selection"])
    seed_ids = sampler.seed_set(budgets[0], sd["seed_set"], State())
    pos = sampler.pos
    out = {"eval_fold": eval_fold, "seed": seed, "seeds": sd, "seed_set": seed_ids, "primary_u": primary_u, "budgets": list(budgets),
           "n_members": n_members, "model": MODEL_CONFIG, "eval_set_sha256": eval_set.sha if eval_set is not None else None,
           "strategies": {}}
    for strat in strategies:
        oracle = prep["oracle"].fork()
        state = sampler.init_state(seed_ids)
        lab = oracle.reveal(seed_ids, 0)
        rounds, evals, preds = [], [], {}
        exhausted_at = None
        if len(seed_ids) < budgets[0]:
            exhausted_at = budgets[0]
        for r, b in enumerate(budgets):
            if exhausted_at is not None:
                break
            t0 = time.perf_counter()
            known = [(f, y) for f, y in lab.items() if y is not None]
            ii = np.array([pos[f] for f, _ in known], dtype=int)
            y = np.array([y for _, y in known], dtype=int)
            ens = FrameEnsemble(n_members, sd["model"]).fit(Xc[ii], y, cand.video_id.values[ii])
            t1 = time.perf_counter()
            if evaluate:
                from safedrive_v4.n3_07a.evaluation import evaluate as ev_metrics
                pe = ens.predict_samples(eval_set.X).mean(0)
                evals.append({"budget": b, "n_labelled": len(state.selected), "n_train": int(len(ii)),
                              "train_positives": int(y.sum()), "degenerate_model": ens.degenerate,
                              **ev_metrics(pe, eval_set, ens.degenerate)})
                preds[str(b)] = pe.astype(np.float32)
            if r == len(budgets) - 1:
                break
            b_next = budgets[r + 1]
            P = ens.predict_samples(Xc)
            Pp = ens.predict_samples(Xp) if len(Xp) else None
            pprev = np.zeros(len(cand))
            if Pp is not None:
                pprev[hp] = Pp.mean(0)
            neg_ii = np.array([pos[f] for f, v in lab.items() if v == 0], dtype=int)
            tau = U.operational_tau(P.mean(0)[neg_ii] if len(neg_ii) else [])
            M = U.metrics(P, tau, pprev, hp)
            t2 = time.perf_counter()
            labelled_z = Z[[pos[f] for f in state.selected]]
            sel, info = sampler.select(strat, b_next - len(state.selected), state, r + 1,
                                       {"U": M[primary_u], "q": M["p_mean"], "R": prep["R"], "z": Z},
                                       oracle.n_revealed_positive(), labelled_z)
            t3 = time.perf_counter()
            lab.update(oracle.reveal(sel, r + 1))
            rounds.append({**info, "budget_after": len(state.selected), "tau": tau, "degenerate_model": ens.degenerate,
                           "bootstrap_redraws": ens.redraws, "revealed_positive": oracle.n_revealed_positive(),
                           "revealed_unknown": sum(1 for v in lab.values() if v is None), "selected_ids": sel,
                           "time_train_s": t1 - t0, "time_uncertainty_s": t2 - t1, "time_select_s": t3 - t2})
            if info["exhausted"]:
                exhausted_at = b_next
        out["strategies"][strat] = {"rounds": rounds, "evals": evals, "eval_predictions": preds, "exhausted_at": exhausted_at,
                                    "audit": sampler.audit(state), "final_n": len(state.selected), "selected": list(state.selected),
                                    "reveal_log": oracle.log}
    return out
