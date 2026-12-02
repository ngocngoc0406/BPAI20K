"""Stage-aware frame selection (design §2.1, §4, §7.2; milestone 3).

All selection goes through the LOCKED n3_07a.sampler.FrameSampler (spacing >= 1 s, <= 4 keyframes / video / batch, <= 8 / video /
run, blake2b tie-break). Nothing is re-implemented and no constraint is ever relaxed: when too few feasible candidates remain the
batch stops short and the result says so (`exhausted`, `shortfall`); the strategy is never switched silently.

Strategies:
  "uh"      the app default (approved decision 2). Stage decides the ranking:
              SEED        constrained random seed set (FrameSampler.seed_set, as E9)
              FALLBACK    constrained random (I1)            - the model learned a single class, there is no model score
              COLD_START  I2 path ranked by p_mean           - the sampler's registered cold-start rule (q = p_mean)
              U_H         I2 path ranked by U-H              - the locked uncertainty metric
  "random"  baseline arm: always I1 (any stage)
  "top_p"   research arm of direction R (approved decision 4): I2 path ranked by p_mean at every stage with a model
The sampler's own cold-start switch (n_revealed_positive < 10 -> q) is driven by the stage's n_pos; the result is cross-checked so a
COLD_START batch can never be recorded as U-H and vice versa.

Inputs are checked before selecting: no held-out video in the candidate table, scores aligned row-for-row with the candidates and
computed for the stage's model version, previously selected frames present in the candidate table.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from safedrive_v4.frame_al.stage import Stage
from safedrive_v4.n3_07a.sampler import COLD_START_MIN_POSITIVES, FrameSampler, Rules, State

STRATEGIES = ("uh", "random", "top_p")


class SelectionError(ValueError):
    pass


@dataclass
class SelectionResult:
    strategy: str
    stage: str                    # the model stage (decided by stage.py)
    selection_mode: str           # what actually ranked the batch: SEED | FALLBACK | COLD_START | U_H | TOP_P | RANDOM
    ranking_basis: str            # "random_seed" | "random" | "p_mean" | "U-H"
    sampler_strategy: str         # the locked sampler path actually called
    round_id: int
    seed: int
    budget: int
    selected: list                # frame ids in pick order
    exhausted: bool
    shortfall: int
    info: dict
    model_version: str | None
    model_sha256: str | None
    state_before: list = field(default_factory=list)     # frame ids already selected before this batch (for explanations)


def _ranking(strategy: str, stage_name: str) -> tuple[str, str]:
    if strategy == "random":
        return ("random_seed", "I1_random") if stage_name == Stage.SEED else ("random", "I1_random")
    if stage_name == Stage.SEED:
        return "random_seed", "I1_random"
    if stage_name == Stage.FALLBACK:
        return "random", "I1_random"
    if strategy == "top_p":
        return "p_mean", "I2_uncertainty"
    return ("p_mean", "I2_uncertainty") if stage_name == Stage.COLD_START else ("U-H", "I2_uncertainty")


def selection_mode(strategy: str, stage_name: str) -> str:
    if stage_name == Stage.SEED:
        return "SEED"
    if strategy == "random":
        return "RANDOM"
    if stage_name == Stage.FALLBACK:
        return "FALLBACK"
    if strategy == "top_p":
        return "TOP_P"
    return stage_name                                   # COLD_START | U_H


def select_batch(cand, stage, budget: int, round_id: int, seed: int, previously_selected: list | None = None,
                 scores=None, strategy: str = "uh", heldout_ids: frozenset | None = None, model=None,
                 rules: Rules | None = None) -> SelectionResult:
    """Select up to `budget` new keyframes. `previously_selected`: every frame already selected in this run (labelled or queued)."""
    if strategy not in STRATEGIES:
        raise SelectionError(f"unknown strategy {strategy}")
    if budget < 0:
        raise SelectionError("budget must be >= 0")
    table = cand.table
    if heldout_ids is None:
        from safedrive_v4.frame_al.heldout_guard import heldout_ids as _ho
        heldout_ids = _ho()
    bad = sorted(set(table.video_id) & set(heldout_ids))
    if bad:
        raise SelectionError(f"held-out video(s) in the candidate pool: {bad[:3]}")
    prev = list(previously_selected or [])
    ids = set(table.frame_id)
    unknown = [f for f in prev if f not in ids]
    if unknown:
        raise SelectionError(f"previously selected frame(s) not in the candidate pool: {unknown[:3]}")
    basis, path = _ranking(strategy, stage.name)
    sc = None
    if basis in ("p_mean", "U-H"):
        if scores is None:
            raise SelectionError(f"stage {stage.name} / strategy {strategy} needs model scores")
        if scores.model_version != stage.model_version:
            raise SelectionError("scores were computed by another model version than the stage's")
        if scores.stage != stage.name:
            raise SelectionError(f"scores were computed for stage {scores.stage}, not {stage.name}")
        if list(scores.table.frame_id) != list(table.frame_id):
            raise SelectionError("scores are not aligned row-for-row with the candidate table")
        sc = scores.table
    if model is not None and stage.model_version is not None and model.version != stage.model_version:
        raise SelectionError("model does not match the stage's model version")

    sampler = FrameSampler(table, rules, seed=seed)
    state = sampler.init_state(prev)
    if stage.name == Stage.SEED or (strategy == "random" and basis == "random_seed"):
        if prev:
            raise SelectionError("SEED stage with frames already selected")
        sel = sampler.seed_set(budget, seed, state)
        info = dict(state.rounds[-1])
        info["seed_set"] = True
    elif path == "I1_random":
        sel, info = sampler.select("I1_random", budget, state, round_id)
    else:
        p_mean = sc["p_mean"].values
        U = p_mean if basis == "p_mean" else sc["U-H"].values
        n_pos_signal = stage.n_pos if strategy == "uh" else COLD_START_MIN_POSITIVES   # top_p: U already = p_mean
        sel, info = sampler.select("I2_uncertainty", budget, state, round_id, {"U": U, "q": p_mean}, n_pos_signal)
        if strategy == "uh" and bool(info["cold_start"]) != (stage.name == Stage.COLD_START):
            raise SelectionError("sampler cold-start flag disagrees with the stage (would mislabel U-H / cold start)")
    msha = model.model_sha256 if model is not None else None
    return SelectionResult(strategy, stage.name, selection_mode(strategy, stage.name), basis, path, round_id, seed, budget, list(sel), bool(info["exhausted"]),
                           int(info["shortfall"]), info, stage.model_version, msha, prev)
