"""Milestone 3: stage-aware selection (safedrive_v4/frame_al/selection.py). Labels are Nexar dev statuses used as test fixtures."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from safedrive_v4.frame_al import candidates as C
from safedrive_v4.frame_al import scoring as S
from safedrive_v4.frame_al.selection import SelectionError, select_batch
from safedrive_v4.frame_al.stage import Stage, StageDecision, decide
from safedrive_v4.n3_07a.labels import label_of
from safedrive_v4.n3_07a.sampler import FrameSampler, tiebreak

NO_HO = frozenset()


@pytest.fixture(scope="module")
def study():
    from safedrive_v4.n3_07a.data import FrameStudy
    return FrameStudy()


@pytest.fixture(scope="module")
def cand(study):
    ev = [v for v in sorted(study.dev) if study.recs[v].label == 1][:25]
    nm = [v for v in sorted(study.dev) if study.recs[v].label == 0][:25]
    return C.from_dev_cache(study, ev + nm)


@pytest.fixture(scope="module")
def known(study, cand):
    st = study.status_table(cand.table)
    return [(f, v, label_of(st[f])) for f, v in zip(cand.table.frame_id, cand.table.video_id) if label_of(st[f]) is not None]


def _ts(known, n_pos, n_neg):
    pos = [S.TrainingLabel(f, v, 1, "accepted", "nexar-interval-v1", "nexar_dev") for f, v, y in known if y == 1][:n_pos]
    neg = [S.TrainingLabel(f, v, 0, "accepted", "nexar-interval-v1", "nexar_dev") for f, v, y in known if y == 0][:n_neg]
    return S.TrainingSet(pos + neg)


@pytest.fixture(scope="module")
def staged(cand, known):
    """(stage, model, scores, training) for each of the four stages."""
    out = {Stage.SEED: (decide(None, S.TrainingSet([])), None, None, S.TrainingSet([]))}
    for name, (p, n) in {Stage.FALLBACK: (0, 80), Stage.COLD_START: (9, 120), Stage.U_H: (14, 150)}.items():
        ts = _ts(known, p, n)
        mv = S.train(ts, cand)
        stg = decide(mv, ts)
        assert stg.name == name
        sc = S.score(mv, cand, stg, ts) if name != Stage.FALLBACK else None
        out[name] = (stg, mv, sc, ts)
    return out


def _run(cand, staged, name, budget=40, rnd=1, seed=7, prev=None, strategy="uh"):
    stg, mv, sc, _ = staged[name]
    return select_batch(cand, stg, budget, rnd, seed, prev, sc, strategy, NO_HO, mv)


# ------------------------------------------------------------------ stage -> ranking
def test_each_stage_uses_its_registered_ranking(cand, staged):
    seed = _run(cand, staged, Stage.SEED, 30)
    assert seed.ranking_basis == "random_seed" and seed.sampler_strategy == "I1_random" and seed.info["seed_set"]
    fb = _run(cand, staged, Stage.FALLBACK, 30, prev=seed.selected)
    assert fb.ranking_basis == "random" and fb.sampler_strategy == "I1_random" and fb.model_sha256 is None
    for name, col in ((Stage.COLD_START, "p_mean"), (Stage.U_H, "U-H")):
        r = _run(cand, staged, name, 30, prev=seed.selected)
        assert r.ranking_basis == col and r.sampler_strategy == "I2_uncertainty"
        assert r.info["cold_start"] == (name == Stage.COLD_START)
        sc = staged[name][2].table
        s = FrameSampler(cand.table, seed=7)
        ok = s.feasible(s.init_state(seed.selected))
        tb = tiebreak(7, 1, s.ids)
        first = np.lexsort((tb, -sc[col].values))
        assert r.selected[0] == s.ids[first[ok[first]][0]]                       # the top feasible frame of that ranking


def test_cold_start_is_never_recorded_as_uh_and_mismatch_is_refused(cand, staged):
    r = _run(cand, staged, Stage.COLD_START, 20)
    assert r.stage == Stage.COLD_START and r.ranking_basis == "p_mean" and r.ranking_basis != "U-H"
    stg, mv, sc, _ = staged[Stage.COLD_START]
    fake = StageDecision(Stage.U_H, "forged", stg.model_version, stg.n_pos, stg.n_neg)          # U_H label with n_pos < 10
    with pytest.raises(SelectionError, match="cold-start flag"):
        select_batch(cand, fake, 20, 1, 7, None, replace(sc, stage=Stage.U_H), "uh", NO_HO, mv)


def test_random_and_top_p_arms(cand, staged):
    for name in (Stage.SEED, Stage.FALLBACK, Stage.COLD_START, Stage.U_H):
        r = _run(cand, staged, name, 20, strategy="random")
        assert r.sampler_strategy == "I1_random"
    cs, uh = _run(cand, staged, Stage.COLD_START, 30, strategy="top_p"), _run(cand, staged, Stage.COLD_START, 30)
    assert cs.selected == uh.selected and cs.ranking_basis == "p_mean"                  # identical while n_pos < 10 (design §7.2)
    tp = _run(cand, staged, Stage.U_H, 30, strategy="top_p")
    assert tp.ranking_basis == "p_mean" and tp.info["cold_start"] is False


# ------------------------------------------------------------------ determinism
def test_deterministic_and_seed_sensitive(cand, staged):
    for name in (Stage.SEED, Stage.FALLBACK, Stage.COLD_START, Stage.U_H):
        assert _run(cand, staged, name).selected == _run(cand, staged, name).selected
    assert _run(cand, staged, Stage.SEED, seed=1).selected != _run(cand, staged, Stage.SEED, seed=2).selected
    assert _run(cand, staged, Stage.FALLBACK, seed=1).selected != _run(cand, staged, Stage.FALLBACK, seed=2).selected


# ------------------------------------------------------------------ constraints
def test_constraints_budget_and_caps_over_several_rounds(cand, staged):
    sel = _run(cand, staged, Stage.SEED, 50).selected
    rounds = []
    for rnd, (name, b) in enumerate([(Stage.COLD_START, 80), (Stage.U_H, 120), (Stage.U_H, 150)], start=1):
        r = _run(cand, staged, name, b, rnd=rnd, prev=sel)
        assert len(r.selected) <= b and r.info["max_per_video_in_batch"] <= 4
        assert not set(r.selected) & set(sel)
        rounds.append(r)
        sel = sel + r.selected
    s = FrameSampler(cand.table)
    assert s.audit(s.init_state(sel)) == {"spacing": 0, "total_cap": 0, "duplicates": 0}
    t = cand.table.set_index("frame_id")
    per_video = t.loc[sel].groupby("video_id").t.apply(lambda x: (len(x), np.diff(np.sort(x.values)).min() if len(x) > 1 else 9))
    assert all(n <= 8 and d >= 1.0 - 1e-9 for n, d in per_video)


def test_too_few_candidates_is_reported_never_relaxed(cand, staged):
    one = cand.table.video_id.iloc[0]
    m = (cand.table.video_id == one).values
    small = C.CandidateSet(cand.table[m].reset_index(drop=True), cand.X[m], cand.source, cand.kind)
    seed = select_batch(small, staged[Stage.SEED][0], 50, 0, 3, None, None, "uh", NO_HO)
    assert len(seed.selected) == 4 and seed.exhausted and seed.shortfall == 46            # per-batch cap 4 kept
    r2 = select_batch(small, staged[Stage.FALLBACK][0], 50, 1, 3, seed.selected, None, "uh", NO_HO)
    assert len(r2.selected) == 4 and r2.sampler_strategy == "I1_random"                    # cumulative 8 reached
    r3 = select_batch(small, staged[Stage.FALLBACK][0], 50, 2, 3, seed.selected + r2.selected, None, "uh", NO_HO)
    assert r3.selected == [] and r3.exhausted and r3.shortfall == 50 and r3.strategy == "uh"   # no silent change of strategy


def test_empty_pool_and_zero_budget(cand, staged):
    empty = C.CandidateSet(cand.table.iloc[0:0].reset_index(drop=True), cand.X[:0], cand.source, cand.kind)
    r = select_batch(empty, staged[Stage.SEED][0], 10, 0, 1, None, None, "uh", NO_HO)
    assert r.selected == [] and r.exhausted and r.shortfall == 10
    assert _run(cand, staged, Stage.U_H, 0).selected == []


# ------------------------------------------------------------------ invalid inputs
def test_held_out_or_invalid_candidates_are_refused(cand, staged):
    from safedrive_v4.frame_al.heldout_guard import heldout_ids
    stg, mv, sc, _ = staged[Stage.U_H]
    v0 = cand.table.video_id.iloc[0]
    with pytest.raises(SelectionError, match="held-out"):
        select_batch(cand, stg, 10, 1, 1, None, sc, "uh", frozenset({v0}), mv)
    select_batch(cand, stg, 10, 1, 1, None, sc, "uh", None, mv)                           # real held-out list: dev pool is clean
    assert not set(cand.table.video_id) & heldout_ids()
    with pytest.raises(SelectionError, match="not in the candidate pool"):
        select_batch(cand, stg, 10, 1, 1, ["zz@00010"], sc, "uh", NO_HO, mv)
    with pytest.raises(SelectionError, match="aligned"):
        select_batch(cand, stg, 10, 1, 1, None, replace(sc, table=sc.table.iloc[::-1]), "uh", NO_HO, mv)
    with pytest.raises(SelectionError, match="another model version"):
        select_batch(cand, stg, 10, 1, 1, None, replace(sc, model_version="fm-other"), "uh", NO_HO, mv)
    with pytest.raises(SelectionError, match="needs model scores"):
        select_batch(cand, stg, 10, 1, 1, None, None, "uh", NO_HO, mv)
    with pytest.raises(SelectionError, match="SEED stage"):
        select_batch(cand, staged[Stage.SEED][0], 10, 0, 1, [cand.table.frame_id.iloc[0]], None, "uh", NO_HO)


def test_selection_never_sees_labels(cand):
    with pytest.raises(C.ProtocolError):
        C.CandidateSet(cand.table.assign(status="x"), cand.X, cand.source, cand.kind)
