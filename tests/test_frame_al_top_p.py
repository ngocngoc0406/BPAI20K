"""Milestone 4: the Top-p_mean control arm (research direction R; NOT an E9 arm)."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from safedrive_v4.frame_al import candidates as C
from safedrive_v4.frame_al import scoring as S
from safedrive_v4.frame_al.explain import annotator_payload, explain
from safedrive_v4.frame_al.selection import select_batch
from safedrive_v4.frame_al.stage import Stage, decide
from safedrive_v4.n3_07a.labels import label_of
from safedrive_v4.n3_07a.sampler import FrameSampler, tiebreak

NO_HO = frozenset()


@pytest.fixture(scope="module")
def setup():
    from safedrive_v4.n3_07a.data import FrameStudy
    study = FrameStudy()
    ev = [v for v in sorted(study.dev) if study.recs[v].label == 1][:25]
    nm = [v for v in sorted(study.dev) if study.recs[v].label == 0][:25]
    cand = C.from_dev_cache(study, ev + nm)
    st = study.status_table(cand.table)
    known = [(f, v, label_of(st[f])) for f, v in zip(cand.table.frame_id, cand.table.video_id) if label_of(st[f]) is not None]
    out = {}
    for name, (p, n) in {Stage.COLD_START: (9, 120), Stage.U_H: (14, 150)}.items():
        ts = S.TrainingSet([S.TrainingLabel(f, v, 1, "accepted", "nexar-interval-v1", "nexar_dev") for f, v, y in known if y == 1][:p]
                           + [S.TrainingLabel(f, v, 0, "accepted", "nexar-interval-v1", "nexar_dev") for f, v, y in known if y == 0][:n])
        mv = S.train(ts, cand)
        stg = decide(mv, ts)
        out[name] = (stg, mv, S.score(mv, cand, stg, ts))
    return cand, out


def _sel(setup, name, strategy, budget=60, seed=4, scores=None):
    cand, out = setup
    stg, mv, sc = out[name]
    return select_batch(cand, stg, budget, 1, seed, None, scores or sc, strategy, NO_HO, mv)


def test_top_p_ranks_by_p_mean_and_is_labelled_top_p(setup):
    cand, out = setup
    for name in (Stage.COLD_START, Stage.U_H):
        r = _sel(setup, name, "top_p")
        assert r.selection_mode == "TOP_P" and r.ranking_basis == "p_mean" and r.info["cold_start"] is False
        sc = out[name][2].table
        s = FrameSampler(cand.table, seed=4)
        order = np.lexsort((tiebreak(4, 1, s.ids), -sc.p_mean.values))
        assert r.selected[0] == s.ids[order[0]]
        assert sc.set_index("frame_id").loc[r.selected[0], "p_mean"] == sc.p_mean.max()


def test_top_p_never_uses_the_uncertainty_metric(setup):
    stg, mv, sc = setup[1][Stage.U_H]
    garbage = replace(sc, table=sc.table.assign(**{"U-H": np.random.default_rng(0).random(len(sc.table))}))
    assert _sel(setup, Stage.U_H, "top_p").selected == _sel(setup, Stage.U_H, "top_p", scores=garbage).selected
    assert _sel(setup, Stage.U_H, "uh").selected != _sel(setup, Stage.U_H, "uh", scores=garbage).selected


def test_top_p_is_not_cold_start_and_does_not_change_random_or_uh(setup):
    uh_before, rnd_before = _sel(setup, Stage.U_H, "uh").selected, _sel(setup, Stage.U_H, "random").selected
    tp = _sel(setup, Stage.U_H, "top_p")
    assert tp.selection_mode == "TOP_P" and tp.stage == Stage.U_H and tp.selection_mode != "COLD_START"
    assert _sel(setup, Stage.U_H, "uh").selected == uh_before and _sel(setup, Stage.U_H, "random").selected == rnd_before
    assert tp.selected != uh_before                                   # the arms really differ once U-H ranks


def test_top_p_constraints_and_determinism(setup):
    cand = setup[0]
    a, b = _sel(setup, Stage.U_H, "top_p", 200), _sel(setup, Stage.U_H, "top_p", 200)
    assert a.selected == b.selected and len(a.selected) <= 200 and a.info["max_per_video_in_batch"] <= 4
    s = FrameSampler(cand.table)
    assert s.audit(s.init_state(a.selected)) == {"spacing": 0, "total_cap": 0, "duplicates": 0}
    assert _sel(setup, Stage.U_H, "top_p", 50).selected == a.selected[:50]      # same ranking, smaller budget = prefix


def test_top_p_explanation_and_blind_payload(setup):
    cand, out = setup
    sc = out[Stage.U_H][2]
    tp, uh, rnd = (_sel(setup, Stage.U_H, s, 150) for s in ("top_p", "uh", "random"))
    ex = explain(tp, cand, sc)
    assert all(e.selection_mode == "TOP_P" and e.u_h is None and "TOP_P" in e.reason and "U-H" not in e.reason for e in ex)
    assert all(e.priority_value == e.p_mean for e in ex)
    salt = "s"
    P = {n: {d["task_id"]: d for d in annotator_payload(r, cand, salt)} for n, r in (("tp", tp), ("uh", uh), ("rnd", rnd))}
    common = set(P["tp"]) & set(P["uh"])
    assert common
    assert all(P["tp"][k] == P["uh"][k] for k in common)
    assert all(P["tp"][k] == P["rnd"][k] for k in set(P["tp"]) & set(P["rnd"]))
