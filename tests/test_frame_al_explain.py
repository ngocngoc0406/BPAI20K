"""Milestone 3: explanations + blind annotator payload (safedrive_v4/frame_al/explain.py)."""
from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from safedrive_v4.frame_al import candidates as C
from safedrive_v4.frame_al import scoring as S
from safedrive_v4.frame_al.explain import (ANNOTATOR_FIELDS, ExplanationMismatch, annotator_payload, clip_ref, explain,
                                           resolve_tasks)
from safedrive_v4.frame_al.selection import select_batch
from safedrive_v4.frame_al.stage import Stage, decide
from safedrive_v4.n3_07a.labels import label_of
from safedrive_v4.n3_07a.sampler import FrameSampler, tiebreak

NO_HO = frozenset()
SALT = "campaign-secret"


@pytest.fixture(scope="module")
def setup():
    from safedrive_v4.n3_07a.data import FrameStudy
    study = FrameStudy()
    ev = [v for v in sorted(study.dev) if study.recs[v].label == 1][:25]
    nm = [v for v in sorted(study.dev) if study.recs[v].label == 0][:25]
    cand = C.from_dev_cache(study, ev + nm)
    st = study.status_table(cand.table)
    known = [(f, v, label_of(st[f])) for f, v in zip(cand.table.frame_id, cand.table.video_id) if label_of(st[f]) is not None]
    staged = {Stage.SEED: (decide(None, S.TrainingSet([])), None, None)}
    for name, (p, n) in {Stage.FALLBACK: (0, 80), Stage.COLD_START: (9, 120), Stage.U_H: (14, 150)}.items():
        ts = S.TrainingSet([S.TrainingLabel(f, v, 1, "accepted", "nexar-interval-v1", "nexar_dev") for f, v, y in known if y == 1][:p]
                           + [S.TrainingLabel(f, v, 0, "accepted", "nexar-interval-v1", "nexar_dev") for f, v, y in known if y == 0][:n])
        mv = S.train(ts, cand)
        stg = decide(mv, ts)
        staged[name] = (stg, mv, S.score(mv, cand, stg, ts) if name != Stage.FALLBACK else None)
    seed = select_batch(cand, staged[Stage.SEED][0], 40, 0, 5, None, None, "uh", NO_HO)
    return cand, staged, seed


def _batch(setup, name, strategy="uh", budget=60):
    cand, staged, seed = setup
    stg, mv, sc = staged[name]
    if name == Stage.SEED:
        return seed, None
    return select_batch(cand, stg, budget, 1, 5, seed.selected, sc, strategy, NO_HO, mv), sc


@pytest.mark.parametrize("name", [Stage.SEED, Stage.FALLBACK, Stage.COLD_START, Stage.U_H])
def test_explanations_match_the_selection_exactly(setup, name):
    cand = setup[0]
    res, sc = _batch(setup, name)
    ex = explain(res, cand, sc)
    assert [e.frame_id for e in ex] == res.selected and [e.pick_order for e in ex] == list(range(1, len(ex) + 1))
    assert all(e.stage == name and e.ranking_basis == res.ranking_basis and e.round_id == res.round_id and e.seed == res.seed
               for e in ex)
    assert ex[0].rank_at_round_start == 1 and all(a.rank_at_round_start < b.rank_at_round_start for a, b in zip(ex, ex[1:]))
    t = cand.table.set_index("frame_id")
    assert all(e.video_id == t.at[e.frame_id, "video_id"] and e.t == t.at[e.frame_id, "t"] for e in ex)
    if name in (Stage.SEED, Stage.FALLBACK):
        assert all(e.p_mean is None and e.u_h is None and e.priority_value is None and e.score_note for e in ex)
    else:
        s = sc.table.set_index("frame_id")
        assert all(e.p_mean == s.at[e.frame_id, "p_mean"] for e in ex)
        assert all(e.model_version == res.model_version and e.model_sha256 == res.model_sha256 is not None for e in ex)
    if name == Stage.U_H:
        assert all(e.u_h == s.at[e.frame_id, "U-H"] and "U-H" in e.reason for e in ex)
    else:
        assert all(e.u_h is None and "U-H" not in e.reason for e in ex)                  # no U-H wording outside U_H
    if name == Stage.COLD_START:
        assert all("Khởi đầu lạnh" in e.reason and "không phải điểm độ bất định" in e.reason for e in ex)


def test_rank_is_the_position_in_the_locked_ranking_among_feasible_frames(setup):
    cand, staged, seed = setup
    res, sc = _batch(setup, Stage.U_H)
    ex = explain(res, cand, sc)
    s = FrameSampler(cand.table, seed=5)
    ok = s.feasible(s.init_state(seed.selected))
    order = np.lexsort((tiebreak(5, 1, s.ids), -sc.table["U-H"].values))
    feas_order = [s.ids[i] for i in order if ok[i]]
    assert all(feas_order.index(e.frame_id) + 1 == e.rank_at_round_start for e in ex)
    assert ex[0].n_feasible_at_round_start == int(ok.sum())


def test_blocked_neighbours_follow_the_spacing_and_cap_rules(setup):
    cand, staged, seed = setup
    res, sc = _batch(setup, Stage.U_H, budget=120)
    ex = explain(res, cand, sc)
    t = cand.table.set_index("frame_id")
    sel = set(res.selected)
    for e in ex:
        for b in e.blocked_neighbours:
            assert t.at[b, "video_id"] == e.video_id and b not in sel
            near = abs(t.at[b, "t"] - e.t) < 1.0
            assert near or len([x for x in ex if x.video_id == e.video_id and x.pick_order <= e.pick_order]) >= 4 or \
                len([f for f in seed.selected + res.selected if t.at[f, "video_id"] == e.video_id]) >= 8


def test_tampered_selection_is_detected(setup):
    cand = setup[0]
    res, sc = _batch(setup, Stage.U_H)
    bad = replace(res, selected=[res.selected[1], res.selected[0]] + res.selected[2:])
    with pytest.raises(ExplanationMismatch):
        explain(bad, cand, sc)
    with pytest.raises(ExplanationMismatch):
        explain(res, cand, None)


# ------------------------------------------------------------------ blind annotation
def test_annotator_payload_is_a_blind_whitelist(setup):
    cand = setup[0]
    res, sc = _batch(setup, Stage.U_H)
    ex = explain(res, cand, sc)
    pay = annotator_payload(ex, cand, SALT)
    assert all(tuple(d) == ANNOTATOR_FIELDS for d in pay) and len(pay) == len(res.selected)
    blob = json.dumps(pay)
    for leak in ("p_mean", "u_h", "U-H", "rank", "strategy", "stage", "reason", "model", "round", "uh", "cold"):
        assert leak not in blob
    assert all(d["clip_ref"] != e.video_id and e.video_id not in blob for d, e in zip(pay, ex))
    assert [d["task_id"] for d in pay] == sorted(d["task_id"] for d in pay)            # order is not the pick order
    m = resolve_tasks(res.selected, SALT)
    assert sorted(m[d["task_id"]] for d in pay) == sorted(res.selected)


def test_payload_of_a_frame_does_not_depend_on_strategy_or_stage(setup):
    cand = setup[0]
    a, _ = _batch(setup, Stage.U_H)
    b, _ = _batch(setup, Stage.FALLBACK, strategy="random")
    common = set(a.selected) & set(b.selected) or {a.selected[0]}
    pa = {d["task_id"]: d for d in annotator_payload(a, cand, SALT)}
    pb = {d["task_id"]: d for d in annotator_payload(replace(b, selected=sorted(common)), cand, SALT)}
    for k, d in pb.items():
        if k in pa:
            assert pa[k] == d
    assert clip_ref("x", SALT) != clip_ref("x", "other")
