"""Milestone 2: frame scoring + stage management (safedrive_v4/frame_al/scoring.py, stage.py).

Training labels in these tests are Nexar dev statuses (label_source "nexar_dev", definition "nexar-interval-v1"), used only as
test fixtures; held-out is never loaded."""
from __future__ import annotations

import numpy as np
import pytest

from safedrive_v4.frame_al import candidates as C
from safedrive_v4.frame_al import scoring as S
from safedrive_v4.frame_al.stage import ModelStale, Stage, decide
from safedrive_v4.n3_07a import uncertainty as U
from safedrive_v4.n3_07a.labels import label_of
from safedrive_v4.n3_07a.model import FrameEnsemble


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
    rows = [(f, v, label_of(st[f])) for f, v in zip(cand.table.frame_id, cand.table.video_id)]
    return [r for r in rows if r[2] is not None]


def L(frame, video, y, status="accepted", definition="nexar-interval-v1", source="nexar_dev"):
    return S.TrainingLabel(frame, video, y, status, definition, source)


def tset(rows, n_pos, n_neg):
    pos = [L(f, v, 1) for f, v, y in rows if y == 1][:n_pos]
    neg = [L(f, v, 0) for f, v, y in rows if y == 0][:n_neg]
    assert len(pos) == n_pos and len(neg) == n_neg
    return S.TrainingSet(pos + neg)


# ------------------------------------------------------------------ schema
def test_feature_schema_matches_the_frozen_v3_bundle(cand):
    sc = S.feature_schema()
    assert sc["n_features"] == 528 and sc["groups"] == ["motion", "diff", "rel_none"] and sc["window_s"] == 1.0
    assert cand.X.shape[1] == 528 and cand.X.dtype == np.float32


# ------------------------------------------------------------------ training-data integrity
@pytest.mark.parametrize("status", ["pending", "in_progress", "completed", "rejected"])
def test_training_refuses_labels_that_are_not_accepted(known, status):
    f, v, y = known[0]
    with pytest.raises(S.UnreviewedLabel):
        S.TrainingSet([L(f, v, y, status=status)])


def test_unknown_is_never_a_negative(known):
    f, v, _ = known[0]
    with pytest.raises(S.UnreviewedLabel):
        S.TrainingSet([L(f, v, None)])


def test_label_semantics_are_never_mixed(known):
    (f1, v1, y1), (f2, v2, y2) = known[0], known[1]
    with pytest.raises(S.MixedLabelSemantics):
        S.TrainingSet([L(f1, v1, y1), L(f2, v2, y2, definition="frame-anticipation-v1", source="human_frame")])


def test_cannot_train_on_held_out():
    from safedrive_v4.frame_al.heldout_guard import heldout_ids
    ho = frozenset(heldout_ids())
    v = sorted(ho)[0]
    with pytest.raises(S.HeldOutTraining):
        S.TrainingSet([L(f"{v}@00010", v, 1)], heldout_ids=ho)


def test_training_frames_must_come_from_the_candidate_set(cand, known):
    ts = S.TrainingSet([L(*known[0]), L("zz@00010", "zz", 0)])
    with pytest.raises(ValueError, match="not in the candidate set"):
        S.train(ts, cand)


# ------------------------------------------------------------------ model = locked FrameEnsemble
def test_model_is_the_locked_frame_ensemble_with_5_members(cand, known):
    ts = tset(known, 15, 120)
    mv = S.train(ts, cand)
    assert mv.n_members == 5 and len(mv.ensemble.members) == 5 and not mv.degenerate
    pos = {f: i for i, f in enumerate(cand.table.frame_id)}
    labels = sorted(ts.labels, key=lambda x: pos[x.frame_id])
    ii = np.array([pos[x.frame_id] for x in labels])
    ref = FrameEnsemble(5, S.DEFAULT_SEED).fit(cand.X[ii], np.array([x.label for x in labels]), cand.table.video_id.values[ii])
    assert np.array_equal(mv.predict_samples(cand.X), ref.predict_samples(cand.X))
    assert mv.provenance["model_config"]["class"] == "FrameEnsemble" and mv.provenance["seed"] == 13000


def test_scores_equal_the_locked_uncertainty_module(cand, known):
    ts = tset(known, 15, 120)
    mv = S.train(ts, cand)
    stg = decide(mv, ts)
    sc = S.score(mv, cand, stg, ts)
    P = mv.predict_samples(cand.X)
    for m in range(5):
        assert np.array_equal(sc.table[f"p_m{m}"].values, P[m])                          # individual member probabilities
    assert np.allclose(sc.table.p_mean.values, P.mean(0), rtol=0, atol=0)                # mean probability
    from safedrive_v4.n3_07a.features import frame_matrix
    prev, hp = S.previous_keyframes(cand.table)
    pprev = np.zeros(len(cand.table))
    pprev[hp] = mv.predict_samples(frame_matrix(study_like(cand), prev)).mean(0)
    pos = {f: i for i, f in enumerate(cand.table.frame_id)}
    tau = U.operational_tau(P.mean(0)[[pos[x.frame_id] for x in ts.labels if x.label == 0]])
    ref = U.metrics(P, tau, pprev, hp)
    for k in U.METRICS:
        assert np.array_equal(sc.table[k].values, ref[k]), k                              # U-H etc. identical to the locked module
    assert sc.tau == tau


def study_like(cand):
    return cand.source


def test_previous_keyframe_rule_equals_e9_prepare(cand):
    prev, hp = S.previous_keyframes(cand.table)
    assert (prev.step.values >= 0).all() and len(prev) == hp.sum()
    assert not hp[cand.table.t.values < 1.5 - 1e-6].any()                                 # t - 0.5 < 1.0 s -> no previous keyframe


# ------------------------------------------------------------------ stages
def test_cold_start_ranks_by_p_mean_and_is_never_labelled_uh(cand, known):
    ts = tset(known, 9, 120)
    mv = S.train(ts, cand)
    stg = decide(mv, ts)
    assert stg.name == Stage.COLD_START and "p_mean" in stg.ranking and "U-H" not in stg.ranking
    sc = S.score(mv, cand, stg, ts)
    assert sc.stage == Stage.COLD_START and sc.ranking_basis == "p_mean"
    assert np.array_equal(sc.table.ranking_score.values, sc.table.p_mean.values)
    assert not np.array_equal(sc.table.ranking_score.values, sc.table["U-H"].values)


def test_uh_stage_needs_10_accepted_risk_labels_in_the_training_set(cand, known):
    ts = tset(known, 10, 120)
    mv = S.train(ts, cand)
    stg = decide(mv, ts)
    assert stg.name == Stage.U_H and stg.n_pos == 10
    sc = S.score(mv, cand, stg, ts)
    assert sc.ranking_basis == "U-H" and np.array_equal(sc.table.ranking_score.values, sc.table["U-H"].values)


def test_fallback_when_the_model_learned_one_class_and_no_scoring(cand, known):
    ts = tset(known, 0, 80)
    mv = S.train(ts, cand)
    assert mv.degenerate and mv.model_sha256 is None
    stg = decide(mv, ts)
    assert stg.name == Stage.FALLBACK
    with pytest.raises(S.ModelNotEligible):
        S.score(mv, cand, stg, ts)


def test_seed_stage_without_a_model(known):
    ts = S.TrainingSet([])
    stg = decide(None, ts)
    assert stg.name == Stage.SEED and stg.model_version is None


def test_stale_model_blocks_selection_and_stage_can_move_back(cand, known):
    ts10 = tset(known, 10, 120)
    mv = S.train(ts10, cand)
    more = S.TrainingSet(ts10.labels + [L(f, v, 0) for f, v, y in known if y == 0][120:121])
    with pytest.raises(ModelStale):
        decide(mv, more)                                               # newly accepted label not yet trained on
    fewer = S.TrainingSet([x for x in ts10.labels if x.label == 0] + [x for x in ts10.labels if x.label == 1][:9])
    mv9 = S.train(fewer, cand)                                         # a risk label rejected -> retrain -> back to cold start
    assert decide(mv9, fewer).name == Stage.COLD_START


def test_score_refuses_a_stage_decided_for_another_model(cand, known):
    ts = tset(known, 10, 120)
    mv, mv2 = S.train(ts, cand), S.train(ts, cand, seed=13001)
    with pytest.raises(S.ModelNotEligible):
        S.score(mv2, cand, decide(mv, ts), ts)


# ------------------------------------------------------------------ versions, hashes, reproducibility
def test_model_hash_and_version_are_stable_and_reproducible(cand, known):
    ts = tset(known, 12, 150)
    a, b = S.train(ts, cand), S.train(ts, cand)
    assert a.model_sha256 == b.model_sha256 and a.version == b.version
    assert np.array_equal(a.predict_samples(cand.X), b.predict_samples(cand.X))
    c = S.train(tset(known, 12, 151), cand)
    assert c.version != a.version                                       # different training set -> new version
    assert S.train(ts, cand, order=[x.frame_id for x in reversed(ts.labels)]).provenance["training_order_sha256"] != \
        a.provenance["training_order_sha256"]


def test_save_load_roundtrip_and_versions_are_never_overwritten(tmp_path, cand, known):
    ts = tset(known, 12, 150)
    mv = S.train(ts, cand)
    d = S.save(mv, tmp_path)
    assert S.save(mv, tmp_path) == d                                    # identical re-save is a no-op
    back = S.load(mv.version, tmp_path)
    assert back.model_sha256 == mv.model_sha256 and back.provenance == mv.provenance
    assert np.array_equal(back.predict_samples(cand.X), mv.predict_samples(cand.X))
    prov = (d / "provenance.json").read_text()
    (d / "provenance.json").write_text(prov.replace('"seed": 13000', '"seed": 13999'))
    with pytest.raises(S.ModelVersionConflict):
        S.save(mv, tmp_path)                                            # never overwritten
    (d / "provenance.json").write_text(prov)
    (d / "member_0.txt").write_text((d / "member_0.txt").read_text() + "\n")
    with pytest.raises(S.ModelVersionConflict):
        S.load(mv.version, tmp_path)                                    # tampered member detected


def test_incompatible_candidates_are_refused(cand, known):
    from dataclasses import replace
    ts = tset(known, 10, 120)
    mv = S.train(ts, cand)
    stg = decide(mv, ts)
    with pytest.raises(S.SchemaMismatch):
        S.score(mv, replace(cand, feature_config_sha256="0" * 64), stg, ts)
    bad = cand.X.copy()
    bad[0, 0] = np.nan
    with pytest.raises(S.SchemaMismatch):
        S.score(mv, replace(cand, X=bad), stg, ts)
