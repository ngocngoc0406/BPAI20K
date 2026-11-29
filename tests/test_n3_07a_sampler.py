"""E9 frame sampler, label rules and uncertainty metrics on synthetic data (no caches needed)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from safedrive_v4.n3_07a import labels as L
from safedrive_v4.n3_07a import uncertainty as U
from safedrive_v4.n3_07a.data import Oracle, LabelAccessError, frame_id, source_frame_index
from safedrive_v4.n3_07a.sampler import STRATEGIES, FrameSampler, Rules, State


def _cands(n_videos=30, per_video=60, seed=0):
    rows = []
    for v in range(n_videos):
        for k in range(per_video):
            s = 10 + 5 * k
            rows.append((frame_id(f"v{v:03d}", s), f"v{v:03d}", s, s / 10, s * 3))
    return pd.DataFrame(rows, columns=["frame_id", "video_id", "step", "t", "frame_index"])


def _scores(c, seed=0):
    rng = np.random.default_rng(seed)
    n = len(c)
    return {"U": rng.random(n), "q": rng.random(n), "R": rng.random(n), "z": rng.normal(size=(n, 4))}


def _run(strategy, c, sc, budgets=(50, 150, 300), seed=3, npos=20):
    s = FrameSampler(c, seed=seed)
    seed_ids = s.seed_set(budgets[0], 99, State())
    st = s.init_state(seed_ids)
    infos = []
    for r, b in enumerate(budgets[1:], start=1):
        sel, info = s.select(strategy, b - len(st.selected), st, r, sc, npos, sc["z"][[s.pos[f] for f in st.selected]])
        infos.append(info)
    return s, st, infos


# ---------------------------------------------------------------- label rules
def test_label_rules_boundaries_partial_overlap_and_unknown():
    a, e = 10.0, 11.5
    assert L.status(1, a, e, 0.95) == "ineligible_no_window"
    assert L.status(1, a, e, 1.0) == "unknown_pre_alert"
    assert L.status(1, a, e, 9.99) == "unknown_pre_alert"
    assert L.status(1, a, e, 10.0) == "interval_positive"          # closed at the alert
    assert L.status(1, a, e, 10.4) == "interval_positive"          # window starts before alert, ends inside: positive
    assert L.status(1, a, e, 11.5) == "interval_positive"          # closed at the event
    assert L.status(1, a, e, 11.6) == "unknown_post_event"         # starts inside, ends after the event: unknown
    assert L.status(0, None, None, 25.0) == "clip_weak_negative"
    assert L.status(1, None, None, 5.0) == "unknown_no_interval"
    for s in L.UNKNOWN + L.INELIGIBLE:
        assert L.label_of(s) is None                               # unknown never becomes 0
    assert L.label_of("clip_weak_negative") == 0 and L.label_of("interval_positive") == 1


def test_source_frame_index_matches_v3_grid_sampler():
    from src.preprocessing.frame_sampler import sample_on_grid
    for fps in (29.2, 29.97, 30.0, 30.6, 31.0):
        frames = ((i, i / fps, None) for i in range(int(fps * 12)))
        for step, _, idx, _ in sample_on_grid(frames, 10.0):
            assert source_frame_index(step, fps) == idx, (fps, step)


# ---------------------------------------------------------------- constraints
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_constraints_spacing_batch_and_cumulative_caps(strategy):
    c = _cands(n_videos=80)          # 80 videos: total cap 8 -> 640 >= 300; batch cap 4 -> 320 >= 150 per batch
    s, st, infos = _run(strategy, c, _scores(c))
    a = s.audit(st)
    assert a == {"spacing": 0, "total_cap": 0, "duplicates": 0}
    assert all(i["max_per_video_in_batch"] <= 4 for i in infos)
    assert max(len(v) for v in st.times.values()) <= 8
    assert len(st.selected) == 300 and not any(i["exhausted"] for i in infos)


def test_spacing_is_checked_against_previous_batches():
    c = _cands(n_videos=1, per_video=40)            # one video, keyframes every 0.5 s
    s = FrameSampler(c, Rules(total_cap=100, batch_cap=100), seed=0)
    st = State()
    s.select("I1_random", 6, st, 1)
    s.select("I1_random", 6, st, 2)
    ts = sorted(st.times["v000"])
    assert np.all(np.diff(ts) >= 1.0 - 1e-9)


def test_candidate_exhaustion_is_reported_not_violated():
    c = _cands(n_videos=3, per_video=10)            # 3 videos x 10 keyframes over 4.5 s -> at most 5 per video by spacing
    for strat in STRATEGIES:
        s, st, infos = _run(strat, c, _scores(c), budgets=(5, 20, 40))
        assert infos[-1]["exhausted"] and infos[-1]["shortfall"] > 0
        assert s.audit(st) == {"spacing": 0, "total_cap": 0, "duplicates": 0}
        assert len(st.selected) <= 3 * 8


def test_deterministic_and_independent_of_row_order():
    c = _cands()
    sc = _scores(c)
    for strat in STRATEGIES:
        a = _run(strat, c, sc)[1].selected
        b = _run(strat, c, sc)[1].selected
        assert a == b
    perm = np.random.default_rng(1).permutation(len(c))
    c2 = c.iloc[perm].reset_index(drop=True)
    sc2 = {k: v[perm] for k, v in sc.items()}
    for strat in ("I1_random", "I2_uncertainty", "I4_class_balanced", "I6_unc_div_rar"):
        assert set(_run(strat, c, sc)[1].selected) == set(_run(strat, c2, sc2)[1].selected)


def test_random_differs_by_seed_and_uncertainty_takes_top_scores():
    c = _cands()
    sc = _scores(c)
    assert _run("I1_random", c, sc, seed=1)[1].selected != _run("I1_random", c, sc, seed=2)[1].selected
    s = FrameSampler(c, Rules(total_cap=100, batch_cap=100, spacing_s=0.0), seed=0)
    st = State()
    sel, _ = s.select("I2_uncertainty", 10, st, 1, sc, n_revealed_positive=50)
    assert set(sel) == set(c.frame_id.values[np.argsort(-sc["U"])[:10]])


def test_cold_start_uses_propensity_and_class_balance_strata():
    c = _cands()
    sc = _scores(c)
    s = FrameSampler(c, Rules(total_cap=100, batch_cap=100, spacing_s=0.0), seed=0)
    sel, info = s.select("I2_uncertainty", 10, State(), 1, sc, n_revealed_positive=0)
    assert info["cold_start"] and set(sel) == set(c.frame_id.values[np.argsort(-sc["q"])[:10]])
    sel, _ = s.select("I4_class_balanced", 20, State(), 1, sc, n_revealed_positive=50)
    thr = np.quantile(sc["q"], 0.9)
    top = sum(sc["q"][s.pos[f]] >= thr for f in sel)
    assert top == 10


def test_sampler_rejects_label_columns_and_video_level_scores():
    c = _cands()
    with pytest.raises(ValueError):
        FrameSampler(c.assign(label=0))
    with pytest.raises(ValueError):
        FrameSampler(c.assign(status="x"))
    s = FrameSampler(c)
    with pytest.raises(ValueError):          # a per-VIDEO score array cannot be passed for frames
        s.select("I2_uncertainty", 5, State(), 1, {"U": np.ones(30), "q": np.ones(30)}, 50)


# ---------------------------------------------------------------- label reveal timing
def test_selection_does_not_depend_on_unrevealed_labels():
    """Two rounds with a label-dependent scorer: permuting the labels of never-selected candidates must not change anything."""
    c = _cands()
    rng = np.random.default_rng(0)
    X = rng.normal(size=(len(c), 3))
    base = {f: ("interval_positive" if rng.random() < 0.1 else "clip_weak_negative") for f in c.frame_id}

    def run(status):
        orc = Oracle(status)
        s = FrameSampler(c, seed=4)
        seed_ids = s.seed_set(40, 7, State())
        st = s.init_state(seed_ids)
        lab = orc.reveal(seed_ids, 0)
        for r in (1, 2):
            pos_ids = [s.pos[f] for f, y in lab.items() if y == 1]
            centre = X[pos_ids].mean(0) if pos_ids else np.zeros(3)
            u = -np.linalg.norm(X - centre, axis=1)
            sel, _ = s.select("I2_uncertainty", 40, st, r, {"U": u, "q": u}, 50)
            lab.update(orc.reveal(sel, r))
        return list(st.selected), orc
    sel1, orc1 = run(base)
    chosen = set(sel1)
    flipped = {f: (v if f in chosen else ("clip_weak_negative" if v == "interval_positive" else "interval_positive")) for f, v in base.items()}
    sel2, _ = run(flipped)
    assert sel1 == sel2
    assert [e["round"] for e in orc1.log] == [0, 1, 2]


def test_oracle_refuses_double_reveal_and_unknown_frames():
    o = Oracle({"a": "interval_positive", "b": "unknown_pre_alert"})
    assert o.reveal(["a", "b"], 0) == {"a": 1, "b": None}
    with pytest.raises(LabelAccessError):
        o.reveal(["a"], 1)
    with pytest.raises(LabelAccessError):
        o.reveal(["zzz"], 1)


# ---------------------------------------------------------------- uncertainty metrics
def test_uncertainty_metrics_ranges_and_redundancy():
    rng = np.random.default_rng(0)
    P = rng.random((5, 500))
    M = U.metrics(P, tau=0.9, p_prev=rng.random(500), has_prev=rng.random(500) > 0.2)
    for k in U.METRICS:
        assert np.all((M[k] >= 0) & (M[k] <= 1 + 1e-12)), k
    from scipy.stats import spearmanr
    assert spearmanr(M["U-H"], M["U-MG"]).correlation > 0.999999      # rank-identical by construction
    assert np.allclose(U.metrics(P, tau=0.5)["U-MGop"], U.metrics(P, tau=0.5)["U-MG"])
    same = np.full((5, 3), 0.3)
    assert np.allclose(U.metrics(same)["U-MI"], 0) and np.allclose(U.metrics(same)["U-SD"], 0)
    assert U.operational_tau(np.arange(10) / 10) == 0.5
    assert abs(U.operational_tau(np.linspace(0, 1, 1001)) - 0.99) < 1e-9
