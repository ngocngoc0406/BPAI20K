"""AI-core audit C2: causal least-squares kinematics and radial hysteresis (opt-in config). Synthetic tracks only.
The default configuration keeps the legacy two-point kinematics (bit-identity with the precomputed cache is checked on dev by
safedrive_v4/evaluation/scene_graph_c2.py and was verified before this change)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from safedrive_v4.config import config_hash, load_config
from safedrive_v4.scene_graph.builder import SceneGraphBuilder

ROOT = Path(__file__).resolve().parents[1]
C2 = load_config(ROOT / "safedrive_v4/configs/v4_c2_scene_graph.json")
LEGACY = load_config()
CAR = 2


def _box(cx, cy, w, h):
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


def _run(cfg, frames, fps=10.0):
    """frames: list of lists of (tid, box) per step (an empty list = no detection at that step)."""
    b = SceneGraphBuilder(cfg, fps)
    out = []
    for s, objs in enumerate(frames):
        d = np.array([[tid, CAR, 0.9, *box] for tid, box in objs], float).reshape(-1, 7)
        out.append(b.update(s, s / fps, d, None, {"flow_mag_mean": 0.03, "flow_dx_median": 0.0, "brightness": 0.5,
                                                 "mean_det_conf": 0.9}))
    return out


def _rel(snaps, rel):
    return [any(e.relation_type == rel for e in s.edges) for s in snaps]


def _segments(flags):
    return sum(1 for i, f in enumerate(flags) if f and (i == 0 or not flags[i - 1]))


def _approaching_track(T=60, growth=0.4, noise=0.02, seed=0):
    """Corridor car whose size grows at `growth` / s (log), with multiplicative box jitter."""
    rng = np.random.default_rng(seed)
    out = []
    for s in range(T):
        size = 0.08 * np.exp(growth * s / 10.0) * (1 + rng.normal(0, noise))
        out.append([(1, _box(0.5 + rng.normal(0, 0.003), 0.6, size, size * 0.8))])
    return out


def test_default_config_is_unchanged_two_point():
    assert "kinematics" not in LEGACY["scene_graph"] and SceneGraphBuilder(LEGACY).kin == "two_point"
    assert SceneGraphBuilder(C2).kin == "causal_lsq"
    assert not SceneGraphBuilder(LEGACY).experimental and SceneGraphBuilder(C2).experimental
    assert C2["status"].startswith("EXPERIMENTAL") and "experimental" in C2["config_version"]
    with pytest.raises(ValueError):
        SceneGraphBuilder({**LEGACY, "scene_graph": {**LEGACY["scene_graph"], "kinematics": "future"}})


def test_causal_no_future_step_is_used():
    a = _approaching_track(seed=1)
    b = a[:30] + [[(1, _box(0.2, 0.3, 0.02, 0.02))]] * 30           # different future
    sa, sb = _run(C2, a), _run(C2, b)
    for x, y in zip(sa[:30], sb[:30]):
        assert [(e.relation_type, e.source_node, e.confidence) for e in x.edges] == \
               [(e.relation_type, e.source_node, e.confidence) for e in y.edges]
        assert x.nodes["obj:1"].scale_growth == y.nodes["obj:1"].scale_growth
        assert x.nodes["obj:1"].velocity_estimate == y.nodes["obj:1"].velocity_estimate


def test_jittery_approach_is_stable_and_never_contradictory():
    flags_c2, flags_lg = [], []
    for seed in range(10):
        f = _approaching_track(noise=0.04, seed=seed)
        s2, sl = _run(C2, f), _run(LEGACY, f)
        app2, away2 = _rel(s2, "APPROACHING"), _rel(s2, "MOVING_AWAY")
        assert not any(a and w for a, w in zip(app2, away2))
        flags_c2.append(_segments(app2))
        flags_lg.append(_segments(_rel(sl, "APPROACHING")))
        assert sum(app2[20:]) >= 0.9 * len(app2[20:])                 # held while the approach lasts
    assert np.mean(flags_c2) < np.mean(flags_lg)


def test_stationary_jitter_gives_no_radial_relation():
    rng = np.random.default_rng(3)
    f = [[(1, _box(0.5, 0.6, 0.1 * (1 + rng.normal(0, 0.03)), 0.08))] for _ in range(80)]
    s2 = _run(C2, f)
    assert sum(_rel(s2, "APPROACHING")) + sum(_rel(s2, "MOVING_AWAY")) <= 4
    assert s2[-1].nodes["obj:1"].attrs["radial_state"] == "STATIONARY"


def test_hysteresis_holds_between_exit_and_entry_thresholds():
    sg = C2["scene_graph"]
    g_in, g_out = sg["approach_growth_min"], sg["approach_exit_growth"]
    b = SceneGraphBuilder(C2)
    assert b._radial_state(1, g_in + 0.01) == "APPROACHING"
    assert b._radial_state(1, (g_in + g_out) / 2) == "APPROACHING"           # between thresholds: kept
    assert b._radial_state(1, g_out - 0.01) == "STATIONARY"
    assert b._radial_state(1, (g_in + g_out) / 2) == "STATIONARY"            # not re-entered below the entry threshold
    assert b._radial_state(1, -sg["away_growth_min"] - 0.01) == "MOVING_AWAY"
    assert b._radial_state(1, None) == "MOVING_AWAY"                          # no estimate: state unchanged


def test_short_track_has_no_estimate_until_enough_points():
    s2 = _run(C2, _approaching_track(T=6, noise=0.0))
    assert s2[2].nodes["obj:1"].velocity_estimate is None                    # 3 points: below lsq_min_points
    assert s2[3].nodes["obj:1"].velocity_estimate is not None                # 4 points spanning 0.3 s


def test_missed_detections_are_tolerated_and_long_gaps_reset():
    f = _approaching_track(T=40, noise=0.0)
    gappy = [x if s % 4 else [] for s, x in enumerate(f)]                    # every fourth detection missing
    s2, sl = _run(C2, gappy), _run(LEGACY, gappy)
    present = [s for s in range(10, 40) if s % 4]                            # legacy needs step s - 3, missing when s % 4 == 3
    assert all(s2[s].nodes["obj:1"].scale_growth is not None for s in present)
    assert sum(sl[s].nodes["obj:1"].scale_growth is not None for s in present) < len(present)
    long_gap = f[:20] + [[]] * 7 + f[27:]
    s3 = _run(C2, long_gap)
    assert s3[27].nodes["obj:1"].velocity_estimate is None                   # 0.7 s gap: history before it is not used


def test_truncated_boxes_do_not_create_moving_away():
    f = []
    for s in range(40):
        x2 = min(1.0, 0.85 + 0.01 * s)                                       # box runs into the right image edge
        f.append([(1, [0.62, 0.5, x2, 0.7])])
    s2 = _run(C2, f)
    assert not any(_rel(s2[15:], "MOVING_AWAY"))


def test_single_outlier_box_does_not_flip_direction():
    f = _approaching_track(T=40, noise=0.0)
    f[25] = [(1, _box(0.5, 0.6, 0.03, 0.024))]                                # one wildly small detection
    s2 = _run(C2, f)
    assert all(s2[s].nodes["obj:1"].scale_growth > 0 for s in range(20, 40))


def test_research_model_with_another_config_is_refused():
    from safedrive_v4.pipeline import V4Pipeline

    class Dummy:
        groups, names, median = ["motion"], [], None

        def __init__(self, h):
            self.meta = {"window_s": 1.0, "thresholds_from_dev_oof": {"@20FA": 0.5, "@10FA": 0.7}, "v4_config_hash": h}

    V4Pipeline(Dummy(config_hash(LEGACY)), LEGACY)                            # trained config: accepted
    with pytest.raises(ValueError, match="v4 config"):
        V4Pipeline(Dummy(config_hash(LEGACY)), C2)                            # other scene-graph kinematics: refused
