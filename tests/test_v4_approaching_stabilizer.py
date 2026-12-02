"""Opt-in APPROACHING stabiliser (round 2, B2_m5): equivalence with the evaluated configuration, causality, default off."""
from __future__ import annotations

import numpy as np

from safedrive_v4.config import load_config
from safedrive_v4.evaluation import round2_core as R
from safedrive_v4.scene_graph.approaching_stabilizer import ApproachingStabilizer
from safedrive_v4.scene_graph.builder import build_video


def _feat(seed: int, gaps: bool = True):
    from src.features.motion_features import MOTION_FEATURES
    from src.preprocessing.feature_cache import VideoFeatures
    rng = np.random.default_rng(seed)
    n = 200
    rows, ls = [], np.log(0.1)
    for s in range(n):
        t = s / 10
        g = (0.17 + 0.05 * np.sin(2 * np.pi * t / 0.8)) * (1 if int(t // 3) % 2 == 0 else -1)
        ls += g * 0.1
        if gaps and s % 37 in (5, 6):
            continue
        sz = np.exp(ls + rng.normal(0, 0.024))
        cx = 0.5 + rng.normal(0, 0.001)
        rows.append([s, 1, 2, 0.9, cx - sz / 2, 0.75 - 0.8 * sz, cx + sz / 2, 0.75])
        rows.append([s, 2, 2, 0.9, 0.74, 0.55, 0.82, 0.62])
    tr = np.array(rows, np.float32)
    return VideoFeatures(f"syn{seed}", np.arange(n) / 10.0, np.zeros((n, 0), np.float16), np.zeros((n, len(MOTION_FEATURES)), np.float32),
                         tr, {"target_fps": 10.0, "motion_features": list(MOTION_FEATURES)}, None, None)


def test_equals_round2_b2_m5():
    cfg = load_config()
    for seed in range(4):
        f = _feat(seed)
        stab = ApproachingStabilizer(cfg)
        got = set()
        for snap in build_video(f, cfg):
            got |= {(int(nid.split(":")[1]), snap.step) for nid in stab.update(snap)}
        T = R.split_tracks(f.tracks)
        ext = R.extract(f, cfg)
        cond = R.b_conditions(next(c for c in R.b_configs() if c["id"] == "B2_m5"), T, ext["nodes"], R.raw_signals(T))
        ref = R.b_valid_fast(cond, ext["nodes"])["APPROACHING"]
        assert got == ref and len(ref) > 0


def test_causal_future_does_not_change_past():
    cfg = load_config()
    a, b = _feat(7), _feat(7)
    b.tracks = b.tracks[b.tracks[:, 0] < 100]           # different future
    out = []
    for f in (a, b):
        stab = ApproachingStabilizer(cfg)
        out.append([sorted(stab.update(snap)) for snap in build_video(f, cfg)][:100])
    assert out[0] == out[1]


def test_not_wired_by_default():
    import inspect
    from safedrive_v4 import pipeline
    from safedrive_v4.scene_graph import builder
    assert "ApproachingStabilizer" not in inspect.getsource(pipeline)
    assert "ApproachingStabilizer" not in inspect.getsource(builder)
