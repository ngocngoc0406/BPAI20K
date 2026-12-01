"""SYNTHETIC inputs for the direction-R engine tests: invented videos and labels, no Nexar data. The window features are
computed by the real v3 feature code from random motion channels, so the whole engine runs; the numbers mean nothing."""
from __future__ import annotations

import hashlib
from types import SimpleNamespace

import numpy as np

from safedrive_v4.frame_al import candidates as C
from safedrive_v4.frame_al.features_adapter import FeatureSource
from safedrive_v4.n3_07a.data import Oracle
from src.features.motion_features import MOTION_FEATURES
from src.preprocessing.feature_cache import VideoFeatures

KEYS = {"seed_set": 91001, "selection": 92001, "model": 93001}
BUDGETS = (50, 150, 400, 800)
ONSET_S = 6.0                                    # synthetic "risk" starts here in positive videos


def _toy_features(vid: str, label: int, seed: int, T: int = 120) -> VideoFeatures:
    """Random channels; positives get a rising motion cue. (Kept here, not in conftest, so that no test tooling is imported.)"""
    rng = np.random.default_rng(seed)
    motion = rng.normal(0, 1, (T, len(MOTION_FEATURES))).astype(np.float32)
    if label:
        motion[:, MOTION_FEATURES.index("looming_center")] += np.linspace(0, 4, T)
    return VideoFeatures(vid, np.arange(T, dtype=np.float32) / 10.0, rng.normal(0, 1, (T, 512)).astype(np.float16), motion,
                         np.zeros((0, 8), np.float32), {"target_fps": 10.0},
                         np.abs(rng.normal(0, 0.05, (T, 20))).astype(np.float32))


def _videos(kind: str, n: int, positive_every: int = 6):
    out = {}
    for i in range(n):
        vid = f"synthetic_{kind}_{i:04d}"
        label = int(i % positive_every == 0)
        f = _toy_features(vid, label, seed=int(hashlib.sha256(vid.encode()).hexdigest()[:8], 16))
        out[vid] = (f, label)
    return out


def _keyframes(videos: dict):
    src = FeatureSource({v: f for v, (f, _) in videos.items()})
    full = C._build(src, "synthetic")
    pos = np.array([videos[v][1] for v in full.table.video_id])
    late = full.table.t.values >= ONSET_S
    status = np.where(pos == 0, "clip_weak_negative", np.where(late, "interval_positive", "unknown_pre_alert"))
    return src, full, status


def synthetic_pool(n_videos: int = 150):
    src, full, status = _keyframes(_videos("pool", n_videos))
    keep = status != "unknown_pre_alert"                                    # track S: known statuses only
    table = full.table[keep].reset_index(drop=True)
    cs = C.CandidateSet(table, full.X[keep], src, "synthetic")
    return cs, Oracle(dict(zip(table.frame_id, status[keep]))), {}


def synthetic_eval(n_videos: int = 60):
    _, full, _ = _keyframes(_videos("eval", n_videos))
    labels = {v: lab for v, (_, lab) in _videos("eval", n_videos).items()}
    X, y, g, video = [], [], [], []
    for i, (v, t) in enumerate(zip(full.table.video_id, full.table.t.values)):
        if labels[v] == 1:
            group = {9.0: "h0.5", 8.5: "h1.0", 8.0: "h1.5"}.get(round(float(t), 1))
        else:
            group = "neg" if round(float(t), 1) in (8.0, 8.5, 9.0) else None
        if group:
            X.append(full.X[i]), y.append(labels[v]), g.append(group), video.append(v)
    y, g, video = np.array(y), np.array(g), np.array(video)
    return SimpleNamespace(X=np.stack(X), y=y, g=g, video=video, videos=sorted(set(video.tolist())), samples=list(range(len(y))),
                           sha=hashlib.sha256(("|".join(video) + "".join(map(str, y))).encode()).hexdigest())
