"""Candidate keyframe generation for frame-level active learning (design §2.4; milestone 1).

Sampling protocol (identical to E9 / protocol lock §1, reused from the locked n3_07a code, never re-implemented):
  grid        every CANDIDATE_STRIDE-th step of the v3 10 Hz feature grid  ->  2 Hz keyframes
  eligibility t >= 1.0 s (the 1 s model window ending at the keyframe must not be left-padded)
  window      the v3 window features of the 1 s window ENDING at the keyframe (n3_07a.features.frame_matrix, which asserts that
              the window ends exactly on the keyframe step)
  frame index n3_07a.data.source_frame_index (the rule of v3 sample_on_grid)
Spacing / per-batch / cumulative caps are applied later by the locked FrameSampler, not here.

The output table is LABEL-FREE (it is passed to FrameSampler, which rejects label columns).

Sources:
  from_dev_cache(study, videos)      dev Nexar videos from the feature cache (FrameStudy refuses held-out ids)
  from_video_file(path, guard, ...)  any user video: held-out guard on id + raw-byte SHA-256 BEFORE decoding, then the v3
                                     FeatureExtractor (read-only, same settings as the app's analyze_video); the v3 feature
                                     configuration must equal the frozen one (provenance features_ok), otherwise refused.
User videos get the id "user_<sha256[:16]>" (no file name is stored; no collision with Nexar ids).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from safedrive_v4.frame_al.features_adapter import FeatureSource
from safedrive_v4.frame_al.heldout_guard import HeldOutGuard
from safedrive_v4.n3_07a.data import CANDIDATE_STRIDE, FORBIDDEN_COLUMNS, frame_id, source_frame_index
from safedrive_v4.n3_07a.labels import MIN_T, TOL

GRID_FPS = 10.0                     # v3 feature grid (cache / extractor target_fps)
KEYFRAME_HZ = GRID_FPS / CANDIDATE_STRIDE
WINDOW_S = 1.0
COLUMNS = ["frame_id", "video_id", "step", "t", "frame_index", "source_fps"]
PROTOCOL = {"keyframe_hz": KEYFRAME_HZ, "grid_fps": GRID_FPS, "stride": CANDIDATE_STRIDE, "window_s": WINDOW_S, "min_t": MIN_T,
            "frame_index_rule": "n3_07a.data.source_frame_index (v3 sample_on_grid)"}


class ProtocolError(ValueError):
    pass


class FeatureConfigMismatch(RuntimeError):
    pass


def keyframes(feat, video_id: str | None = None) -> pd.DataFrame:
    """2 Hz keyframes with t >= 1 s of one video (label-free)."""
    fps = float(feat.fps)
    if abs(fps - GRID_FPS) > 1e-9:
        raise ProtocolError(f"feature grid is {fps} Hz; the protocol requires the v3 {GRID_FPS} Hz grid")
    vid = video_id or feat.video_id
    sfps = float(feat.meta.get("source_fps") or 30.0)
    start = float(feat.meta.get("start_s") or 0.0)
    rows = []
    for s in range(0, len(feat.times), CANDIDATE_STRIDE):
        t = float(feat.times[s])
        if t < MIN_T - TOL:
            continue
        rows.append((frame_id(vid, s), vid, s, t, source_frame_index(s, sfps, fps, start), sfps))
    return pd.DataFrame(rows, columns=COLUMNS)


@dataclass
class CandidateSet:
    table: pd.DataFrame                 # label-free, COLUMNS
    X: np.ndarray                       # (N, 528) v3 window features, rows aligned with table
    source: FeatureSource
    kind: str                           # "user" | "nexar_dev"
    video_sha256: dict = field(default_factory=dict)      # user videos: video_id -> raw-byte sha256
    feature_config_sha256: str | None = None
    protocol: dict = field(default_factory=lambda: dict(PROTOCOL))

    def __post_init__(self):
        bad = FORBIDDEN_COLUMNS & set(self.table.columns)
        if bad:
            raise ProtocolError(f"candidate table carries label columns {sorted(bad)}")
        if len(self.table) != len(self.X):
            raise ProtocolError("feature rows not aligned with the candidate table")
        if not self.table.frame_id.is_unique:
            raise ProtocolError("duplicate frame ids")

    def digest(self) -> str:
        """Content hash of the candidate set (frame ids + features) for provenance."""
        h = hashlib.sha256(",".join(self.table.frame_id).encode())
        h.update(np.ascontiguousarray(self.X).tobytes())
        return h.hexdigest()


def _build(src: FeatureSource, kind: str, video_sha: dict | None = None, fcfg: str | None = None) -> CandidateSet:
    from safedrive_v4.n3_07a.features import frame_matrix
    parts = [keyframes(src.feats(v), v) for v in src.videos()]
    table = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLUMNS)
    X = frame_matrix(src, table) if len(table) else np.zeros((0, 528), np.float32)
    return CandidateSet(table, X, src, kind, dict(video_sha or {}), fcfg)


def frozen_feature_config_ok() -> str:
    """The current v3 feature configuration must be the frozen one (models/safedrive_v3). Returns its sha256."""
    from src.realworld import provenance as P
    prov = P.compute("models/safedrive_v3")
    chk = P.check(prov)
    if not chk.get("features_ok"):
        raise FeatureConfigMismatch("v3 feature configuration differs from the frozen reference; refusing to extract")
    return prov["feature_config_sha256"]


def from_dev_cache(study, videos: list[str], guard: HeldOutGuard | None = None) -> CandidateSet:
    """Dev Nexar videos from the feature cache. FrameStudy.feats raises HeldOutAccess for held-out ids; the guard double-checks."""
    guard = guard or HeldOutGuard(require_registry=False)
    src = FeatureSource()
    for v in videos:
        guard.check_video_id(v)
        src.add(v, study.feats(v))
    return _build(src, "nexar_dev")


def default_extractor():
    """Same perception settings as the app's analyze_video (v3 FeatureExtractor, no CNN; ego motion on)."""
    from src.features.extractor import FeatureExtractor
    from src.utils.config import load_config
    from src.utils.device import get_device
    return FeatureExtractor(load_config(), get_device(), use_cnn=False, use_ego=True)


def from_video_file(path: str | Path, guard: HeldOutGuard | None = None, extractor=None, max_duration_s: float | None = 600.0,
                    progress=None) -> CandidateSet:
    """User video. Order matters: guard (id + content hash, no decoding) -> feature-config check -> extraction."""
    guard = guard or HeldOutGuard()
    sha = guard.check_file(path)                      # raises HeldOutVideo / RegistryMissing before any decoding
    fcfg = frozen_feature_config_ok()
    vid = f"user_{sha[:16]}"
    fx = extractor or default_extractor()
    feat, _ = fx.extract(path, vid, progress=progress, max_duration_s=max_duration_s)
    return _build(FeatureSource({vid: feat}), "user", {vid: sha}, fcfg)
