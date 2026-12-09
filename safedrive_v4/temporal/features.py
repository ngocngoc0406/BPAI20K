"""Causal per-step channels for sequence models + multi-scale window features for LightGBM.

Per-step channels (all causal: step t uses only steps <= t):
  motion (28, signed-log), frame difference (20), relational cues raw + homography-compensated (2 x 18, signed-log),
  camera ego-motion statistics (6), and 6 missing-detection channels:
    no_objects, no_lead (lead vehicle absent), steps since any detection / since a lead vehicle (in s, capped at 5),
    lead features carried forward with exponential decay when the lead track drops out (lead_area, lead_bottom_y).
"""
from __future__ import annotations

import numpy as np

from src.features.motion_features import MOTION_FEATURES
from src.features.window_features import build_matrix, ego_channels, rel_channels, slog, video_window_matrix

LEAD_AREA = MOTION_FEATURES.index("lead_area")
LEAD_BOTTOM = MOTION_FEATURES.index("lead_bottom_y")
N_OBJ = MOTION_FEATURES.index("n_objects")
GAP_CAP_S = 5.0


def _since(flag: np.ndarray, fps: float) -> np.ndarray:
    out = np.empty(len(flag), np.float32)
    c = GAP_CAP_S * fps
    for i, f in enumerate(flag):
        c = 0.0 if f else min(c + 1, GAP_CAP_S * fps)
        out[i] = c / fps
    return out


def _carry(x: np.ndarray, present: np.ndarray, decay: float = 0.9) -> np.ndarray:
    out = np.empty_like(x)
    last = 0.0
    for i in range(len(x)):
        last = x[i] if present[i] else last * decay
        out[i] = last
    return out


def gap_channels(f) -> np.ndarray:
    m = f.motion
    det = m[:, N_OBJ] > 0
    lead = m[:, LEAD_AREA] > 0
    return np.stack([~det, ~lead, _since(det, f.fps), _since(lead, f.fps),
                     _carry(m[:, LEAD_AREA], lead), _carry(m[:, LEAD_BOTTOM], lead)], 1).astype(np.float32)


def step_channels(f, use_gaps: bool = True, use_comp: bool = True) -> np.ndarray:
    key = f"step:{use_gaps}:{use_comp}"
    if key not in f.derived:
        parts = [slog(f.motion), f.diff, slog(rel_channels(f, "rel_none"))]
        if use_comp:
            parts += [slog(rel_channels(f, "rel_h")), ego_channels(f, "ego_h")]
        if use_gaps:
            parts.append(gap_channels(f))
        X = np.concatenate(parts, 1).astype(np.float32)
        f.derived[key] = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return f.derived[key]


# ---------- LightGBM: multi-scale causal window aggregates ----------
V3_GROUPS = ["motion", "diff", "rel_none"]
NEW_GROUPS = ["motion", "diff", "rel_none", "rel_h", "ego_h"]


def multiscale_matrix(samples, feats, scales=(1.0, 3.0), groups=NEW_GROUPS):
    Xs, y = [], None
    for W in scales:
        X, y = build_matrix(samples, feats, W, groups)
        Xs.append(X)
    return np.concatenate(Xs, 1), y


def multiscale_video(f, t_ends, scales=(1.0, 3.0), groups=NEW_GROUPS):
    return np.concatenate([video_window_matrix(f, t_ends, W, groups) for W in scales], 1)
