"""Per-keyframe model inputs and difficulty proxies.

Model input: the v3 window features of the 1 s window ENDING at the keyframe, computed by calling the v3 function
src.features.window_features.video_window_matrix (read-only reuse; groups and W from the frozen v3 bundle), so the definition
cannot drift from v3. The window end passed to v3 is the cache grid time of the keyframe step; parity with the v3 training path
(build_matrix over WindowSample) and with the frozen bundle's feature names is tested.
Difficulty proxies (taxonomy K2; never model inputs, never labels):
  cache   n_tracks, min / median normalised box area, mean detector confidence, brightness (v3 motion channel) at the step
  decoded brightness (mean grey / 255), Laplacian variance (blur; lower = blurrier), saturated share (grey >= 250) of the source
          frame, computed on the frame downscaled to 640x360 (INTER_AREA)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

V3_GROUPS = ["motion", "diff", "rel_none"]
W = 1.0


def bundle_spec() -> dict:
    from src.utils.config import resolve
    b = json.loads(resolve("models/safedrive_v3/bundle.json").read_text(encoding="utf-8"))
    return {"groups": b["groups"], "window_s": b["window_s"], "fps": b["fps"], "feature_names": b["feature_names"]}


def frame_matrix(study, frames: pd.DataFrame) -> np.ndarray:
    """(N, 528) float32, rows in the order of `frames`."""
    from src.features.window_features import video_window_matrix
    from src.prediction.windows import window_indices
    X = np.zeros((len(frames), 528), np.float32)
    for v, idx in frames.groupby("video_id", sort=False).indices.items():
        f = study.feats(v)
        steps = frames.step.values[idx]
        t_end = f.times[steps]
        n = int(round(W * f.fps))
        last = np.array([window_indices(f.times, float(t), n)[-1] for t in t_end])
        assert np.array_equal(last, steps), f"{v}: window end does not land on the keyframe step"
        X[idx] = video_window_matrix(f, t_end, W, V3_GROUPS)
    return X


class Embedding:
    """z_f: standardise the 528 window features on the POOL candidates, then PCA(32) fitted on the pool only."""

    def __init__(self, dim: int = 32, seed: int = 0):
        self.dim, self.seed = dim, seed

    def fit(self, X_pool: np.ndarray) -> "Embedding":
        from sklearn.decomposition import PCA
        self.mu = X_pool.mean(0)
        self.sd = X_pool.std(0) + 1e-6
        self.pca = PCA(self.dim, random_state=self.seed).fit((X_pool - self.mu) / self.sd)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self.pca.transform((X - self.mu) / self.sd).astype(np.float32)


def cache_proxies(study, frames: pd.DataFrame) -> pd.DataFrame:
    from src.features.motion_features import MOTION_FEATURES
    bi, ci = MOTION_FEATURES.index("brightness"), MOTION_FEATURES.index("mean_det_conf")
    out = np.full((len(frames), 5), np.nan, np.float32)
    for v, idx in frames.groupby("video_id", sort=False).indices.items():
        f = study.feats(v)
        steps = frames.step.values[idx]
        tr = f.tracks
        for j, s in zip(idx, steps):
            rows = tr[tr[:, 0] == s]
            area = (rows[:, 6] - rows[:, 4]) * (rows[:, 7] - rows[:, 5]) if len(rows) else np.array([])
            out[j] = [len(rows), area.min() if len(area) else np.nan, np.median(area) if len(area) else np.nan,
                      f.motion[s, ci], f.motion[s, bi]]
    return pd.DataFrame(out, columns=["n_tracks", "min_box_area", "median_box_area", "mean_det_conf", "brightness_cache"],
                        index=frames.frame_id.values)


def decode_proxies(video_path: str | Path, frame_indices: list[int]) -> dict[int, tuple[float, float, float]]:
    """Sequential decode (grab, retrieve only the needed frames): {frame_index: (brightness, laplacian_var, saturated_share)}."""
    import cv2
    want = sorted(set(int(i) for i in frame_indices))
    out: dict[int, tuple[float, float, float]] = {}
    cap = cv2.VideoCapture(str(video_path))
    try:
        idx, k = 0, 0
        while k < len(want):
            if not cap.grab():
                break
            if idx == want[k]:
                ok, fr = cap.retrieve()
                if ok:
                    g = cv2.cvtColor(cv2.resize(fr, (640, 360), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
                    out[idx] = (float(g.mean() / 255.0), float(cv2.Laplacian(g, cv2.CV_64F, ksize=3).var()), float((g >= 250).mean()))
                k += 1
            idx += 1
    finally:
        cap.release()
    return out


def clip_rarity(study, videos) -> dict[str, float]:
    """Inverse frequency of the clip's light x weather x scene combination over the given pool videos (CLIP-level metadata;
    applied to every frame of the clip and reported as clip-level)."""
    from collections import Counter
    key = {v: tuple(study.recs[v].meta.get(k) for k in ("light_conditions", "weather", "scene")) for v in videos}
    c = Counter(key.values())
    return {v: 1.0 / c[key[v]] for v in videos}
