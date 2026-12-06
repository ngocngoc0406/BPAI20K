"""K2 "hard image" proxies (docs/SAFEDRIVE_V4_HARD_IMAGE_TAXONOMY.md), computed WITHOUT labels for any (video, step).

Each proxy is a pipeline-measured surrogate, not human-confirmed difficulty (K3). Quantile thresholds are fitted once on a
label-free reference set of frames (all dev keyframes) and then frozen in a HardGroups object, so the same definition is used for
pool frames and evaluation windows.

Groups (a frame can be in several):
  night         clip light_conditions in {Dark, Twilight}
  bad_weather   clip weather in {Rain, Snow, Fog}
  dense         n_objects >= q75
  small_far     at least one object and max_area <= q25 (everything is small / far)
  low_conf      at least one object and mean_det_conf <= q25 (detector unsure)
  two_wheeler   n_two_wheelers > 0
  track_churn   n_new_tracks + n_lost_tracks >= q90 (tracker instability)
  cut_in        max_lateral_in >= q90 (an object moving laterally towards the ego path)
  closing       max_pair_closing >= q90
  empty         n_objects == 0
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

GROUPS = ("night", "bad_weather", "dense", "small_far", "low_conf", "two_wheeler", "track_churn", "cut_in", "closing", "empty")
GROUP_VI = {"night": "Đêm / chạng vạng", "bad_weather": "Mưa / tuyết", "dense": "Đông xe", "small_far": "Vật nhỏ / ở xa",
            "low_conf": "Detector không chắc", "two_wheeler": "Có xe hai bánh", "track_churn": "Tracking chập chờn",
            "cut_in": "Cắt ngang", "closing": "Hai vật lao vào nhau", "empty": "Không thấy vật nào"}
_COLS = ("n_objects", "max_area", "mean_det_conf", "n_two_wheelers", "n_new_tracks", "n_lost_tracks", "max_lateral_in",
         "max_pair_closing")


def raw_proxies(study, video_ids, steps) -> pd.DataFrame:
    """Per-row raw proxy values (label-free: motion channels of the cache + clip metadata)."""
    rows = []
    for v, s in zip(video_ids, steps):
        f = study.feats(v)
        names = f.meta["motion_features"]
        s = int(min(max(s, 0), len(f.times) - 1))
        m = f.motion[s]
        d = {c: float(m[names.index(c)]) for c in _COLS}
        meta = study.recs[v].meta
        d["light"] = meta.get("light_conditions")
        d["weather"] = meta.get("weather")
        rows.append(d)
    return pd.DataFrame(rows)


@dataclass
class HardGroups:
    q: dict = field(default_factory=dict)

    @classmethod
    def fit(cls, raw: pd.DataFrame) -> "HardGroups":
        has = raw.n_objects > 0
        q = {"dense": float(raw.n_objects.quantile(0.75)),
             "small_far": float(raw.max_area[has].quantile(0.25)),
             "low_conf": float(raw.mean_det_conf[has].quantile(0.25)),
             "track_churn": float((raw.n_new_tracks + raw.n_lost_tracks).quantile(0.90)),
             "cut_in": float(raw.max_lateral_in.quantile(0.90)),
             "closing": float(raw.max_pair_closing.quantile(0.90))}
        return cls(q)

    def assign(self, raw: pd.DataFrame) -> pd.DataFrame:
        q = self.q
        has = raw.n_objects > 0
        out = pd.DataFrame({
            "night": raw.light.isin(["Dark", "Twilight"]),
            "bad_weather": raw.weather.isin(["Rain", "Snow", "Fog"]),
            "dense": raw.n_objects >= max(q["dense"], 1),
            "small_far": has & (raw.max_area <= q["small_far"]),
            "low_conf": has & (raw.mean_det_conf <= q["low_conf"]),
            "two_wheeler": raw.n_two_wheelers > 0,
            "track_churn": (raw.n_new_tracks + raw.n_lost_tracks) >= max(q["track_churn"], 1),
            "cut_in": raw.max_lateral_in >= q["cut_in"],
            "closing": raw.max_pair_closing >= q["closing"],
            "empty": ~has,
        })
        return out[list(GROUPS)].astype(bool)
