"""Locked V4 candidate scorer (pickled by scripts/lock_candidate.py): V3 window features + new-source channels, 5-seed LightGBM bags."""
from __future__ import annotations

import numpy as np

import scripts.run_newinfo_study as NI
from scripts.compare_y11m_v3 import GROUPS as V3G, W


class Candidate:
    """Scores a video from its V3 cache + new-source channels. fusion: early (one bag on V3+new) or late (V3 bag + new-only bag)."""

    def __init__(self, sources, fusion, members, pcas):
        self.sources, self.fusion, self.members, self.pcas = sources, fusion, members, pcas

    def channels(self, feat, raw_v):
        out = []
        for s in self.sources:
            if s in ("dino", "mb"):
                steps, e = raw_v[s]
                blocks = [(0, 384), (384, 768), (768, 1152)] if s == "dino" else [(0, 576)]
                z = np.concatenate([p.transform(e[:, a:b]) for p, (a, b) in zip(self.pcas[s], blocks)], 1)
                out.append(NI.ffill(steps, z.astype(np.float32), len(feat.times)))
            else:
                out.append(raw_v[s])
        return out

    def score(self, feat, raw_v, t_ends):
        from src.features.window_features import video_window_matrix
        Xb = video_window_matrix(feat, t_ends, W, V3G)
        Xn = np.concatenate([NI.agg(feat, c, t_ends) for c in self.channels(feat, raw_v)], 1)
        if self.fusion == "early":
            return np.mean([m.predict_proba(np.c_[Xb, Xn])[:, 1] for m in self.members["early"]], 0)
        pb = np.mean([m.predict_proba(Xb)[:, 1] for m in self.members["v3"]], 0)
        pn = np.mean([m.predict_proba(Xn)[:, 1] for m in self.members["new"]], 0)
        z = 0.5 * NI.logit(pb) + 0.5 * NI.logit(pn)
        return 1 / (1 + np.exp(-z))
