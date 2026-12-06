"""N3-07A step 3: "find more like this" - nearest-neighbour search over the v3 window features (label-free).

Use: a reviewer marks a frame (e.g. a missed dangerous case); the tool lists the most similar unlabelled candidate frames from OTHER
videos so they can be queued for annotation. Space: signed-log + z-score of the 528 v3 window features (fitted on the candidate
set itself, no labels), cosine distance. Same-video neighbours are excluded (they are near-duplicates, not new evidence).
"""
from __future__ import annotations

import numpy as np


class SimilarFrames:
    def __init__(self, X: np.ndarray, frame_ids, video_ids):
        Z = np.sign(X) * np.log1p(np.abs(X))
        mu, sd = Z.mean(0), Z.std(0) + 1e-6
        Z = (Z - mu) / sd
        Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9
        self.Z = Z.astype(np.float32)
        self.ids = np.asarray(frame_ids)
        self.vid = np.asarray(video_ids)
        self.pos = {f: i for i, f in enumerate(self.ids)}

    def query(self, frame_id: str, k: int = 10, exclude=()) -> list[tuple[str, float]]:
        i = self.pos[frame_id]
        sim = self.Z @ self.Z[i]
        sim[self.vid == self.vid[i]] = -np.inf
        if exclude:
            sim[[self.pos[f] for f in exclude if f in self.pos]] = -np.inf
        top = np.argpartition(-sim, k)[:k]
        top = top[np.argsort(-sim[top])]
        return [(str(self.ids[j]), float(sim[j])) for j in top]

    def query_many(self, frame_ids, k: int = 10, per_query: int = 10) -> list[str]:
        """Union of neighbours of several queries (pool order: best similarity first, no duplicates)."""
        best: dict[str, float] = {}
        for f in frame_ids:
            for g, s in self.query(f, per_query):
                best[g] = max(best.get(g, -np.inf), s)
        return [g for g, _ in sorted(best.items(), key=lambda x: -x[1])][:k]
