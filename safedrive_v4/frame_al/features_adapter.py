"""A minimal "study-like" feature source so the LOCKED n3_07a.features.frame_matrix can be reused unchanged for any video.

frame_matrix(study, frames) only calls study.feats(video_id) -> VideoFeatures. FeatureSource provides exactly that from an in-memory
mapping (user videos, already guarded) without importing FrameStudy (which only knows dev Nexar videos)."""
from __future__ import annotations


class FeatureSource:
    def __init__(self, feats: dict | None = None):
        self._feats = dict(feats or {})

    def add(self, video_id: str, feat) -> None:
        if video_id in self._feats:
            raise ValueError(f"duplicate video id {video_id}")
        self._feats[video_id] = feat

    def feats(self, video_id: str):
        return self._feats[video_id]

    def videos(self) -> list[str]:
        return list(self._feats)
