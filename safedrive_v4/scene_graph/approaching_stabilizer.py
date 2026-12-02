"""Opt-in APPROACHING stabiliser validated by the pre-registered round 2 (docs/AI_CORE_ROUND2_RESULTS.md).

NOT wired into the pipeline or the builder, and OFF by default: the product keeps the builder's APPROACHING edges until the
semantic change it implies (raw, camera-relative scale growth instead of the builder's compensated one; audit P2) is approved.

Rule (identical to round 2 configuration B2_m5, which passed every lockbox criterion B-1..B-9):
  raw two-point g_t = (sqrt(A_t / A_{t-3}) - 1) / 0.3 of the object's own boxes (no camera transform), defined iff a box exists
  at t and t-3; stabilised signal = median of the last <= 5 defined g within the current continuous run of the track (reset at
  every gap); kinematic condition = median > 0.15; gate = builder velocity available, confidence >= min_conf, area >= min_area,
  corridor / adjacent region; persistence: hit now and >= 2 of the last 3 steps (an absent step is a miss).
Usage (causal, one call per builder snapshot):
    stab = ApproachingStabilizer(cfg)
    for snap in build_video(feat, cfg):
        approaching_ids = stab.update(snap)      # object node ids with a valid stabilised APPROACHING relation at this step
"""
from __future__ import annotations

from collections import defaultdict, deque

import numpy as np

from safedrive_v4.scene_graph.schema import REGION_IDS


class ApproachingStabilizer:
    def __init__(self, cfg: dict, window: int = 5, fps: float = 10.0):
        c = cfg["scene_graph"] if "scene_graph" in cfg else cfg
        self.k = int(c["k_steps"])
        self.thr = float(c["approach_growth_min"])
        self.min_conf, self.min_area = float(c["min_conf"]), float(c["min_area"])
        self.window, self.fps = int(window), float(fps)
        self.boxes: dict[int, dict[int, np.ndarray]] = defaultdict(dict)
        self.last_step: dict[int, int] = {}
        self.buf: dict[int, deque] = {}
        self.hits: dict[int, dict[int, bool]] = defaultdict(dict)

    @staticmethod
    def _area(b) -> float:
        return max(b[2] - b[0], 1e-4) * max(b[3] - b[1], 1e-4)

    def update(self, snap) -> list[str]:
        s = snap.step
        out = []
        for n in snap.nodes.values():
            tid = n.object_id
            if tid is None or n.bounding_box is None:
                continue
            b = np.asarray(n.bounding_box, float)
            self.boxes[tid][s] = b
            for old in [x for x in self.boxes[tid] if x < s - self.k]:
                del self.boxes[tid][old]
            if self.last_step.get(tid) != s - 1:                  # new continuous run: reset the median buffer
                self.buf[tid] = deque(maxlen=self.window)
            self.last_step[tid] = s
            p = self.boxes[tid].get(s - self.k)
            if p is None:
                continue
            g = float(np.clip((np.sqrt(self._area(b) / self._area(p)) - 1.0) / (self.k / self.fps), -5, 5))
            self.buf[tid].append(g)
            gate = (n.velocity_estimate is not None and (n.confidence or 0) >= self.min_conf and n.attrs["area"] >= self.min_area
                    and n.region in REGION_IDS[:3])
            if not gate:
                continue
            hit = float(np.median(self.buf[tid])) > self.thr
            self.hits[tid][s] = hit
            h = self.hits[tid]
            if hit and (1 + h.get(s - 1, False) + h.get(s - 2, False)) >= 2:
                out.append(n.node_id)
            for old in [x for x in h if x < s - 2]:
                del h[old]
        return out
