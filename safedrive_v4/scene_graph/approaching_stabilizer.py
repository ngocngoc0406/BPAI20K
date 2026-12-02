"""APPROACHING stabiliser validated by the pre-registered round 2 (docs/AI_CORE_ROUND2_RESULTS.md).

Used by V4Pipeline (on by default with the frozen-v3 model, refused for a research bundle trained on builder edges) and by the
app's graph replay, through ApproachingEdgeReplacer. The builder itself is unchanged. APPROACHING then uses the raw,
camera-relative scale growth (the obj -> ego semantics established by audit P2) instead of the builder's compensated one.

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


class ApproachingEdgeReplacer(ApproachingStabilizer):
    """Replaces the builder's APPROACHING edges of a snapshot by the stabilised ones (same rule as update()).
    Edge fields mirror the builder: confidence = node reliability x (support / 3) x clip(g / (2 thr), 0, 1); the subjective-logic
    opinion is built from the last <= 10 evaluated (hit, reliability) observations (base rate 0.1, decay 0.9); the evidence holds
    the stabilised raw scale growth and its image TTC (tau = 1 / g, capped). Other relations are untouched."""

    def __init__(self, cfg: dict, window: int = 5, fps: float = 10.0):
        super().__init__(cfg, window, fps)
        c = cfg["scene_graph"] if "scene_graph" in cfg else cfg
        self.tau_cap = float(c["tau_cap_s"])
        self.evid: dict[int, deque] = {}
        self.valid_since: dict[int, float] = {}
        self.last_seen_step: dict[int, int] = {}
        self.base_rate = float(c.get("relation_base_rate", 0.1))
        self.decay = float(c.get("evidence_decay", 0.9))
        self.win = int(c.get("opinion_window", 10))

    def apply(self, snap) -> list[str]:
        from safedrive_v4.scene_graph.schema import EGO_ID, Edge
        from safedrive_v4.uncertainty.subjective_logic import weighted_observations
        s, t = snap.step, snap.timestamp
        gmed = {}
        for n in snap.nodes.values():
            if n.object_id is not None and n.object_id in self.buf and self.buf[n.object_id]:
                gmed[n.object_id] = float(np.median(self.buf[n.object_id]))
        valid_ids = set(self.update(snap))
        for n in snap.nodes.values():
            tid = n.object_id
            if tid is None or s not in self.hits.get(tid, {}):
                continue
            base = float(n.attrs.get("reliability", 1.0))
            self.evid.setdefault(tid, deque(maxlen=self.win)).append((bool(self.hits[tid][s]), base))
            self.last_seen_step[tid] = s
        for tid in [x for x, ls in self.last_seen_step.items() if s - ls > 3]:
            self.evid.pop(tid, None)
            self.valid_since.pop(tid, None)
            self.last_seen_step.pop(tid, None)
        new_edges = [e for e in snap.edges if not (e.relation_type == "APPROACHING" and e.target_node == EGO_ID)]
        for n in snap.nodes.values():
            tid = n.object_id
            if tid is None:
                continue
            if n.node_id not in valid_ids:
                self.valid_since.pop(tid, None)
                continue
            g = float(np.median(self.buf[tid]))
            h = self.hits[tid]
            support = float(h.get(s, False) + h.get(s - 1, False) + h.get(s - 2, False))
            base = float(n.attrs.get("reliability", 1.0))
            conf = float(np.clip(base * (support / 3.0) * np.clip(g / (2 * self.thr), 0.0, 1.0), 0.0, 1.0))
            self.valid_since.setdefault(tid, t)
            op = weighted_observations(list(self.evid.get(tid, [])), a=self.base_rate, decay=self.decay)
            tau = float(min(1.0 / g, self.tau_cap)) if g > self.thr else self.tau_cap
            new_edges.append(Edge(f"APPROACHING:{n.node_id}->{EGO_ID}@{s}", n.node_id, EGO_ID, "APPROACHING", conf, t,
                                  {"scale_growth": g, "tau_s": tau, "stabilized_median_steps": float(self.window)},
                                  {"first_seen": self.valid_since[tid], "last_seen": t, "support": support, "window_n": 3.0,
                                   "valid_since": self.valid_since[tid]}, float(op.u), op.to_dict()))
        snap.edges[:] = new_edges
        return sorted(valid_ids)
