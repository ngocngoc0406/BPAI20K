"""B2: evaluation of E9 models on the v3-protocol evaluation windows of the evaluation fold.

Evaluation set (protocol lock §1): oof_ev[k] = eval_samples(fold-k clips, seed 5000 + k): for every event clip the windows ending
0.5 / 1.0 / 1.5 s before time_of_event (positives, group "h0.5"/"h1.0"/"h1.5"), for every normal clip three windows at one random
anchor (negatives, group "neg"). Negatives therefore only come from NORMAL clips: an unknown frame is never a negative here either.
Metric: src.evaluation.metrics.nexar_map (AP per horizon = that horizon's positives vs all negatives; mAP = mean), reported per
horizon. NA (with a reason) when the metric cannot be computed (degenerate single-class training set; a horizon without both classes).
weighted_ap reproduces sklearn's average_precision_score with integer sample weights (used by the bootstrap; tested for equality).
"""
from __future__ import annotations

import hashlib

import numpy as np

HORIZONS = (0.5, 1.0, 1.5)


class EvalSet:
    def __init__(self, study, eval_fold: int):
        from safedrive_v4.n3_07a.features import V3_GROUPS, W
        from src.features.window_features import build_matrix
        ev = study.eval_windows(eval_fold)                       # refuses fold 0 in E9 mode
        vids = sorted({s.video_id for s in ev})
        for v in vids:
            study.check_dev(v)
        self.eval_fold = eval_fold
        self.samples = ev
        self.X, y = build_matrix(ev, {v: study.feats(v) for v in vids}, W, V3_GROUPS)
        self.y = y.astype(int)
        self.g = np.array([s.group for s in ev])
        self.video = np.array([s.video_id for s in ev])
        self.t_end = np.array([s.t_end for s in ev])
        self.videos = vids
        neg_clip = {v for v in vids if study.recs[v].label == 0}
        assert all((self.video[i] in neg_clip) == (self.y[i] == 0) for i in range(len(self.y))), "negative not from a normal clip"
        self.sha = hashlib.sha256(("|".join(f"{v}:{t:.4f}:{yy}:{gg}" for v, t, yy, gg in
                                           zip(self.video, self.t_end, self.y, self.g))).encode()).hexdigest()

    def summary(self) -> dict:
        from collections import Counter
        return {"eval_fold": self.eval_fold, "windows": int(len(self.y)), "videos": len(self.videos), "groups": dict(Counter(self.g)),
                "positives": int(self.y.sum()), "sha256": self.sha}


def evaluate(p: np.ndarray, es: EvalSet, degenerate: bool = False) -> dict:
    from src.evaluation.metrics import nexar_map
    if degenerate:
        return {"mAP": None, **{f"ap_h{h}": None for h in HORIZONS}, "na_reason": "degenerate model: single-class training set"}
    m = nexar_map(es.y, np.asarray(p, float), es.g, list(HORIZONS))
    out = {"mAP": m.get("mAP"), "na_reason": None}
    missing = []
    for h in HORIZONS:
        k = f"ap_h{h}"
        out[k] = m.get(k)
        if k not in m:
            missing.append(h)
    if missing:
        out["mAP"] = None
        out["na_reason"] = f"horizon(s) {missing} without both classes in the evaluation set"
    return out


def weighted_ap(y: np.ndarray, s: np.ndarray, w: np.ndarray) -> float:
    """sklearn average_precision_score(y, s, sample_weight=w): sum over distinct thresholds (descending) of
    (R_i - R_{i-1}) * P_i."""
    order = np.argsort(-s, kind="mergesort")
    y, s, w = y[order], s[order], w[order]
    tpw, fpw = np.cumsum(w * (y == 1)), np.cumsum(w * (y == 0))
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]          # last index of each distinct score
    tp, fp = tpw[last], fpw[last]
    P = tp[-1]
    if P <= 0:
        return float("nan")
    prec = np.divide(tp, tp + fp, out=np.zeros_like(tp, dtype=float), where=(tp + fp) > 0)
    rec = tp / P
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def weighted_map(y, s, g, w) -> float:
    neg = g == "neg"
    aps = []
    for h in HORIZONS:
        m = (g == f"h{h}") | neg
        if (w[m] * (y[m] == 1)).sum() > 0 and (w[m] * (y[m] == 0)).sum() > 0:
            aps.append(weighted_ap(y[m], s[m], w[m]))
        else:
            return float("nan")
    return float(np.mean(aps))
