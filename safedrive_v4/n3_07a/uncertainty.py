"""The six registered uncertainty metrics (protocol lock §4). Input P: (M, N) member probabilities for N keyframes.
All metrics are oriented so that LARGER = MORE uncertain and are normalised to [0, 1]:

  U-H     entropy of the mean        H(p̄) / ln 2,  H(p) = -p ln p - (1-p) ln(1-p),  p clipped to [1e-6, 1 - 1e-6]
  U-MI    mutual information (BALD)  (H(p̄) - mean_m H(p_m)) / ln 2,  clipped at 0
  U-SD    member disagreement        2 * std_m(p_m)   (population std; max 0.5 for p in [0, 1])
  U-MG    distance to 0.5            1 - |2 p̄ - 1|
  U-MGop  distance to the operational threshold tau:  1 - |p̄ - tau| / max(tau, 1 - tau)
  U-TV    temporal instability       |p̄(t) - p̄(t - 0.5 s)|  (the previous 2 Hz keyframe of the same video; 0 when t - 0.5 s < 1.0 s)

Redundancy: for a binary output U-H and U-MG are strictly monotone functions of |p̄ - 0.5|, so they produce IDENTICAL rankings
(only their normalised values differ). U-MI and U-SD both measure member disagreement and are expected to be strongly
correlated. U-MGop equals U-MG when tau = 0.5. Stage 0 reports all of them; ranking-identical metrics tie by construction.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-6
LN2 = float(np.log(2.0))
METRICS = ("U-H", "U-MI", "U-SD", "U-MG", "U-MGop", "U-TV")
SIMPLICITY_ORDER = ("U-H", "U-SD", "U-MI", "U-MG", "U-MGop", "U-TV")     # tie-break order of stage 0


def binary_entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def operational_tau(p_labelled_neg: np.ndarray, q: float = 0.99, min_n: int = 50) -> float:
    """tau = 99th percentile of p̄ over REVEALED weak-negative keyframes (≈ 1 % false-alarm rate among normal frames); 0.5 when
    fewer than min_n negatives have been revealed. Uses labels of the labelled set only."""
    p = np.asarray(p_labelled_neg, float)
    return float(np.quantile(p, q)) if len(p) >= min_n else 0.5


def metrics(P: np.ndarray, tau: float = 0.5, p_prev: np.ndarray | None = None, has_prev: np.ndarray | None = None) -> dict[str, np.ndarray]:
    P = np.asarray(P, float)
    pbar = P.mean(0)
    h = binary_entropy(pbar)
    mi = np.maximum(h - binary_entropy(P).mean(0), 0.0)
    out = {"U-H": h / LN2, "U-MI": np.minimum(mi / LN2, 1.0), "U-SD": np.minimum(2 * P.std(0), 1.0),
           "U-MG": 1 - np.abs(2 * pbar - 1),
           "U-MGop": np.clip(1 - np.abs(pbar - tau) / max(tau, 1 - tau), 0.0, 1.0)}
    if p_prev is None:
        out["U-TV"] = np.zeros_like(pbar)
    else:
        tv = np.abs(pbar - np.asarray(p_prev, float))
        out["U-TV"] = np.where(has_prev if has_prev is not None else True, tv, 0.0)
    out["p_mean"] = pbar
    return out
