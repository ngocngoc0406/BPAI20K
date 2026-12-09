"""Scoring of per-video score streams with the frozen V3 streaming definitions (src/evaluation/*), plus a per-video table that
supports video bootstrap, EDR/lead time at any FA budget, and nested model selection.

Threshold grid: quantile levels of the stream's negative-video scores (same levels for every model), so tables of different
models can be mixed row-wise in nested selection (rows = videos, columns = grid levels)."""
from __future__ import annotations

import numpy as np

from src.evaluation.early_warning import alarm_onsets
from src.evaluation.metrics import nexar_map
from src.evaluation.streaming import MAX_LEAD
from src.uncertainty.calibration import ece

LEVELS = np.linspace(0.80, 1.0, 161)
BUDGETS = (5, 10, 20)
LEADS = (1.0, 2.0, 3.0)


def video_table(streams: dict, recs: dict, ids: list, k: int = 3, warmup: float = 1.0) -> dict:
    neg = np.concatenate([np.asarray(streams[v]["score"], float) for v in ids if recs[v].label == 0])
    grid = np.r_[np.quantile(neg, LEVELS), neg.max() + 1e-6]
    n, J = len(ids), len(grid)
    is_pos, hours, fa, lead = np.zeros(n, bool), np.zeros(n), np.zeros((n, J)), np.full((n, J), np.nan)
    for i, v in enumerate(ids):
        r, s = recs[v], streams[v]
        t, sc = np.asarray(s["times"], float), np.asarray(s["score"], float)
        keep = t >= warmup - 1e-6
        t, sc = t[keep], sc[keep]
        if r.label == 1 and r.time_of_event is not None:
            is_pos[i] = True
            m = t < r.time_of_event
            for j, th in enumerate(grid):
                ons = [o for o in alarm_onsets(t[m], sc[m], th, k) if o >= r.time_of_event - MAX_LEAD]
                if ons:
                    lead[i, j] = r.time_of_event - ons[0]
        elif r.label == 0:
            hours[i] = (t[-1] - t[0]) / 3600 if len(t) > 1 else 0.0
            fa[i] = [len(alarm_onsets(t, sc, th, k)) for th in grid]
    return dict(ids=list(ids), is_pos=is_pos, hours=hours, fa=fa, lead=lead, grid=grid)


def at_budgets(tab: dict, w: np.ndarray | None = None) -> dict:
    """Recall, EDR@1/2/3 s and median lead at the lowest threshold whose FA/h <= budget (V3 rule), for video weights w."""
    w = np.ones(len(tab["ids"])) if w is None else w
    pos, neg = tab["is_pos"], ~tab["is_pos"]
    fah = (w[neg, None] * tab["fa"][neg]).sum(0) / max(float((w[neg] * tab["hours"][neg]).sum()), 1e-9)
    wp = w[pos]
    L = tab["lead"][pos]
    out = {}
    for b in BUDGETS:
        ok = np.where(fah <= b)[0]
        j = ok[0] if len(ok) else len(fah) - 1
        hit = ~np.isnan(L[:, j])
        res = {"recall": float((wp * hit).sum() / wp.sum()), "fa_per_hour": float(fah[j])}
        for x in LEADS:
            res[f"edr@{x:g}s"] = float((wp * (np.nan_to_num(L[:, j], nan=-1) >= x)).sum() / wp.sum())
        lv = L[hit, j]
        res["median_lead_s"] = float(np.median(np.repeat(lv, wp[hit].astype(int)))) if hit.any() and wp[hit].sum() >= 1 else float("nan")
        out[b] = res
    out["S"] = float(np.mean([out[b]["recall"] for b in BUDGETS]))
    return out


def window_map(streams: dict, windows: list, horizons) -> float:
    """Window mAP on the study's fixed OOF evaluation windows, scoring each window with the stream value at its end time."""
    y, p, g = [], [], []
    for s in windows:
        st = streams[s.video_id]
        i = max(int(np.searchsorted(st["times"], s.t_end + 1e-4, side="right") - 1), 0)
        y.append(s.label), p.append(float(st["score"][i])), g.append(s.group)
    return float(nexar_map(np.array(y, float), np.array(p), np.array(g), horizons)["mAP"])


def crossfit_ece(streams: dict, folds_windows: dict) -> float:
    """ECE after Platt scaling cross-fitted over folds (fit on the other folds' windows)."""
    from sklearn.linear_model import LogisticRegression
    data = {}
    for k, ws in folds_windows.items():
        p = []
        for s in ws:
            st = streams[s.video_id]
            i = max(int(np.searchsorted(st["times"], s.t_end + 1e-4, side="right") - 1), 0)
            p.append(float(st["score"][i]))
        data[k] = (np.array(p), np.array([s.label for s in ws], float))
    P, Y = [], []
    for k in data:
        Xtr = np.concatenate([data[j][0] for j in data if j != k])
        ytr = np.concatenate([data[j][1] for j in data if j != k])
        lg = lambda x: np.log(np.clip(x, 1e-6, 1 - 1e-6) / (1 - np.clip(x, 1e-6, 1 - 1e-6)))  # noqa: E731
        m = LogisticRegression(C=1e6).fit(lg(Xtr)[:, None], ytr)
        P.append(m.predict_proba(lg(data[k][0])[:, None])[:, 1])
        Y.append(data[k][1])
    return ece(np.concatenate(P), np.concatenate(Y))


def mix(tabs: dict, choice_per_video: list) -> dict:
    base = next(iter(tabs.values()))
    out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in base.items()}
    for i, c in enumerate(choice_per_video):
        out["fa"][i], out["lead"][i] = tabs[c]["fa"][i], tabs[c]["lead"][i]
    return out


def nested_select(tabs: dict, fold_of: np.ndarray) -> tuple[dict, dict]:
    """For each outer fold pick the candidate with the best S on the other folds; return the mixed table and the choices."""
    choice = {}
    for o in sorted(set(fold_of)):
        w = (fold_of != o).astype(float)
        choice[int(o)] = max(tabs, key=lambda c: at_budgets(tabs[c], w)["S"])
    return mix(tabs, [choice[int(f)] for f in fold_of]), choice


def paired(ta: dict, tb: dict, n: int = 2000, seed: int = 0) -> dict:
    """Video bootstrap of (a - b) for S, recall@10 and EDR@2s@10."""
    rng = np.random.default_rng(seed)
    nv = len(ta["ids"])
    keys = [("S", None), ("recall", 10), ("edr@2s", 10)]
    point = {f"{k}{'' if b is None else '@' + str(b)}": (at_budgets(ta)["S"] - at_budgets(tb)["S"]) if b is None
             else at_budgets(ta)[b][k] - at_budgets(tb)[b][k] for k, b in keys}
    draws = {name: [] for name in point}
    for _ in range(n):
        w = np.bincount(rng.integers(0, nv, nv), minlength=nv).astype(float)
        A, B = at_budgets(ta, w), at_budgets(tb, w)
        for (k, b), name in zip(keys, draws):
            draws[name].append(A["S"] - B["S"] if b is None else A[b][k] - B[b][k])
    return {name: dict(point=round(point[name], 4), ci95=[round(float(np.quantile(d, .025)), 4), round(float(np.quantile(d, .975)), 4)],
                       p_better=round(float((np.array(d) > 0).mean()), 3)) for name, d in draws.items()}
