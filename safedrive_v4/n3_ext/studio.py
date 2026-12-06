"""Lightweight coordinator-side development selection; no oracle input."""
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

STRATEGIES = ("random", "risk", "mi", "proxy", "fusion", "context", "fusion_context", "cost_proxy")


def describe(table: pd.DataFrame, raw: pd.DataFrame, risk, mi) -> pd.DataFrame:
    out = table[["frame_id", "video_id", "step", "t"]].reset_index(drop=True).copy()
    out["risk"], out["mi"] = risk, mi
    detected = raw.n_objects > 0
    out["temporal"] = (raw.n_new_tracks + raw.n_lost_tracks) / raw.n_objects.clip(lower=1)
    confidence = (1 - raw.mean_det_conf).where(detected, 0)
    out["proxy"] = (confidence.rank(pct=True) + out.temporal.rank(pct=True)) / 2
    out["context"] = (raw.light.fillna("?").astype(str) + "|" + raw.weather.fillna("?").astype(str)
                      + "|" + np.select([~detected, raw.n_two_wheelers > 0], ["empty", "two-wheel"], default="other"))
    out["rarity"] = 1 - out.context.map(out.context.value_counts(normalize=True))
    out["cost"] = 1 + raw.n_objects
    if out.frame_id.duplicated().any() or not np.isfinite(out.select_dtypes("number")).all().all():
        raise ValueError("Duplicate frame or invalid feature")
    return out


def select(pool: pd.DataFrame, strategy: str, budget: int, seed: int, previous=(),
           cap: int = 5, gap: float = 1.0, cost_limit: float | None = None,
           visual_vectors: pd.DataFrame | None = None, max_cosine: float = .995) -> pd.DataFrame:
    if strategy not in STRATEGIES or budget < 0 or cap < 1 or gap < 0:
        raise ValueError("Invalid selection parameters")
    indexed = pool.set_index("frame_id", drop=False)
    times, contexts = defaultdict(list), Counter()
    excluded = set(previous)
    for row in indexed.loc[list(excluded)].itertuples():
        times[row.video_id].append(row.t)
        contexts[row.context] += 1
    vectors = None
    if visual_vectors is not None:
        if not 0 < max_cosine <= 1 or not indexed.index.isin(visual_vectors.index).all() or not visual_vectors.index.is_unique:
            raise ValueError("Near-duplicate filtering requires aligned embeddings for every frame")
        visual = visual_vectors.loc[indexed.index].to_numpy(dtype=float)
        norms = np.linalg.norm(visual,axis=1)
        if not np.isfinite(visual).all() or (norms <= 0).any():
            raise ValueError("Invalid visual embedding")
        vectors = pd.DataFrame(visual / norms[:,None],index=indexed.index)
    remaining = indexed.drop(index=list(excluded)).copy()
    fusion = (remaining.mi.rank(pct=True) + remaining.proxy.rank(pct=True)) / 2
    if vectors is not None:
        for old in sorted(excluded):
            cosine = vectors.loc[remaining.index].to_numpy() @ vectors.loc[old].to_numpy()
            remaining = remaining.loc[cosine < max_cosine]
        fusion = fusion.loc[remaining.index]
    scores = {"random": np.random.default_rng(seed).random(len(remaining)), "risk": remaining.risk,
              "mi": remaining.mi, "proxy": remaining.proxy, "fusion": fusion, "context": 0.,
              "fusion_context": fusion, "cost_proxy": fusion / remaining.cost}
    remaining["base_score"] = scores[strategy]
    eligible = [len(times[v]) < cap and all(abs(t - old) >= gap for old in times[v])
                for v, t in zip(remaining.video_id, remaining.t)]
    remaining = remaining.loc[eligible].copy()
    chosen = []
    spent = 0.
    while len(chosen) < budget and not remaining.empty:
        if cost_limit is not None:
            remaining = remaining[remaining.cost <= cost_limit - spent]
            if remaining.empty:
                break
        bonus = (1 / (1 + remaining.context.map(contexts))) if strategy in ("context", "fusion_context") else 0.
        remaining["selection_score"] = remaining.base_score + bonus
        row = remaining.loc[remaining.selection_score.idxmax()].copy()
        chosen.append(row)
        vid, t = row.video_id, row.t
        times[vid].append(t)
        contexts[row.context] += 1
        spent += row.cost
        same_video = remaining.video_id == vid
        conflict = same_video & ((remaining.t - t).abs() < gap)
        if len(times[vid]) >= cap:
            conflict = same_video
        if vectors is not None:
            similarity = vectors.loc[remaining.index].to_numpy() @ vectors.loc[row.name].to_numpy()
            conflict |= similarity >= max_cosine
        remaining = remaining.loc[~(conflict | (remaining.index == row.name))].copy()
    return pd.DataFrame(chosen, columns=remaining.columns).reset_index(drop=True)

