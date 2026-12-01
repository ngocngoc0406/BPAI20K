"""Dev-Nexar candidate pools for simulation studies (E9 compatibility check Q5, direction R-S / E10 readiness).

The pool of an evaluation fold is defined by the LOCKED FrameStudy.candidate_pool (videos of the other folds; track S keeps only
frames with a known Nexar status). The new generator (frame_al.candidates.from_dev_cache, all eligible keyframes) is run on the
same videos and the pool is taken as a row subset of it, so the check also proves that the new generator yields the E9 keyframes
and bit-identical window features. The oracle (labels) stays on the simulation side and never enters the candidate table.
"""
from __future__ import annotations

import numpy as np

from safedrive_v4.frame_al import candidates as C


class PoolMismatch(RuntimeError):
    pass


def pool_candidates(study, eval_fold: int, track: str = "S", check_features: bool = True):
    """Returns (CandidateSet in E9 pool order, oracle, checks)."""
    pool, oracle = study.candidate_pool(eval_fold, track)
    vids = list(dict.fromkeys(pool.video_id))
    full = C.from_dev_cache(study, vids)
    pos = {f: i for i, f in enumerate(full.table.frame_id)}
    missing = [f for f in pool.frame_id if f not in pos]
    if missing:
        raise PoolMismatch(f"{len(missing)} E9 pool frame(s) not produced by the new generator (e.g. {missing[0]})")
    rows = np.array([pos[f] for f in pool.frame_id], int)
    sub = full.table.iloc[rows].reset_index(drop=True)
    for col in ("frame_id", "video_id", "step", "frame_index"):
        if list(sub[col]) != list(pool[col]):
            raise PoolMismatch(f"column {col} differs from the E9 pool")
    if not np.array_equal(sub.t.values, pool.t.values):
        raise PoolMismatch("keyframe times differ from the E9 pool")
    X = full.X[rows]
    checks = {"n_pool": len(pool), "n_generated_all_eligible": len(full.table), "videos": len(vids), "frames_match": True}
    if check_features:
        from safedrive_v4.n3_07a.features import frame_matrix
        if not np.array_equal(X, frame_matrix(study, pool)):
            raise PoolMismatch("window features differ from the E9 feature matrix")
        checks["features_bit_identical"] = True
    cs = C.CandidateSet(sub, X, full.source, "nexar_dev")
    return cs, oracle, checks
