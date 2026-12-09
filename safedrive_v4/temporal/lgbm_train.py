"""Per-fold LightGBM arms: V3-identical sampling (L7 dense negatives, 3 draws) on multi-scale features, optional negative mining
that reuses the N3-07A acquisition idea (uncertainty x hardness, diversity cap) versus random negatives at the same budget."""
from __future__ import annotations

import numpy as np

from safedrive_v4.temporal.features import NEW_GROUPS, multiscale_matrix, multiscale_video
from src.prediction.light_models import make_model
from src.prediction.windows import WindowSample, train_samples


def _streams(models, ids, feats, scales, groups, stride):
    out = {}
    for v in ids:
        f = feats[v]
        idx = np.arange(0, len(f.times), stride)
        X = multiscale_video(f, f.times[idx], scales, groups)
        out[v] = {"times": f.times[idx], "score": np.mean([m.predict_proba(X)[:, 1] for m in models], 0)}
    return out


def _candidates(neg_ids, feats, rng, per_video=30):
    c = []
    for v in neg_ids:
        f = feats[v]
        for t in rng.uniform(min(2.0, f.times[-1]), f.times[-1], per_video):
            c.append(WindowSample(v, float(t), 0, float("nan"), "minecand"))
    return c


def fit_predict(train_recs, test_ids, feats, cfg_windows, fold_seed, scales=(1.0, 3.0), groups=NEW_GROUPS, mining=None,
                budget=4000, cap=8, stride=2):
    r2 = np.random.default_rng(600 + fold_seed)
    tr = sum((train_samples(train_recs, feats, cfg_windows, r2) for _ in range(3)), [])
    X, y = multiscale_matrix(tr, feats, scales, groups)
    m = make_model("lgbm", 42).fit(X, y)
    info = {"n_train": len(y), "n_features": X.shape[1]}
    if mining in ("uncertain", "random"):
        rng = np.random.default_rng(1000 + fold_seed)
        cand = _candidates([r.video_id for r in train_recs if r.label == 0], feats, rng)
        if not cand:
            raise ValueError("no negative videos to mine from")
        if mining == "uncertain":
            Xc, _ = multiscale_matrix(cand, feats, scales, groups)
            members = [m] + [make_model("lgbm", 42 + s).set_params(subsample=0.7, subsample_freq=1, colsample_bytree=0.7).fit(X, y) for s in (1, 2)]
            P = np.stack([q.predict_proba(Xc)[:, 1] for q in members])
            score = P.mean(0) + P.std(0)                       # hard (false-alarm-like) and uncertain
            order = np.argsort(-score)
        else:
            order = rng.permutation(len(cand))
        chosen, per, times = [], {}, {}
        for i in order:                                        # diversity: <= cap per video, >= 1 s apart
            s = cand[i]
            if per.get(s.video_id, 0) >= cap or any(abs(s.t_end - t) < 1.0 for t in times.get(s.video_id, [])):
                continue
            chosen.append(s)
            per[s.video_id] = per.get(s.video_id, 0) + 1
            times.setdefault(s.video_id, []).append(s.t_end)
            if len(chosen) >= budget:
                break
        Xm, ym = multiscale_matrix(chosen, feats, scales, groups)
        m = make_model("lgbm", 42).fit(np.concatenate([X, Xm]), np.concatenate([y, ym]))
        info["mined"] = len(chosen)
    return _streams([m], test_ids, feats, scales, groups, stride), info
