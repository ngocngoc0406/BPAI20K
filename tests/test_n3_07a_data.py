"""E9 on the real dev caches: held-out access, fold isolation and parity with v3 / E5, video-level leakage, candidate
eligibility, feature parity with the v3 feature path, frame-index mapping and decoded proxies."""
from __future__ import annotations

import glob
import json

import numpy as np
import pytest

from src.utils.config import resolve

pytestmark = pytest.mark.skipif(not glob.glob(str(resolve("data/processed/features/clean/00063.npz"))), reason="no caches")


@pytest.fixture(scope="module")
def study():
    from safedrive_v4.n3_07a.data import FrameStudy
    return FrameStudy()


def test_held_out_is_never_loaded(study):
    from safedrive_v4.n3_07a.data import HeldOutAccess
    assert not set(study.recs) & study.held_out and not set(study.dev) & study.held_out
    h = sorted(study.held_out)[0]
    with pytest.raises(HeldOutAccess):
        study.feats(h)
    assert not set(study._feats) & study.held_out


def test_folds_identical_to_v3_and_e5(study):
    import hashlib
    cfg = json.loads(resolve("experiments/v4/annotation_e5_declared_20261129_094015/config.json").read_text(encoding="utf-8"))
    pool0 = [v for v in study.dev if study.fold[v] != 0]
    ev0 = sorted(v for v in study.dev if study.fold[v] == 0)
    assert hashlib.sha256(",".join(pool0).encode()).hexdigest()[:16] == cfg["pool_hash"]
    assert hashlib.sha256(",".join(ev0).encode()).hexdigest()[:16] == cfg["eval_hash"]
    assert len(study.dev) == 1276


def test_fold_isolation_and_video_level_leakage(study):
    from safedrive_v4.n3_07a.data import E9_EVAL_FOLDS
    with pytest.raises(ValueError):
        study.candidate_pool(0, "S")                   # fold 0 is never an E9 evaluation fold
    with pytest.raises(ValueError):
        study.eval_windows(0)
    assert E9_EVAL_FOLDS == (1, 2, 3, 4)
    k = 1
    pool = set(study.pool_videos(k))
    ev = set(study.videos_in([k]))
    assert not pool & ev and pool | ev == set(study.dev)
    ev_windows = study.eval_windows(k)
    assert {s.video_id for s in ev_windows} <= ev                     # eval windows only from eval-fold videos


def test_candidate_eligibility_tracks_and_no_labels(small_pool):
    cand, oracle, cand_r = small_pool
    from safedrive_v4.n3_07a.data import FORBIDDEN_COLUMNS
    assert not FORBIDDEN_COLUMNS & set(cand.columns)
    assert (cand.t >= 1.0 - 1e-6).all() and (cand.step % 5 == 0).all()
    st = oracle.pool_status_counts()
    assert set(st) <= {"interval_positive", "clip_weak_negative"}
    assert len(cand_r) > len(cand)


@pytest.fixture(scope="module")
def small_pool(study):
    from safedrive_v4.n3_07a.data import FrameStudy
    sub = FrameStudy(max_videos=60)
    cand, oracle = sub.candidate_pool(1, "S")
    cand_r, _ = sub.candidate_pool(1, "R")
    return cand, oracle, cand_r


def test_feature_parity_with_v3_training_path_and_bundle(study):
    from safedrive_v4.n3_07a import features as F
    from src.features.window_features import build_matrix, channel_names
    from src.prediction.windows import WindowSample
    spec = F.bundle_spec()
    assert spec["groups"] == F.V3_GROUPS and spec["window_s"] == F.W and spec["fps"] == 10
    assert channel_names(F.V3_GROUPS) == spec["feature_names"] and len(spec["feature_names"]) == 528
    vids = [v for v in study.dev if study.fold[v] == 2][:3] + [v for v in study.dev if study.fold[v] == 3][-3:]
    fr = study.frames(vids, stride=7, min_step=10)
    X = F.frame_matrix(study, fr)
    samples = [WindowSample(v, float(study.feats(v).times[s]), 0, float("nan")) for v, s in zip(fr.video_id, fr.step)]
    Xv3, _ = build_matrix(samples, {v: study.feats(v) for v in vids}, 1.0, F.V3_GROUPS)
    assert X.shape == Xv3.shape == (len(fr), 528)
    assert np.array_equal(X, Xv3)                                     # bit-identical to the v3 training feature path
    assert len(fr) > 300 and len(set(fr.video_id)) == 6


def test_frame_scores_are_per_frame_not_per_video(study):
    from safedrive_v4.n3_07a import features as F
    v = study.dev[5]
    fr = study.frames([v], min_step=10)
    X = F.frame_matrix(study, fr)
    assert len(np.unique(X.round(5), axis=0)) > 0.9 * len(fr)        # distinct inputs per keyframe of one video


def test_frame_mapping_source_fps_and_decoded_brightness(study):
    import cv2
    from safedrive_v4.n3_07a import features as F
    vids = study.dev[:4]
    dec_b, cache_b = [], []
    for v in vids:
        f = study.feats(v)
        cap = cv2.VideoCapture(str(study.recs[v].path))
        fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        assert abs(float(f.meta["source_fps"]) - fps) < 1e-6
        fr = study.frames([v], stride=40, min_step=10)
        assert (fr.frame_index < n).all()
        d = F.decode_proxies(study.recs[v].path, fr.frame_index.tolist())
        assert len(d) == len(fr)
        prox = F.cache_proxies(study, fr)
        dec_b += [d[i][0] for i in fr.frame_index]
        cache_b += list(prox.brightness_cache.values)
        assert all(d[i][1] >= 0 and 0 <= d[i][2] <= 1 for i in fr.frame_index)
    r = np.corrcoef(dec_b, cache_b)[0, 1]
    assert r > 0.95, r
