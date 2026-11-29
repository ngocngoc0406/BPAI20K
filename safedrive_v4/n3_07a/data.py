"""Dev-only data access for E9, video-level folds identical to v3, label-free candidate tables and the label oracle.

Held-out (test + test_ext) video ids are read from the split file ONLY to build a deny-list; their labels are dropped right after
parsing the annotation file and their feature caches are never opened (HeldOutAccess is raised).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from safedrive_v4.n3_07a import labels as L

GRID_HZ_CACHE = 10.0
CANDIDATE_STRIDE = 5            # every 5th cache step = 2 Hz candidate grid
E9_EVAL_FOLDS = (1, 2, 3, 4)
STAGE0_FOLD = 0
FORBIDDEN_COLUMNS = {"label", "status", "y", "time_of_event", "time_of_alert", "clip_label"}


class HeldOutAccess(RuntimeError):
    pass


class LabelAccessError(RuntimeError):
    pass


def source_frame_index(step: int, source_fps: float, target_fps: float = GRID_HZ_CACHE, start_s: float = 0.0) -> int:
    """Exactly the rule of src/preprocessing/frame_sampler.sample_on_grid: the first source frame whose timestamp
    idx / fps satisfies idx / fps + 1e-6 >= grid time start_s + step / target_fps."""
    T = start_s + step / target_fps
    return max(int(math.ceil((T - 1e-6) * source_fps - 1e-9)), 0)


def frame_id(video_id: str, step: int) -> str:
    return f"{video_id}@{step:05d}"


class FrameStudy:
    def __init__(self, max_videos: int | None = None):
        from src.data.dataset_loader import load_dataset
        from src.preprocessing.feature_cache import cache_path
        from src.utils.config import load_config, resolve
        self.cfg = load_config()
        sp = json.loads(resolve("data/processed/splits_full.json").read_text(encoding="utf-8"))
        self.held_out = frozenset(sp["test"]) | frozenset(sp.get("test_ext", []))
        dev_ids = list(sp["train"]) + list(sp["val"]) + list(sp.get("dev_new", []))
        dev_set = set(dev_ids)
        recs = {r.video_id: r for r in load_dataset(resolve(self.cfg["paths"]["annotations"]), resolve(self.cfg["paths"]["raw_dir"]))
                if r.video_id in dev_set}                      # held-out labels are dropped here
        self._fdir = resolve(self.cfg["paths"]["features_dir"])
        self._cache_path = cache_path
        self.dev = sorted(v for v in dev_ids if cache_path(self._fdir, v).exists())   # same rule and order as v3 Study
        assert not set(self.dev) & self.held_out, "held-out video in dev"
        self.recs = {v: recs[v] for v in self.dev}
        rng = np.random.default_rng(13)                      # identical to scripts/run_ew_study.Study
        self.fold: dict[str, int] = {}
        for lab in (0, 1):
            vs = [v for v in self.dev if self.recs[v].label == lab]
            rng.shuffle(vs)
            self.fold.update({v: i % 5 for i, v in enumerate(vs)})
        if max_videos:
            keep = set(sorted(self.dev, key=lambda v: hashlib.sha1(v.encode()).hexdigest())[:max_videos])
            self.dev = [v for v in self.dev if v in keep]
        self._feats: dict = {}

    # ------------------------------------------------------------------ guarded access
    def check_dev(self, v: str) -> None:
        if v in self.held_out:
            raise HeldOutAccess(f"held-out video {v} requested")
        if v not in self.recs:
            raise KeyError(f"{v} is not a dev video")

    def feats(self, v: str):
        self.check_dev(v)
        if v not in self._feats:
            from src.preprocessing.feature_cache import load_features
            self._feats[v] = load_features(self._cache_path(self._fdir, v))
        return self._feats[v]

    def videos_in(self, folds) -> list[str]:
        folds = set(folds)
        return [v for v in self.dev if self.fold[v] in folds]

    def pool_videos(self, eval_fold: int) -> list[str]:
        return [v for v in self.dev if self.fold[v] != eval_fold]

    def eval_windows(self, eval_fold: int, mode: str = "e9"):
        """v3-protocol evaluation windows (oof_ev[k], seed 5000 + k). E9 never evaluates on fold 0."""
        if mode == "e9" and eval_fold not in E9_EVAL_FOLDS:
            raise ValueError("E9 evaluation folds are 1-4; fold 0 is reserved for stage 0")
        from src.prediction.windows import eval_samples
        vids = self.videos_in([eval_fold])
        return eval_samples([self.recs[v] for v in vids], {v: self.feats(v) for v in vids}, self.cfg, seed=5000 + eval_fold)

    # ------------------------------------------------------------------ frames
    def frames(self, videos: list[str], stride: int = CANDIDATE_STRIDE, min_step: int = 0) -> pd.DataFrame:
        """All keyframes of the given videos on the candidate grid, WITHOUT labels."""
        rows = []
        for v in videos:
            f = self.feats(v)
            sfps = float(f.meta.get("source_fps") or 30.0)
            start = float(f.meta.get("start_s") or 0.0)
            for s in range(min_step, len(f.times), stride):
                rows.append((frame_id(v, s), v, s, float(f.times[s]), source_frame_index(s, sfps, f.fps, start)))
        return pd.DataFrame(rows, columns=["frame_id", "video_id", "step", "t", "frame_index"])

    def status_table(self, frames: pd.DataFrame) -> pd.Series:
        """Label status per frame (oracle side only; never passed to a sampler)."""
        out = []
        for v, t in zip(frames.video_id, frames.t):
            r = self.recs[v]
            out.append(L.status(r.label, r.time_of_alert, r.time_of_event, float(t)))
        return pd.Series(out, index=frames.frame_id.values)

    def candidate_pool(self, eval_fold: int, track: str = "S", mode: str = "e9") -> tuple[pd.DataFrame, "Oracle"]:
        """Label-free candidate table for the pool of `eval_fold` + the oracle holding the labels.
        track S: only known statuses; track R: every eligible frame (unknown frames need a human; the oracle refuses them)."""
        if mode == "e9" and eval_fold not in E9_EVAL_FOLDS:
            raise ValueError("E9 evaluation folds are 1-4")
        vids = self.pool_videos(eval_fold)
        fr = self.frames(vids)
        stt = self.status_table(fr)
        elig = ~stt.isin(L.INELIGIBLE).values
        if track == "S":
            elig &= stt.isin(L.KNOWN).values
        cand = fr[elig].reset_index(drop=True)
        assert not set(cand.video_id) & set(self.videos_in([eval_fold])), "eval-fold video in pool"
        assert not set(cand.video_id) & self.held_out
        return cand, Oracle(stt.loc[cand.frame_id].to_dict())


class Oracle:
    """Holds the labels of the candidate pool. Labels are only released by reveal(), after selection; every reveal is logged."""

    def __init__(self, status_by_frame: dict[str, str]):
        self._status = dict(status_by_frame)
        self.log: list[dict] = []
        self._revealed: dict[str, int | None] = {}

    def reveal(self, ids: list[str], round_index: int) -> dict[str, int | None]:
        out = {}
        for i in ids:
            if i not in self._status:
                raise LabelAccessError(f"{i} is not in the candidate pool")
            if i in self._revealed:
                raise LabelAccessError(f"{i} revealed twice")
            lab = L.label_of(self._status[i])
            if lab is None:
                lab = None            # unknown: a human would have to label it (track R); never turned into 0
            self._revealed[i] = lab
            out[i] = lab
        self.log.append({"round": round_index, "n": len(ids), "ids_sha": hashlib.sha256(",".join(ids).encode()).hexdigest()[:16]})
        return out

    def fork(self) -> "Oracle":
        """Fresh oracle over the same pool (one per strategy run, so each run has its own reveal log)."""
        return Oracle(self._status)

    @property
    def revealed(self) -> dict[str, int | None]:
        return dict(self._revealed)

    def n_revealed_positive(self) -> int:
        return sum(1 for v in self._revealed.values() if v == 1)

    def pool_status_counts(self) -> dict:
        from collections import Counter
        return dict(Counter(self._status.values()))
