from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features.motion_features import MOTION_FEATURES  # noqa: E402
from src.preprocessing.feature_cache import VideoFeatures  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from tests.fixtures import make_blank_video, make_zoom_video  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    c = load_config()
    c["model"].update(epochs=3, ensemble_size=2, mc_samples=3, patience=2, batch_size=32)
    c["windows"].update(train_samples_per_video=4)
    return c


@pytest.fixture(scope="session")
def zoom_video(tmp_path_factory):
    return make_zoom_video(tmp_path_factory.mktemp("vid") / "zoom.mp4")


@pytest.fixture(scope="session")
def blank_video(tmp_path_factory):
    return make_blank_video(tmp_path_factory.mktemp("vid") / "blank.mp4")


def toy_features(vid: str, label: int, T: int = 120, seed: int = 0) -> VideoFeatures:
    """Random features for software tests only. Positives get a rising motion cue."""
    rng = np.random.default_rng(seed)
    m = rng.normal(0, 1, (T, len(MOTION_FEATURES))).astype(np.float32)
    if label:
        m[:, MOTION_FEATURES.index("looming_center")] += np.linspace(0, 4, T)
    return VideoFeatures(vid, np.arange(T, dtype=np.float32) / 10.0, rng.normal(0, 1, (T, 512)).astype(np.float16), m,
                         np.zeros((0, 8), np.float32), {"target_fps": 10.0},
                         np.abs(rng.normal(0, 0.05, (T, 20))).astype(np.float32))


@pytest.fixture()
def toy_dataset():
    from src.data.dataset_loader import VideoRecord
    recs, feats = [], {}
    for i in range(16):
        lab = i % 2
        vid = f"{i:05d}"
        recs.append(VideoRecord(vid, None, lab, 10.0 if lab else None, 8.5 if lab else None))
        feats[vid] = toy_features(vid, lab, seed=i)
    return recs, feats


@pytest.fixture(autouse=True)
def _campaign_logs_to_tmp(tmp_path, monkeypatch):
    """v3.4.4: no test may append to the real campaign logs in data/campaign or data/annotator_training."""
    from src.realworld import privacy, readiness, training
    monkeypatch.setattr(privacy, "REVIEW_LOG", tmp_path / "_privacy_review_log.jsonl")
    monkeypatch.setattr(training, "SUBMISSIONS", tmp_path / "_training_submissions.jsonl")
    monkeypatch.setattr(readiness, "ENCRYPTION_PATH", tmp_path / "_encryption_status.jsonl")


# ---------------------------------------------------------------- E10 safety: no test may execute an official unit
class RealOfficialExecution(AssertionError):
    """A test reached the real execution boundary with something other than synthetic data."""


@pytest.fixture(scope="session", autouse=True)
def _guard_e10_execution_boundary():
    """Layer 1 (whole session, also covers module fixtures): only SYNTHETIC may cross r_runner's execution boundary
    (READINESS never reaches it; the boundary itself additionally verifies that SYNTHETIC data really is synthetic)."""
    from safedrive_v4.frame_al import r_runner as R
    real = R._execute_unit

    def guarded(*args, **kwargs):
        mode = kwargs["mode"] if "mode" in kwargs else args[6]
        if mode != "SYNTHETIC":
            raise RealOfficialExecution(f"a test tried to execute a unit in mode {mode!r}")
        return real(*args, **kwargs)

    e10_main = ROOT / "experiments" / "v4" / "e10_main"
    existed = e10_main.exists()
    mp = pytest.MonkeyPatch()
    mp.setattr(R, "_execute_unit", guarded)
    yield
    mp.undo()
    assert e10_main.exists() == existed, "a test created or removed experiments/v4/e10_main"


@pytest.fixture(autouse=True)
def _hide_real_e10_code_lock(tmp_path, monkeypatch):
    """Layer 2: by default no test sees the real code lock, so results do not depend on whether it exists."""
    from safedrive_v4.frame_al import e10_prereg as P
    from safedrive_v4.frame_al import r_runner as R
    monkeypatch.setattr(R, "E10_LOCK", str(tmp_path / "_no_real_code_lock" / P.LOCK_V4))


@pytest.fixture()
def e10_boundary(monkeypatch):
    """Mocks the execution boundary and every training / inference / input-building call; records any attempt."""
    from safedrive_v4.frame_al import r_runner as R
    from safedrive_v4.n3_07a.model import FrameEnsemble
    calls = []

    def trap(name):
        def f(*a, **k):
            calls.append(name)
            raise RealOfficialExecution(f"{name} was reached")
        return f

    monkeypatch.setattr(R, "_execute_unit", trap("_execute_unit"))
    monkeypatch.setattr(R, "_build_inputs", trap("_build_inputs"))
    monkeypatch.setattr(R.S, "train", trap("scoring.train"))
    monkeypatch.setattr(R.S, "score", trap("scoring.score"))
    monkeypatch.setattr(R, "select_batch", trap("select_batch"))
    monkeypatch.setattr(FrameEnsemble, "fit", trap("FrameEnsemble.fit"))
    monkeypatch.setattr(FrameEnsemble, "predict_samples", trap("FrameEnsemble.predict_samples"))
    return calls
