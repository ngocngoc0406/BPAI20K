"""Milestone 1: candidate generation + held-out guard (safedrive_v4/frame_al)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from safedrive_v4.frame_al import candidates as C
from safedrive_v4.frame_al.heldout_guard import (HeldOutGuard, HeldOutVideo, RegistryMissing, build_registry, heldout_ids,
                                                 sha256_file)


class Boom:
    """Extractor that must never be called (proves the guard runs before any decoding)."""
    calls = 0

    def extract(self, *a, **k):
        Boom.calls += 1
        raise AssertionError("extractor called")


def _synthetic_feat(n=120, sfps=29.97, start=0.0, fps=10.0):
    from src.preprocessing.feature_cache import VideoFeatures
    times = np.array([round(start + k / fps, 4) for k in range(n)])
    return VideoFeatures("synthetic", times, np.zeros((n, 0), np.float16), np.zeros((n, 4), np.float32),
                         np.zeros((0, 8), np.float32), {"target_fps": fps, "source_fps": sfps, "start_s": start})


@pytest.fixture(scope="module")
def study():
    from safedrive_v4.n3_07a.data import FrameStudy
    return FrameStudy()


@pytest.fixture(scope="module")
def dev_videos(study):
    return sorted(study.dev)[:3]


# ------------------------------------------------------------------ sampling protocol
@pytest.mark.parametrize("sfps,start", [(29.97, 0.0), (30.0, 0.0), (25.0, 0.0), (29.97, 2.5)])
def test_keyframes_follow_the_2hz_grid_min_t_and_v3_frame_index(sfps, start):
    from src.preprocessing.frame_sampler import sample_on_grid
    f = _synthetic_feat(sfps=sfps, start=start)
    kf = C.keyframes(f, "v")
    assert list(kf.columns) == C.COLUMNS
    assert (kf.step % 5 == 0).all() and kf.step.diff().dropna().eq(5).all()            # 2 Hz keyframes on the 10 Hz grid
    assert (kf.t >= 1.0 - 1e-6).all()
    first = int(np.flatnonzero(f.times >= 1.0 - 1e-6)[0])
    assert kf.step.iloc[0] == int(np.ceil(first / 5) * 5)                              # the first eligible grid keyframe
    src = {k: idx for k, _, idx, _ in sample_on_grid(((i, i / sfps, None) for i in range(int(20 * sfps))), 10.0, start)}
    assert all(kf.frame_index.values == [src[s] for s in kf.step])                     # identical to v3 sample_on_grid
    assert kf.frame_id.iloc[0] == f"v@{kf.step.iloc[0]:05d}"


def test_keyframes_refuse_a_non_protocol_grid():
    with pytest.raises(C.ProtocolError):
        C.keyframes(_synthetic_feat(fps=15.0), "v")


def test_parity_with_e9_candidates_and_window_features(study, dev_videos):
    """Same keyframes and bit-identical window features as the locked E9 path (FrameStudy.frames + t >= 1 s, frame_matrix)."""
    from safedrive_v4.n3_07a.features import frame_matrix
    cs = C.from_dev_cache(study, dev_videos)
    ref = study.frames(dev_videos)
    ref = ref[ref.t >= 1.0 - 1e-6].reset_index(drop=True)
    for col in ("frame_id", "video_id", "step", "frame_index"):
        assert list(cs.table[col]) == list(ref[col])
    assert np.allclose(cs.table.t, ref.t, atol=0)
    assert np.array_equal(cs.X, frame_matrix(study, ref))
    assert cs.X.shape[1] == 528 and cs.kind == "nexar_dev"


def test_candidate_table_is_label_free_and_accepted_by_the_locked_sampler(study, dev_videos):
    from safedrive_v4.n3_07a.sampler import FrameSampler, State
    cs = C.from_dev_cache(study, dev_videos)
    assert not ({"label", "status", "y", "time_of_event", "time_of_alert", "clip_label"} & set(cs.table.columns))
    s = FrameSampler(cs.table, seed=1)
    st = State()
    sel, info = s.select("I1_random", 10, st, 1)
    assert len(sel) == 10 and s.audit(st) == {"spacing": 0, "total_cap": 0, "duplicates": 0}
    with pytest.raises(C.ProtocolError):
        C.CandidateSet(cs.table.assign(label=0), cs.X, cs.source, "nexar_dev")


def test_digest_is_deterministic(study, dev_videos):
    assert C.from_dev_cache(study, dev_videos).digest() == C.from_dev_cache(study, dev_videos).digest()


# ------------------------------------------------------------------ held-out protection
def test_dev_cache_refuses_held_out_ids_before_loading():
    class NoStudy:
        def feats(self, v):
            raise AssertionError("features of a held-out video were requested")
    ho = sorted(heldout_ids())[0]
    with pytest.raises(HeldOutVideo):
        C.from_dev_cache(NoStudy(), [ho])


def test_frame_study_itself_refuses_held_out(study):
    from safedrive_v4.n3_07a.data import HeldOutAccess
    with pytest.raises(HeldOutAccess):
        study.feats(sorted(heldout_ids())[0])


def _tmp_registry(tmp_path, content=b"heldout-bytes"):
    raw = tmp_path / "raw" / "test" / "positive"
    raw.mkdir(parents=True)
    (raw / "h0001.mp4").write_bytes(content)
    reg = tmp_path / "reg.json"
    build_registry(reg, tmp_path / "raw", frozenset({"h0001"}))
    return reg


def test_registry_stores_no_path_or_label(tmp_path):
    reg = json.loads(_tmp_registry(tmp_path).read_text())
    assert reg["n_files"] == 1 and set(reg["entries"][0]) == {"video_id", "sha256", "size_bytes"}
    assert "positive" not in json.dumps(reg) and "raw" not in json.dumps(reg["entries"])


def test_renamed_copy_of_a_held_out_video_is_blocked_before_decoding(tmp_path):
    reg = _tmp_registry(tmp_path)
    g = HeldOutGuard(ids=frozenset({"h0001"}), registry=reg)
    copy = tmp_path / "my_trip.mp4"
    copy.write_bytes(b"heldout-bytes")
    Boom.calls = 0
    with pytest.raises(HeldOutVideo):
        C.from_video_file(copy, g, extractor=Boom())
    assert Boom.calls == 0


def test_held_out_id_as_file_name_is_blocked(tmp_path):
    reg = _tmp_registry(tmp_path)
    ho = sorted(heldout_ids())[0]
    f = tmp_path / f"{ho}.mp4"
    f.write_bytes(b"other bytes")
    with pytest.raises(HeldOutVideo):
        C.from_video_file(f, HeldOutGuard(registry=reg), extractor=Boom())


def test_missing_registry_fails_closed(tmp_path):
    f = tmp_path / "trip.mp4"
    f.write_bytes(b"x")
    Boom.calls = 0
    with pytest.raises(RegistryMissing):
        C.from_video_file(f, HeldOutGuard(registry=tmp_path / "none.json"), extractor=Boom())
    assert Boom.calls == 0


def test_corrupted_registry_is_detected(tmp_path):
    reg = _tmp_registry(tmp_path)
    d = json.loads(reg.read_text())
    d["entries"][0]["sha256"] = "0" * 64
    reg.write_text(json.dumps(d))
    with pytest.raises(RuntimeError, match="corrupted"):
        HeldOutGuard(registry=reg)


def test_real_registry_covers_every_held_out_video():
    from src.utils.config import resolve
    p = resolve("data/processed/n3_07a/heldout_video_sha256.json")
    if not p.exists():
        pytest.skip("registry not built on this machine")
    reg = json.loads(p.read_text())
    ids = heldout_ids()
    assert reg["missing_ids"] == [] and {e["video_id"] for e in reg["entries"]} == set(ids) and reg["n_files"] == len(ids)
    assert all(set(e) == {"video_id", "sha256", "size_bytes"} for e in reg["entries"])
    HeldOutGuard()                                                  # integrity hash verifies


# ------------------------------------------------------------------ user-video path
def test_feature_config_mismatch_refuses_extraction(tmp_path, monkeypatch):
    from src.realworld import provenance
    reg = _tmp_registry(tmp_path)
    f = tmp_path / "trip.mp4"
    f.write_bytes(b"user bytes")
    monkeypatch.setattr(provenance, "check", lambda prov, ref=None: {"features_ok": False})
    Boom.calls = 0
    with pytest.raises(C.FeatureConfigMismatch):
        C.from_video_file(f, HeldOutGuard(registry=reg), extractor=Boom())
    assert Boom.calls == 0


def test_user_video_integration(tmp_path, study, dev_videos):
    """Guard -> config check -> extractor (fake: returns a real dev feature file) -> keyframes -> v3 window features -> sampler."""
    from safedrive_v4.n3_07a.features import frame_matrix
    from safedrive_v4.n3_07a.sampler import FrameSampler, State
    feat = study.feats(dev_videos[0])

    class FakeExtractor:
        def extract(self, path, vid, **k):
            from dataclasses import replace
            return replace(feat, video_id=vid), []

    reg = _tmp_registry(tmp_path)
    f = tmp_path / "trip.mp4"
    f.write_bytes(b"a user video")
    cs = C.from_video_file(f, HeldOutGuard(registry=reg), extractor=FakeExtractor())
    sha = sha256_file(f)
    vid = f"user_{sha[:16]}"
    assert cs.kind == "user" and set(cs.table.video_id) == {vid} and cs.video_sha256 == {vid: sha}
    assert cs.feature_config_sha256 is not None and "trip" not in json.dumps(cs.table.to_dict())
    ref = C.keyframes(feat, dev_videos[0])
    assert list(cs.table.step) == list(ref.step) and np.array_equal(cs.X, frame_matrix(study, ref))
    s = FrameSampler(cs.table, seed=3)
    st = State()
    sel, info = s.select("I1_random", 12, st, 1)
    assert info["max_per_video_in_batch"] <= 4 and s.audit(st)["spacing"] == 0
