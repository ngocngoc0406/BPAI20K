"""Owner decision 2026-12-06: without a VeraCrypt volume the app stores data in a normal local folder; video-file clips are saved,
live-camera clips are only saved into an encrypted store."""
from pathlib import Path

import safedrive_v4.event_memory.store as E
from safedrive_v4.event_memory.store import EventStore, V4Event


def _ev():
    return V4Event("e1", "t", "video", "risk_event", 1, 1, 1, "MODERATE", 0.6, 0.1, 0.8, False, [], [])


def test_unencrypted_local_store_saves_video_clips_but_not_camera(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "default_root", lambda: (tmp_path / "safedrive_v4_events", False))
    st = EventStore()
    assert not st.encrypted and st.clips_allowed and not st.camera_clips_allowed
    clip = tmp_path / "c.mp4"
    clip.write_bytes(b"x")
    ev = st.attach_clip(st.save(_ev()), clip)
    assert ev.clip_status == "saved" and Path(ev.clip).exists()


def test_encrypted_store_allows_camera_clips(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "default_root", lambda: (tmp_path / "safedrive_v4_events", True))
    assert EventStore().camera_clips_allowed


def test_missing_sessions_link_falls_back_to_local_folder(tmp_path, monkeypatch):
    import safedrive_v4.config as C
    monkeypatch.setattr(C, "resolve", lambda p: tmp_path / p)          # data/sessions does not exist under tmp_path
    root, enc = E.default_root()
    assert root == tmp_path / "data/safedrive_v4_events" and enc is False
