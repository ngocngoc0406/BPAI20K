"""Page 8 (Annotation Intelligence) renders for an annotator and a coordinator on a temporary store; the annotator view shows
no model output and no coordinator tab; refused when the encrypted volume is absent."""
from __future__ import annotations

import json

import numpy as np
import pytest

from src.utils.config import resolve

PAGE = str(resolve("safedrive_v4/app/views/labeling.py"))


@pytest.fixture()
def env(tmp_path, monkeypatch):
    import safedrive_v4.event_memory.store as E
    from src.realworld import privacy
    root = tmp_path / "sessions" / "v4"
    root.mkdir(parents=True)
    monkeypatch.setattr(E, "default_root", lambda: (root, True))
    acc = tmp_path / "access.json"
    acc.write_text(json.dumps({"raw_access": ["ANN-A", "ANN-B"], "coordinators": ["COORD-01"]}))
    monkeypatch.setattr(privacy, "ACCESS_PATH", acc)
    from safedrive_v4.annotation.schema import TemporalEvent
    from safedrive_v4.annotation.store import AnnotationStore
    S = AnnotationStore(access_path=acc)
    for ann, cat in (("ANN-A", "near_miss"), ("ANN-B", "risk_event")):
        ref = S.save_evidence("00071", np.full((30, 40, 3), 80, np.uint8), 5.0, 150)
        S.put("event", TemporalEvent("00071", ann, cat, 4, 6, 5, [], [ref], "lead brakes"))
        S.submit("00071", ann)
    return S


def _app(tab: str = "Gán nhãn"):
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    st.cache_data.clear()
    at = AppTest.from_file(PAGE, default_timeout=300)
    at.session_state["ann_video"] = "00071"
    at.session_state["_tab_lb"] = tab
    return at


def test_annotator_view(env):
    at = _app()
    at.run()
    assert not at.exception
    at.text_input(key="ann_who").set_value("ANN-A").run()
    assert not at.exception, [e.value for e in at.exception]
    labels = [t.label for t in at.tabs]
    assert "Đồng thuận" not in labels and "Xuất dữ liệu" not in labels and "Hàng đợi chủ động" in labels
    text = " ".join(str(m.value) for m in at.markdown) + " ".join(str(c.value) for c in at.caption)
    assert "risk_event" not in text                     # never shows the other annotator's label
    at.button(key="p_tl").click().run()                 # +0.1 s step works (callback)
    assert not at.exception and at.session_state["t_tl"] == pytest.approx(0.1)


def test_coordinator_view(env):
    at = _app("Kiểm duyệt")
    at.run()
    at.text_input(key="rv_who").set_value("COORD-01").run()
    assert not at.exception, [e.value for e in at.exception]
    assert {"Đồng thuận", "Chất lượng dữ liệu", "Phân xử", "Xuất dữ liệu"} <= {t.label for t in at.tabs}


def test_non_coordinator_cannot_take_role(env):
    at = _app("Kiểm duyệt")
    at.run()
    at.text_input(key="rv_who").set_value("ANN-A").run()
    assert any("danh sách điều phối viên" in str(e.value) for e in at.error)


def test_runs_on_local_unencrypted_folder(tmp_path, monkeypatch):
    """Owner decision 2026-12-06: annotation of dev videos works in the local (unencrypted) folder; no VeraCrypt volume needed."""
    import safedrive_v4.event_memory.store as E
    monkeypatch.setattr(E, "default_root", lambda: (tmp_path / "safedrive_v4_events", False))
    at = _app()
    at.run()
    assert not at.exception
    assert not any("mã hoá" in str(e.value) or "kho gán nhãn" in str(e.value) for e in at.error)
    assert (tmp_path / "safedrive_v4_annotation" / "ops").is_dir()


def test_blind_tab_shows_no_model_output(env):
    """The K3 blind rating tab never shows a model score, uncertainty or selection rank."""
    at = _app("Đánh giá mù")
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    text = " ".join(str(m.value) for m in at.markdown) + " ".join(str(c.value) for c in at.caption)
    for word in ("MI ", "entropy", "điểm rủi ro", "risk", "thứ hạng:"):
        assert word not in text
