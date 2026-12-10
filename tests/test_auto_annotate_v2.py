"""Invariants of the AI-only protocol (no model needed)."""
import numpy as np
import pytest

import scripts.auto_annotate_v2 as A


def test_human_verified_impossible():
    with pytest.raises(AssertionError):
        A.ann("x", "HUMAN_VERIFIED", 1, "m", {}, "observable", "low")
    assert A.ann("x", "ACCEPT", 1, "m", {}, "observable", "low")["protocol_version"].startswith("N3-07A-AI")


def test_quintile_and_weighted_kappa():
    q = A.quintile(np.arange(200))
    assert set(q) == {1, 2, 3, 4, 5} and (np.bincount(q)[1:] == 40).all()
    assert A.wkappa(q, q) == pytest.approx(1.0)
    assert A.wkappa(q, 6 - q) < 0


def test_clusters_track_support():
    d = {"a": [{"cls": "Car", "box": (0, 0, 100, 100), "conf": .9}], "b": [{"cls": "Truck", "box": (2, 2, 100, 100), "conf": .8}],
         "c": [{"cls": "Car", "box": (500, 500, 50, 50), "conf": .7}]}
    cl = sorted(A.clusters(d), key=lambda c: -len(c["src"]))
    assert len(cl) == 2 and sorted(cl[0]["src"]) == ["a", "b"] and cl[0]["classes"] == ["Car", "Truck"] and list(cl[1]["src"]) == ["c"]
