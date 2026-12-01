"""Regression tests for AI-core audit C1: the subjective-logic perception reliability is recorded but is never a decision gate.
Independent conditions (degraded input, OOD, ensemble disagreement, evidence gate) and the v3 thresholds are unchanged."""
from __future__ import annotations

import numpy as np
import pytest

from safedrive_v4.event_memory.store import auto_category
from safedrive_v4.warning.policy import WarningPolicy

MOD, HIGH, K = 0.5, 0.8, 3


def _run(p_seq, rel_seq, **kw):
    pol = WarningPolicy(MOD, HIGH, K, 0.45, **{k: v for k, v in kw.items() if k in ("mi_max", "evidence_min")})
    out = []
    for i, (p, r) in enumerate(zip(p_seq, rel_seq)):
        d = pol.decide(p, kw.get("mi", 0.0), r, kw.get("ood"), bool(kw.get("degraded_at") == i))
        out.append(d)
    return out


@pytest.mark.parametrize("rel", [0.0, 0.1, 0.3, 0.449, 0.45, 0.9, 1.0])
def test_moderate_is_never_replaced_by_insufficient_because_of_low_reliability(rel):
    d = _run([0.6] * K, [rel] * K)[-1]
    assert d.level == "MODERATE" and d.perception_reliability == rel
    assert d.flags["perception_reliability_below_display_threshold"] is (rel < 0.45)


@pytest.mark.parametrize("rel", [0.0, 0.2, 0.44, 0.9])
def test_high_is_never_flagged_cautious_because_of_low_reliability(rel):
    d = _run([0.9] * K, [rel] * K)[-1]
    assert d.level == "HIGH" and not d.cautious and not any("reliability" in r for r in d.reasons)
    assert auto_category(d.level, d.cautious, 0.5) == "potential_near_miss"      # no longer "uncertain" because of SL


def test_low_risk_stays_low_whatever_the_reliability():
    assert {d.level for d in _run([0.1] * 10, np.linspace(0, 1, 10))} == {"LOW"}


def test_levels_do_not_depend_on_reliability_at_all():
    rng = np.random.default_rng(0)
    for _ in range(50):
        p = rng.uniform(0.3, 1.0, 40)
        a = _run(p, rng.uniform(0, 1, 40))
        b = _run(p, np.ones(40))
        assert [(x.level, x.cautious, x.reasons) for x in a] == [(x.level, x.cautious, x.reasons) for x in b]


def test_independent_conditions_are_unchanged():
    assert _run([0.9] * K, [0.9] * K, degraded_at=K - 1)[-1].level == "DEGRADED_INPUT"
    assert _run([0.6] * K, [0.9] * K, ood=0.995)[-1].level == "INSUFFICIENT_EVIDENCE"     # OOD (when supplied)
    d = _run([0.9] * K, [0.9] * K, ood=0.995)[-1]
    assert d.level == "HIGH" and d.cautious                                                 # HIGH is never hidden
    assert _run([0.6] * K, [0.9] * K, mi_max=0.1, mi=0.5)[-1].level == "INSUFFICIENT_EVIDENCE"   # ensemble disagreement
    assert _run([0.9] * K, [0.9] * K, evidence_min=0.3)[-1].level == "LOW"                 # evidence gate (no evidence)


def test_thresholds_and_onset_rule_unchanged():
    pol = WarningPolicy(MOD, HIGH, K, 0.45)
    assert (pol.mod, pol.high, pol.k) == (MOD, HIGH, K)
    assert [pol.decide(0.9, 0.0, 0.1).level for _ in range(K)] == ["LOW"] * (K - 1) + ["HIGH"]
    assert pol.decide(0.79, 0.0, 0.1).level == "MODERATE"
    assert pol.decide(0.49, 0.0, 0.1).level == "LOW"


def test_pipeline_records_reliability_without_gating():
    from safedrive_v4 import pipeline
    src = open(pipeline.__file__, encoding="utf-8").read()
    assert "reliability_min" in src and '"reliability": rel["score"]' in src                # still recorded per step
