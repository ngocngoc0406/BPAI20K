"""Causality and label tests for safedrive_v4.temporal (no data needed)."""
import numpy as np
import pytest
import torch

from safedrive_v4.temporal.evaluate import at_budgets, nested_select
from safedrive_v4.temporal.labels import step_targets
from safedrive_v4.temporal.models import SeqModel


@pytest.mark.parametrize("kind", ["gru", "tcn", "tcn_gru"])
def test_sequence_models_are_causal(kind):
    torch.manual_seed(0)
    m = SeqModel(7, 4, kind, hid=16).eval()
    x = torch.randn(1, 60, 7)
    y = m(x)
    x2 = x.clone()
    x2[:, 40:] = torch.randn(1, 20, 7) * 10          # change only the future after step 39
    y2 = m(x2)
    assert torch.allclose(y[:, :40], y2[:, :40], atol=1e-5)
    assert not torch.allclose(y[:, 40:], y2[:, 40:])


def test_multi_horizon_targets():
    t = np.arange(0, 10, 0.5)
    y, mask = step_targets(t, 1, 6.0, (1.0, 2.0))
    assert mask.sum() == (t < 6.0).sum()               # steps at/after the event are masked
    assert y[t == 5.0, 0] == 1 and y[t == 4.5, 0] == 0  # 1 s head: lead in (0, 1]
    assert y[t == 4.0, 1] == 1 and y[t == 3.5, 1] == 0  # 2 s head
    y0, m0 = step_targets(t, 0, None)
    assert y0.sum() == 0 and m0.all()


def _tab(hit_at):
    """2 positives + 1 negative over 3 thresholds; FA decreases with threshold."""
    lead = np.full((3, 3), np.nan)
    for i, j in hit_at:
        lead[i, j] = 2.5
    return dict(ids=["a", "b", "n"], is_pos=np.array([True, True, False]), hours=np.array([0, 0, 1.0]),
                fa=np.array([[0, 0, 0], [0, 0, 0], [30, 8, 0]], float), lead=lead, grid=np.arange(3))


def test_budget_rule_and_nested_selection():
    good = _tab([(0, 0), (0, 1), (1, 1), (0, 2), (1, 2)])
    bad = _tab([(0, 0)])
    m = at_budgets(good)
    assert m[10]["recall"] == 1.0 and m[5]["recall"] == 1.0 and m[10]["edr@2s"] == 1.0
    mixed, choice = nested_select({"good": good, "bad": bad}, np.array([0, 1, 0]))
    assert set(choice.values()) == {"good"}
