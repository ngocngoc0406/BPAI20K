"""Milestone 4 / Q5: the new pipeline reproduces E9 unit (fold 1, seed 0) frame ids and order (budgets up to 400 here; the full
unit to 3200 is run by `python -m safedrive_v4.frame_al.e9_compat`). E9 artifacts are only read."""
from __future__ import annotations

import hashlib

import pytest

from safedrive_v4.frame_al import e9_compat


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def report():
    from safedrive_v4.n3_07a.data import FrameStudy
    from src.utils.config import resolve
    files = [resolve(f"experiments/v4/e9_main/{n}") for n in ("unit_k1_s0.json", "unit_k1_s0_preds.npz", "run_manifest.json")]
    before = [_sha(p) for p in files]
    rep = e9_compat.run(FrameStudy(), 1, 0, max_budget=400)
    assert [_sha(p) for p in files] == before                      # E9 artifacts untouched
    return rep


def test_q5_pass_candidates_seed_set_and_features(report):
    assert report["verdict"] == "PASS"
    c = report["candidates"]
    assert c["frames_match"] and c["features_bit_identical"] and c["n_pool"] == 38364
    assert report["seed_set"]["match"] and report["seed_set"]["n"] == 100


@pytest.mark.parametrize("strat", ["I1_random", "I2_uncertainty"])
def test_q5_every_round_matches_ids_order_stage_tau_and_model(report, strat):
    r = report["strategies"][strat]
    assert r["failure"] is None and r["cumulative_match"] and r["n_selected_compared"] == 300
    sel_rounds = [x for x in r["rounds"] if "selected_sha256" in x]
    assert len(sel_rounds) == 2
    for x in sel_rounds:
        assert x["first_diff"] is None and x["n_match_position"] == x["n_e9"] == x["n_selected"]
        assert x["selected_sha256"] == x["e9_selected_sha256"] and x["tau"] == x["e9_tau"]
        assert (x["stage"] == "COLD_START") == x["e9_cold_start"]
    assert all(x["eval_predictions_identical"] for x in r["rounds"])              # model identity, bit for bit
    if strat == "I2_uncertainty":
        assert [x["selection_mode"] for x in sel_rounds] == ["COLD_START", "COLD_START"]


def test_q5_refuses_to_write_into_e9(tmp_path):
    from src.utils.config import resolve
    with pytest.raises(SystemExit):
        e9_compat.main(["--max-budget", "100", "--out", str(resolve("experiments/v4/e9_main/q5_out"))])
