"""Milestone 4: direction-R runner readiness (no E10 run). Small dev subset, READINESS mode, non-E9 seed keys."""
from __future__ import annotations

from tests.e10_state import is_owner_authorization, official_out_untouched, official_run_completed  # noqa: E402

import json

import pytest

from safedrive_v4.frame_al import r_runner as R
from safedrive_v4.frame_al import scoring as S

KEYS = {"seed_set": 91001, "selection": 92001, "model": 93001}
BUDGETS = (50, 150, 400, 800)


@pytest.fixture(scope="module")
def env():
    from tests.e10_synthetic import synthetic_eval, synthetic_pool
    return synthetic_pool(), synthetic_eval()


@pytest.fixture(scope="module")
def unit(env):
    prep, es = env
    return R.run_synthetic(prep, es, KEYS, BUDGETS)


def _strip(x):
    x = {k: v for k, v in x.items() if k != "_eval_predictions"}
    x = json.loads(json.dumps(x, default=float))
    x.pop("seconds", None)
    return x


def test_arms_share_inputs_and_have_separate_provenance(unit):
    assert unit["label"] == R.SYNTHETIC_LABEL and unit["mode"] == "SYNTHETIC" and unit["lock_sha256"] is None
    assert unit["authorization_sha256"] is None
    A = unit["arms_results"]
    assert set(A) == {"random", "top_p", "uh"}
    assert all(r["selected"][:BUDGETS[0]] == unit["seed_set"] for r in A.values())           # same seed set
    assert all([e["budget"] for e in r["evals"]] == list(BUDGETS) for r in A.values())       # same budgets
    assert len({r["provenance_sha256"] for r in A.values()}) == 3
    assert all(r["reveal_log"][0]["n"] == BUDGETS[0] for r in A.values())                    # each arm has its own reveal log
    modes = {arm: {x["selection_mode"] for x in r["rounds"]} for arm, r in A.items()}
    assert modes["random"] == {"RANDOM"}
    assert modes["top_p"] <= {"TOP_P", "FALLBACK"} and modes["uh"] <= {"COLD_START", "U_H", "FALLBACK"}
    assert "U_H" in modes["uh"] and "COLD_START" in modes["uh"]                             # the config reaches the U-H stage


def test_no_leakage_between_arms_and_reproducible(env, unit):
    prep, es = env
    for arm in ("random", "top_p", "uh"):
        solo = R.run_synthetic(prep, es, KEYS, BUDGETS, arms=(arm,))
        assert _strip(solo["arms_results"][arm]) == _strip(unit["arms_results"][arm])       # running alone = running together
    again = R.run_synthetic(prep, es, KEYS, BUDGETS)
    assert _strip(again) == _strip(unit)
    for k, v in unit["_eval_predictions"].items():
        assert (again["_eval_predictions"][k] == v).all()


def test_metrics_overlap_and_dangerous_frames_are_reported(unit):
    for arm, r in unit["arms_results"].items():
        for e in r["evals"]:
            assert {"mAP", "ap_h0.5", "ap_h1.0", "ap_h1.5", "train_positives", "videos_covered"} <= set(e)
        assert sum(x["dangerous_selected"] for x in r["rounds"]) + r["evals"][0]["train_positives"] == r["evals"][-1]["train_positives"]
        assert all(x["unknown_selected"] == 0 for x in r["rounds"])                          # track S pool: no unknown frames
    ov = unit["overlap_top_p_uh"]
    assert len(ov) == len(BUDGETS) - 1 and all(0 <= o["batch"]["jaccard"] <= 1 for o in ov if o["batch"]["jaccard"] is not None)
    tab = R.summarise([unit])
    assert tab["decision"] is None and tab["label"] == R.SYNTHETIC_LABEL
    assert set(tab["table"]) == {"random", "top_p", "uh"} and set(tab["table"]["uh"]) == {str(b) for b in BUDGETS}
    assert set(tab["table"]["uh"]["400"]) == {"1"}


def test_official_runs_are_refused_without_the_e10_lock(e10_boundary, tmp_path, monkeypatch):
    """Independent of the real code lock: the lock path is a missing temporary file and the execution boundary is mocked."""
    from src.utils.config import resolve
    monkeypatch.setattr(R, "E10_LOCK", str(tmp_path / "missing" / "e10_protocol_lock_v7.json"))
    for mode in ("OFFICIAL", "READINESS"):
        for study, prep in ((object(), (None, None, {})), (None, None)):
            with pytest.raises(R.E10NotRegistered, match="does not exist"):
                R.run_unit(study, 1, 0, KEYS, BUDGETS, mode=mode, prepared=prep)
    assert e10_boundary == []                                          # no pool build, training, scoring or selection
    assert official_out_untouched() and not list(tmp_path.rglob("r_unit_*"))


def test_label_semantics_are_not_mixed(e10_boundary):
    with pytest.raises(S.MixedLabelSemantics):
        R.run_unit(None, 1, 0, KEYS, BUDGETS, label_definition="frame-anticipation-v1")
    assert e10_boundary == []


def test_never_writes_into_e9(unit, tmp_path):
    from src.utils.config import resolve
    import hashlib

    import numpy as np
    p = R.write_unit(unit, tmp_path)
    body = json.loads(p.read_text())
    npz = tmp_path / body["eval_predictions_file"]
    assert "_eval_predictions" not in body and hashlib.sha256(npz.read_bytes()).hexdigest() == body["eval_predictions_sha256"]
    z = np.load(npz)
    assert set(z.files) == {"y", "g", "video"} | {f"{a}|{b}" for a in R.ARMS for b in BUDGETS}
    assert np.array_equal(z["uh|800"], unit["_eval_predictions"]["uh|800"])
    with pytest.raises(FileExistsError):
        R.write_unit(unit, tmp_path)                                  # unit artifacts are never overwritten (G2)
    with pytest.raises(SystemExit):
        R.write_unit(unit, resolve("experiments/v4/e9_main/r"))
