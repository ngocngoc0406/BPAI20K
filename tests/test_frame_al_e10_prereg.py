"""E10 preregistration (frozen protocol, seed manifest, provenance). No E10 run."""
from __future__ import annotations

from tests.e10_state import is_owner_authorization, official_out_untouched, official_run_completed  # noqa: E402

import json

import pytest

from safedrive_v4.frame_al import e10_prereg as P
from safedrive_v4.frame_al import r_runner as R


def _r(p):
    from src.utils.config import resolve
    return resolve(p)


@pytest.fixture(scope="module")
def lock():
    p = _r(f"{P.OUT}/e10_protocol_lock.json")
    if not p.exists():
        pytest.skip("E10 preregistration not built")
    return json.loads(p.read_text(encoding="utf-8"))


def test_lock_verifies_and_is_frozen_not_ready(lock):
    v = P.verify()
    assert v["ok"], v
    assert lock["status"] == P.STATUS_FROZEN and "code_lock" not in lock


def test_seed_manifest_is_derived_unique_and_disjoint():
    sm = P.seed_manifest()
    vals = [x for u in sm["units"].values() for x in u.values()]
    assert len(sm["units"]) == 40 and len(vals) == 120 == len(set(vals))
    assert not set(vals) & P.other_study_keys()
    assert sm["units"]["k1_s0"]["model"] == P.derive_seed("model", 1, 0)
    assert json.loads(_r(f"{P.OUT}/seed_manifest.json").read_text()) == sm if _r(f"{P.OUT}/seed_manifest.json").exists() else True


def test_protocol_fixes_budgets_units_metrics_and_overlap_rule():
    pr = P.protocol()
    assert pr["budgets"] == [100, 200, 400, 800, 1600, 3200] and pr["budgets_fixed"]
    assert pr["units"]["n"] == 40 and pr["data"]["folds"] == [1, 2, 3, 4]
    assert set(pr["comparisons"]["primary_family"]) == {"P1", "P2"}
    ov = pr["overlap_rule"]
    assert ov["threshold"] == 0.90 and "median" in ov["aggregation"] and "NOT IDENTIFIABLE" in ov["if_J_above_threshold"]
    assert "no equivalence" in ov["if_J_above_threshold"] and ov["applies_to"].startswith("P1")
    assert "10,000" in pr["statistics"]["ci"] and "Holm" in pr["statistics"]["multiplicity"]
    assert "E11" in pr["excluded"] and "not part of E10" in pr["excluded"]
    assert "not claimed" in pr["statistics"]["power"]


def _real_code_lock_state():
    p = _r(f"{P.OUT}/{P.LOCK_CODE}")
    return p.read_bytes() if p.exists() else None


def test_official_e10_run_is_refused_while_frozen(lock, e10_boundary, tmp_path):
    before = _real_code_lock_state()
    with pytest.raises(R.E10NotRegistered, match="does not exist"):
        R.check_official()                                                    # default path = missing temporary lock
    v1 = str(_r(f"{P.OUT}/e10_protocol_lock.json"))
    with pytest.raises(R.E10NotRegistered, match="FROZEN_PENDING_APPROVAL"):
        R.check_official(v1)                                                  # v1 alone is not runnable
    keys = P.seed_manifest()["units"]["k1_s0"]
    with pytest.raises(R.E10NotRegistered, match="does not exist"):
        R.run_unit(None, 1, 0, keys, P.BUDGETS, mode="OFFICIAL")
    assert e10_boundary == [] and _real_code_lock_state() == before
    assert official_out_untouched() and not list(tmp_path.rglob("r_unit_*"))


def test_tampered_lock_is_refused(lock, tmp_path):
    bad = dict(lock)
    bad["protocol"] = {**lock["protocol"], "budgets": [100, 200, 400]}
    p = tmp_path / "lock.json"
    p.write_text(json.dumps(bad))
    with pytest.raises(R.E10NotRegistered, match="does not verify"):
        R.check_official(str(p))
    ready_wrong_code = P.seal({**{k: v for k, v in lock.items() if k != "lock_sha256"}, "status": P.STATUS_READY,
                               "code_lock": {"frame_al_code_sha256": {"x": "0"}}})
    p.write_text(json.dumps(ready_wrong_code))
    with pytest.raises(R.E10NotRegistered, match="code"):
        R.check_official(str(p))


def test_frozen_preregistration_is_never_overwritten(lock):
    with pytest.raises(FileExistsError):
        P.build()


# ---------------------------------------------------------------- amendment (lock v2), code lock (lock v3), preflight
@pytest.fixture()
def prereg_copy(lock, tmp_path):
    """A temporary copy of the preregistration directory (the real one is never written by these tests)."""
    import shutil
    d = tmp_path / "prereg"
    shutil.copytree(_r(P.OUT), d)
    (d / P.LOCK_CODE).unlink(missing_ok=True)
    return d


ALL_OK = {c: True for c in P.REQUIRED_CHECKS}


def test_amendment_lock_v2_verifies_references_v1_and_is_not_ready(lock):
    v = P.verify_amendment()
    assert v["ok"], v
    v2 = json.loads(_r(f"{P.OUT}/{P.LOCK_V2}").read_text(encoding="utf-8"))
    assert v2["status"] == P.STATUS_AMENDED != P.STATUS_READY and v2["previous_lock_sha256"] == lock["lock_sha256"]
    assert v2["previous_protocol_sha256"] == lock["protocol_sha256"] and v2["seed_manifest_sha256"] == lock["seed_manifest_sha256"]
    pr2 = v2["protocol"]
    assert pr2["na_rule"]["status_name"] == "NA_COMMON_SEED" and "treat NA as 0" in pr2["na_rule"]["never"]
    assert "sha256" in pr2["prediction_artifacts"]["integrity"] and pr2["budgets"] == lock["protocol"]["budgets"]
    assert {k: v for k, v in pr2.items() if k not in ("version", "amendments", "na_rule", "prediction_artifacts", "outputs")} ==         {k: v for k, v in lock["protocol"].items() if k != "outputs"}                      # nothing else changed
    assert P.verify()["ok"] and P.open_protocol_gaps() == []                               # v1 intact; gaps resolved by v2 / v3
    with pytest.raises(FileExistsError):
        P.build_amendment()


def test_amendment_2_lock_v3_min_valid_rule_chain_and_not_ready(lock):
    v = P.verify_amendment_2()
    assert v["ok"], v
    v3 = json.loads(_r(f"{P.OUT}/{P.LOCK_V3}").read_text(encoding="utf-8"))
    v2 = json.loads(_r(f"{P.OUT}/{P.LOCK_V2}").read_text(encoding="utf-8"))
    assert v3["status"] == P.STATUS_AMENDED and v3["previous_lock_sha256"] == v2["lock_sha256"]
    assert v3["chain"] == {"v1_lock_sha256": lock["lock_sha256"], "v1_protocol_sha256": lock["protocol_sha256"],
                           "v2_lock_sha256": v2["lock_sha256"], "v2_protocol_sha256": v2["protocol_sha256"]}
    mv = v3["protocol"]["minimum_valid_units"]
    assert (mv["min_per_fold"], mv["min_total"], mv["both_required"]) == (8, 32, True) and "INSUFFICIENT_VALID_UNITS" in mv["if_not_met"]
    from safedrive_v4.frame_al import e10_analysis as A
    assert (A.MIN_VALID_PER_FOLD, A.MIN_VALID_TOTAL) == (8, 32)                            # code = registered rule
    assert {k: v for k, v in v3["protocol"].items() if k not in ("version", "amendments", "minimum_valid_units")} ==         {k: v for k, v in v2["protocol"].items() if k not in ("version", "amendments")}   # nothing else changed
    with pytest.raises(FileExistsError):
        P.build_amendment_2()


def test_official_e10_run_is_refused_at_every_lock_level(lock, e10_boundary, monkeypatch, tmp_path):
    before = _real_code_lock_state()
    keys = P.seed_manifest()["units"]["k1_s0"]
    with pytest.raises(R.E10NotRegistered, match="does not exist"):
        R.check_official()                                                    # no code lock (v4)
    levels = [(P.LOCK_V1, P.STATUS_FROZEN), (P.LOCK_V2, P.STATUS_AMENDED), (P.LOCK_V3, P.STATUS_AMENDED)]
    for name, status in levels:
        path = str(_r(f"{P.OUT}/{name}"))
        with pytest.raises(R.E10NotRegistered, match=status):
            R.check_official(path)                                            # protocol locks alone are not runnable
        monkeypatch.setattr(R, "E10_LOCK", path)
        with pytest.raises(R.E10NotRegistered, match=status):
            R.run_unit(None, 1, 0, keys, P.BUDGETS, mode="OFFICIAL")
    assert e10_boundary == [] and _real_code_lock_state() == before
    assert official_out_untouched() and not list(tmp_path.rglob("r_unit_*"))


def test_code_lock_is_never_ready_with_an_open_gap_or_failed_check(prereg_copy):
    v7 = P.build_code_lock(str(prereg_copy), open_gaps=[P.G1_DESCRIPTION], checks=ALL_OK)
    assert v7["status"] == "CODE_LOCKED_NOT_READY"
    with pytest.raises(R.E10NotRegistered, match="CODE_LOCKED_NOT_READY"):
        R.check_official(str(prereg_copy / P.LOCK_CODE))
    with pytest.raises(FileExistsError):
        P.build_code_lock(str(prereg_copy), checks=ALL_OK)                    # never overwritten
    for checks in ({}, {**ALL_OK, "e9": False}):
        (prereg_copy / P.LOCK_CODE).unlink()
        assert P.build_code_lock(str(prereg_copy), checks=checks)["status"] != P.STATUS_READY


@pytest.mark.parametrize("missing", [P.LOCK_V2, P.LOCK_V3])
def test_code_lock_requires_the_amended_protocols(prereg_copy, missing):
    (prereg_copy / missing).unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        P.build_code_lock(str(prereg_copy), checks=ALL_OK)


def test_ready_lock_chain_and_detection_of_any_later_change(prereg_copy, monkeypatch):
    v7 = P.build_code_lock(str(prereg_copy), checks=ALL_OK)                  # gaps resolved by v2 / v3 in the copy
    v3 = json.loads((prereg_copy / P.LOCK_V3).read_text(encoding="utf-8"))
    v4 = json.loads((prereg_copy / P.LOCK_V4).read_text(encoding="utf-8"))
    v5 = json.loads((prereg_copy / P.LOCK_V5).read_text(encoding="utf-8"))
    v6 = json.loads((prereg_copy / P.LOCK_V6).read_text(encoding="utf-8"))
    assert v7["status"] == P.STATUS_READY and v7["version"] == 7 and v7["previous_lock_sha256"] == v6["lock_sha256"]
    assert v6["previous_lock_sha256"] == v5["lock_sha256"] and v5["previous_lock_sha256"] == v4["lock_sha256"]
    assert v7["protocol_lock_sha256"] == v3["lock_sha256"] == v4["previous_lock_sha256"]
    assert v7["supersedes"]["lock_sha256"] == v6["lock_sha256"] and "SUPERSEDED" in v7["supersedes"]["effective_status"]
    for old in (P.LOCK_V4, P.LOCK_V5, P.LOCK_V6):                                       # superseded code locks can no longer run
        with pytest.raises(R.E10NotRegistered):
            R.check_official(str(prereg_copy / old))
    assert "safedrive_v4/frame_al/e10_orchestrator.py" in v7["code_lock"]["files"]
    assert {f"models/safedrive_v3_stabilized/{n}" for n in ("bundle.json", "model.pkl")} <= set(v7["code_lock"]["artifacts"])
    assert P.DEV_VIDEO_INVENTORY in v7["code_lock"]["artifacts"] and v7["dev_video_inventory"]["n_videos"] == 1276
    assert v7["protocol_sha256"] == v3["protocol_sha256"]
    assert set(v7["code_lock"]["files"]) == set(P.code_lock_files()) and len(v7["code_lock"]["files"]) >= 30
    assert "lock_sha256" not in json.dumps(v7["code_lock"])                   # no hash of the lock inside the lock (no loop)
    assert R.check_official(str(prereg_copy / P.LOCK_CODE))["status"] == P.STATUS_READY
    assert P.verify_code_lock(str(prereg_copy))["ok"]
    monkeypatch.setattr(P, "code_lock_files", lambda: {**v7["code_lock"]["files"], "safedrive_v4/frame_al/e10_analysis.py": "0"})
    vc = P.verify_code_lock(str(prereg_copy))
    assert not vc["ok"] and vc["code_changed_since_lock"] == ["safedrive_v4/frame_al/e10_analysis.py"]
    monkeypatch.setattr(R, "code_hashes", lambda: {"x": "0"})
    with pytest.raises(R.E10NotRegistered, match="code"):
        R.check_official(str(prereg_copy / P.LOCK_CODE))


@pytest.mark.parametrize("which", [P.LOCK_V1, P.LOCK_V2, P.LOCK_V3, P.LOCK_V4, P.LOCK_V5, P.LOCK_V6])
def test_modifying_any_earlier_lock_invalidates_the_chain(prereg_copy, which):
    P.build_code_lock(str(prereg_copy), checks=ALL_OK)
    p = prereg_copy / which
    p.write_text(p.read_text(encoding="utf-8") + " ", encoding="utf-8")
    assert not P.verify_code_lock(str(prereg_copy))["ok"]
    with pytest.raises(R.E10NotRegistered, match="chain"):
        R.check_official(str(prereg_copy / P.LOCK_CODE))


def test_preflight_only_checks_and_reports_not_ready(prereg_copy, e10_boundary):
    """On a temporary copy without a code lock: not ready. With a temporary (fake) code lock: reported ready, nothing runs."""
    before = _real_code_lock_state()
    pf = P.preflight(str(prereg_copy), video_content=False)
    assert (pf["e10_main_absent"] or official_run_completed()) and pf["e9_artifacts_unchanged_vs_git"]         and pf["pre_e10_summary_reproduces"]
    assert pf["protocol_lock_v1"]["ok"] and pf["amendment_lock_v2"]["ok"] and pf["amendment_lock_v3"]["ok"]
    assert pf["dependency_closure"]["ok"] and not pf["code_lock_v7"]["present"]
    assert not pf["ready_to_run"] and pf["blocking"] == ["no code lock (v7)"] + (["experiments/v4/e10_main exists"] if official_run_completed() else [])
    P.build_code_lock(str(prereg_copy), checks={})                            # no check supplied -> never READY
    pf = P.preflight(str(prereg_copy), video_content=False)
    assert not pf["ready_to_run"] and pf["blocking"] == ["code lock status CODE_LOCKED_NOT_READY"] + (["experiments/v4/e10_main exists"] if official_run_completed() else [])
    (prereg_copy / P.LOCK_CODE).unlink()
    P.build_code_lock(str(prereg_copy), checks=ALL_OK)
    pf = P.preflight(str(prereg_copy), video_content=False)
    # after the completed official run, the only blocking item is the existing output (a second run is refused)
    assert pf["ready_to_run"] is (not official_run_completed()) and pf["blocking"] == (["experiments/v4/e10_main exists"] if official_run_completed() else []) and pf["code_lock_v7"]["ok"]
    assert pf["dev_video_inventory"]["ok"] and pf["registered_units"]["ok"] and pf["registered_units"]["n_units"] == 40
    assert e10_boundary == [] and _real_code_lock_state() == before
    assert official_out_untouched() and not list(prereg_copy.rglob("r_unit_*"))


@pytest.mark.parametrize("lost", ["models/safedrive_v3_stabilized", "data/processed/splits_full.json",
                                  "experiments/v4/pre_e10_diagnostic/summary.json", "data/raw/nexar"])
def test_preflight_with_a_missing_local_file_is_blocked_not_crashed_or_passed(monkeypatch, e10_boundary, lost):
    real = P._resolve
    monkeypatch.setattr(P, "_resolve", lambda p: real("no_such_dir/absent") if str(p) == lost else real(p))
    pf = P.preflight()
    assert pf["ready_to_run"] is False and pf["missing_local_files"] == [lost] and "missing" in pf["blocking"][0]
    assert e10_boundary == []
