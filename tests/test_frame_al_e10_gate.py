"""E10 official gate and code-lock dependency closure. Every lock here is a temporary copy; the execution boundary, input
building, training and inference are mocked (conftest.e10_boundary). No E10 unit is run and no unit result is written."""
from __future__ import annotations

from tests.e10_state import is_owner_authorization, official_out_untouched, official_run_completed  # noqa: E402

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from safedrive_v4.frame_al import e10_prereg as P
from safedrive_v4.frame_al import r_runner as R

ALL_OK = {c: True for c in P.REQUIRED_CHECKS}
K, S = 2, 3
UNIT = f"k{K}_s{S}"


def _r(p):
    from src.utils.config import resolve
    return resolve(p)


def _keys(unit=UNIT):
    return dict(P.seed_manifest()["units"][unit])


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """One READY lock built in a temporary copy of the preregistration directory."""
    d = tmp_path_factory.mktemp("gate") / "prereg"
    shutil.copytree(_r(P.OUT), d)
    (d / P.LOCK_CODE).unlink(missing_ok=True)
    lock = P.build_code_lock(str(d), checks=ALL_OK)
    assert lock["status"] == P.STATUS_READY
    return d


def _authorize(path: Path, lock_dir: Path, **over) -> str:
    """A TEMPORARY authorization for a temporary lock (never a real one)."""
    lock = json.loads((lock_dir / P.LOCK_CODE).read_text(encoding="utf-8"))
    body = {"id": "E10", "action": "RUN_E10", "code_lock_sha256": lock["lock_sha256"], "statement": R.AUTHORIZATION_STATEMENT,
            "authorized_by": "test fixture", "authorized_at": "2000-01-01T00:00:00", **over}
    path.write_text(json.dumps({k: v for k, v in body.items() if v is not None}), encoding="utf-8")
    return str(path)


AUTH = {}


@pytest.fixture()
def ready(built, tmp_path, monkeypatch):
    d = tmp_path / "prereg"
    shutil.copytree(built, d)
    monkeypatch.setattr(R, "E10_LOCK", str(d / P.LOCK_CODE))
    monkeypatch.setitem(AUTH, "path", _authorize(tmp_path / "authorization.json", d))
    return d


@pytest.fixture()
def untouched(e10_boundary, tmp_path):
    yield e10_boundary
    assert official_out_untouched() and not list(tmp_path.rglob("r_unit_*"))


def _run(**over):
    a = {"study": None, "eval_fold": K, "seed": S, "seed_keys": _keys(), "budgets": P.BUDGETS, "mode": "OFFICIAL",
         "authorization": AUTH.get("path"), **over}
    return R.run_unit(a.pop("study"), a.pop("eval_fold"), a.pop("seed"), a.pop("seed_keys"), a.pop("budgets"), **a)


def _edit(d: Path, change):
    """Edit the code lock and RE-SEAL it, so that only the content check can refuse it."""
    lock = json.loads((d / P.LOCK_CODE).read_text(encoding="utf-8"))
    change(lock)
    (d / P.LOCK_CODE).write_text(json.dumps(P.seal({k: v for k, v in lock.items() if k != "lock_sha256"})), encoding="utf-8")


def _refused(match, calls, **over):
    with pytest.raises(R.E10NotRegistered, match=match):
        _run(**over)
    assert calls == []


# ------------------------------------------------------------------ lock states
def test_missing_lock(ready, untouched):
    (ready / P.LOCK_CODE).unlink()
    _refused("does not exist", untouched)


@pytest.mark.parametrize("checks", [{}, {**ALL_OK, "tests": False}, {k: True for k in P.REQUIRED_CHECKS[:-1]},
                                    {**ALL_OK, "extra": False}, {**ALL_OK, "tests": "yes"}])
def test_lock_not_ready_when_a_required_check_is_missing_or_failed(ready, untouched, checks):
    (ready / P.LOCK_CODE).unlink()
    assert P.build_code_lock(str(ready), checks=checks)["status"] == "CODE_LOCKED_NOT_READY"
    _refused("CODE_LOCKED_NOT_READY", untouched)


def test_wrong_seal(ready, untouched):
    p = ready / P.LOCK_CODE
    lock = json.loads(p.read_text(encoding="utf-8"))
    lock["created"] = "2000-01-01T00:00:00"
    p.write_text(json.dumps(lock), encoding="utf-8")
    _refused("does not verify", untouched)


@pytest.mark.parametrize("which", [P.LOCK_V1, P.LOCK_V2, P.LOCK_V3])
def test_modified_earlier_lock(ready, untouched, which):
    p = ready / which
    p.write_text(p.read_text(encoding="utf-8") + " ", encoding="utf-8")
    _refused("lock chain", untouched)


@pytest.mark.parametrize("name", ["protocol_v3.json", "provenance_v2.json", "protocol.json"])
def test_modified_protocol_file_breaks_the_chain(ready, untouched, name):
    p = ready / name
    body = json.loads(p.read_text(encoding="utf-8"))
    body["tampered"] = True
    p.write_text(json.dumps(body), encoding="utf-8")
    _refused("does not verify", untouched)


@pytest.mark.parametrize("change, match", [
    (lambda x: x.update(version=3), "not the current E10 code lock"),
    (lambda x: x.update(open_protocol_gaps=[{"id": "G9"}]), "required check"),
    (lambda x: x["checks"].pop("e9"), "required check"),
    (lambda x: x.update(protocol_sha256="0" * 64), "different protocol"),
    (lambda x: x.update(seed_manifest_sha256="0" * 64), "different protocol"),
    (lambda x: x["code_lock"].update(frame_al_code_sha256={}), "code differs"),
    (lambda x: x["code_lock"]["files"].update({"safedrive_v4/n3_07a/sampler.py": "0"}), "integrity"),
    (lambda x: x["code_lock"]["dependency_sources"].update({"src/prediction/light_models.py": "0"}), "integrity"),
    (lambda x: x["code_lock"]["dependency_sources"].pop("src/evaluation/metrics.py"), "integrity"),
    (lambda x: x["code_lock"]["artifacts"].update({"data/annotations/nexar_train.csv": "0"}), "integrity"),
    (lambda x: x["code_lock"]["artifacts"].pop(next(k for k in x["code_lock"]["artifacts"] if "/features/" in k)), "integrity"),
    (lambda x: x["code_lock"]["libraries"].update(lightgbm="0.0.0"), "integrity"),
    (lambda x: x["code_lock"].pop("artifacts"), "integrity"),
])
def test_resealed_but_wrong_lock_content_is_refused(ready, untouched, change, match):
    _edit(ready, change)
    _refused(match, untouched)


@pytest.mark.parametrize("fn, key", [("code_lock_files", "safedrive_v4/n3_07a/model.py"),
                                     ("dependency_sources", "src/features/window_features.py"),
                                     ("artifact_hashes", "models/safedrive_v3/bundle.json"),
                                     ("locked_libraries", "numpy")])
def test_current_state_differing_from_the_lock_is_refused(ready, untouched, monkeypatch, fn, key):
    real = getattr(P, fn)
    monkeypatch.setattr(P, fn, lambda: {**real(), key: "changed"})
    _refused("integrity", untouched)
    assert not P.verify_code_lock(str(ready))["ok"]


# ------------------------------------------------------------------ dependency closure
def test_dependency_closure_is_complete_and_pins_the_expected_items(built):
    st = P.closure_status()
    assert st["ok"], st
    cl = json.loads((built / P.LOCK_CODE).read_text(encoding="utf-8"))["code_lock"]
    assert len(cl["files"]) == 30 and "safedrive_v4/frame_al/e10_orchestrator.py" in cl["files"]
    assert {"src/prediction/light_models.py", "src/evaluation/metrics.py", "src/features/window_features.py",
            "src/prediction/windows.py", "src/preprocessing/feature_cache.py", "src/utils/config.py"} <= set(cl["dependency_sources"])
    caches = [k for k in cl["artifacts"] if k.startswith("data/processed/features/")]
    assert caches == P.dev_cache_files() and len(caches) > 1000
    from safedrive_v4.frame_al.heldout_guard import heldout_ids
    assert not {Path(k).stem for k in cl["artifacts"]} & set(heldout_ids())
    assert {"configs/default.yaml", "data/annotations/nexar_train.csv", "models/safedrive_v3/bundle.json",
            "models/safedrive_v3_stabilized/bundle.json", "models/safedrive_v3_stabilized/model.pkl"} <= set(cl["artifacts"])
    assert not any(x in k for k in list(cl["dependency_sources"]) + list(cl["artifacts"]) for x in ("annotation/", "pages/", "ui/"))
    assert not {"streamlit", "altair"} & set(cl["libraries"])
    static, _ = P.static_closure()
    assert not [f for f in static if f.startswith(("safedrive_v4/annotation/", "safedrive_v4/app/", "pages/", "ui/"))]
    assert P.manifest_digest({k: cl[k] for k in ("files", "dependency_sources", "artifacts", "libraries")}) == cl["manifest_sha256"]


@pytest.mark.parametrize("how", ["unclassified", "missing_artifact", "unversioned_library"])
def test_incomplete_closure_blocks_the_build_and_the_official_gate(ready, untouched, monkeypatch, how):
    if how == "unclassified":
        monkeypatch.setattr(P, "DEP_SOURCES", {k: v for k, v in P.DEP_SOURCES.items() if k != "src/prediction/light_models.py"})
    elif how == "missing_artifact":
        monkeypatch.setattr(P, "ARTIFACT_FILES", {**P.ARTIFACT_FILES, "configs/does_not_exist.yaml": ("config", "x")})
    else:
        monkeypatch.setattr(P, "LOCKED_DISTS", {**P.LOCKED_DISTS, "no-such-distribution-xyz": "x"})
    assert not P.closure_status()["ok"]
    _refused("integrity", untouched)
    (ready / P.LOCK_CODE).unlink()
    with pytest.raises(P.CodeLockBlocked, match="closure"):
        P.build_code_lock(str(ready), checks=ALL_OK)
    assert not (ready / P.LOCK_CODE).exists()


def test_build_is_blocked_if_the_state_changes_or_differs_from_the_tested_state(ready, monkeypatch):
    (ready / P.LOCK_CODE).unlink()
    with pytest.raises(P.CodeLockBlocked, match="tested state"):
        P.build_code_lock(str(ready), checks=ALL_OK, expected_manifest_sha="0" * 64)
    real, n = P.dependency_sources, []

    def changing():
        n.append(1)
        return {**real(), "src/utils/config.py": str(len(n))}

    monkeypatch.setattr(P, "dependency_sources", changing)
    with pytest.raises(P.CodeLockBlocked, match="while the lock was being built"):
        P.build_code_lock(str(ready), checks=ALL_OK)
    assert not (ready / P.LOCK_CODE).exists()


# ------------------------------------------------------------------ registration (valid lock)
WRONG = {
    "fold 0": {"eval_fold": 0}, "fold 5": {"eval_fold": 5}, "fold bool": {"eval_fold": True}, "fold numpy": {"eval_fold": np.int64(K)},
    "seed 10": {"seed": 10}, "seed float": {"seed": float(S)}, "another unit's seed": {"seed": S + 1},
    "another unit's fold": {"eval_fold": K + 1},
    "keys of another unit": {"seed_keys": _keys("k1_s0")},
    "one key off by one": {"seed_keys": {**_keys(), "model": _keys()["model"] + 1}},
    "extra key": {"seed_keys": {**_keys(), "extra": 1}},
    "readiness keys": {"seed_keys": {"seed_set": 91001, "selection": 92001, "model": 93001}},
    "budgets shorter": {"budgets": P.BUDGETS[:-1]}, "budgets longer": {"budgets": P.BUDGETS + (6400,)},
    "budgets changed": {"budgets": (100, 200, 400, 800, 1600, 3000)}, "budgets reordered": {"budgets": P.BUDGETS[::-1]},
    "budgets float": {"budgets": tuple(float(b) for b in P.BUDGETS)},
    "one arm": {"arms": ("uh",)}, "arms reordered": {"arms": ("uh", "top_p", "random")}, "unknown arm": {"arms": ("random", "top_p", "x")},
    "ensemble 3": {"n_members": 3}, "ensemble 10": {"n_members": 10},
    "other labels": {"label_definition": "frame-anticipation-v1"},
}


@pytest.mark.parametrize("case", list(WRONG))
def test_unregistered_unit_is_refused_before_inputs_and_execution(ready, untouched, case):
    _refused("not registered", untouched, **WRONG[case])


@pytest.mark.parametrize("over", [{"study": object()}, {"prepared": (None, None, {})}])
def test_injected_study_or_pool_is_refused(ready, untouched, over):
    _refused("injected", untouched, **over)


@pytest.mark.parametrize("name, value", [("COLD_START_MIN_POSITIVES", 5)])
def test_sampler_constant_changed_in_memory_is_refused(ready, untouched, monkeypatch, name, value):
    from safedrive_v4.n3_07a import sampler
    monkeypatch.setattr(sampler, name, value)
    _refused("sampler constants", untouched)


# ------------------------------------------------------------------ inputs must equal the registered digests
def _fake_inputs(lock_dir, **bad):
    v3 = json.loads((lock_dir / P.LOCK_V3).read_text(encoding="utf-8"))["provenance"]
    pool = {"digest": v3["pool_digest_per_fold"][str(K)]["digest"], "n": v3["pool_digest_per_fold"][str(K)]["n_candidates"],
            "bit": True, "es": v3["eval_set_sha256_per_fold"][str(K)], **bad}

    class Pool:
        table = range(pool["n"])

        def digest(self):
            return pool["digest"]

    class Eval:
        sha = pool["es"]

    return lambda fold: ("study", (Pool(), "oracle", {"features_bit_identical": pool["bit"]}), Eval())


@pytest.mark.parametrize("bad, match", [({"digest": "0" * 64}, "pool digest"), ({"n": 5}, "pool digest"),
                                        ({"bit": False}, "bit-identical"), ({"es": "0" * 64}, "evaluation set")])
def test_wrong_pool_or_evaluation_set_is_refused_before_execution(ready, untouched, monkeypatch, bad, match):
    monkeypatch.setattr(R, "_build_inputs", _fake_inputs(ready, **bad))
    _refused(match, untouched)


# ------------------------------------------------------------------ valid lock: reaches the (mocked) boundary only
def test_valid_lock_and_registered_unit_reach_only_the_mocked_boundary(ready, untouched, monkeypatch):
    reached = []
    monkeypatch.setattr(R, "_build_inputs", _fake_inputs(ready))
    monkeypatch.setattr(R, "_execute_unit", lambda *a: reached.append(a) or {"mocked": True})
    assert _run() == {"mocked": True} and untouched == []
    (study, fold, seed, keys, budgets, arms, mode, labels, n, prepared, es, lock, auth), = reached
    assert auth["path"] == AUTH["path"] and len(auth["sha256"]) == 64
    assert (fold, seed, keys, tuple(budgets), tuple(arms), mode, n) == (K, S, _keys(), P.BUDGETS, R.ARMS, "OFFICIAL", 5)
    assert labels == R.NEXAR_DEFINITION and study == "study" and prepared[2]["features_bit_identical"]
    assert lock["lock_sha256"] == json.loads((ready / P.LOCK_CODE).read_text(encoding="utf-8"))["lock_sha256"]


def test_session_guard_blocks_the_real_boundary_even_with_a_valid_lock(ready, monkeypatch, tmp_path):
    """No e10_boundary mock here: the real r_runner boundary is wrapped by the session guard in conftest."""
    from tests.conftest import RealOfficialExecution
    monkeypatch.setattr(R, "_build_inputs", _fake_inputs(ready))
    with pytest.raises(AssertionError) as e:
        _run()
    assert type(e.value).__name__ == RealOfficialExecution.__name__ and "OFFICIAL" in str(e.value)
    assert official_out_untouched() and not list(tmp_path.rglob("r_unit_*"))


# ------------------------------------------------------------------ writing
def _result(ready, **over):
    lock = json.loads((ready / P.LOCK_CODE).read_text(encoding="utf-8"))
    v3 = json.loads((ready / P.LOCK_V3).read_text(encoding="utf-8"))["provenance"]
    auth = R.check_authorization(AUTH["path"], lock["lock_sha256"])["sha256"]
    return {"mode": "OFFICIAL", "authorization_sha256": auth, "eval_fold": K, "seed": S, "seed_keys": _keys(), "budgets": list(P.BUDGETS),
            "arms": list(R.ARMS), "n_members": 5, "label_definition": R.NEXAR_DEFINITION, "lock_sha256": lock["lock_sha256"],
            "code_sha256": R.code_hashes(), "candidate_digest": v3["pool_digest_per_fold"][str(K)]["digest"],
            "eval_set_sha256": v3["eval_set_sha256_per_fold"][str(K)], "arms_results": {a: {} for a in R.ARMS}, **over}


def test_output_check_accepts_only_a_matching_official_result_in_the_official_directory(ready, untouched):
    R.check_output(_result(ready), _r(R.OFFICIAL_OUT), AUTH["path"])       # check only: nothing is created
    assert official_out_untouched()


@pytest.mark.parametrize("over", [{"lock_sha256": "0"}, {"code_sha256": {}}, {"candidate_digest": "0"}, {"eval_set_sha256": "0"},
                                  {"arms_results": {"uh": {}}}, {"seed_keys": {}}, {"budgets": [100]}, {"n_members": 3},
                                  {"eval_fold": 0}])
def test_wrong_official_result_is_not_written(ready, untouched, tmp_path, over):
    out = tmp_path / "out"
    for target in (out, _r(R.OFFICIAL_OUT)):
        with pytest.raises(R.E10NotRegistered):
            R.write_unit(_result(ready, **over), target, AUTH["path"])
    assert not out.exists()


def test_official_result_outside_the_official_directory_is_not_written(ready, untouched, tmp_path):
    with pytest.raises(R.E10NotRegistered, match="only into"):
        R.write_unit(_result(ready), tmp_path / "out", AUTH["path"])
    assert not (tmp_path / "out").exists()


def test_integrity_is_rechecked_before_writing(ready, untouched, monkeypatch):
    res = _result(ready)
    real = P.artifact_hashes
    monkeypatch.setattr(P, "artifact_hashes", lambda: {**real(), "configs/default.yaml": "changed"})
    with pytest.raises(R.E10NotRegistered, match="integrity"):
        R.write_unit(res, _r(R.OFFICIAL_OUT), AUTH["path"])


@pytest.mark.parametrize("sub", ["", "nested"])
def test_non_official_results_never_go_into_the_official_directory(untouched, sub):
    with pytest.raises(R.E10NotRegistered, match="only OFFICIAL"):
        R.write_unit({"mode": "SYNTHETIC", "eval_fold": 1, "seed": 0, "arms_results": {}}, _r(R.OFFICIAL_OUT) / sub)


# ------------------------------------------------------------------ explicit authorization (separate from READY_TO_RUN)
def test_ready_lock_alone_does_not_permit_running(ready, untouched, monkeypatch):
    built_inputs = []
    monkeypatch.setattr(R, "_build_inputs", lambda k: built_inputs.append(k))
    _refused("no explicit run authorization", untouched, authorization=None)
    _refused("does not exist", untouched, authorization=str(ready / "nowhere.json"))
    assert built_inputs == []


@pytest.mark.parametrize("over, match", [
    ({"code_lock_sha256": "0" * 64}, "different code lock"), ({"statement": "yes"}, "does not state"),
    ({"action": "READINESS"}, "does not state"), ({"id": "E9"}, "does not state"), ({"authorized_by": " "}, "who authorized"),
    ({"authorized_at": None}, "exactly"), ({"extra": "x"}, "exactly"),
])
def test_wrong_authorization_is_refused(ready, untouched, tmp_path, over, match):
    _refused(match, untouched, authorization=_authorize(tmp_path / "bad.json", ready, **over))


def test_the_repository_contains_no_authorization_and_no_code_creates_one():
    from safedrive_v4.frame_al import e10_analysis
    for p in _r("experiments").rglob("*.json"):
        if "authoriz" in p.name.lower() and not is_owner_authorization(p):   # the owner's file of the completed official run
            raise AssertionError(f"authorization file present in the repository: {p}")
    for mod in (R, P, e10_analysis):
        src = Path(mod.__file__).read_text(encoding="utf-8")
        assert '"action": "RUN_E10",' not in src.replace('      {"id": "E10", "action": "RUN_E10",', "")


# ------------------------------------------------------------------ READINESS = checks only
@pytest.fixture()
def readiness(ready, untouched, monkeypatch):     # after `untouched`, so the fake inputs replace its input trap
    base = _fake_inputs(ready)

    def inputs(fold):
        study, (cs, oracle, checks), es = base(fold)
        es.samples = list(range(7))
        return study, (cs, oracle, checks), es

    monkeypatch.setattr(R, "_build_inputs", inputs)


def test_readiness_returns_only_a_check_report_and_never_reaches_execution(readiness, untouched):
    for auth in (None, AUTH["path"]):                                        # an authorization changes nothing in READINESS
        rep = _run(mode="READINESS", authorization=auth)
        assert rep["ready"] and rep["executed"] is False and rep["mode"] == "READINESS" and all(rep["checks"].values())
        assert set(rep) == {"mode", "label", "ready", "executed", "eval_fold", "seed", "lock_sha256", "lock_status", "checks",
                            "pool_digest", "n_candidates", "eval_set_sha256", "n_eval_windows", "authorization"}
        text = json.dumps(rep).lower()
        assert not any(x in text for x in ("map", "ap_h", "arms_results", "predictions", "selected", "positives", "model_version"))
    assert untouched == []                    # boundary, scoring.train / score, select_batch, FrameEnsemble.fit / predict


def test_readiness_result_cannot_be_written_as_a_unit(readiness, untouched, tmp_path):
    rep = _run(mode="READINESS")
    for target in (tmp_path / "out", _r(R.OFFICIAL_OUT)):
        with pytest.raises(R.E10NotRegistered, match="not a unit result"):
            R.write_unit(rep, target)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("case", ["readiness keys", "budgets shorter", "one arm", "ensemble 3", "fold 0"])
def test_readiness_checks_the_registration(readiness, untouched, case):
    _refused("not registered", untouched, mode="READINESS", **WRONG[case])


def test_readiness_refuses_injected_inputs_and_unready_lock(readiness, ready, untouched):
    _refused("injected", untouched, mode="READINESS", prepared=(None, None, {}))
    _edit(ready, lambda x: x.update(status="CODE_LOCKED_NOT_READY"))
    _refused("CODE_LOCKED_NOT_READY", untouched, mode="READINESS")


# ------------------------------------------------------------------ the execution boundary enforces its own permit
@pytest.fixture()
def real_boundary(monkeypatch):
    """The REAL _execute_unit (bypassing the test guard) with training / scoring / selection trapped: shows that the boundary
    itself refuses, before any model work."""
    import inspect

    from safedrive_v4.n3_07a.model import FrameEnsemble
    calls = []

    def trap(*a, **k):
        calls.append(1)
        raise AssertionError("model work reached")

    guarded = R._execute_unit
    real = inspect.getclosurevars(guarded).nonlocals["real"]
    monkeypatch.setattr(R, "_execute_unit", real)
    for obj, name in ((R.S, "train"), (R.S, "score"), (R, "select_batch"), (FrameEnsemble, "fit"),
                      (FrameEnsemble, "predict_samples")):
        monkeypatch.setattr(obj, name, trap)
    return calls


def _direct(mode, study=None, keys=None, prepared=None, es=None, lock=None, auth=None):
    return R._execute_unit(study, K, S, keys or _keys(), P.BUDGETS, R.ARMS, mode, R.NEXAR_DEFINITION, 5, prepared, es, lock, auth)


@pytest.mark.parametrize("mode", ["READINESS", "official", "", "SYNTHETIC", "OFFICIAL"])
def test_boundary_refuses_a_bare_mode_label(real_boundary, tmp_path, mode):
    with pytest.raises(R.E10NotRegistered):
        _direct(mode)
    assert real_boundary == []


def _fake_pool(prefix="synthetic_", kind="synthetic", eval_prefix=None):
    from types import SimpleNamespace

    import pandas as pd
    cs = SimpleNamespace(kind=kind, table=pd.DataFrame({"video_id": [f"{prefix}1"], "frame_id": [f"{prefix}1@00010"]}))
    v = f"{eval_prefix if eval_prefix is not None else prefix}2"
    es = SimpleNamespace(videos=[v], video=np.array([v]))
    return (cs, SimpleNamespace(_status={f"{prefix}1@00010": "x"}), {}), es


@pytest.mark.parametrize("pool, keys, why", [
    (_fake_pool(prefix="000"), {"seed_set": 1, "selection": 2, "model": 3}, "non-synthetic"),
    (_fake_pool(eval_prefix="000"), {"seed_set": 1, "selection": 2, "model": 3}, "non-synthetic"),
    (_fake_pool(kind="nexar_dev"), {"seed_set": 1, "selection": 2, "model": 3}, "not marked synthetic"),
    (_fake_pool(), None, "registered E10 seed keys"),
])
def test_boundary_refuses_synthetic_label_on_real_data_or_registered_keys(real_boundary, pool, keys, why):
    prepared, es = pool
    with pytest.raises(R.ExecutionRefused, match=why):
        _direct("SYNTHETIC", keys=keys, prepared=prepared, es=es)
    assert real_boundary == []


def test_boundary_refuses_a_real_dev_pool_relabelled_as_synthetic(real_boundary):
    from safedrive_v4.frame_al.dev_pool import pool_candidates
    from safedrive_v4.n3_07a.data import FrameStudy
    from safedrive_v4.n3_07a.evaluation import EvalSet
    study = FrameStudy(max_videos=60)
    cs, oracle, checks = pool_candidates(study, 1, "S", check_features=False)
    cs.kind = "synthetic"
    with pytest.raises(R.ExecutionRefused, match="non-synthetic"):
        _direct("SYNTHETIC", keys={"seed_set": 1, "selection": 2, "model": 3}, prepared=(cs, oracle, checks),
                es=EvalSet(study, 1))
    assert real_boundary == []


def test_boundary_official_needs_the_current_lock_and_authorization(ready, real_boundary):
    lock = R.check_official()
    auth = R.check_authorization(AUTH["path"], lock["lock_sha256"])
    prepared, es = _fake_pool()
    for kwargs, match in (({"lock": None, "auth": auth}, "current verified code lock"),
                          ({"lock": {"lock_sha256": "0"}, "auth": auth}, "current verified code lock"),
                          ({"lock": lock, "auth": None}, "authorization"),
                          ({"lock": lock, "auth": {**auth, "sha256": "0" * 64}}, "authorization")):
        with pytest.raises(R.E10NotRegistered, match=match):
            _direct("OFFICIAL", prepared=prepared, es=es, **kwargs)

    class Wrong:
        sha = "0"

        def digest(self):
            return "0"

    with pytest.raises(R.ExecutionRefused, match="not the registered ones"):
        _direct("OFFICIAL", prepared=(Wrong(), None, {}), es=Wrong(), lock=lock, auth=auth)
    assert real_boundary == []
