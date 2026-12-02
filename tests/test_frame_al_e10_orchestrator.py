"""40-unit orchestrator safety. Everything is synthetic: a temporary copy of the lock chain, a temporary authorization for
that temporary lock, a temporary output directory and a FAKE runner (no training; the execution boundary is trapped). The real
write_unit / check_output / load_run are used. One test runs the real engine on synthetic data. No E10 run."""
from __future__ import annotations

from tests.e10_state import is_owner_authorization, official_out_untouched, official_run_completed  # noqa: E402

import copy
import hashlib
import io
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from safedrive_v4.frame_al import e10_analysis as A
from safedrive_v4.frame_al import e10_orchestrator as O
from safedrive_v4.frame_al import e10_prereg as P
from safedrive_v4.frame_al import r_runner as R
from tests.test_frame_al_e10_load import _unit, built, official  # noqa: F401  (fixtures: temporary lock + fake inputs)

ORDER = [(k, s) for k in (1, 2, 3, 4) for s in range(10)]


def _r(p):
    from src.utils.config import resolve
    return resolve(p)


def _authorize(path: Path, lock_sha: str, who: str = "test fixture") -> str:
    """A TEMPORARY authorization for a temporary lock (never a real one)."""
    path.write_text(json.dumps({"id": "E10", "action": "RUN_E10", "code_lock_sha256": lock_sha,
                                "statement": R.AUTHORIZATION_STATEMENT, "authorized_by": who,
                                "authorized_at": "2000-01-01T00:00:00"}), encoding="utf-8")
    return str(path)


class FakeRunner:
    """Stands for r_runner.run_unit: records every call and returns an invented unit result (nothing is computed)."""

    def __init__(self, o):
        self.o, self.calls, self.hooks = o, [], {}

    def __call__(self, study, eval_fold, seed, seed_keys, budgets, arms, mode="READINESS", label_definition=None,
                 n_members=None, prepared=None, authorization=None):
        self.calls.append({"unit": (eval_fold, seed), "mode": mode, "keys": seed_keys, "budgets": list(budgets),
                           "arms": tuple(arms), "n_members": n_members, "label": label_definition, "study": study,
                           "prepared": prepared, "authorization": authorization})
        if mode == "READINESS":
            res = {"mode": "READINESS", "ready": True, "executed": False}
        else:
            body, npz = _unit(self.o, eval_fold, seed)
            body = copy.deepcopy(body)
            body["authorization_sha256"] = hashlib.sha256(Path(authorization).read_bytes()).hexdigest()
            del body["eval_predictions_file"], body["eval_predictions_sha256"]      # added by the real write_unit
            z = np.load(io.BytesIO(npz), allow_pickle=False)
            res = {**body, "_eval_predictions": {k: z[k] for k in z.files}}
        hook = self.hooks.get((eval_fold, seed))
        return hook(res) if hook else res


@pytest.fixture(scope="module")
def artifact_hashes_once():
    """The ~1,300 pinned data files (~270 MB) are hashed ONCE per module: no test here changes them. Every other part of the
    gate (seal, lock chain, protocol chain, closure, code, dependency sources, libraries) still runs on every call."""
    return P.artifact_hashes()


@pytest.fixture(scope="module")
def inventory_content_once():
    """Content sha256 of the 1,276 dev videos (~22 GB), hashed ONCE per module (no test here changes a video). Names, paths
    and sizes are still re-checked by the gate on every call."""
    r = P.dev_video_inventory_status(content=True)
    assert r["ok"] and r["content_integrity"] == "VERIFIED", r
    return r


@pytest.fixture()
def orch(official, monkeypatch, tmp_path, e10_boundary, artifact_hashes_once, inventory_content_once):
    monkeypatch.setattr(P, "artifact_hashes", lambda: dict(artifact_hashes_once))
    real_status = P.dev_video_inventory_status
    monkeypatch.setattr(P, "dev_video_inventory_status", lambda content=False, exact=False:
                        dict(inventory_content_once) if content and not exact else real_status(content, exact))
    out = tmp_path / "official_out_tmp"           # temporary stand-in for the official directory (never experiments/v4/...)
    monkeypatch.setattr(R, "OFFICIAL_OUT", str(out))
    fake = FakeRunner(official)
    monkeypatch.setattr(R, "run_unit", fake)
    auth = _authorize(tmp_path / "authorization.json", official.lock["lock_sha256"])
    ns = type("Orch", (), {})()
    ns.out, ns.fake, ns.auth, ns.o, ns.tmp = out, fake, auth, official, tmp_path
    yield ns
    assert e10_boundary == [], "training / inference / the execution boundary was reached"
    assert official_out_untouched()


def _go(o, auth=None):
    return O.run(auth or o.auth, log=lambda *_: None)


def _snapshot(d: Path) -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.iterdir())} if d.exists() else {}


def _fail(o, unit, exc=RuntimeError("boom")):
    def hook(_):
        raise exc
    o.fake.hooks[unit] = hook


def _stop_after_two(o):
    _fail(o, (1, 2))
    with pytest.raises(O.OrchestrationStopped):
        _go(o)
    o.fake.hooks.clear()
    o.fake.calls.clear()


# ------------------------------------------------------------------ the registered plan
def test_plan_is_exactly_the_40_registered_units_with_protocol_v3_settings(orch):
    res = O.plan_only()
    assert res["n_units"] == 40 and res["units"] == [f"k{k}_s{s}" for k, s in ORDER] and res["executed"] is False
    assert res["arms"] == ["random", "top_p", "uh"] and res["budgets"] == [100, 200, 400, 800, 1600, 3200]
    assert res["n_members"] == 5 and res["seed_manifest_sha256"] == P.seed_manifest()["manifest_sha256"]
    plan = O.registered_plan(orch.o.dir)
    assert {u["name"]: u["seed_keys"] for u in plan["units"]} == P.seed_manifest()["units"]
    assert orch.fake.calls == [] and not orch.out.exists()


def test_there_is_no_option_to_change_units_or_configuration(orch, capsys):
    assert list(inspect.signature(O.run).parameters) == ["authorization", "log"]
    assert list(inspect.signature(O.readiness).parameters) == ["log"]
    for extra in (["--seeds", "1"], ["--budgets", "100"], ["--out", "x"], ["--n-members", "3"], ["--folds", "1"],
                  ["--arms", "uh"], ["--skip", "k1_s0"], ["--auth", "x"]):
        with pytest.raises(SystemExit):
            O.main(["run", "--authorization", orch.auth, *extra])
    with pytest.raises(SystemExit):
        O.main(["run"])
    assert orch.fake.calls == [] and not orch.out.exists()


def test_a_seed_manifest_or_protocol_that_does_not_give_40_units_stops(orch, monkeypatch):
    sm = P.seed_manifest()
    fewer = {**sm, "units": {k: v for k, v in sm["units"].items() if k != "k4_s9"}}
    monkeypatch.setattr(P, "seed_manifest", lambda: fewer)
    with pytest.raises((O.OrchestrationStopped, R.E10NotRegistered)):
        _go(orch)
    assert orch.fake.calls == [] and not orch.out.exists()


# ------------------------------------------------------------------ gates
@pytest.mark.parametrize("case", ["none", "missing", "wrong_lock", "wrong_statement"])
def test_without_a_valid_authorization_nothing_runs_and_nothing_is_created(orch, case):
    auth = {"none": None, "missing": str(orch.tmp / "no.json")}.get(case)
    if case == "wrong_lock":
        auth = _authorize(orch.tmp / "other.json", "0" * 64)
    if case == "wrong_statement":
        a = json.loads(Path(orch.auth).read_text())
        a["statement"] = "ok"
        (orch.tmp / "bad.json").write_text(json.dumps(a))
        auth = str(orch.tmp / "bad.json")
    with pytest.raises(R.E10NotAuthorized):
        O.run(auth)
    assert orch.fake.calls == [] and not orch.out.exists()
    assert O.main(["run", "--authorization", str(orch.tmp / "no.json")]) == 2


def test_without_a_ready_code_lock_nothing_runs(orch):
    (orch.o.dir / P.LOCK_CODE).unlink()
    for call in (lambda: _go(orch), O.plan_only, O.readiness):
        with pytest.raises(R.E10NotRegistered, match="does not exist"):
            call()
    assert orch.fake.calls == [] and not orch.out.exists()


def test_readiness_mode_only_asks_for_readiness_and_writes_nothing(orch):
    res = O.readiness(log=lambda *_: None)
    assert res["n_units_ready"] == 40 and res["executed"] is False and not orch.out.exists()
    assert [c["unit"] for c in orch.fake.calls] == ORDER
    assert {c["mode"] for c in orch.fake.calls} == {"READINESS"} and {c["authorization"] for c in orch.fake.calls} == {None}


def test_a_failing_dev_video_inventory_stops_the_run_before_anything_is_created(orch, monkeypatch):
    bad = {"ok": False, "status": "BLOCKED", "problems": ["1 dev videos have different content (sha256), e.g. ['00000']"]}
    real = P.dev_video_inventory_status
    monkeypatch.setattr(P, "dev_video_inventory_status", lambda content=False, exact=False:
                        dict(bad) if content else real(content, exact))
    with pytest.raises(O.OrchestrationStopped, match="dev video inventory"):
        _go(orch)
    assert orch.fake.calls == [] and not orch.out.exists()


# ------------------------------------------------------------------ a complete (fake) run
def test_complete_run_calls_each_registered_unit_once_records_hashes_and_is_loadable(orch):
    lines = []
    res = O.run(orch.auth, log=lines.append)
    assert res["completed"] and res["n_units"] == 40
    sm = P.seed_manifest()["units"]
    assert [c["unit"] for c in orch.fake.calls] == ORDER
    for c in orch.fake.calls:
        assert c["mode"] == "OFFICIAL" and c["keys"] == sm["k%d_s%d" % c["unit"]] and c["n_members"] == 5
        assert c["budgets"] == [100, 200, 400, 800, 1600, 3200] and c["arms"] == ("random", "top_p", "uh")
        assert c["study"] is None and c["prepared"] is None and c["authorization"] == orch.auth
        assert c["label"] == "nexar-interval-v1"
    entries = O.read_journal(orch.out / O.JOURNAL)
    assert [e["event"] for e in entries] == ["run_started"] + ["unit_started", "unit_written"] * 40 + ["run_completed"]
    head = entries[0]
    assert head["lock_sha256"] == orch.o.lock["lock_sha256"] and head["code_manifest_sha256"]
    assert head["authorization_sha256"] == hashlib.sha256(Path(orch.auth).read_bytes()).hexdigest()
    assert head["orchestrator_sha256"] == hashlib.sha256(Path(O.__file__).read_bytes()).hexdigest()
    m = json.loads((orch.out / O.RUN_MANIFEST).read_text(encoding="utf-8"))
    assert m["manifest_sha256"] == O._sha({k: v for k, v in m.items() if k != "manifest_sha256"}) and len(m["units"]) == 40
    assert m["journal_sha256"] == hashlib.sha256((orch.out / O.JOURNAL).read_bytes()).hexdigest()
    for name, rec in m["units"].items():
        assert rec["unit_json_sha256"] == hashlib.sha256((orch.out / f"r_unit_{name}.json").read_bytes()).hexdigest()
        assert rec["predictions_sha256"] == hashlib.sha256((orch.out / f"r_unit_{name}_preds.npz").read_bytes()).hexdigest()
    assert not (orch.out / O.GUARD).exists() and len(list(orch.out.iterdir())) == 82
    assert not any("mAP" in s or "ap_h" in s for s in lines + [json.dumps(entries), json.dumps(m)])     # no metric exposed
    assert A.is_official(A.load_run(orch.out, provenance=orch.o.prov))          # the analysis accepts the layout
    before, n = _snapshot(orch.out), len(orch.fake.calls)
    with pytest.raises(O.OrchestrationStopped, match="already complete"):
        _go(orch)
    assert _snapshot(orch.out) == before and len(orch.fake.calls) == n


# ------------------------------------------------------------------ fail-stop
@pytest.mark.parametrize("exc", [RuntimeError("boom"), R.E10NotRegistered("candidate pool differs from the registered pool digest"),
                                 MemoryError(), KeyboardInterrupt()])
def test_the_first_error_stops_the_run_without_retry(orch, exc):
    _fail(orch, (2, 4), exc)
    with pytest.raises(KeyboardInterrupt if isinstance(exc, KeyboardInterrupt) else O.OrchestrationStopped):
        _go(orch)
    assert [c["unit"] for c in orch.fake.calls] == ORDER[:15]                      # the failing unit once, nothing after it
    last = O.read_journal(orch.out / O.JOURNAL)[-1]
    assert (last["event"], last["unit"], last["stage"], last["error"]) == ("unit_failed", "k2_s4", "execute",
                                                                           type(exc).__name__)
    assert len(list(orch.out.glob("r_unit_*.json"))) == 14
    assert not (orch.out / O.RUN_MANIFEST).exists() and not (orch.out / O.GUARD).exists()


@pytest.mark.parametrize("change", [
    lambda r: r.update(candidate_digest="0" * 64), lambda r: r.update(eval_set_sha256="0" * 64),
    lambda r: r.update(lock_sha256="0" * 64), lambda r: r.update(code_sha256={}), lambda r: r.update(n_members=3),
    lambda r: r.update(budgets=[100]), lambda r: r.update(seed=9), lambda r: r.update(mode="SYNTHETIC"),
    lambda r: r.update(authorization_sha256="b" * 64), lambda r: r["arms_results"].pop("uh")])
def test_a_result_that_differs_from_the_registration_is_not_written(orch, change):
    def hook(res):
        change(res)
        return res
    orch.fake.hooks[(1, 1)] = hook
    with pytest.raises(O.OrchestrationStopped, match="k1_s1"):
        _go(orch)
    assert len(orch.fake.calls) == 2 and sorted(p.name for p in orch.out.glob("r_unit_*")) == \
        ["r_unit_k1_s0.json", "r_unit_k1_s0_preds.npz"]


@pytest.fixture(scope="module")
def synthetic_result():
    """The real engine on invented data (the session guard lets only SYNTHETIC cross the execution boundary)."""
    from tests.e10_synthetic import BUDGETS, KEYS, synthetic_eval, synthetic_pool
    return R.run_synthetic(synthetic_pool(), synthetic_eval(), KEYS, BUDGETS[:2], arms=("uh",))


def test_a_real_engine_result_on_synthetic_data_is_never_written_as_official(synthetic_result, orch):
    orch.fake.hooks[(1, 0)] = lambda _: synthetic_result
    with pytest.raises(O.OrchestrationStopped, match="different unit or mode"):
        _go(orch)
    assert synthetic_result["mode"] == "SYNTHETIC" and not list(orch.out.glob("r_unit_*"))


@pytest.mark.parametrize("what", ["authorization_replaced", "authorization_removed", "lock_removed"])
def test_lock_and_authorization_are_rechecked_for_every_unit(orch, what):
    def hook(res):
        if what == "authorization_replaced":
            _authorize(Path(orch.auth), orch.o.lock["lock_sha256"], who="someone else")
        elif what == "authorization_removed":
            Path(orch.auth).unlink()
        else:
            (orch.o.dir / P.LOCK_CODE).unlink()
        return res
    orch.fake.hooks[(1, 2)] = hook                                              # changes while unit k1_s2 "runs"
    with pytest.raises(O.OrchestrationStopped):
        _go(orch)
    assert [c["unit"] for c in orch.fake.calls] == ORDER[:3] and len(list(orch.out.glob("r_unit_*.json"))) == 2


# ------------------------------------------------------------------ continuing a stopped run
def test_continuing_runs_only_the_missing_units_with_the_same_configuration(orch):
    _stop_after_two(orch)
    kept = {k: v for k, v in _snapshot(orch.out).items() if k.startswith("r_unit")}
    assert _go(orch)["completed"]
    assert [c["unit"] for c in orch.fake.calls] == ORDER[2:]
    assert all(_snapshot(orch.out)[k] == v for k, v in kept.items())
    events = [e["event"] for e in O.read_journal(orch.out / O.JOURNAL)]
    assert events.count("unit_failed") == 1 and events.count("run_continued") == 1 and events[-1] == "run_completed"


def _edit_json(p: Path):
    j = json.loads(p.read_text(encoding="utf-8"))
    p.write_text(json.dumps(j, indent=3), encoding="utf-8")                      # same content, different bytes


def _tamper_journal(o):
    p = o.out / O.JOURNAL
    p.write_text(p.read_text(encoding="utf-8").replace("unit_failed", "unit_note"), encoding="utf-8")


@pytest.mark.parametrize("damage, match", [
    (lambda o: (o.out / "r_unit_k1_s0_preds.npz").unlink(), "partial or unrecorded"),
    (lambda o: [(o.out / n).unlink() for n in ("r_unit_k1_s0.json", "r_unit_k1_s0_preds.npz")], "files are gone"),
    (lambda o: [(o.out / f"r_unit_k3_s3{x}").write_bytes(b"x") for x in (".json", "_preds.npz")], "partial or unrecorded"),
    (lambda o: _edit_json(o.out / "r_unit_k1_s1.json"), "differ from the journal"),
    (lambda o: (o.out / "r_unit_k1_s1_preds.npz").write_bytes(b"x"), "prediction file differs"),
    (_tamper_journal, "journal does not verify"),
    (lambda o: (o.out / O.JOURNAL).unlink(), "no journal"),
    (lambda o: (o.out / "analysis.json").write_text("{}"), "unexpected files"),
    (lambda o: (o.out / O.GUARD).write_text(""), "guard"),
    (lambda o: _authorize(Path(o.auth), o.o.lock["lock_sha256"], who="a second authorization"),
     "different code lock or authorization")])
def test_anything_unexplained_stops_before_any_execution_and_deletes_nothing(orch, damage, match):
    _stop_after_two(orch)
    damage(orch)
    before = _snapshot(orch.out)
    with pytest.raises((O.OrchestrationStopped, R.E10NotRegistered), match=match):
        _go(orch)
    assert orch.fake.calls == [] and _snapshot(orch.out) == before


def test_orchestrator_is_covered_by_the_code_lock(orch):
    name = "safedrive_v4/frame_al/e10_orchestrator.py"
    assert name in orch.o.lock["code_lock"]["files"] and name in P.ENTRY_POINTS
    assert orch.o.lock["code_lock"]["files"][name] == hashlib.sha256(Path(O.__file__).read_bytes()).hexdigest()


def test_orchestrator_imports_no_data_label_or_model_module():
    import ast
    tree = ast.parse(Path(O.__file__).read_text(encoding="utf-8"))
    mods = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | \
        {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    names = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module == "safedrive_v4.frame_al"
             for a in n.names}
    assert names == {"e10_prereg", "r_runner"}
    assert not [m for m in mods if m.startswith(("src.data", "safedrive_v4.n3_07a", "numpy", "pandas", "lightgbm"))]
