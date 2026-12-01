"""Fail-closed official analysis loading (e10_analysis.load_run / analyse / write_*). The lock is a temporary copy, the
registered inputs are fakes and the 40 "official" unit files are fixtures written into a temporary directory: no E10 run."""
from __future__ import annotations

import copy
import hashlib
import io
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from safedrive_v4.frame_al import e10_analysis as A
from safedrive_v4.frame_al import e10_prereg as P
from safedrive_v4.frame_al import r_runner as R

AUTH_SHA = "a" * 64
N_FRAMES = 3300


def _r(p):
    from src.utils.config import resolve
    return resolve(p)


def _frames(k):
    return [f"v{k}p{i:05d}@00010" for i in range(N_FRAMES)]


def _eval(k):
    from tests.test_frame_al_e10_analysis import _eval_set
    return _eval_set(k, n_event=4, n_normal=4)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    d = tmp_path_factory.mktemp("load") / "prereg"
    shutil.copytree(_r(P.OUT), d)
    (d / P.LOCK_CODE).unlink(missing_ok=True)
    assert P.build_code_lock(str(d), checks={c: True for c in P.REQUIRED_CHECKS})["status"] == P.STATUS_READY
    return d


@pytest.fixture()
def official(built, monkeypatch, tmp_path):
    d = tmp_path / "prereg"
    shutil.copytree(built, d)
    monkeypatch.setattr(R, "E10_LOCK", str(d / P.LOCK_CODE))
    prov = json.loads((d / P.LOCK_V3).read_text(encoding="utf-8"))["provenance"]
    rebuilt = []

    def fake_inputs(k, registered):
        """Stands for the recomputation from the pinned data (the real one is verified separately)."""
        rebuilt.append(k)
        assert registered["pool_digest"] == prov["pool_digest_per_fold"][str(k)]["digest"]
        y, g, v = _eval(k)
        cs = SimpleNamespace(table=pd.DataFrame({"frame_id": _frames(k)}))
        return None, (cs, None, {}), SimpleNamespace(y=y, g=g, video=v)

    monkeypatch.setattr(R, "official_inputs", fake_inputs)
    lock = json.loads((d / P.LOCK_CODE).read_text(encoding="utf-8"))
    return SimpleNamespace(dir=d, prov=prov, lock=lock, rebuilt=rebuilt)


def _unit(o, k, s):
    y, g, v = _eval(k)
    preds = {"y": y, "g": g, "video": v}
    frames = _frames(k)
    arms = {}
    for arm in A.ARMS:
        selected, rounds = frames[:100], []
        for r in range(1, len(A.BUDGETS)):
            ids = frames[A.BUDGETS[r - 1]:A.BUDGETS[r]]
            rounds.append({"round": r, "selected_ids": ids, "exhausted": False})
            selected = selected + ids
        for b in A.BUDGETS:
            preds[f"{arm}|{b}"] = np.linspace(0, 1, len(y), dtype=np.float32)
        arms[arm] = {"rounds": rounds, "selected": selected, "evals": [{"budget": b, "mAP": 0.5} for b in A.BUDGETS]}
    buf = io.BytesIO()
    np.savez_compressed(buf, **preds)
    pool = o.prov["pool_digest_per_fold"][str(k)]
    body = {"label": "OFFICIAL", "mode": "OFFICIAL", "eval_fold": k, "seed": s,
            "seed_keys": P.seed_manifest()["units"][f"k{k}_s{s}"], "budgets": list(A.BUDGETS), "arms": list(A.ARMS),
            "n_members": 5, "label_definition": "nexar-interval-v1", "lock_sha256": o.lock["lock_sha256"],
            "authorization_sha256": AUTH_SHA, "code_sha256": R.code_hashes(), "candidate_digest": pool["digest"],
            "n_candidates": pool["n_candidates"], "eval_set_sha256": o.prov["eval_set_sha256_per_fold"][str(k)],
            "seed_set": frames[:100], "arms_results": arms, "eval_predictions_file": f"r_unit_k{k}_s{s}_preds.npz",
            "eval_predictions_sha256": hashlib.sha256(buf.getvalue()).hexdigest()}
    return body, buf.getvalue()


def _write(o, out: Path, change=None, target=(2, 3), npz_change=None):
    out.mkdir(parents=True, exist_ok=True)
    for k in (1, 2, 3, 4):
        for s in range(10):
            body, npz = _unit(o, k, s)
            if (k, s) == target and npz_change:
                z = dict(np.load(io.BytesIO(npz), allow_pickle=False))
                npz_change(z)
                buf = io.BytesIO()
                np.savez_compressed(buf, **z)
                npz = buf.getvalue()
                body["eval_predictions_sha256"] = hashlib.sha256(npz).hexdigest()
            if (k, s) == target and change:
                body = copy.deepcopy(body)
                change(body)
            (out / f"r_unit_k{k}_s{s}.json").write_text(json.dumps(body), encoding="utf-8")
            (out / f"r_unit_k{k}_s{s}_preds.npz").write_bytes(npz)
    return out


def test_valid_official_run_is_validated_and_digests_are_recomputed(official, tmp_path):
    run = A.load_run(_write(official, tmp_path / "run"), provenance=official.prov)
    assert A.is_official(run) and run.validation["units"] == 40 and official.rebuilt == [1, 2, 3, 4]
    assert run.validation["lock_sha256"] == official.lock["lock_sha256"] and run.validation["authorization_sha256"] == AUTH_SHA


def test_missing_provenance_is_refused(official, tmp_path):
    out = _write(official, tmp_path / "run")
    with pytest.raises(A.E10InputError, match="requires the registered provenance"):
        A.load_run(out)
    with pytest.raises(A.E10InputError, match="requires the registered provenance"):
        A.load_run(out, provenance=None, expect_mode="OFFICIAL")


@pytest.mark.parametrize("change", [
    lambda p: p["pool_digest_per_fold"]["1"].update(digest="0" * 64),
    lambda p: p["eval_set_sha256_per_fold"].update({"3": "0" * 64}),
    lambda p: p.pop("pool_digest_per_fold"), lambda p: p.pop("eval_set_sha256_per_fold"), lambda p: p.clear()])
def test_wrong_or_incomplete_provenance_is_refused(official, tmp_path, change):
    prov = copy.deepcopy(official.prov)
    change(prov)
    with pytest.raises(A.E10InputError, match="provenance"):
        A.load_run(_write(official, tmp_path / "run"), provenance=prov)


def test_recomputed_digest_mismatch_is_refused(official, tmp_path, monkeypatch):
    def mismatch(k, registered):
        raise R.E10NotRegistered("candidate pool differs from the registered pool digest")

    monkeypatch.setattr(R, "official_inputs", mismatch)
    with pytest.raises(R.E10NotRegistered, match="pool digest"):
        A.load_run(_write(official, tmp_path / "run"), provenance=official.prov)


@pytest.mark.parametrize("over, match", [
    ({"seed_manifest": {"units": {}}}, "seed"), ({"budgets": (100, 200)}, "budgets"),
    ({"heldout_ids": frozenset()}, "held-out")])
def test_caller_overrides_that_differ_from_the_registration_are_refused(official, tmp_path, over, match):
    with pytest.raises(A.E10InputError, match=match):
        A.load_run(_write(official, tmp_path / "run"), provenance=official.prov, **over)


def test_without_a_verified_code_lock_nothing_is_loaded(official, tmp_path):
    out = _write(official, tmp_path / "run")
    (official.dir / P.LOCK_CODE).unlink()
    with pytest.raises(R.E10NotRegistered, match="does not exist"):
        A.load_run(out, provenance=official.prov)


def _drop(arm, key):
    def f(b):
        b["arms_results"][arm][key] = b["arms_results"][arm][key][:-1]
    return f


@pytest.mark.parametrize("change", [
    lambda b: b.update(candidate_digest="0" * 64), lambda b: b.update(eval_set_sha256="0" * 64),
    lambda b: b.update(n_candidates=1), lambda b: b.update(eval_fold=1), lambda b: b.update(seed=4),
    lambda b: b["seed_keys"].update(model=1), lambda b: b.update(budgets=[100, 200]), lambda b: b.update(arms=["uh"]),
    lambda b: b.update(arms=["uh", "top_p", "random"]), lambda b: b.update(n_members=3), lambda b: b.pop("n_members"),
    lambda b: b.update(label_definition="frame-anticipation-v1"), lambda b: b.update(lock_sha256="0" * 64),
    lambda b: b.update(lock_sha256=None), lambda b: b.update(label="SYNTHETIC"), lambda b: b.update(code_sha256={}),
    lambda b: b.pop("authorization_sha256"), lambda b: b.update(authorization_sha256="b" * 64),
    lambda b: b.update(mode="SYNTHETIC"), lambda b: b.update(eval_predictions_file="r_unit_k1_s0_preds.npz"),
    lambda b: b["arms_results"].pop("random"), lambda b: b.update(seed_set=b["seed_set"][:99]),
    _drop("uh", "evals"), _drop("uh", "rounds"), _drop("top_p", "selected"),
    lambda b: b["arms_results"]["uh"]["evals"][0].update(budget=101),
    lambda b: b["arms_results"]["uh"]["rounds"][4]["selected_ids"].__setitem__(0, "other@00010"),
    lambda b: (b["arms_results"]["uh"]["rounds"][4]["selected_ids"].__setitem__(0, "other@00010"),
               b["arms_results"]["uh"]["selected"].__setitem__(b["arms_results"]["uh"]["selected"].index(
                   _frames(2)[1600]), "other@00010")),
    lambda b: (b["arms_results"]["uh"]["rounds"][-1]["selected_ids"].pop(), b["arms_results"]["uh"]["selected"].pop())])
def test_wrong_unit_metadata_is_refused(official, tmp_path, change):
    with pytest.raises(A.E10InputError):
        A.load_run(_write(official, tmp_path / "run", change=change), provenance=official.prov)


@pytest.mark.parametrize("change", [lambda z: z["y"].__setitem__(0, 1 - z["y"][0]),
                                    lambda z: z["video"].__setitem__(0, z["video"][-1]),
                                    lambda z: z["g"].__setitem__(0, "neg")])
def test_predictions_over_a_different_evaluation_set_are_refused(official, tmp_path, change):
    """The unit still declares the registered digest and a matching npz sha: only the recomputed arrays expose it."""
    with pytest.raises(A.E10InputError):
        A.load_run(_write(official, tmp_path / "run", npz_change=change), provenance=official.prov)


def test_missing_unit_is_refused(official, tmp_path):
    out = _write(official, tmp_path / "run")
    (out / "r_unit_k4_s9.json").unlink()
    with pytest.raises(A.E10InputError, match="missing"):
        A.load_run(out, provenance=official.prov)


# ------------------------------------------------------------------ no official report without validation
def test_unvalidated_input_can_never_get_the_official_label(tmp_path):
    from tests.test_frame_al_e10_analysis import SMALL, build, load
    run = load(tmp_path, build(tmp_path))
    assert not A.is_official(run)
    with pytest.raises(A.E10InputError, match="official label"):
        A.analyse(run, n_boot=50, label=A.LABEL_OFFICIAL, **SMALL)
    res = A.analyse(run, n_boot=50, **SMALL)
    assert res["label"] == A.LABEL_UNVALIDATED and res["validation"] == {"official": False}
    for forged in ({**res, "label": A.LABEL_OFFICIAL}, {"label": A.LABEL_OFFICIAL},
                   {**res, "validation": {"official": True, "lock_sha256": "0"}}):
        with pytest.raises(A.E10InputError, match="nothing written"):
            A.write_analysis(forged, tmp_path / "report")
    exc = A.E10InsufficientValidUnits("x", {"label": A.LABEL_OFFICIAL})
    with pytest.raises(A.E10InputError, match="nothing written"):
        A.write_insufficient_report(exc, tmp_path / "report")
    assert not (tmp_path / "report").exists()


@pytest.mark.parametrize("over", [{"n_boot": 100}, {"seed": 1}, {"min_per_fold": 1}, {"min_total": 1}, {"label": "other"}])
def test_official_analysis_cannot_change_registered_settings(official, tmp_path, monkeypatch, over):
    run = A.load_run(_write(official, tmp_path / "run"), provenance=official.prov)
    monkeypatch.setattr(A.Run, "bootstrap", lambda *a, **k: pytest.fail("bootstrap must not run"))
    with pytest.raises(A.E10InputError, match="registered"):
        A.analyse(run, **over)


def test_official_report_is_bound_to_the_code_lock(official, tmp_path):
    res = {"label": A.LABEL_OFFICIAL, "validation": {"official": True, "lock_sha256": official.lock["lock_sha256"]}}
    assert A.write_analysis(res, tmp_path / "ok").exists()
    with pytest.raises(A.E10InputError, match="different code lock"):
        A.write_analysis({**res, "validation": {"official": True, "lock_sha256": "0" * 64}}, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_only_official_or_synthetic_modes_exist(tmp_path):
    with pytest.raises(A.E10InputError, match="unknown analysis mode"):
        A.load_run(tmp_path, {"units": {}}, expect_mode="READINESS")
