"""Dev video inventory (code lock v7). SYNTHETIC only: invented "videos" (random bytes, synthetic ids) in a temporary directory,
a temporary READY copy of the lock chain; input building, training and inference are trapped (conftest.e10_boundary). Every
wrong case must be BLOCKED before the real inputs are built. No E10 run, no real video is touched by these checks."""
from __future__ import annotations

from tests.e10_state import is_owner_authorization, official_out_untouched, official_run_completed  # noqa: E402

import copy
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from safedrive_v4.frame_al import e10_prereg as P
from safedrive_v4.frame_al import r_runner as R

IDS = [f"synthetic_dev_{i:03d}" for i in range(12)]
HELD = ["synthetic_ho_000", "synthetic_ho_001"]


def _r(p):
    from src.utils.config import resolve
    return resolve(p)


@pytest.fixture()
def env(tmp_path):
    raw = tmp_path / "raw"
    rng = np.random.default_rng(7)
    for i, v in enumerate(IDS):
        d = raw / "train" / ("positive" if i % 3 == 0 else "negative")
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{v}.mp4").write_bytes(rng.bytes(1000 + 17 * i))
    inv = P.inventory_body(raw, set(IDS), {v: "dev_new" for v in IDS}, {v: i % 5 for i, v in enumerate(IDS)})
    return type("Env", (), {"raw": raw, "inv": inv, "tmp": tmp_path})()


def _check(e, inv=None, **kw):
    return P.check_dev_video_inventory(e.inv if inv is None else inv, e.raw, set(IDS), set(HELD), **kw)


def _reseal(inv, change):
    inv = copy.deepcopy(inv)
    body = {k: v for k, v in inv.items() if k != "manifest_sha256"}
    change(body)
    return {**body, "manifest_sha256": P._sha(body)}


def _path(e, v):
    return e.raw / next(x["path"] for x in e.inv["videos"] if x["video_id"] == v)


# ------------------------------------------------------------------ the inventory itself
def test_correct_inventory_passes_with_names_sizes_and_content(env):
    assert env.inv["n_videos"] == len(IDS) and env.inv["content_integrity"] == P.CONTENT_RECORDED
    assert all(len(x["sha256"]) == 64 and x["bytes"] > 0 and x["file_name"] == f"{x['video_id']}.mp4" for x in env.inv["videos"])
    for exact in (False, True):
        r = _check(env, content=True, exact=exact)
        assert r["status"] == "PASS" and r["inventory_integrity"] == r["content_integrity"] == "VERIFIED", r
        assert r["n_content_hashed"] == len(IDS)
    r = _check(env)
    assert r["ok"] and r["content_integrity"] == "NOT_CHECKED (names and sizes only)"


def _missing(e):
    _path(e, IDS[3]).unlink()


def _extra(e):
    (e.raw / "train" / "negative" / "synthetic_extra_000.mp4").write_bytes(b"x" * 10)


def _duplicate(e):
    (e.raw / "other").mkdir()
    shutil.copyfile(_path(e, IDS[4]), e.raw / "other" / f"{IDS[4]}.mp4")


def _size(e):
    with open(_path(e, IDS[5]), "ab") as f:
        f.write(b"\0")


def _content(e):
    p = _path(e, IDS[6])
    b = bytearray(p.read_bytes())
    b[10] ^= 0xFF
    p.write_bytes(bytes(b))                         # same size, different content


def _heldout_present(e):
    (e.raw / "train" / "positive" / f"{HELD[0]}.mp4").write_bytes(b"h" * 50)


def _misplaced(e):
    p = _path(e, IDS[7])
    (e.raw / "elsewhere").mkdir()
    p.rename(e.raw / "elsewhere" / p.name)


def _all_videos_missing(e):
    shutil.rmtree(e.raw)


@pytest.mark.parametrize("damage, key, exact_only", [
    (_missing, "n_missing", False), (_duplicate, "n_duplicated", False), (_size, "n_wrong_size", False),
    (_content, "n_wrong_content", False), (_misplaced, "n_misplaced", False), (_extra, None, True),
    (_heldout_present, None, True), (_all_videos_missing, "n_missing", False)])
def test_every_wrong_file_state_is_blocked(env, damage, key, exact_only):
    damage(env)
    r = _check(env, content=True, exact=True)
    assert r["status"] == "BLOCKED" and r["problems"], r
    if key:
        assert r[key] >= 1
    loose = _check(env, content=True, exact=False)
    assert loose["ok"] is exact_only                  # extra / held-out files: refused only in a provisioned (exact) copy
    if damage is _all_videos_missing:
        assert r["n_missing"] == len(IDS) and any("directory is missing" in p for p in r["problems"])


def test_heldout_files_are_counted_never_named(env):
    _heldout_present(env)
    for exact in (False, True):
        r = _check(env, content=True, exact=exact)
        assert r["heldout_video_files_present"] == 1 and HELD[0] not in json.dumps(r)


def test_content_change_with_the_same_size_is_found_only_by_the_content_check(env):
    _content(env)
    assert _check(env)["ok"]                                                    # names and sizes only: not detectable
    r = _check(env, content=True)
    assert not r["ok"] and r["content_integrity"] == "FAILED" and r["wrong_content"] == [IDS[6]]


@pytest.mark.parametrize("edit", [
    lambda b: b["videos"][0].update(bytes=1), lambda b: b["videos"][0].update(sha256="0" * 64),
    lambda b: b["videos"].pop(), lambda b: b["videos"].append(dict(b["videos"][0])), lambda b: b.update(n_videos=99),
    lambda b: b["videos"][0].update(path="../escape.mp4")])
def test_an_edited_manifest_is_blocked_with_or_without_resealing(env, edit):
    unsealed = copy.deepcopy(env.inv)
    edit(unsealed)
    r = _check(env, unsealed, content=True)
    assert not r["ok"] and any("modified" in p for p in r["problems"])
    assert not _check(env, _reseal(env.inv, edit), content=True)["ok"]


def test_a_heldout_video_in_the_manifest_is_blocked(env):
    def add(b):
        b["videos"].append({**b["videos"][0], "video_id": HELD[1], "file_name": f"{HELD[1]}.mp4",
                            "path": f"train/negative/{HELD[1]}.mp4"})
        b["n_videos"] += 1
    r = _check(env, _reseal(env.inv, add))
    assert not r["ok"] and any("held-out videos are listed" in p for p in r["problems"])


def test_registered_ids_must_equal_the_manifest(env):
    r = P.check_dev_video_inventory(env.inv, env.raw, set(IDS) | {"synthetic_dev_999"}, set(HELD))
    assert not r["ok"] and any("differ from the registered" in p for p in r["problems"])
    assert not P.check_dev_video_inventory(None, env.raw, set(IDS), set(HELD))["ok"]


def test_without_content_digests_content_is_never_claimed_verified(env):
    inv = P.inventory_body(env.raw, set(IDS), {}, {}, content=False)
    assert inv["content_integrity"] == P.CONTENT_NOT_VERIFIED and all(x["sha256"] is None for x in inv["videos"])
    r = _check(env, inv, content=True)
    assert r["content_integrity"] == P.CONTENT_NOT_VERIFIED and r["n_content_hashed"] == 0


def test_build_refuses_missing_or_ambiguous_videos(env):
    _duplicate(env)
    with pytest.raises(P.InventoryBlocked, match="not unique"):
        P.inventory_body(env.raw, set(IDS), {}, {})


def test_the_real_inventory_is_never_overwritten():
    if not _r(P.DEV_VIDEO_INVENTORY).exists():
        pytest.skip("inventory not built")
    before = _r(P.DEV_VIDEO_INVENTORY).read_bytes()
    with pytest.raises(FileExistsError):
        P.build_dev_video_inventory()
    assert _r(P.DEV_VIDEO_INVENTORY).read_bytes() == before


# ------------------------------------------------------------------ the gate: BLOCKED before the real inputs are built
@pytest.fixture(scope="module")
def built(tmp_path_factory):
    d = tmp_path_factory.mktemp("inv") / "prereg"
    shutil.copytree(_r(P.OUT), d)
    (d / P.LOCK_CODE).unlink(missing_ok=True)
    assert P.build_code_lock(str(d), checks={c: True for c in P.REQUIRED_CHECKS})["status"] == P.STATUS_READY
    return d


@pytest.fixture()
def gate(built, env, monkeypatch, tmp_path, e10_boundary):
    d = tmp_path / "prereg"
    shutil.copytree(built, d)
    monkeypatch.setattr(R, "E10_LOCK", str(d / P.LOCK_CODE))
    state = {"inv": env.inv}
    monkeypatch.setattr(P, "_raw_dir", lambda: env.raw)
    monkeypatch.setattr(P, "_registered_dev_ids", lambda: frozenset(IDS))
    monkeypatch.setattr(P, "_heldout_ids", lambda: frozenset(HELD))
    monkeypatch.setattr(P, "_load_inventory", lambda: state["inv"])
    return type("Gate", (), {"dir": d, "env": env, "calls": e10_boundary, "state": state})()


def _readiness():
    keys = P.seed_manifest()["units"]["k2_s3"]
    return R.run_unit(None, 2, 3, keys, P.BUDGETS)


def test_with_a_correct_inventory_the_gate_passes_and_the_next_step_is_input_building(gate):
    from tests.conftest import RealOfficialExecution
    with pytest.raises(RealOfficialExecution, match="_build_inputs"):
        _readiness()
    assert gate.calls == ["_build_inputs"]


@pytest.mark.parametrize("damage", [_missing, _duplicate, _size, _misplaced, _all_videos_missing])
def test_a_wrong_video_state_is_blocked_before_the_real_inputs_are_built(gate, damage):
    damage(gate.env)
    with pytest.raises(R.E10NotRegistered, match="dev_video_inventory_problems"):
        _readiness()
    with pytest.raises(R.E10NotRegistered, match="dev_video_inventory_problems"):
        R.run_unit(None, 2, 3, P.seed_manifest()["units"]["k2_s3"], P.BUDGETS, mode="OFFICIAL", authorization="x.json")
    assert gate.calls == [] and official_out_untouched()


@pytest.mark.parametrize("inv", [None, "unsealed", "heldout"])
def test_a_missing_or_edited_inventory_is_blocked_before_the_real_inputs_are_built(gate, inv):
    if inv == "unsealed":
        bad = copy.deepcopy(gate.env.inv)
        bad["videos"][0]["bytes"] += 1
    elif inv == "heldout":
        bad = _reseal(gate.env.inv, lambda b: b["videos"].__setitem__(0, {**b["videos"][0], "video_id": HELD[0]}))
    else:
        bad = None
    gate.state["inv"] = bad
    with pytest.raises(R.E10NotRegistered, match="dev_video_inventory_problems"):
        _readiness()
    assert gate.calls == []


def test_preflight_blocks_on_the_inventory_and_reports_why(gate):
    _size(gate.env)
    pf = P.preflight(str(gate.dir))
    assert pf["ready_to_run"] is False and not pf["dev_video_inventory"]["ok"]
    assert any(b.startswith("dev video inventory:") and "different size" in b for b in pf["blocking"])
    assert pf["registered_units"] == {"checked": False} and gate.calls == []


def test_preflight_in_a_clone_without_any_dev_video_is_blocked(gate):
    _all_videos_missing(gate.env)
    pf = P.preflight(str(gate.dir))
    assert pf["ready_to_run"] is False and pf["missing_local_files"] == ["data/raw/nexar"]
    assert "missing" in pf["blocking"][0] and gate.calls == []


def test_preflight_with_all_dev_videos_but_another_artifact_missing_is_blocked(gate, monkeypatch):
    assert P.dev_video_inventory_status(content=True, exact=True)["ok"]            # the inventory alone is complete
    real = P._resolve
    monkeypatch.setattr(P, "_resolve", lambda p: real("no_such_dir/absent") if str(p) == "models/yolov8n.pt" else real(p))
    pf = P.preflight(str(gate.dir))
    assert pf["ready_to_run"] is False and pf["missing_local_files"] == ["models/yolov8n.pt"] and gate.calls == []


def test_preflight_ready_with_a_correct_inventory_and_checks_the_registered_units(gate):
    pf = P.preflight(str(gate.dir))
    assert pf["dev_video_inventory"]["ok"] and pf["dev_video_inventory"]["content_integrity"] == "VERIFIED"
    assert pf["registered_units"]["ok"] and pf["registered_units"]["n_units"] == 40
    assert pf["ready_to_run"] is (not official_run_completed()) and pf["blocking"] == (["experiments/v4/e10_main exists"] if official_run_completed() else []) and gate.calls == []


# ------------------------------------------------------------------ the artifact tool
def _tool():
    spec = importlib.util.spec_from_file_location("e10_artifacts_tool", _r("scripts/e10_artifacts.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.mark.parametrize("damage, allow, ok", [(None, False, True), (_heldout_present, False, False),
                                               (_heldout_present, True, True), (_extra, False, False),
                                               (_content, True, False), (_all_videos_missing, True, False)])
def test_artifact_tool_video_verification(gate, damage, allow, ok):
    if damage:
        damage(gate.env)
    r = _tool().verify_videos(allow_other_videos=allow)
    assert (r["status"] == "PASS") is ok and (ok or r["reasons"])
    assert HELD[0] not in json.dumps(r)
