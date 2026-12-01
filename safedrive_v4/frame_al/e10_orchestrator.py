"""E10 orchestrator: drives exactly the 40 registered units (4 folds x 10 seeds). Part of the code lock.

    python -m safedrive_v4.frame_al.e10_orchestrator plan                       # verify lock + registration, list 40 units
    python -m safedrive_v4.frame_al.e10_orchestrator readiness                  # READINESS (checks only) for the 40 units
    python -m safedrive_v4.frame_al.e10_orchestrator run --authorization FILE   # OFFICIAL; needs the owner's authorization

There is deliberately NO option for folds, seeds, seed keys, arms, budgets, ensemble size or the output directory: all come
from protocol v3 and the seed manifest. Every unit goes through r_runner.run_unit / write_unit, which re-check everything; the
orchestrator adds, around them:
  - before anything is created, the dev video inventory is verified including the content sha256 of every registered dev
    video (each unit's gate re-checks names, paths and sizes);
  - the code lock and the authorization are re-verified before every unit and again before its result is written, and both must
    be the ones the run started with;
  - an append-only, hash-chained journal (provenance and file hashes) in the official output directory;
  - fail-stop: the first error is recorded and ends the run. Nothing is retried, replaced, skipped or deleted;
  - continuing a stopped run (a new, explicit `run` call with the same lock and authorization) skips a unit only if its files
    match the journal and pass the runner's output check; a partial, unrecorded or modified artifact stops the run.
It never analyses results, never prints a metric and never reads labels or held-out data itself.
The journal detects accidental or partial changes; it is not signed and is no defence against deliberate forgery.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from datetime import datetime
from pathlib import Path

from safedrive_v4.frame_al import e10_prereg as P
from safedrive_v4.frame_al import r_runner as R

N_UNITS = 40
JOURNAL = "orchestrator_journal.jsonl"
RUN_MANIFEST = "orchestrator_run_manifest.json"
GUARD = ".orchestrator.guard"


class OrchestrationStopped(RuntimeError):
    """The run stopped safely. Nothing was retried, substituted or deleted."""


def _sha(x) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()


def _file_sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _resolve(p) -> Path:
    from src.utils.config import resolve
    return resolve(str(p))


def _lock_dir() -> Path:
    return _resolve(R.E10_LOCK).parent


def registered_plan(lock_dir: Path) -> dict:
    """The 40 units and the whole configuration, from the registered protocol and seed manifest only. Call after
    check_official (which verifies the protocol chain). Each unit is also passed through the runner's registration check."""
    v3 = json.loads((Path(lock_dir) / P.LOCK_V3).read_text(encoding="utf-8"))
    pr, sm = v3["protocol"], P.seed_manifest()
    folds, seeds = list(pr["units"]["folds"]), list(pr["units"]["seeds"])
    names = [f"k{k}_s{s}" for k in folds for s in seeds]
    if not (pr["units"]["n"] == N_UNITS == len(names) == len(set(names)) and set(names) == set(sm["units"])):
        raise OrchestrationStopped("protocol v3 and the seed manifest do not define exactly the 40 registered units")
    if sm["manifest_sha256"] != v3["seed_manifest_sha256"] or set(pr["arms"]) != set(R.ARMS):
        raise OrchestrationStopped("seed manifest or arms differ from protocol v3")
    plan = {"units": [{"fold": k, "seed": s, "name": f"k{k}_s{s}", "seed_keys": dict(sm["units"][f"k{k}_s{s}"])}
                      for k in folds for s in seeds],
            "arms": list(R.ARMS), "budgets": list(pr["budgets"]), "n_members": pr["model"]["n_members"],
            "label_definition": R.NEXAR_DEFINITION, "protocol_sha256": v3["protocol_sha256"],
            "seed_manifest_sha256": sm["manifest_sha256"]}
    for u in plan["units"]:
        R.check_registration(lock_dir, u["fold"], u["seed"], u["seed_keys"], plan["budgets"], plan["arms"], plan["n_members"],
                             plan["label_definition"])
    return plan


def _gate(authorization, expected: tuple | None = None) -> tuple[dict, dict]:
    """Code lock (full integrity) and authorization. With `expected`, both must be the ones the run started with."""
    lock = R.check_official()
    auth = R.check_authorization(authorization, lock["lock_sha256"])
    if expected is not None and (lock["lock_sha256"], auth["sha256"]) != expected:
        raise OrchestrationStopped("the code lock or the run authorization changed during the run")
    return lock, auth


# ------------------------------------------------------------------ journal (append-only, hash-chained)
def read_journal(path: Path) -> list:
    if not path.exists():
        return []
    entries, prev = [], None
    try:
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            e = json.loads(line)
            body = {k: v for k, v in e.items() if k != "entry_sha256"}
            if e["seq"] != i or e["previous_entry_sha256"] != prev or _sha(body) != e["entry_sha256"]:
                raise OrchestrationStopped(f"the journal does not verify at entry {i}")
            prev = e["entry_sha256"]
            entries.append(e)
    except (ValueError, KeyError, TypeError) as err:
        raise OrchestrationStopped(f"the journal cannot be read: {err!r}") from err
    return entries


def _append(path: Path, event: str, **data) -> None:
    entries = read_journal(path)
    body = {"seq": len(entries), "time": datetime.now().isoformat(timespec="seconds"), "event": event,
            "previous_entry_sha256": entries[-1]["entry_sha256"] if entries else None, **data}
    with open(path, "ab") as f:
        f.write((json.dumps({**body, "entry_sha256": _sha(body)}) + "\n").encode("utf-8"))
        f.flush()
        os.fsync(f.fileno())


# ------------------------------------------------------------------ existing output
def _unit_files(out: Path, u: dict) -> tuple[Path, Path]:
    return out / f"r_unit_k{u['fold']}_s{u['seed']}.json", out / f"r_unit_k{u['fold']}_s{u['seed']}_preds.npz"


def _check_unit_files(out: Path, u: dict, authorization) -> dict:
    """The written files of one unit: same unit, accepted by the runner's output check, prediction hash intact."""
    jp, npz = _unit_files(out, u)
    j = json.loads(jp.read_text(encoding="utf-8"))
    if (j.get("eval_fold"), j.get("seed"), j.get("seed_keys")) != (u["fold"], u["seed"], u["seed_keys"]):
        raise OrchestrationStopped(f"{u['name']}: the file belongs to a different unit")
    R.check_output(j, out, authorization)
    if j.get("eval_predictions_file") != npz.name or j.get("eval_predictions_sha256") != _file_sha(npz):
        raise OrchestrationStopped(f"{u['name']}: prediction file differs from the hash in the unit result")
    return {"unit": u["name"], "unit_json_sha256": _file_sha(jp), "predictions_sha256": _file_sha(npz),
            "candidate_digest": j["candidate_digest"], "eval_set_sha256": j["eval_set_sha256"],
            "seed_keys": j["seed_keys"], "seed_set_sha256": j.get("seed_set_sha256"),
            "arm_provenance_sha256": {a: r.get("provenance_sha256") for a, r in j["arms_results"].items()}}


def inspect_output(out: Path, plan: dict, authorization, lock: dict, auth: dict, own_guard: bool = False) -> dict:
    """Read-only. Returns {unit name: record} of units already completed by THIS run; anything unexplained stops.
    own_guard=True: the guard file belongs to this process (second inspection, once the guard is held)."""
    if not out.exists():
        return {}
    if not own_guard and (out / GUARD).exists():
        raise OrchestrationStopped(f"{GUARD} exists: another run is active, or one was killed (the owner must check first)")
    if (out / RUN_MANIFEST).exists():
        raise OrchestrationStopped("this run is already complete: nothing is run again")
    allowed = ({GUARD} if own_guard else set()) | {JOURNAL} | {f.name for u in plan["units"] for f in _unit_files(out, u)}
    unexpected = sorted(p.name for p in out.iterdir() if p.name not in allowed)
    if unexpected:
        raise OrchestrationStopped(f"unexpected files in the output directory: {unexpected[:5]}")
    entries = read_journal(out / JOURNAL)
    if not entries:
        if any(p.name != GUARD for p in out.iterdir()):
            raise OrchestrationStopped("the output directory has files but no journal")
        return {}
    head = entries[0]
    if head["event"] != "run_started" or (head["lock_sha256"], head["authorization_sha256"]) != (lock["lock_sha256"],
                                                                                              auth["sha256"]):
        raise OrchestrationStopped("the existing run was started under a different code lock or authorization")
    written = {e["unit"]: e for e in entries if e["event"] == "unit_written"}
    done = {}
    for u in plan["units"]:
        present = [f.exists() for f in _unit_files(out, u)]
        if not any(present):
            if u["name"] in written:
                raise OrchestrationStopped(f"{u['name']}: recorded as written but its files are gone")
            continue
        if not all(present) or u["name"] not in written:
            raise OrchestrationStopped(f"{u['name']}: partial or unrecorded artifact (never overwritten or deleted)")
        rec = _check_unit_files(out, u, authorization)
        if any(written[u["name"]].get(k) != v for k, v in rec.items()):
            raise OrchestrationStopped(f"{u['name']}: files differ from the journal record")
        done[u["name"]] = rec
    return done


# ------------------------------------------------------------------ modes
def plan_only() -> dict:
    lock = R.check_official()
    plan = registered_plan(_lock_dir())
    return {"mode": "PLAN", "executed": False, "lock_sha256": lock["lock_sha256"], "n_units": len(plan["units"]),
            "arms": plan["arms"], "budgets": plan["budgets"], "n_members": plan["n_members"],
            "protocol_sha256": plan["protocol_sha256"], "seed_manifest_sha256": plan["seed_manifest_sha256"],
            "units": [u["name"] for u in plan["units"]]}


def readiness(log=print) -> dict:
    """READINESS for every registered unit: checks only (r_runner never executes in this mode). Writes nothing."""
    lock = R.check_official()
    plan = registered_plan(_lock_dir())
    for u in plan["units"]:
        rep = R.run_unit(None, u["fold"], u["seed"], dict(u["seed_keys"]), list(plan["budgets"]), tuple(plan["arms"]),
                         mode="READINESS", label_definition=plan["label_definition"], n_members=plan["n_members"])
        if rep.get("mode") != "READINESS" or rep.get("executed") is not False or rep.get("ready") is not True:
            raise OrchestrationStopped(f"{u['name']}: not a clean READINESS report")
        log(f"{u['name']}: ready (checks only)")
    return {"mode": "READINESS", "executed": False, "n_units_ready": len(plan["units"]), "lock_sha256": lock["lock_sha256"]}


def run(authorization, log=print) -> dict:
    """OFFICIAL run of the 40 units. Nothing is created unless the code lock and the authorization are valid."""
    lock, auth = _gate(authorization)
    expected = (lock["lock_sha256"], auth["sha256"])
    plan = registered_plan(_lock_dir())
    inv = P.dev_video_inventory_status(content=True)                 # once per run: names, sizes AND content sha256
    if not inv["ok"]:
        raise OrchestrationStopped("dev video inventory: " + "; ".join(inv["problems"]))
    out = _resolve(R.OFFICIAL_OUT)                                   # fixed by the protocol, not an option
    done = inspect_output(out, plan, authorization, lock, auth)
    out.mkdir(parents=True, exist_ok=True)
    try:
        guard = os.open(out / GUARD, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as e:
        raise OrchestrationStopped("another run holds the guard file") from e
    journal = out / JOURNAL
    try:
        done = _drive(plan, authorization, expected, out, journal, lock, auth, log)
    finally:
        os.close(guard)
        (out / GUARD).unlink()
    return done


def _provenance(plan: dict, lock: dict, auth: dict) -> dict:
    return {"lock_sha256": lock["lock_sha256"], "lock_file": Path(R.E10_LOCK).name,
            "lock_file_sha256": _file_sha(_resolve(R.E10_LOCK)), "authorization_sha256": auth["sha256"],
            "code_manifest_sha256": lock["code_lock"]["manifest_sha256"], "frame_al_code_sha256": R.code_hashes(),
            "orchestrator_sha256": _file_sha(Path(__file__)), "protocol_sha256": plan["protocol_sha256"],
            "seed_manifest_sha256": plan["seed_manifest_sha256"], "plan_sha256": _sha(plan),
            "dev_video_inventory_sha256": (P._load_inventory() or {}).get("manifest_sha256"),
            "libraries": P.locked_libraries(), "platform": platform.platform(), "machine": platform.machine()}


def _drive(plan, authorization, expected, out: Path, journal: Path, lock, auth, log) -> dict:
    done = inspect_output(out, plan, authorization, lock, auth, own_guard=True)       # again, now that the guard is held
    if not journal.exists():
        _append(journal, "run_started", **_provenance(plan, lock, auth))
    else:
        _append(journal, "run_continued", completed_units=len(done), **_provenance(plan, lock, auth))
    for u in plan["units"]:
        if u["name"] in done:
            continue
        stage = "gate"
        try:
            _gate(authorization, expected)
            _append(journal, "unit_started", unit=u["name"], seed_keys=u["seed_keys"])
            stage = "execute"
            res = R.run_unit(None, u["fold"], u["seed"], dict(u["seed_keys"]), list(plan["budgets"]), tuple(plan["arms"]),
                             mode="OFFICIAL", label_definition=plan["label_definition"], n_members=plan["n_members"],
                             authorization=authorization)
            stage = "write"
            _gate(authorization, expected)
            if res.get("mode") != "OFFICIAL" or (res.get("eval_fold"), res.get("seed"), res.get("seed_keys")) \
                    != (u["fold"], u["seed"], u["seed_keys"]):
                raise OrchestrationStopped("the runner returned a result for a different unit or mode")
            R.write_unit(res, out, authorization)
            stage = "verify"
            rec = _check_unit_files(out, u, authorization)
            _append(journal, "unit_written", **rec)
        except BaseException as e:                                    # includes KeyboardInterrupt: record, then stop
            _append(journal, "unit_failed", unit=u["name"], stage=stage, error=type(e).__name__, message=str(e)[:500])
            if not isinstance(e, Exception):
                raise
            raise OrchestrationStopped(f"{u['name']} failed at stage '{stage}': {type(e).__name__}: {e}") from e
        done[u["name"]] = rec
        log(f"{u['name']}: written ({len(done)}/{len(plan['units'])}) json={rec['unit_json_sha256'][:16]}")
    _gate(authorization, expected)
    final = {u["name"]: _check_unit_files(out, u, authorization) for u in plan["units"]}
    if final != done:
        raise OrchestrationStopped("a unit file changed before the run was completed")
    _append(journal, "run_completed", n_units=len(final), units_sha256=_sha(final))
    body = {"id": "E10", "n_units": len(final), "completed": datetime.now().isoformat(timespec="seconds"),
            **_provenance(plan, lock, auth), "journal_sha256": _file_sha(journal), "units": final}
    with open(out / RUN_MANIFEST, "xb") as f:
        f.write(json.dumps({**body, "manifest_sha256": _sha(body)}, indent=1).encode("utf-8"))
    return {"mode": "OFFICIAL", "completed": True, "n_units": len(final),
            "run_manifest_sha256": _file_sha(out / RUN_MANIFEST)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("plan", allow_abbrev=False)
    sub.add_parser("readiness", allow_abbrev=False)
    sub.add_parser("run", allow_abbrev=False).add_argument("--authorization", required=True)
    a = ap.parse_args(argv)
    try:
        res = plan_only() if a.command == "plan" else readiness() if a.command == "readiness" else run(a.authorization)
    except (OrchestrationStopped, R.E10NotRegistered) as e:
        print(f"STOPPED: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
