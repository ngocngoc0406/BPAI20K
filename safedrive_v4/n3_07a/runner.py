"""B3: E9 experiment runner (4 evaluation folds x 10 seeds x 6 strategies x budgets 100..3200).

Run directory layout:
  run_manifest.json            config + sha of protocol lock, amendments, stage-0 artefact (and its primary metric) + code hashes
  unit_k{k}_s{s}.json          one finished (fold, seed) unit; written atomically (tmp + os.replace) AFTER validation
  unit_k{k}_s{s}_preds.npz     evaluation-window predictions per strategy and budget (for the bootstrap)
Rules: a finished unit is never recomputed or overwritten (only with overwrite=<unit key> AND confirm=<same key>); a resume whose
manifest differs (code, lock, amendments, stage 0, config) stops with ProtocolMismatch; any leakage / constraint violation stops
the whole run with LeakageError. Main mode needs a SELECTED stage-0 artefact and the registered configuration; pilot mode may use a
placeholder primary metric and a reduced configuration, and is labelled as such.
Usage: python -m safedrive_v4.n3_07a.runner --out experiments/v4/e9_main            (main; refuses unless READY)
       python -m safedrive_v4.n3_07a.runner --pilot --out <dir> --folds 1 --seeds 0 --budgets 100,200,400
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from safedrive_v4.n3_07a.manifest import ProtocolMismatch  # noqa: E402

REGISTERED = {"folds": [1, 2, 3, 4], "seeds": list(range(10)), "budgets": [100, 200, 400, 800, 1600, 3200], "n_members": 5,
              "strategies": ["I1_random", "I2_uncertainty", "I3_diversity", "I4_class_balanced", "I5_unc_div", "I6_unc_div_rar"],
              "track": "S"}


class LeakageError(RuntimeError):
    pass


def unit_key(k: int, s: int) -> str:
    return f"unit_k{k}_s{s}"


def build_manifest(cfg: dict, primary_u: str, stage0_sha: str | None, pilot: bool) -> dict:
    from safedrive_v4.n3_07a.manifest import amendments_sha, code_hashes, lock_sha
    return {"protocol": "E9-N3-07A", "mode": "PILOT (not evidence)" if pilot else "MAIN", "config": cfg, "primary_u": primary_u,
            "stage0_artifact_sha256": stage0_sha, "lock_sha256": lock_sha(), "amendments_sha256": amendments_sha(),
            "code_sha256": code_hashes()}


def check_manifest(run_dir: Path, man: dict) -> None:
    p = run_dir / "run_manifest.json"
    if not p.exists():
        p.write_text(json.dumps({**man, "created": datetime.now().isoformat(timespec="seconds")}, indent=1), encoding="utf-8")
        return
    old = json.loads(p.read_text(encoding="utf-8"))
    diff = [k for k in man if old.get(k) != man[k]]
    if diff:
        raise ProtocolMismatch(f"run manifest differs in {diff}: resume refused (start a new run directory)")


def validate_unit(res: dict, prep: dict, eval_set, study) -> None:
    """Stops the run on any leakage / constraint violation."""
    pool = set(prep["cand"].frame_id)
    pool_v = set(prep["cand"].video_id)
    if set(eval_set.videos) & pool_v:
        raise LeakageError("evaluation video in the candidate pool")
    if (pool_v | set(eval_set.videos)) & study.held_out:
        raise LeakageError("held-out video used")
    if res["eval_fold"] == 0:
        raise LeakageError("fold 0 used as an E9 evaluation fold")
    for s, r in res["strategies"].items():
        if r["selected"][: len(res["seed_set"])] != res["seed_set"]:
            raise LeakageError(f"{s}: seed set differs between strategies")
        if not set(r["selected"]) <= pool:
            raise LeakageError(f"{s}: selected frame outside the candidate pool")
        if r["audit"] != {"spacing": 0, "total_cap": 0, "duplicates": 0}:
            raise LeakageError(f"{s}: constraint violation {r['audit']}")
        if any(x["max_per_video_in_batch"] > 4 for x in r["rounds"]):
            raise LeakageError(f"{s}: batch cap violated")
        rounds = [e["round"] for e in r["reveal_log"]]
        if rounds != sorted(rounds) or rounds[0] != 0:
            raise LeakageError(f"{s}: reveal order {rounds}")
        if res["eval_set_sha256"] != eval_set.sha:
            raise LeakageError("evaluation set changed")


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def run(out: str | Path, folds, seeds, budgets, strategies, n_members: int, primary_u: str, stage0_sha: str | None,
        pilot: bool, study=None, overwrite: str | None = None, confirm: str | None = None, require_blur: bool = True,
        log=print) -> dict:
    from safedrive_v4.n3_07a import loop
    from safedrive_v4.n3_07a.data import E9_EVAL_FOLDS, FrameStudy
    from safedrive_v4.n3_07a.evaluation import EvalSet
    cfg = {"folds": list(folds), "seeds": list(seeds), "budgets": list(budgets), "strategies": list(strategies), "n_members": n_members,
           "track": "S", "require_blur": require_blur}
    if not set(folds) <= set(E9_EVAL_FOLDS):
        raise LeakageError(f"E9 evaluation folds must be within {E9_EVAL_FOLDS}")
    if not pilot:
        if stage0_sha is None:
            raise ProtocolMismatch("main mode needs a SELECTED stage-0 artefact")
        reg = {k: REGISTERED[k] for k in ("folds", "seeds", "budgets", "strategies", "n_members", "track")}
        if {k: cfg[k] for k in reg} != reg or not require_blur:
            raise ProtocolMismatch("main mode must use the registered configuration")
    if overwrite is not None and overwrite != confirm:
        raise ProtocolMismatch("overwrite needs confirm=<the same unit key>")
    run_dir = Path(out)
    run_dir.mkdir(parents=True, exist_ok=True)
    check_manifest(run_dir, build_manifest(cfg, primary_u, stage0_sha, pilot))
    study = study or FrameStudy()
    done, ran = [], []
    for k in folds:
        todo = [s for s in seeds if not (run_dir / f"{unit_key(k, s)}.json").exists() or overwrite == unit_key(k, s)]
        done += [unit_key(k, s) for s in seeds if s not in todo]
        if not todo:
            continue
        t0 = time.perf_counter()
        prep = loop.prepare(study, k, "S", require_blur=require_blur)
        es = EvalSet(study, k)
        log(f"fold {k}: prepare {time.perf_counter() - t0:.0f}s, {len(prep['cand'])} candidates, {len(es.y)} eval windows")
        for s in todo:
            t1 = time.perf_counter()
            res = loop.run_unit(study, k, s, prep, strategies, budgets, primary_u, n_members, evaluate=True, eval_set=es)
            validate_unit(res, prep, es, study)
            key = unit_key(k, s)
            preds = {f"{st}|{b}": v for st, r in res["strategies"].items() for b, v in r.pop("eval_predictions").items()}
            buf = __import__("io").BytesIO()
            np.savez_compressed(buf, y=es.y, g=es.g, video=es.video, **preds)
            _atomic_write(run_dir / f"{key}_preds.npz", buf.getvalue())
            res.update({"unit": key, "seconds": time.perf_counter() - t1, "eval_summary": es.summary(), "complete": True,
                        "manifest_sha256": hashlib.sha256((run_dir / "run_manifest.json").read_bytes()).hexdigest()})
            _atomic_write(run_dir / f"{key}.json", json.dumps(res, indent=1, default=float).encode())
            ran.append(key)
            log(f"{key} done in {res['seconds']:.0f}s")
    return {"ran": ran, "skipped_finished": done, "run_dir": str(run_dir)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--folds", default="1,2,3,4")
    ap.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9")
    ap.add_argument("--budgets", default="100,200,400,800,1600,3200")
    ap.add_argument("--strategies", default=",".join(REGISTERED["strategies"]))
    ap.add_argument("--members", type=int, default=5)
    ap.add_argument("--placeholder-u", default=None, help="pilot only: primary metric when stage 0 has not selected one")
    ap.add_argument("--overwrite", default=None)
    ap.add_argument("--confirm", default=None)
    a = ap.parse_args()
    from safedrive_v4.config import resolve
    from safedrive_v4.n3_07a.manifest import file_sha
    s0 = resolve("experiments/v4/n3_07a_stage0.json")
    primary, s0sha = None, None
    if s0.exists():
        d = json.loads(s0.read_text(encoding="utf-8"))
        if d["decision"]["status"] == "SELECTED":
            primary, s0sha = d["decision"]["primary_u"], file_sha(s0)
    if primary is None:
        if not a.pilot or not a.placeholder_u:
            raise ProtocolMismatch("no SELECTED stage-0 artefact (main mode refused; pilot needs --placeholder-u)")
        primary = a.placeholder_u
    r = run(a.out, [int(x) for x in a.folds.split(",")], [int(x) for x in a.seeds.split(",")], [int(x) for x in a.budgets.split(",")],
            a.strategies.split(","), a.members, primary, s0sha, a.pilot, overwrite=a.overwrite, confirm=a.confirm)
    print(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
