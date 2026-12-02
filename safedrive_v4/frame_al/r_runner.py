"""Direction R runner: Random vs Top-p_mean vs U-H (design §7; milestone 4: READINESS ONLY - E10 is NOT run here).

Top-p_mean is an ADDITIONAL control for the new study R (approved decision 4); it is not a registered E9 arm. R results are never
merged with E9.

Simulation (R-S) unit = (evaluation fold, seed): the three arms share the candidate pool (dev_pool, track S, Nexar
"nexar-interval-v1" labels from the oracle), the seed set, the budgets, the sampler constraints, the model configuration and the
evaluation set; each arm has its OWN oracle fork / reveal log / labelled set / model versions (no state shared between arms).
Per round: train on the arm's revealed labels (reveal order) -> evaluate on the fold's v3-protocol windows -> stage.decide ->
score (COLD_START / U_H only) -> select_batch(arm) -> reveal. Unknown labels (None) are never training negatives: they are
excluded and counted. Labels of one definition only (nexar-interval-v1 for the Nexar oracle; frame-anticipation-v1 is refused).

Modes of run_unit:
  READINESS  CHECKS ONLY. Verifies the code lock, chain, dependencies, data artifacts, libraries, configuration, unit
             registration, candidate pool and evaluation-set digests, then returns a check report. It never trains a model, never
             runs inference, never selects frames, never produces predictions or metrics and never calls the execution boundary.
  OFFICIAL   every check happens BEFORE any training / inference, and again before a result is written:
             (1) integrity: the code lock (experiments/v4/e10_preregistration/e10_protocol_lock_v7.json) verifies, its whole
             chain (v7 -> superseded code locks v6, v5, v4 -> amended protocols v3, v2 -> protocol v1) is unmodified and re-verifies,
             status READY_TO_RUN, no open gap, and every pinned source, data / config artifact and library version is unchanged;
             (2) AUTHORIZATION: an explicit, separate run authorization file (passed by the caller; no default location; no code
             creates it) bound to the sha256 of that code lock. READY_TO_RUN alone is NOT permission to run;
             (3) registration: fold, seed, seed keys, arms, budgets, ensemble size, label definition and sampler constants are
             exactly the registered ones; no injected study / pool; the pool built here (features bit-identical to E9) and the
             evaluation set must equal the registered digests;
             (4) output: only experiments/v4/e10_main/, never overwritten. Nothing is substituted.

The EXECUTION BOUNDARY (_execute_unit: all training / scoring / selection / evaluation) enforces its own permit and does not
trust the mode label: either a re-verified OFFICIAL authorization for a registered unit, or inputs that are provably SYNTHETIC
(every pool / evaluation video id starts with "synthetic_", no registered seed key) for software tests (run_synthetic).
No other input can cross it. Scope: this protects the runner's code paths; it is not a defence against code that re-implements
the experiment from the library primitives, or against someone who deliberately forges files.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from safedrive_v4.frame_al import scoring as S
from safedrive_v4.frame_al.dev_pool import pool_candidates
from safedrive_v4.frame_al.selection import select_batch
from safedrive_v4.frame_al.stage import Stage, decide

ARMS = ("random", "top_p", "uh")
E10_LOCK = "experiments/v4/e10_preregistration/e10_protocol_lock_v7.json"     # code lock (-> v6..v4 superseded -> v3..v1)
OFFICIAL_OUT = "experiments/v4/e10_main"
READINESS_LABEL = "READINESS - checks only, nothing executed"
SYNTHETIC_LABEL = "SYNTHETIC - software test on synthetic data, not evidence"
SYNTHETIC_PREFIX = "synthetic_"
AUTHORIZATION_STATEMENT = "I authorize running the E10 experiment under this code lock."
NEXAR_DEFINITION = "nexar-interval-v1"


class E10NotRegistered(RuntimeError):
    pass


class E10NotAuthorized(E10NotRegistered):
    """No valid explicit authorization to run E10."""


class ExecutionRefused(E10NotRegistered):
    """Something tried to cross the execution boundary without a permit."""


def _sha(x) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()


def code_hashes() -> dict:
    root = Path(__file__).resolve().parent
    return {f"safedrive_v4/frame_al/{p.name}": hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.glob("*.py"))}


def check_official(lock_path: str | None = None) -> dict:
    from src.utils.config import resolve
    p = resolve(lock_path or E10_LOCK)
    if not p.exists():
        raise E10NotRegistered("E10 protocol lock does not exist: official R-S runs are refused (readiness only)")
    lock = json.loads(p.read_text(encoding="utf-8"))
    body = {k: v for k, v in lock.items() if k != "lock_sha256"}
    if _sha(body) != lock.get("lock_sha256"):
        raise E10NotRegistered("E10 protocol lock does not verify")
    link, seen = lock, 0
    while link.get("previous_lock_file") is not None and seen < 10:         # whole chain v3 -> v2 -> v1, every link verified
        pp = p.parent / link["previous_lock_file"]
        if not pp.exists() or hashlib.sha256(pp.read_bytes()).hexdigest() != link.get("previous_lock_file_sha256"):
            raise E10NotRegistered(f"the referenced lock {link['previous_lock_file']} (lock chain) is missing or was modified")
        link = json.loads(pp.read_text(encoding="utf-8"))
        if _sha({k: v for k, v in link.items() if k != "lock_sha256"}) != link.get("lock_sha256"):
            raise E10NotRegistered(f"the referenced lock {pp.name} does not verify")
        seen += 1
    if lock.get("status") != "READY_TO_RUN":
        raise E10NotRegistered(f"E10 lock status is {lock.get('status')!r}: official runs need an approved READY_TO_RUN lock")
    locked_code = (lock.get("code_lock") or {}).get("frame_al_code_sha256")
    if locked_code is None or locked_code != code_hashes():
        raise E10NotRegistered("frame_al code differs from the code locked for E10 (or no code lock)")
    from safedrive_v4.frame_al import e10_prereg as P
    if (lock.get("id"), lock.get("version"), lock.get("previous_lock_file")) != ("E10", 7, P.LOCK_V6):
        raise E10NotRegistered("not the current E10 code lock (version 7 superseding v6)")
    checks = lock.get("checks") or {}
    if lock.get("open_protocol_gaps") != [] or any(checks.get(c) is not True for c in P.REQUIRED_CHECKS) \
            or any(v is not True for v in checks.values()):
        raise E10NotRegistered("the code lock records an open protocol gap or a required check that did not pass")
    try:
        chain = P.verify_amendment_2(str(p.parent))
        v3 = json.loads((p.parent / P.LOCK_V3).read_text(encoding="utf-8"))
    except (OSError, KeyError, ValueError) as e:
        raise E10NotRegistered(f"protocol lock chain v3 -> v2 -> v1 cannot be verified: {e}") from e
    if not chain.get("ok"):
        raise E10NotRegistered("protocol lock chain v3 -> v2 -> v1 does not verify")
    if lock.get("protocol_sha256") != v3["protocol_sha256"] \
            or lock.get("seed_manifest_sha256") != P.seed_manifest()["manifest_sha256"]:
        raise E10NotRegistered("the code lock refers to a different protocol or seed manifest")
    integ = P.integrity_report(lock["code_lock"])
    if not integ["ok"]:
        bad = {k: v[:5] if isinstance(v, list) else v for k, v in integ.items() if k != "ok" and v}
        raise E10NotRegistered(f"code lock integrity failed (pinned code / dependency / artifact / library changed): {bad}")
    return lock


def check_authorization(path, lock_sha256: str) -> dict:
    """The explicit, separate permission to run E10. The file is written by the project owner (or on the owner's explicit
    instruction) AFTER the code lock exists; nothing in this repository creates it. Exact fields:
      {"id": "E10", "action": "RUN_E10", "code_lock_sha256": <lock_sha256 of the READY code lock>,
       "statement": AUTHORIZATION_STATEMENT, "authorized_by": "...", "authorized_at": "<ISO date-time>"}
    A new code lock invalidates every earlier authorization."""
    if not path:
        raise E10NotAuthorized("no explicit run authorization given: READY_TO_RUN alone does not permit running E10")
    p = Path(path)
    if not p.is_file():
        raise E10NotAuthorized("the run authorization file does not exist")
    try:
        a = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise E10NotAuthorized(f"the run authorization cannot be read: {e}") from e
    fields = {"id", "action", "code_lock_sha256", "statement", "authorized_by", "authorized_at"}
    if not isinstance(a, dict) or set(a) != fields:
        raise E10NotAuthorized(f"the run authorization must contain exactly {sorted(fields)}")
    if a["id"] != "E10" or a["action"] != "RUN_E10" or a["statement"] != AUTHORIZATION_STATEMENT:
        raise E10NotAuthorized("the run authorization does not state an authorization to run E10")
    if a["code_lock_sha256"] != lock_sha256:
        raise E10NotAuthorized("the run authorization was given for a different code lock")
    if not all(isinstance(a[k], str) and a[k].strip() for k in ("authorized_by", "authorized_at")):
        raise E10NotAuthorized("the run authorization must name who authorized it and when")
    return {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "path": str(p)}


def _is_int(x) -> bool:
    return type(x) is int


def check_registration(lock_dir: str | Path, eval_fold, seed, seed_keys, budgets, arms, n_members, label_definition) -> dict:
    """The unit must be exactly one of the registered units with the registered configuration. Returns the registered pool and
    evaluation-set digests. Call only after check_official (which verifies the protocol files read here)."""
    from safedrive_v4.frame_al import e10_prereg as P
    from safedrive_v4.n3_07a.sampler import COLD_START_MIN_POSITIVES, Rules
    v3 = json.loads((Path(lock_dir) / P.LOCK_V3).read_text(encoding="utf-8"))
    pr, sm = v3["protocol"], P.seed_manifest()
    bad = []
    if not (_is_int(eval_fold) and eval_fold in pr["units"]["folds"]):
        bad.append(f"fold {eval_fold!r}")
    if not (_is_int(seed) and seed in pr["units"]["seeds"]):
        bad.append(f"seed {seed!r}")
    if not bad:
        want = sm["units"][f"k{eval_fold}_s{seed}"]
        if not (isinstance(seed_keys, dict) and seed_keys == want and all(_is_int(v) for v in seed_keys.values())):
            bad.append("seed keys differ from the seed manifest")
    budgets, arms = list(budgets), list(arms)
    if not (all(_is_int(b) for b in budgets) and budgets == pr["budgets"]):
        bad.append(f"budgets {budgets}")
    if arms != list(ARMS) or set(arms) != set(pr["arms"]):
        bad.append(f"arms {arms} (registered: {list(ARMS)})")
    if not (_is_int(n_members) and n_members == pr["model"]["n_members"]):
        bad.append(f"ensemble size {n_members!r}")
    if label_definition != NEXAR_DEFINITION:
        bad.append(f"label definition {label_definition!r}")
    r, smp = Rules(), pr["sampling"]
    if (r.spacing_s, r.batch_cap, r.total_cap) != (smp["spacing_s"], smp["batch_cap"], smp["total_cap"]) \
            or COLD_START_MIN_POSITIVES != 10:
        bad.append("sampler constants in memory differ from the registered ones")
    if bad:
        raise E10NotRegistered("unit not registered for E10: " + "; ".join(bad))
    prov = v3["provenance"]
    pool = prov["pool_digest_per_fold"][str(eval_fold)]
    return {"pool_digest": pool["digest"], "n_candidates": pool["n_candidates"],
            "eval_set_sha256": prov["eval_set_sha256_per_fold"][str(eval_fold)]}


def _build_inputs(eval_fold: int):
    """The official inputs, always built here from the pinned dev caches (no training, no inference)."""
    from safedrive_v4.n3_07a.data import FrameStudy
    from safedrive_v4.n3_07a.evaluation import EvalSet
    study = FrameStudy()
    return study, pool_candidates(study, eval_fold, "S", check_features=True), EvalSet(study, eval_fold)


def official_inputs(eval_fold: int, registered: dict):
    study, prepared, es = _build_inputs(eval_fold)
    cs, _, checks = prepared
    if cs.digest() != registered["pool_digest"] or len(cs.table) != registered["n_candidates"]:
        raise E10NotRegistered("candidate pool differs from the registered pool digest")
    if checks.get("features_bit_identical") is not True:
        raise E10NotRegistered("pool features were not verified bit-identical to the E9 feature matrix")
    if es.sha != registered["eval_set_sha256"]:
        raise E10NotRegistered("evaluation set differs from the registered one")
    return study, prepared, es


def overlap(a: list, b: list) -> dict:
    A, B = set(a), set(b)
    return {"n_a": len(A), "n_b": len(B), "intersection": len(A & B), "jaccard": (len(A & B) / len(A | B)) if A | B else None}


def run_unit(study, eval_fold: int, seed: int, seed_keys: dict, budgets=(100, 200, 400, 800, 1600, 3200), arms=ARMS,
             mode: str = "READINESS", label_definition: str = NEXAR_DEFINITION, n_members: int = 5, prepared=None,
             authorization: str | None = None) -> dict:
    """seed_keys: {"seed_set": int, "selection": int, "model": int}. `study` and `prepared` must be None: the inputs are built
    and checked here. READINESS returns a check report only; OFFICIAL executes only with a valid `authorization` file."""
    if mode not in ("READINESS", "OFFICIAL"):
        raise ValueError(mode)
    if label_definition != NEXAR_DEFINITION and mode == "READINESS":
        raise S.MixedLabelSemantics("the simulation oracle provides Nexar labels only; frame-anticipation-v1 needs human labels (R-H)")
    from src.utils.config import resolve
    lock = check_official()
    auth = check_authorization(authorization, lock["lock_sha256"]) if mode == "OFFICIAL" else None
    if study is not None or prepared is not None:
        raise E10NotRegistered("the runner builds its own study and candidate pool: injected inputs are refused")
    registered = check_registration(resolve(E10_LOCK).parent, eval_fold, seed, seed_keys, budgets, arms, n_members,
                                    label_definition)
    study, prepared, es = official_inputs(eval_fold, registered)
    if mode == "READINESS":
        return _readiness_report(eval_fold, seed, lock, registered, prepared, es)
    return _execute_unit(study, eval_fold, seed, seed_keys, budgets, arms, mode, label_definition, n_members, prepared, es, lock,
                         auth)


def _readiness_report(eval_fold, seed, lock, registered, prepared, es) -> dict:
    """Digests and counts only: no model, no score, no selection, no prediction, no metric, no label statistic."""
    cs, _, checks = prepared
    return {"mode": "READINESS", "label": READINESS_LABEL, "ready": True, "executed": False, "eval_fold": eval_fold,
            "seed": seed, "lock_sha256": lock["lock_sha256"], "lock_status": lock["status"],
            "checks": {"code_lock_chain_integrity": True, "unit_registered": True, "pool_digest_registered": True,
                       "pool_features_bit_identical_to_e9": checks.get("features_bit_identical") is True,
                       "eval_set_digest_registered": True},
            "pool_digest": registered["pool_digest"], "n_candidates": len(cs.table),
            "eval_set_sha256": registered["eval_set_sha256"], "n_eval_windows": len(es.samples),
            "authorization": "not read: READINESS never executes"}


def run_synthetic(prepared, es, seed_keys: dict, budgets, arms=ARMS, eval_fold: int = 1, seed: int = 0,
                  n_members: int = 5) -> dict:
    """Software tests of the engine on SYNTHETIC inputs only (the boundary verifies this on the data itself)."""
    return _execute_unit(None, eval_fold, seed, seed_keys, budgets, arms, "SYNTHETIC", NEXAR_DEFINITION, n_members, prepared,
                         es, None, None)


def _require_synthetic(study, prepared, es, seed_keys, lock, auth) -> None:
    from safedrive_v4.frame_al import e10_prereg as P
    if study is not None or lock is not None or auth is not None or prepared is None or es is None:
        raise ExecutionRefused("synthetic execution takes only a prepared synthetic pool and evaluation set")
    cs, oracle, _ = prepared
    if getattr(cs, "kind", None) != "synthetic":
        raise ExecutionRefused("the candidate set is not marked synthetic")
    videos = set(map(str, cs.table.video_id)) | set(map(str, es.videos)) | set(map(str, es.video))
    frames = list(map(str, cs.table.frame_id)) + list(map(str, getattr(oracle, "_status", {})))
    if not videos or not all(v.startswith(SYNTHETIC_PREFIX) for v in videos) \
            or not all(f.startswith(SYNTHETIC_PREFIX) for f in frames):
        raise ExecutionRefused("non-synthetic video / frame ids: only synthetic data may be executed without authorization")
    registered = {v for u in P.seed_manifest()["units"].values() for v in u.values()}
    if registered & set((seed_keys or {}).values()):
        raise ExecutionRefused("registered E10 seed keys are never used outside an authorized official run")


def _require_permit(study, eval_fold, seed, seed_keys, budgets, arms, mode, label_definition, n_members, prepared, es, lock,
                    auth) -> None:
    """The boundary's own check: the mode label alone grants nothing."""
    if mode == "SYNTHETIC":
        _require_synthetic(study, prepared, es, seed_keys, lock, auth)
        return
    if mode != "OFFICIAL":
        raise ExecutionRefused(f"mode {mode!r} never executes")
    from src.utils.config import resolve
    current = check_official()
    if not lock or lock.get("lock_sha256") != current["lock_sha256"]:
        raise ExecutionRefused("official execution without the current verified code lock")
    if not auth or check_authorization(auth.get("path"), current["lock_sha256"])["sha256"] != auth.get("sha256"):
        raise E10NotAuthorized("official execution without a valid run authorization")
    reg = check_registration(resolve(E10_LOCK).parent, eval_fold, seed, seed_keys, budgets, arms, n_members, label_definition)
    if prepared is None or es is None or prepared[0].digest() != reg["pool_digest"] or es.sha != reg["eval_set_sha256"]:
        raise ExecutionRefused("official execution with inputs that are not the registered ones")


def _execute_unit(study, eval_fold, seed, seed_keys, budgets, arms, mode, label_definition, n_members, prepared, es,
                  lock, auth) -> dict:
    """EXECUTION BOUNDARY: all training, scoring, selection and evaluation happen below, only with a permit (_require_permit);
    the test suite additionally guards / replaces it so that no test can execute an official unit."""
    _require_permit(study, eval_fold, seed, seed_keys, budgets, arms, mode, label_definition, n_members, prepared, es, lock, auth)
    if set(arms) - set(ARMS):
        raise ValueError(f"unknown arm(s) {set(arms) - set(ARMS)}")
    from safedrive_v4.n3_07a.evaluation import evaluate
    t0 = time.perf_counter()
    cs, oracle, checks = prepared
    if set(es.videos) & set(cs.table.video_id):
        raise RuntimeError("evaluation video in the candidate pool")
    vid = dict(zip(cs.table.frame_id, cs.table.video_id))
    seed_res = select_batch(cs, decide(None, S.TrainingSet([])), budgets[0], 0, seed_keys["seed_set"], None, None, "uh")
    out = {"label": SYNTHETIC_LABEL if mode == "SYNTHETIC" else "OFFICIAL", "mode": mode, "study": "R-S (direction R simulation)",
           "eval_fold": eval_fold, "seed": seed, "seed_keys": seed_keys, "budgets": list(budgets), "arms": list(arms),
           "n_members": n_members,
           "label_definition": label_definition, "candidate_digest": cs.digest(), "n_candidates": len(cs.table),
           "eval_set_sha256": es.sha, "seed_set": seed_res.selected, "seed_set_sha256": _sha(seed_res.selected),
           "code_sha256": code_hashes(), "lock_sha256": lock["lock_sha256"] if lock else None,
           "authorization_sha256": auth["sha256"] if auth else None, "arms_results": {}}
    preds = {"y": es.y.astype(np.int8), "g": es.g.astype(str), "video": es.video.astype(str)}
    for arm in arms:
        orc = oracle.fork()
        lab = dict(orc.reveal(seed_res.selected, 0))
        selected = list(seed_res.selected)
        rounds, evals = [], []
        for r, b in enumerate(budgets):
            known = [(f, y) for f, y in lab.items() if y is not None]
            ts = S.TrainingSet([S.TrainingLabel(f, vid[f], y, "accepted", label_definition, "nexar_dev") for f, y in known])
            mv = S.train(ts, cs, seed=seed_keys["model"], n_members=n_members, order=[f for f, _ in known])
            pe = mv.predict_samples(es.X).mean(0)
            preds[f"{arm}|{b}"] = pe.astype(np.float32)
            evals.append({"budget": b, "n_labelled": len(selected), "n_train": len(known), "train_positives": ts.n_pos,
                          "revealed_unknown": sum(1 for v in lab.values() if v is None),
                          "videos_covered": len({vid[f] for f in selected}), "model_version": mv.version,
                          "model_sha256": mv.model_sha256, **evaluate(pe, es, mv.degenerate)})
            if r == len(budgets) - 1:
                break
            stg = decide(mv, ts)
            sc = S.score(mv, cs, stg, ts) if stg.name in (Stage.COLD_START, Stage.U_H) else None
            res = select_batch(cs, stg, budgets[r + 1] - len(selected), r + 1, seed_keys["selection"], selected, sc, arm,
                               frozenset(), mv)
            new = orc.reveal(res.selected, r + 1)
            lab.update(new)
            selected += res.selected
            rounds.append({"round": r + 1, "stage": stg.name, "selection_mode": res.selection_mode,
                           "ranking_basis": res.ranking_basis, "n_selected": len(res.selected), "exhausted": res.exhausted,
                           "shortfall": res.shortfall, "dangerous_selected": sum(1 for v in new.values() if v == 1),
                           "unknown_selected": sum(1 for v in new.values() if v is None),
                           "selected_ids": res.selected, "selected_sha256": _sha(res.selected), "model_version": mv.version})
        out["arms_results"][arm] = {"rounds": rounds, "evals": evals, "selected": selected, "reveal_log": orc.log,
                                    "provenance_sha256": _sha({"arm": arm, "rounds": [x["selected_sha256"] for x in rounds],
                                                               "models": [e["model_version"] for e in evals]})}
    if {"top_p", "uh"} <= set(arms):
        tp, uh = out["arms_results"]["top_p"]["rounds"], out["arms_results"]["uh"]["rounds"]
        out["overlap_top_p_uh"] = [{"round": a["round"], "stage_uh": b["stage"], "batch": overlap(a["selected_ids"], b["selected_ids"])}
                                   for a, b in zip(tp, uh)]
        out["overlap_top_p_uh_cumulative"] = overlap(out["arms_results"]["top_p"]["selected"], out["arms_results"]["uh"]["selected"])
    out["seconds"] = round(time.perf_counter() - t0, 1)
    out["_eval_predictions"] = preds              # not JSON: written by write_unit as r_unit_k{k}_s{s}_preds.npz (bootstrap input)
    return out


def summarise(units: list[dict]) -> dict:
    """Per arm x budget x fold: mAP, AP per horizon, dangerous frames, videos covered (descriptive; no decision unless OFFICIAL)."""
    rows = {}
    for u in units:
        for arm, r in u["arms_results"].items():
            for e in r["evals"]:
                rows.setdefault((arm, e["budget"], u["eval_fold"]), []).append(e)
    out = {}
    for (arm, b, k), es in sorted(rows.items()):
        f = lambda key: float(np.mean([e[key] for e in es if e.get(key) is not None])) if any(e.get(key) is not None for e in es) else None  # noqa: E731
        out.setdefault(arm, {}).setdefault(str(b), {})[str(k)] = {
            "n_units": len(es), "mAP": f("mAP"), "ap_h0.5": f("ap_h0.5"), "ap_h1.0": f("ap_h1.0"), "ap_h1.5": f("ap_h1.5"),
            "train_positives": f("train_positives"), "videos_covered": f("videos_covered")}
    labels = {u["label"] for u in units}
    return {"label": " / ".join(sorted(labels)), "decision": None if "OFFICIAL" not in labels else "see the E10 analysis plan",
            "table": out}


def check_output(res: dict, out_dir: str | Path, authorization: str | None = None) -> None:
    """Before anything is written: an OFFICIAL result is re-verified in full and goes only to OFFICIAL_OUT; nothing else may
    be written there."""
    from src.utils.config import resolve
    official, target = resolve(OFFICIAL_OUT).resolve(), Path(out_dir).resolve()
    if res.get("mode") != "OFFICIAL":
        if res.get("mode") != "SYNTHETIC" or "arms_results" not in res:
            raise E10NotRegistered("only executed unit results can be written (a READINESS report is not a unit result)")
        if target == official or official in target.parents:
            raise E10NotRegistered("only OFFICIAL E10 results may be written into the official E10 output directory")
        return
    lock = check_official()
    if res.get("authorization_sha256") != check_authorization(authorization, lock["lock_sha256"])["sha256"]:
        raise E10NotAuthorized("the OFFICIAL result was not produced under this run authorization: not written")
    reg = check_registration(resolve(E10_LOCK).parent, res.get("eval_fold"), res.get("seed"), res.get("seed_keys"),
                             res.get("budgets") or [], res.get("arms") or [], res.get("n_members"), res.get("label_definition"))
    if res.get("lock_sha256") != lock["lock_sha256"] or res.get("code_sha256") != code_hashes() \
            or res.get("candidate_digest") != reg["pool_digest"] or res.get("eval_set_sha256") != reg["eval_set_sha256"] \
            or set(res.get("arms_results") or {}) != set(ARMS):
        raise E10NotRegistered("the OFFICIAL result does not match the verified code lock / registration: not written")
    if target != official:
        raise E10NotRegistered(f"OFFICIAL results are written only into {OFFICIAL_OUT}/")


def write_unit(res: dict, out_dir: str | Path, authorization: str | None = None) -> Path:
    out_dir = Path(out_dir)
    if "e9_main" in str(out_dir.resolve()).replace("\\", "/"):
        raise SystemExit("refusing to write into the E9 artifact directory")
    check_output(res, out_dir, authorization)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"r_unit_k{res['eval_fold']}_s{res['seed']}"
    for existing in (out_dir / f"{stem}.json", out_dir / f"{stem}_preds.npz"):
        if existing.exists():
            raise FileExistsError(f"{existing.name} exists: unit artifacts are never overwritten (E10 amendment G2)")
    body = {k: v for k, v in res.items() if k != "_eval_predictions"}
    if "_eval_predictions" in res:
        import io
        buf = io.BytesIO()
        np.savez_compressed(buf, **res["_eval_predictions"])
        (out_dir / f"{stem}_preds.npz").write_bytes(buf.getvalue())
        body["eval_predictions_file"] = f"{stem}_preds.npz"
        body["eval_predictions_sha256"] = hashlib.sha256(buf.getvalue()).hexdigest()
    p = out_dir / f"{stem}.json"
    p.write_text(json.dumps(body, indent=1, default=float), encoding="utf-8")
    return p
