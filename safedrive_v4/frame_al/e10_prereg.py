"""E10 preregistration: build and verify the frozen protocol, seed manifest and data provenance (NO experiment is run).

    python -m safedrive_v4.frame_al.e10_prereg --build      # writes experiments/v4/e10_preregistration/ (refuses to overwrite)
    python -m safedrive_v4.frame_al.e10_prereg --verify     # recomputes every hash / seed and checks the lock

The lock is created with status FROZEN_PENDING_APPROVAL; r_runner refuses OFFICIAL runs unless status == READY_TO_RUN and the
code hashes match (approval + code-lock step, not taken here).

Seeds: derived (not chosen) from SHA-256("SafeDrive-E10|<role>|k<k>|s<s>") -> int in [1e6, 2^31), so they are independent of any
result; collisions with E9, PRE-E10, readiness and test keys are checked and refused.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

OUT = "experiments/v4/e10_preregistration"
FOLDS = (1, 2, 3, 4)
SEEDS = tuple(range(10))
BUDGETS = (100, 200, 400, 800, 1600, 3200)
ARMS = ("random", "top_p", "uh")
ROLES = ("seed_set", "selection", "model")
OVERLAP_THRESHOLD = 0.90
DOC = "docs/SAFEDRIVE_V4_E10_PREREGISTRATION.md"
STATUS_FROZEN = "FROZEN_PENDING_APPROVAL"
STATUS_READY = "READY_TO_RUN"


def _sha(x) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()


def _file_sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _resolve(p) -> Path:
    from src.utils.config import resolve
    return resolve(str(p))


def derive_seed(role: str, k: int, s: int) -> int:
    h = int(hashlib.sha256(f"SafeDrive-E10|{role}|k{k}|s{s}".encode()).hexdigest()[:8], 16)
    return 1_000_000 + h % (2 ** 31 - 1_000_000)


def other_study_keys() -> set:
    """Seed values already used by E9 (all roles), PRE-E10, the milestone-4 readiness configuration and the tests."""
    used = set()
    for k in range(5):
        for s in range(10):
            used |= {11000 + 100 * k + s, 12000 + 100 * k + s, 13000 + s, 95000 + 100 * k + s, 96000 + 100 * k + s, 97000 + s}
    used |= {91001, 92001, 93001, 10001, 10002, 10003, 10004, 10005, 20261130, 5000, 5001, 5002, 5003, 5004, 13, 0, 1}
    return used


def seed_manifest() -> dict:
    units = {f"k{k}_s{s}": {r: derive_seed(r, k, s) for r in ROLES} for k in FOLDS for s in SEEDS}
    vals = [v for u in units.values() for v in u.values()]
    if len(vals) != len(set(vals)):
        raise ValueError("E10 seed collision inside the manifest")
    clash = set(vals) & other_study_keys()
    if clash:
        raise ValueError(f"E10 seeds collide with other studies: {sorted(clash)[:5]}")
    body = {"rule": "1e6 + int(sha256('SafeDrive-E10|<role>|k<k>|s<s>')[:8], 16) mod (2^31 - 1e6)", "folds": list(FOLDS),
            "seeds": list(SEEDS), "roles": list(ROLES), "units": units,
            "disjoint_from": "E9 (11000/12000/13000 keys, stage-0 10001-10005, bootstrap 20261130, eval 5000+k), PRE-E10 "
                             "(95000/96000/97000 keys), readiness and test keys (91001/92001/93001)"}
    body["manifest_sha256"] = _sha(body)
    return body


def protocol() -> dict:
    return {
        "id": "E10", "title": "U-H vs Top-p_mean vs Random: frame selection at equal annotation budget (simulation R-S)",
        "type": "confirmatory simulation with Nexar dev labels; NOT a real-world driving or annotation-cost claim",
        "prior_exploratory_evidence": "PRE-E10 diagnostic (docs/SAFEDRIVE_V4_PRE_E10_UH_TOPP_DIAGNOSTIC.md): very high overlap "
                                      "between U-H and Top-p_mean; exploratory only, neither confirms nor refutes any hypothesis",
        "arms": {"random": "I1 on every round (locked FrameSampler)",
                 "top_p": "I2 path ranked by p_mean on every round with a non-degenerate model (control for direction R; NOT an E9 arm)",
                 "uh": "I2 as in E9: p_mean while < 10 accepted positives in the training set (cold start), U-H afterwards"},
        "stages": "frame_al.stage: SEED (random seed set) / FALLBACK (single-class model -> random) / COLD_START / U_H",
        "data": {"pool": "frame_al.dev_pool.pool_candidates(study, k, 'S') = locked FrameStudy.candidate_pool track S",
                 "eval": "n3_07a.evaluation.EvalSet(study, k): v3-protocol windows of fold k, horizons 0.5 / 1.0 / 1.5 s",
                 "folds": list(FOLDS), "fold_0": "not used (E9 stage 0)", "split": "video-level (v3 folds, rng 13)",
                 "held_out": "never loaded (FrameStudy HeldOutAccess)", "labels": "nexar-interval-v1 via the oracle only; "
                 "frame-anticipation-v1 is refused; unknown never becomes negative"},
        "model": {"class": "n3_07a.model.FrameEnsemble", "n_members": 5, "params": "v3 LightGBM (make_model('lgbm'))",
                  "training_order": "label-reveal order", "seed": "seed manifest role 'model'"},
        "sampling": {"keyframes": "2 Hz, t >= 1 s, 1 s window ending at the keyframe", "spacing_s": 1.0, "batch_cap": 4,
                     "total_cap": 8, "seed_set": BUDGETS[0], "tie_break": "blake2b(selection seed, round, frame_id)"},
        "budgets": list(BUDGETS), "budgets_fixed": True,
        "exhaustion": "a shortfall is recorded, never relaxed; the analysis drops that budget point and all later points for ALL "
                      "arms of the unit (as E9 amendment A5); counts reported",
        "units": {"definition": "(eval fold k, seed s)", "n": len(FOLDS) * len(SEEDS), "folds": list(FOLDS), "seeds": list(SEEDS)},
        "metrics": {
            "primary": "AUC-mAP: trapezoid over log2(budget) of mAP (mean of AP at the three horizons, nexar_map), normalised by "
                       "the log2 range",
            "secondary": ["final mAP (budget 3200)", "AP per horizon 0.5 / 1.0 / 1.5 s (AUC and final)",
                          "dangerous frames selected (oracle positives revealed) per budget",
                          "video coverage (distinct videos in the labelled set) per budget",
                          "overlap Top-p vs U-H (see overlap_rule)"]},
        "comparisons": {"primary_family": {"P1": "uh - top_p (AUC-mAP)", "P2": "uh - random (AUC-mAP)"},
                        "secondary_family": {"S1": "top_p - random (AUC-mAP)", "S2..": "the three pairs on final mAP"}},
        "statistics": {
            "unit": "(fold, seed) paired across arms; frames and videos are never independent observations",
            "estimand": "mean over folds of the within-fold mean paired difference (conditional on the dataset)",
            "ci": "two-level bootstrap within fold: resample seeds, then evaluation videos (one multiplicity vector per fold, "
                  "shared by all arms and seeds); folds fixed strata; 10,000 replicates; seed 20261201; percentile 95 %",
            "p": "2 * min(P*(d <= 0), P*(d >= 0))",
            "multiplicity": "Holm within the primary family {P1, P2}; separate Holm within the secondary family",
            "decision": {"supported": "Holm p < 0.05 and CI lower bound > 0", "harm": "CI upper bound < 0",
                         "no_evidence": "otherwise (never read as equivalence)"},
            "sensitivity": ["per fold (within-fold CI)", "leave-one-fold-out", "seed-only bootstrap 10,000 replicates",
                            "Wilcoxon on 40 pairs (dependence noted; secondary)"],
            "power": "not claimed. PRE-E10 (exploratory, 12 units, budget 800) gave SD 0.0147 of the paired final-mAP difference "
                     "Top-p - U-H; under an (optimistic) independence assumption ~69 units would be needed for 80 % power at 0.005. "
                     "E10 has 40 dependent units: P2 is expected to be adequately powered (E9 effect U-H - random +0.047), P1 "
                     "is likely underpowered for small differences; hence the overlap rule"},
        "overlap_rule": {
            "metric_per_unit": "cumulative Jaccard J_u = |S_top_p ∩ S_uh| / |S_top_p ∪ S_uh| of the two arms' labelled sets at "
                               "the largest budget reached by both arms in unit u (3200 unless exhausted)",
            "aggregation": "J = median over the 40 units of J_u (primary); also reported: mean over folds of the within-fold "
                           "mean J_u, per fold, per seed, per budget (cumulative) and per round (batch Jaccard)",
            "threshold": OVERLAP_THRESHOLD,
            "if_J_above_threshold": "P1 is reported as NOT IDENTIFIABLE in this configuration: no equivalence claim, no claim that "
                                    "U-H has no value; its CI / p are still reported descriptively; mAP is never used to justify "
                                    "a post-hoc protocol change",
            "if_J_at_or_below": "P1 is decided by the statistics.decision rule",
            "applies_to": "P1 (uh vs top_p) only; P2 / S1 are decided as usual (overlap reported)",
            "evaluated": "after all 40 units, before reading any P1 effect"},
        "excluded": "unique-frame (disagreement) experiment, U-SD / U-MI: future studies E11 / E12, not part of E10",
        "forking_paths": "E10 was designed after the PRE-E10 diagnostic on the same dev data; new derived seeds; PRE-E10 mAP "
                         "differences were not used to choose seeds, budgets, arms or the hypothesis direction",
        "outputs": "experiments/v4/e10_main/r_unit_k{k}_s{s}.json (r_runner format) + analysis.json; never written into e9_main",
        "gates_before_run": ["owner approval of this preregistration", "E10 analysis code implemented, tested on synthetic / "
                             "readiness data, hash recorded in a new lock version with status READY_TO_RUN",
                             "regression + V3 / N3-07A / E9 hash checks pass"],
    }


def provenance(pool_digests: dict | None = None) -> dict:
    from safedrive_v4.frame_al import r_runner
    from safedrive_v4.n3_07a import manifest as M
    from src.realworld import provenance as P
    e9 = json.loads(_resolve("experiments/v4/e9_main/run_manifest.json").read_text(encoding="utf-8"))
    eval_sha = {}
    for k in FOLDS:
        u = json.loads(_resolve(f"experiments/v4/e9_main/unit_k{k}_s0.json").read_text(encoding="utf-8"))
        eval_sha[str(k)] = u["eval_set_sha256"]
    return {"splits_full_sha256": _file_sha(_resolve("data/processed/splits_full.json")),
            "frozen_v3_hashes_sha256": _file_sha(_resolve("configs/frozen_v3_hashes.json")),
            "v3_eligible": {m: P.check(P.compute(f"models/{m}"))["eligible"] for m in ("safedrive_v3", "safedrive_v3_stabilized")},
            "v3_feature_config_sha256": P.compute("models/safedrive_v3")["feature_config_sha256"],
            "n3_07a_code_sha256": M.code_hashes(), "n3_07a_code_equals_e9_manifest": M.code_hashes() == e9["code_sha256"],
            "e9_manifest_sha256": _file_sha(_resolve("experiments/v4/e9_main/run_manifest.json")),
            "e9_lock_sha256": e9["lock_sha256"], "frame_al_code_sha256": r_runner.code_hashes(),
            "pre_e10_summary_sha256": _file_sha(_resolve("experiments/v4/pre_e10_diagnostic/summary.json")),
            "eval_set_sha256_per_fold": eval_sha, "pool_digest_per_fold": pool_digests,
            "heldout_registry_sha256": _registry_sha()}


def _registry_sha():
    p = _resolve("data/processed/n3_07a/heldout_video_sha256.json")
    return json.loads(p.read_text(encoding="utf-8"))["registry_sha256"] if p.exists() else None


def pool_digests() -> dict:
    """Digest + size + per-video capacity of each fold's E10 pool (features checked bit-identical to E9)."""
    from safedrive_v4.frame_al.dev_pool import pool_candidates
    from safedrive_v4.n3_07a.data import FrameStudy
    st = FrameStudy()
    out = {}
    for k in FOLDS:
        cs, _, chk = pool_candidates(st, k, "S", check_features=True)
        n_vid = cs.table.video_id.nunique()
        out[str(k)] = {"digest": cs.digest(), "n_candidates": len(cs.table), "n_videos": int(n_vid),
                       "max_selectable_total_cap": int(n_vid * 8), "max_budget_feasible_by_caps": int(n_vid * 8) >= BUDGETS[-1],
                       "features_bit_identical_to_e9": chk["features_bit_identical"]}
    return out


def lock_body(status: str, pools: dict) -> dict:
    return {"id": "E10", "status": status, "created": datetime.now().isoformat(timespec="seconds"),
            "protocol": protocol(), "protocol_sha256": _sha(protocol()), "seed_manifest_sha256": seed_manifest()["manifest_sha256"],
            "preregistration_doc_sha256": _file_sha(_resolve(DOC)),
            "provenance": provenance(pools)}


def seal(body: dict) -> dict:
    return {**body, "lock_sha256": _sha({k: v for k, v in body.items() if k != "lock_sha256"})}


def build(out: str = OUT, overwrite: bool = False) -> dict:
    d = _resolve(out)
    if (d / "e10_protocol_lock.json").exists() and not overwrite:
        raise FileExistsError("E10 lock exists; a frozen preregistration is never overwritten")
    d.mkdir(parents=True, exist_ok=True)
    pools = pool_digests()
    lock = seal(lock_body(STATUS_FROZEN, pools))
    sm = seed_manifest()
    (d / "seed_manifest.json").write_text(json.dumps(sm, indent=1), encoding="utf-8")
    (d / "protocol.json").write_text(json.dumps(protocol(), indent=1, ensure_ascii=False), encoding="utf-8")
    (d / "provenance.json").write_text(json.dumps(lock["provenance"], indent=1), encoding="utf-8")
    (d / "e10_protocol_lock.json").write_text(json.dumps(lock, indent=1, ensure_ascii=False), encoding="utf-8")
    return lock


def verify(out: str = OUT) -> dict:
    d = _resolve(out)
    lock = json.loads((d / "e10_protocol_lock.json").read_text(encoding="utf-8"))
    sm = json.loads((d / "seed_manifest.json").read_text(encoding="utf-8"))
    chk = {"lock_sha256_ok": _sha({k: v for k, v in lock.items() if k != "lock_sha256"}) == lock["lock_sha256"],
           "protocol_sha256_ok": _sha(lock["protocol"]) == lock["protocol_sha256"],
           "protocol_file_matches_lock": json.loads((d / "protocol.json").read_text(encoding="utf-8")) == lock["protocol"],
           "protocol_matches_code": lock["protocol"] == protocol(),
           "seed_manifest_regenerates": sm == seed_manifest(), "seed_manifest_sha_in_lock": sm["manifest_sha256"] == lock["seed_manifest_sha256"],
           "doc_sha256_ok": _file_sha(_resolve(DOC)) == lock["preregistration_doc_sha256"],
           "status": lock["status"]}
    cur = provenance(lock["provenance"]["pool_digest_per_fold"])
    keys = ("splits_full_sha256", "frozen_v3_hashes_sha256", "v3_eligible", "v3_feature_config_sha256", "n3_07a_code_sha256",
            "e9_manifest_sha256", "e9_lock_sha256", "eval_set_sha256_per_fold", "heldout_registry_sha256", "pre_e10_summary_sha256")
    chk["provenance_unchanged"] = {k: cur[k] == lock["provenance"][k] for k in keys}
    chk["frame_al_code_changed_since_freeze"] = sorted(k for k in set(cur["frame_al_code_sha256"]) | set(lock["provenance"]["frame_al_code_sha256"])
                                                       if cur["frame_al_code_sha256"].get(k) != lock["provenance"]["frame_al_code_sha256"].get(k))
    chk["ok"] = all(v for k, v in chk.items() if k.endswith("_ok") or k.endswith("matches_lock") or k == "protocol_matches_code"
                    or k.startswith("seed_manifest")) and all(chk["provenance_unchanged"].values())
    return chk


# ====================================================================== amendment 1 (lock v2), code lock (lock v3), preflight
LOCK_V1 = "e10_protocol_lock.json"
LOCK_V2 = "e10_protocol_lock_v2.json"           # amended protocol (G1 / G2), status FROZEN_AMENDED_PENDING_CODE_LOCK
LOCK_V3 = "e10_protocol_lock_v3.json"           # amended protocol (amendment 2: minimum valid units), FROZEN_AMENDED_PENDING_CODE_LOCK
LOCK_V4 = "e10_protocol_lock_v4.json"           # first code lock; SUPERSEDED by v5 (never modified, no longer runnable)
LOCK_V5 = "e10_protocol_lock_v5.json"           # second code lock; SUPERSEDED by v6 (never modified, no longer runnable)
LOCK_V6 = "e10_protocol_lock_v6.json"           # third code lock; SUPERSEDED by v7 (never modified, no longer runnable)
LOCK_V7 = "e10_protocol_lock_v7.json"           # current code lock; READY_TO_RUN only when every check passed and no gap is open
LOCK_CODE = LOCK_V7
AMENDMENT_DOC = "docs/SAFEDRIVE_V4_E10_AMENDMENT_1.md"
AMENDMENT_2_DOC = "docs/SAFEDRIVE_V4_E10_AMENDMENT_2.md"
STATUS_AMENDED = "FROZEN_AMENDED_PENDING_CODE_LOCK"
G1_DESCRIPTION = {"id": "G1", "what": "NA mAP when a training set has a single class (degenerate model)",
                  "needs": "registered NA rule (resolved by amendment 1 = lock v2)"}


def amendment_1() -> dict:
    return {
        "id": "E10-A1", "approved": "2026-11-30, by the project owner, before any E10 run",
        "G1_na_rule": {
            "status_name": "NA_COMMON_SEED",
            "condition": "the common 100-frame seed set contains no dangerous frame, so no arm can train: at the seed budget every arm "
                         "has a degenerate (single-class) model, NA mAP and 0 training positives, and the NA pattern (set of NA "
                         "budgets) is identical in all three arms",
            "consequence": "the unit stays in the registered 40-unit list, is reported (fold, seed, reason, NA budgets) and is "
                           "excluded synchronously for all three arms from the inferential mAP / AUC comparisons; bootstrap and "
                           "paired tests use only the valid units (complete in all three arms)",
            "never": ["replace or re-draw a seed", "re-run with a new seed", "treat NA as 0", "truncate budgets to compute AUC",
                      "exclude a single arm"],
            "secondary_statistics": "statistics still defined for the unit (overlap, dangerous frames, video coverage, per-budget "
                                    "values that exist) keep the unit; every statistic reports its denominator",
            "other_na": "NA in one arm only, NA not identical across arms, NA not starting at the seed budget, or any non-degenerate "
                        "NA reason -> protocol error (analysis stops), the G1 rule is not applied",
            "fold_without_valid_unit": "the analysis stops (the registered estimand, a mean over folds, is undefined); no minimum "
                                       "number of valid units is registered (any such threshold needs a separate approval)",
            "reporting": "number of valid units, number of NA units, list of fold / seed and cause"},
        "G2_prediction_artifacts": {
            "artifact": "experiments/v4/e10_main/r_unit_k{k}_s{s}_preds.npz, one per unit, mandatory for the video bootstrap",
            "content": "y, g, video of the fold's evaluation windows + one array per '<arm>|<budget>' for the registered arms and "
                       "budgets (exactly these keys)",
            "integrity": "sha256 recorded in r_unit_k{k}_s{s}.json (eval_predictions_sha256) and verified before analysis; file "
                         "name and keys bind it to fold, seed, arm and budget",
            "never_overwritten": "r_runner.write_unit refuses to overwrite an existing unit JSON or prediction file",
            "estimand": "unchanged: no metric, estimand or decision rule is modified"},
        "unchanged": "arms, units (40), seeds (seed manifest), budgets, metrics, comparisons, bootstrap, Holm, overlap rule, data"}


def protocol_v2() -> dict:
    import copy
    pr = copy.deepcopy(protocol())
    pr["version"] = 2
    pr["amendments"] = [amendment_1()]
    pr["na_rule"] = amendment_1()["G1_na_rule"]
    pr["prediction_artifacts"] = amendment_1()["G2_prediction_artifacts"]
    pr["outputs"] = ("experiments/v4/e10_main/r_unit_k{k}_s{s}.json + r_unit_k{k}_s{s}_preds.npz (r_runner format, never "
                     "overwritten) + analysis.json; never written into e9_main")
    return pr


def _verify_seal(lock: dict) -> bool:
    return _sha({k: v for k, v in lock.items() if k != "lock_sha256"}) == lock.get("lock_sha256")


def build_amendment(out: str = OUT) -> dict:
    """Lock v2: protocol v2 (v1 + amendment 1), referencing lock v1 by sha; v1 files are never touched. Not READY."""
    d = _resolve(out)
    v1p = d / LOCK_V1
    v1 = json.loads(v1p.read_text(encoding="utf-8"))
    if not _verify_seal(v1) or verify(out)["ok"] is not True:
        raise ValueError("lock v1 does not verify")
    if (d / LOCK_V2).exists():
        raise FileExistsError("lock v2 exists; locks are never overwritten")
    pr2 = protocol_v2()
    prov2 = provenance(v1["provenance"]["pool_digest_per_fold"])
    body = {"id": "E10", "version": 2, "status": STATUS_AMENDED, "created": datetime.now().isoformat(timespec="seconds"),
            "previous_lock_file": LOCK_V1, "previous_lock_sha256": v1["lock_sha256"], "previous_lock_file_sha256": _file_sha(v1p),
            "previous_protocol_sha256": v1["protocol_sha256"],
            "protocol": pr2, "protocol_sha256": _sha(pr2), "amendment_sha256": _sha(amendment_1()),
            "seed_manifest_sha256": v1["seed_manifest_sha256"],
            "preregistration_doc_sha256": v1["preregistration_doc_sha256"],
            "amendment_doc_sha256": _file_sha(_resolve(AMENDMENT_DOC)), "provenance": prov2}
    lock = seal(body)
    (d / "protocol_v2.json").write_text(json.dumps(pr2, indent=1, ensure_ascii=False), encoding="utf-8")
    (d / "provenance_v2.json").write_text(json.dumps(prov2, indent=1), encoding="utf-8")
    (d / LOCK_V2).write_text(json.dumps(lock, indent=1, ensure_ascii=False), encoding="utf-8")
    return lock


def verify_amendment(out: str = OUT) -> dict:
    d = _resolve(out)
    p = d / LOCK_V2
    if not p.exists():
        return {"present": False, "ok": False}
    lock = json.loads(p.read_text(encoding="utf-8"))
    v1 = json.loads((d / LOCK_V1).read_text(encoding="utf-8"))
    res = {"present": True, "status": lock["status"], "lock_sha256_ok": _verify_seal(lock),
           "v1_file_unchanged": _file_sha(d / LOCK_V1) == lock["previous_lock_file_sha256"],
           "v1_lock_sha_matches": v1["lock_sha256"] == lock["previous_lock_sha256"],
           "previous_protocol_matches_v1": lock["previous_protocol_sha256"] == v1["protocol_sha256"],
           "protocol_sha256_ok": _sha(lock["protocol"]) == lock["protocol_sha256"],
           "protocol_matches_code": lock["protocol"] == protocol_v2(),
           "protocol_file_matches_lock": json.loads((d / "protocol_v2.json").read_text(encoding="utf-8")) == lock["protocol"],
           "provenance_file_matches_lock": json.loads((d / "provenance_v2.json").read_text(encoding="utf-8")) == lock["provenance"],
           "amendment_sha256_ok": _sha(amendment_1()) == lock["amendment_sha256"],
           "amendment_doc_sha256_ok": _file_sha(_resolve(AMENDMENT_DOC)) == lock["amendment_doc_sha256"],
           "seed_manifest_sha_matches": lock["seed_manifest_sha256"] == seed_manifest()["manifest_sha256"],
           "v1_verify_ok": verify(out)["ok"], "not_ready": lock["status"] != STATUS_READY}
    res["ok"] = all(v for k, v in res.items() if k not in ("present", "status"))
    return res


def amendment_2() -> dict:
    return {
        "id": "E10-A2", "approved": "2026-11-30, by the project owner, before any E10 run",
        "minimum_valid_units": {
            "per_fold": "at least 8 of the 10 registered units of EVERY fold are valid (not NA_COMMON_SEED)",
            "total": "at least 32 of the 40 registered units are valid",
            "both_required": True, "min_per_fold": 8, "min_total": 32,
            "when": "checked after the G1 NA classification and BEFORE any bootstrap or hypothesis test",
            "if_not_met": "the analysis stops with code INSUFFICIENT_VALID_UNITS; the failing folds, their valid and NA counts and "
                          "the NA list are reported; a descriptive report (overlap, per-budget statistics) with explicit "
                          "denominators is still saved",
            "never": ["replace or re-draw a seed", "add units", "re-run a fold", "exclude units beyond G1", "change the estimand",
                      "interpret INSUFFICIENT_VALID_UNITS as evidence against (or for) any hypothesis"]},
        "unchanged": "everything else of protocol v2 (arms, units, seeds, budgets, metrics, comparisons, bootstrap, Holm, "
                     "overlap rule, G1, G2, data)"}


def protocol_v3() -> dict:
    import copy
    pr = copy.deepcopy(protocol_v2())
    pr["version"] = 3
    pr["amendments"] = pr["amendments"] + [amendment_2()]
    pr["minimum_valid_units"] = amendment_2()["minimum_valid_units"]
    return pr


def build_amendment_2(out: str = OUT) -> dict:
    """Lock v3: protocol v3 (v2 + amendment 2), referencing lock v2 (which references v1); older files never touched. Not READY."""
    d = _resolve(out)
    if not verify_amendment(out)["ok"]:
        raise ValueError("lock v2 does not verify")
    if (d / LOCK_V3).exists():
        raise FileExistsError("lock v3 exists; locks are never overwritten")
    v2p = d / LOCK_V2
    v2 = json.loads(v2p.read_text(encoding="utf-8"))
    v1 = json.loads((d / LOCK_V1).read_text(encoding="utf-8"))
    pr3 = protocol_v3()
    prov3 = provenance(v1["provenance"]["pool_digest_per_fold"])
    body = {"id": "E10", "version": 3, "status": STATUS_AMENDED, "created": datetime.now().isoformat(timespec="seconds"),
            "previous_lock_file": LOCK_V2, "previous_lock_sha256": v2["lock_sha256"], "previous_lock_file_sha256": _file_sha(v2p),
            "previous_protocol_sha256": v2["protocol_sha256"],
            "chain": {"v1_lock_sha256": v1["lock_sha256"], "v1_protocol_sha256": v1["protocol_sha256"],
                      "v2_lock_sha256": v2["lock_sha256"], "v2_protocol_sha256": v2["protocol_sha256"]},
            "protocol": pr3, "protocol_sha256": _sha(pr3), "amendment_sha256": _sha(amendment_2()),
            "seed_manifest_sha256": v2["seed_manifest_sha256"],
            "preregistration_doc_sha256": v1["preregistration_doc_sha256"], "amendment_1_doc_sha256": v2["amendment_doc_sha256"],
            "amendment_2_doc_sha256": _file_sha(_resolve(AMENDMENT_2_DOC)), "provenance": prov3}
    lock = seal(body)
    (d / "protocol_v3.json").write_text(json.dumps(pr3, indent=1, ensure_ascii=False), encoding="utf-8")
    (d / "provenance_v3.json").write_text(json.dumps(prov3, indent=1), encoding="utf-8")
    (d / LOCK_V3).write_text(json.dumps(lock, indent=1, ensure_ascii=False), encoding="utf-8")
    return lock


def verify_amendment_2(out: str = OUT) -> dict:
    d = _resolve(out)
    p = d / LOCK_V3
    if not p.exists():
        return {"present": False, "ok": False}
    lock = json.loads(p.read_text(encoding="utf-8"))
    v2 = json.loads((d / LOCK_V2).read_text(encoding="utf-8"))
    res = {"present": True, "status": lock["status"], "lock_sha256_ok": _verify_seal(lock),
           "v2_file_unchanged": _file_sha(d / LOCK_V2) == lock["previous_lock_file_sha256"],
           "v2_lock_sha_matches": v2["lock_sha256"] == lock["previous_lock_sha256"],
           "previous_protocol_matches_v2": lock["previous_protocol_sha256"] == v2["protocol_sha256"],
           "v2_chain_ok": verify_amendment(out)["ok"],
           "protocol_sha256_ok": _sha(lock["protocol"]) == lock["protocol_sha256"],
           "protocol_matches_code": lock["protocol"] == protocol_v3(),
           "protocol_file_matches_lock": json.loads((d / "protocol_v3.json").read_text(encoding="utf-8")) == lock["protocol"],
           "provenance_file_matches_lock": json.loads((d / "provenance_v3.json").read_text(encoding="utf-8")) == lock["provenance"],
           "amendment_sha256_ok": _sha(amendment_2()) == lock["amendment_sha256"],
           "amendment_2_doc_sha256_ok": _file_sha(_resolve(AMENDMENT_2_DOC)) == lock["amendment_2_doc_sha256"],
           "seed_manifest_sha_matches": lock["seed_manifest_sha256"] == seed_manifest()["manifest_sha256"],
           "not_ready": lock["status"] != STATUS_READY}
    res["ok"] = all(v for k, v in res.items() if k not in ("present", "status"))
    return res


MIN_VALID_DESCRIPTION = {"id": "G3", "what": "minimum number of valid units", "needs": "registered rule (amendment 2 = lock v3)"}


def open_protocol_gaps(out: str = OUT) -> list:
    """G1 is resolved by amendment 1 (lock v2); the minimum valid-unit rule by amendment 2 (lock v3)."""
    gaps = []
    if not verify_amendment(out).get("ok"):
        gaps.append(G1_DESCRIPTION)
    if not verify_amendment_2(out).get("ok"):
        gaps.append(MIN_VALID_DESCRIPTION)
    return gaps


# ====================================================================== code-lock dependency closure (approved hardening)
# Entry points of the official E10 path: the 40-unit orchestrator, r_runner.run_unit / write_unit (-> this module for the
# gate) and e10_analysis.
ENTRY_POINTS = ("safedrive_v4/frame_al/e10_orchestrator.py", "safedrive_v4/frame_al/r_runner.py",
                "safedrive_v4/frame_al/e10_analysis.py")
LOCKED_PACKAGES = ("safedrive_v4/frame_al/", "safedrive_v4/n3_07a/")      # every *.py of these two is in the lock

# Repository sources outside the two packages that are loaded on the official path: path -> (category, reason).
DEP_SOURCES = {
    "safedrive_v4/__init__.py": ("package-init", "parent package of the locked packages"),
    "src/__init__.py": ("package-init", "executed on import"),
    "src/data/__init__.py": ("package-init", "executed on import"),
    "src/data/dataset_loader.py": ("data", "FrameStudy: video records / dev list"),
    "src/data/annotation_parser.py": ("labels", "parses the annotation CSV (oracle and evaluation labels)"),
    "src/preprocessing/__init__.py": ("package-init", "executed on import"),
    "src/preprocessing/feature_cache.py": ("data", "loads the per-video feature caches"),
    "src/features/__init__.py": ("package-init", "executed on import"),
    "src/features/window_features.py": ("features", "model inputs: window feature matrices (pool and evaluation)"),
    "src/features/motion_features.py": ("features", "motion channel list used by window_features"),
    "src/features/frame_diff.py": ("features", "frame-difference channel list used by window_features"),
    "src/features/ego_motion.py": ("features", "ego layout used by window / relational features"),
    "src/features/relational.py": ("features", "derives the rel_none channels from cached tracks"),
    "src/features/optical_flow.py": ("features-import", "flow feature names, part of MOTION_FEATURES"),
    "src/detection/__init__.py": ("package-init", "executed on import"),
    "src/detection/detector.py": ("features-import", "vehicle classes imported by motion_features (no detector is run)"),
    "src/prediction/__init__.py": ("package-init", "executed on import"),
    "src/prediction/windows.py": ("evaluation", "window indexing and the evaluation window sampler"),
    "src/prediction/light_models.py": ("model", "make_model('lgbm') and GBM_PARAMS: model creation"),
    "src/evaluation/__init__.py": ("package-init", "executed on import"),
    "src/evaluation/metrics.py": ("evaluation", "nexar_map: the primary metric"),
    "src/uncertainty/__init__.py": ("package-init", "executed on import"),
    "src/uncertainty/calibration.py": ("evaluation-import", "imported at module level by evaluation.metrics"),
    "src/utils/__init__.py": ("package-init", "executed on import"),
    "src/utils/config.py": ("config", "load_config / resolve: which config and files are read"),
    "src/realworld/__init__.py": ("package-init", "executed on import"),
    "src/realworld/provenance.py": ("integrity-gate", "V3 eligibility / feature-configuration check"),
}
# Reached by the static import graph but NOT executed on the official E10 path (each with the reason).
_EXTRACTION = ("only reachable through candidates.default_extractor (feature extraction from a user video); E10 reads the dev "
               "feature caches, whose bytes are hashed in the lock")
EXCLUDED_SOURCES = {
    "src/features/extractor.py": _EXTRACTION, "src/features/visual_features.py": _EXTRACTION,
    "src/preprocessing/frame_extractor.py": _EXTRACTION, "src/preprocessing/frame_sampler.py": _EXTRACTION,
    "src/preprocessing/video_reader.py": _EXTRACTION, "src/tracking/__init__.py": _EXTRACTION,
    "src/tracking/tracker.py": _EXTRACTION, "src/utils/device.py": _EXTRACTION, "src/utils/logging_utils.py": _EXTRACTION,
    "src/uncertainty/mc_dropout.py": "only imported inside light_models.summarize_probs, which no E10 module calls",
    "safedrive_v4/config.py": "only imported inside n3_07a.manifest._resolve and n3_07a.decoded; neither is called on the E10 "
                              "path (decoded proxies belong to E9 strategies)",
}
# Data / configuration files read on the official path: path -> (category, reason). Missing file -> BLOCKED.
ARTIFACT_FILES = {
    "configs/default.yaml": ("config", "data paths and evaluation window settings"),
    "configs/frozen_v3_hashes.json": ("integrity-gate", "frozen V3 reference"),
    "data/annotations/nexar_train.csv": ("labels", "oracle / evaluation labels (hashed as raw bytes)"),
    "data/processed/splits_full.json": ("split", "dev / held-out video ids"),
    "data/processed/n3_07a/heldout_video_sha256.json": ("integrity-gate", "held-out content registry"),
    "models/yolov8n.pt": ("integrity-gate", "bytes hashed by the V3 feature-configuration check (not run)"),
    "experiments/v4/e10_preregistration/seed_manifest.json": ("registration", "registered seed keys"),
    "experiments/v4/e10_preregistration/dev_video_inventory.json": ("inventory", "the registered dev raw videos FrameStudy requires: path, name, size, content sha256"),
}
ARTIFACT_TREES = {"models/safedrive_v3": ("schema / integrity-gate", "bundle.json = feature schema; tree = V3 eligibility"),
                  "models/safedrive_v3_stabilized": ("integrity-gate", "V3 eligibility re-checked by verify(), which "
                                                     "check_official reaches through the protocol lock chain")}
# plus every dev feature cache (dev_cache_files): neither candidate_digest (pool rows only) nor eval_set_sha256 (ids / times /
# labels only) covers the evaluation features, so the cache bytes themselves are hashed.
LOCKED_DISTS = {
    "numpy": "all array computation and random generators", "scipy": "rankdata in the sampler; Wilcoxon in the analysis",
    "scikit-learn": "average precision; LightGBM sklearn wrapper", "lightgbm": "model training and prediction",
    "pandas": "candidate tables, grouping order, annotation parsing", "PyYAML": "configuration parsing",
    "joblib": "scikit-learn / LightGBM dependency", "threadpoolctl": "scikit-learn thread control",
    "opencv-python": "imported at module level by the feature modules", "opencv-python-headless": "same cv2 namespace",
}
EXCLUDED_DISTS = {
    "torch / torchvision / ultralytics": "perception stack used only for feature extraction (excluded path); not loaded",
    "xgboost / catboost": "other make_model kinds; the registered model is 'lgbm'; not loaded",
    "streamlit / altair": "annotation / app UI; not in the static or traced E10 import graph",
    "psutil / pyarrow / narwhals / rich / attrs / cloudpickle / charset-normalizer": "loaded incidentally by other libraries; "
        "no E10 code calls them; E10 inputs are numpy arrays and a CSV read with the default pandas parser",
    "python-dateutil / pytz / tzdata / setuptools": "import-time dependencies; E10 does no date or packaging computation",
}
REQUIRED_CHECKS = ("tests", "v3", "n3_07a", "e9", "pre_e10", "readiness_separated", "git_tracking", "line_endings",
                   "clean_checkout", "orchestrator_safety", "dev_video_inventory")


class CodeLockBlocked(RuntimeError):
    """The code lock cannot be built: the dependency closure is incomplete, unverifiable or changed during the build."""


def _module_file(name: str):
    base = _resolve(".").joinpath(*name.split("."))
    if base.with_suffix(".py").is_file():
        return base.with_suffix(".py")
    if (base / "__init__.py").is_file():
        return base / "__init__.py"
    return None


def static_closure(entries=ENTRY_POINTS) -> tuple[set, list]:
    """Repository import closure of the entry points, INCLUDING imports inside functions: (files, edges)."""
    import ast
    root = _resolve(".")
    todo = [e[:-3].replace("/", ".") for e in entries]
    seen, files, edges = set(), set(), set()
    while todo:
        m = todo.pop()
        f = _module_file(m)
        if f is None or m in seen:
            continue
        seen.add(m)
        rel = f.relative_to(root).as_posix()
        files.add(rel)
        parts = m.split(".")
        todo += [".".join(parts[:i]) for i in range(1, len(parts))]
        tree = ast.parse(f.read_text(encoding="utf-8"))
        inside = {}
        for fn in ast.walk(tree):
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for c in ast.walk(fn):
                    inside[id(c)] = fn.name
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                names = [a.name for a in n.names]
            elif isinstance(n, ast.ImportFrom):
                base = n.module or ""
                if n.level:
                    base = ".".join(Path(rel).parts[:-n.level] + ((base,) if base else ()))
                names = [base] + [f"{base}.{a.name}" for a in n.names]
            else:
                continue
            for x in names:
                g = _module_file(x)
                if g is not None:
                    edges.add((rel, g.relative_to(root).as_posix(), inside.get(id(n), "")))
                    todo.append(x)
    return files, sorted(edges)


def closure_status() -> dict:
    """Every statically reachable repository module must be locked or excluded with a reason; every locked item must exist."""
    from importlib.metadata import PackageNotFoundError, version
    files, _ = static_closure()
    unclassified = sorted(f for f in files if not f.startswith(LOCKED_PACKAGES) and f not in DEP_SOURCES
                          and f not in EXCLUDED_SOURCES)
    missing = sorted(p for p in list(DEP_SOURCES) + list(ARTIFACT_FILES) if not _resolve(p).is_file())
    missing += sorted(p for p in ARTIFACT_TREES if not _resolve(p).is_dir())
    unversioned = []
    for d in LOCKED_DISTS:
        try:
            version(d)
        except PackageNotFoundError:
            unversioned.append(d)
    twice = sorted(set(DEP_SOURCES) & set(EXCLUDED_SOURCES))
    return {"ok": not (unclassified or missing or unversioned or twice), "unclassified": unclassified, "missing": missing,
            "unversioned": unversioned, "classified_twice": twice, "n_static_modules": len(files)}


def dev_cache_files() -> list:
    """The dev feature caches E10 can read (same rule as FrameStudy: dev split ids with a cache). Never a held-out id."""
    from src.preprocessing.feature_cache import cache_path
    from src.utils.config import load_config
    sp = json.loads(_resolve("data/processed/splits_full.json").read_text(encoding="utf-8"))
    held = set(sp["test"]) | set(sp.get("test_ext", []))
    dev = set(sp["train"]) | set(sp["val"]) | set(sp.get("dev_new", []))
    if dev & held:
        raise CodeLockBlocked("a held-out id is listed as a dev video")
    fdir, root = _resolve(load_config()["paths"]["features_dir"]), _resolve(".")
    return sorted(cache_path(fdir, v).relative_to(root).as_posix() for v in dev if cache_path(fdir, v).exists())


def locked_libraries() -> dict:
    from importlib.metadata import PackageNotFoundError, version
    out = {"python": sys.version.split()[0]}
    for d in LOCKED_DISTS:
        try:
            out[d] = version(d)
        except PackageNotFoundError:
            out[d] = None
    return out


def code_lock_files() -> dict:
    """Exact source files covered by the code lock: every safedrive_v4/frame_al/*.py and safedrive_v4/n3_07a/*.py."""
    root = _resolve("safedrive_v4")
    files = sorted(list((root / "frame_al").glob("*.py")) + list((root / "n3_07a").glob("*.py")))
    return {f"safedrive_v4/{f.parent.name}/{f.name}": _file_sha(f) for f in files}


PINNED_DOCS = (DOC, "docs/SAFEDRIVE_V4_E10_AMENDMENT_1.md", "docs/SAFEDRIVE_V4_E10_AMENDMENT_2.md")


def _git(*args) -> str:
    import subprocess
    r = subprocess.run(["git", "-c", "core.quotepath=false", *args], capture_output=True, cwd=str(_resolve(".")))
    if r.returncode != 0:
        raise CodeLockBlocked(f"git {' '.join(args[:3])} failed: {r.stderr.decode(errors='replace')[:200]}")
    return r.stdout.decode()


def _git_sets() -> tuple[set, set]:
    tracked = {x for x in _git("ls-files", "-z").split("\0") if x}
    new = {x for x in _git("ls-files", "-z", "--others", "--exclude-standard").split("\0") if x}
    return tracked, new


def pinned_repo_paths() -> list:
    """Every pinned path that belongs in Git: sources, the documents pinned by the protocol locks, and the artifacts Git does
    not ignore. Local data / model artifacts (ignored on purpose) are protected by their hashes only."""
    tracked, new = _git_sets()
    sources = set(code_lock_files()) | set(DEP_SOURCES) | set(PINNED_DOCS)
    arts = set(ARTIFACT_FILES) | {f"{OUT}/seed_manifest.json"}
    return sorted(sources | (arts & (tracked | new)))


def git_tracking_status() -> dict:
    """No pinned source or document may be ignored by Git, and every pinned dependency source must be in the index."""
    tracked, new = _git_sets()
    sources = set(code_lock_files()) | set(DEP_SOURCES) | set(PINNED_DOCS)
    ignored = sorted(f for f in sources if f not in tracked and f not in new)
    untracked_deps = sorted(f for f in DEP_SOURCES if f not in tracked)
    return {"ok": not ignored and not untracked_deps, "pinned_sources_ignored_by_git": ignored,
            "dependency_sources_not_in_index": untracked_deps,
            "new_files_pending_commit": sorted(f for f in sources if f in new)}


def line_ending_status() -> dict:
    """Every pinned path in Git scope must have an explicit .gitattributes rule that reproduces its current bytes on checkout:
    `-text` (no conversion), or `text eol=lf` / `text eol=crlf` matching the file."""
    unprotected, mismatched, rules = [], [], {}
    for p in pinned_repo_paths():
        parts = _git("check-attr", "-z", "text", "eol", "--", p).split("\0")
        attr = {parts[i + 1]: parts[i + 2] for i in range(0, len(parts) - 2, 3)}
        data = _resolve(p).read_bytes()
        crlf = data.count(b"\r\n")
        lf = data.count(b"\n") - crlf
        if attr.get("text") == "unset":
            rules[p] = "-text"
        elif attr.get("text") == "set" and attr.get("eol") in ("lf", "crlf"):
            rules[p] = f"text eol={attr['eol']}"
            if (attr["eol"] == "lf" and crlf) or (attr["eol"] == "crlf" and lf):
                mismatched.append(p)
        else:
            unprotected.append(p)
    return {"ok": not unprotected and not mismatched, "unprotected": unprotected, "rule_differs_from_bytes": mismatched,
            "n_pinned_repo_paths": len(rules) + len(unprotected), "rules": rules}


def dependency_sources() -> dict:
    return {p: _file_sha(_resolve(p)) for p in sorted(DEP_SOURCES)}


def artifact_hashes() -> dict:
    root = _resolve(".")
    paths = set(ARTIFACT_FILES) | set(dev_cache_files())
    for tree in ARTIFACT_TREES:
        paths |= {f.relative_to(root).as_posix() for f in _resolve(tree).rglob("*") if f.is_file()}
    return {p: _file_sha(_resolve(p)) for p in sorted(paths)}


def dependency_manifest() -> dict:
    """Everything the code lock pins: the locked packages, the other repository sources, data / config artifacts, libraries."""
    return {"files": code_lock_files(), "dependency_sources": dependency_sources(), "artifacts": artifact_hashes(),
            "libraries": locked_libraries()}


def manifest_digest(m: dict | None = None) -> str:
    return _sha(m if m is not None else dependency_manifest())


def _changed(locked: dict, current: dict) -> list:
    return sorted(k for k in set(locked) | set(current) if locked.get(k) != current.get(k))


INTEGRITY_PARTS = ("code_changed_since_lock", "dependencies_changed", "artifacts_changed", "libraries_changed",
                   "dev_video_inventory_problems")


def integrity_report(code_lock: dict) -> dict:
    """Current state vs a code lock. Nothing is accepted or updated automatically."""
    closure = closure_status()
    if not closure["ok"]:
        return {"ok": False, "closure": closure, **{k: [] for k in INTEGRITY_PARTS}}
    res = {"closure": closure,
           "code_changed_since_lock": _changed(code_lock.get("files") or {}, code_lock_files()),
           "dependencies_changed": _changed(code_lock.get("dependency_sources") or {}, dependency_sources()),
           "artifacts_changed": _changed(code_lock.get("artifacts") or {}, artifact_hashes()),
           "libraries_changed": _changed(code_lock.get("libraries") or {}, locked_libraries()),
           # names, paths and sizes of the registered dev videos (content: preflight / artifact verification / orchestrator)
           "dev_video_inventory_problems": dev_video_inventory_status(content=False)["problems"]}
    complete = all(code_lock.get(k) for k in ("files", "dependency_sources", "artifacts", "libraries"))
    res["ok"] = bool(complete) and not any(res[k] for k in INTEGRITY_PARTS)
    return res


def build_code_lock(out: str = OUT, open_gaps: list | None = None, checks: dict | None = None, overwrite: bool = False,
                    evidence: dict | None = None, expected_manifest_sha: str | None = None) -> dict:
    """Lock v7 = new code lock referencing code lock v6 (superseded, never modified) -> v5 -> v4 -> protocol lock v3
    (latest amended protocol). READY_TO_RUN only when every
    REQUIRED check was supplied and passed and no protocol gap is open; otherwise CODE_LOCKED_NOT_READY. Raises
    CodeLockBlocked if the dependency closure is incomplete, or the pinned files change during the build, or they differ from
    `expected_manifest_sha` (the state that was tested). Never called automatically."""
    from safedrive_v4.frame_al import r_runner
    d = _resolve(out)
    if not verify_amendment_2(out)["ok"]:
        raise ValueError("the amended protocol lock (v3) is missing or does not verify")
    v3p = d / LOCK_V3
    v3 = json.loads(v3p.read_text(encoding="utf-8"))
    v6p = d / LOCK_V6
    if not v6p.exists():
        raise ValueError("code lock v6 is missing: v7 supersedes it and must reference it")
    v6 = json.loads(v6p.read_text(encoding="utf-8"))
    if not _v6_chain_ok(d, v6):
        raise ValueError("code lock v6 does not verify against code locks v5, v4 and protocol lock v3")
    if (d / LOCK_CODE).exists() and not overwrite:
        raise FileExistsError("lock v7 exists; locks are never overwritten (create a new version)")
    closure = closure_status()
    if not closure["ok"]:
        raise CodeLockBlocked(f"dependency closure incomplete: {closure}")
    manifest = dependency_manifest()
    digest = manifest_digest(manifest)
    if expected_manifest_sha is not None and digest != expected_manifest_sha:
        raise CodeLockBlocked("pinned files / libraries differ from the tested state")
    gaps = open_protocol_gaps(out) if open_gaps is None else open_gaps
    checks = checks or {}
    ready = all(checks.get(c) is True for c in REQUIRED_CHECKS) and all(v is True for v in checks.values()) and not gaps
    _, edges = static_closure()
    body = {"id": "E10", "version": 7, "status": STATUS_READY if ready else "CODE_LOCKED_NOT_READY",
            "created": datetime.now().isoformat(timespec="seconds"),
            "previous_lock_file": LOCK_V6, "previous_lock_sha256": v6["lock_sha256"], "previous_lock_file_sha256": _file_sha(v6p),
            "protocol_lock_file": LOCK_V3, "protocol_lock_sha256": v3["lock_sha256"],
            "supersedes": {"lock_file": LOCK_V6, "lock_sha256": v6["lock_sha256"],
                           "effective_status": "SUPERSEDED - not runnable (the file is kept unchanged; the runner requires "
                                               "version 7 and the code pinned by v6 has changed)",
                           "reason": "dev video inventory hardening: FrameStudy needs the registered dev raw videos (found by "
                                     "a clean clone of v6); their names, sizes and content sha256 are now pinned and verified"},
            "authorization_required": {"statement": r_runner.AUTHORIZATION_STATEMENT,
                                       "note": "READY_TO_RUN is not permission to run; no authorization exists at build time"},
            "protocol_sha256": v3["protocol_sha256"], "seed_manifest_sha256": v3["seed_manifest_sha256"],
            "code_lock": {**manifest, "frame_al_code_sha256": r_runner.code_hashes(), "manifest_sha256": digest,
                          "entry_points": list(ENTRY_POINTS),
                          "allowlist": {"locked_packages": list(LOCKED_PACKAGES),
                                        "dependency_sources": {k: list(v) for k, v in DEP_SOURCES.items()},
                                        "artifact_files": {k: list(v) for k, v in ARTIFACT_FILES.items()},
                                        "artifact_trees": {k: list(v) for k, v in ARTIFACT_TREES.items()},
                                        "dev_feature_caches": len(dev_cache_files()), "libraries": LOCKED_DISTS},
                          "excluded": {"sources": EXCLUDED_SOURCES, "libraries": EXCLUDED_DISTS},
                          "static_import_graph": [list(e) for e in edges]},
            "required_checks": list(REQUIRED_CHECKS), "checks": checks, "check_evidence": evidence or {},
            "open_protocol_gaps": gaps,
            "dev_video_inventory": {"file": DEV_VIDEO_INVENTORY, "manifest_sha256": (_load_inventory() or {}).get("manifest_sha256"),
                                    "n_videos": (_load_inventory() or {}).get("n_videos"),
                                    "content_integrity": (_load_inventory() or {}).get("content_integrity")}}
    if manifest_digest() != digest:
        raise CodeLockBlocked("pinned files / libraries changed while the lock was being built")
    lock = seal(body)
    (d / LOCK_CODE).write_bytes(json.dumps(lock, indent=1, ensure_ascii=False).encode("utf-8"))
    return lock


def _v4_chain_ok(d: Path, v4: dict) -> bool:
    return bool(_verify_seal(v4) and v4.get("version") == 4 and v4.get("previous_lock_file") == LOCK_V3
                and _file_sha(d / LOCK_V3) == v4.get("previous_lock_file_sha256")
                and json.loads((d / LOCK_V3).read_text(encoding="utf-8"))["lock_sha256"] == v4.get("previous_lock_sha256"))


def _v6_chain_ok(d: Path, v6: dict) -> bool:
    if not (d / LOCK_V5).exists():
        return False
    v5 = json.loads((d / LOCK_V5).read_text(encoding="utf-8"))
    return bool(_verify_seal(v6) and v6.get("version") == 6 and v6.get("previous_lock_file") == LOCK_V5
                and _file_sha(d / LOCK_V5) == v6.get("previous_lock_file_sha256")
                and v5.get("lock_sha256") == v6.get("previous_lock_sha256") and _v5_chain_ok(d, v5))


def _v5_chain_ok(d: Path, v5: dict) -> bool:
    if not (d / LOCK_V4).exists():
        return False
    v4 = json.loads((d / LOCK_V4).read_text(encoding="utf-8"))
    return bool(_verify_seal(v5) and v5.get("version") == 5 and v5.get("previous_lock_file") == LOCK_V4
                and _file_sha(d / LOCK_V4) == v5.get("previous_lock_file_sha256")
                and v4.get("lock_sha256") == v5.get("previous_lock_sha256") and _v4_chain_ok(d, v4))


def verify_code_lock(out: str = OUT) -> dict:
    d = _resolve(out)
    p = d / LOCK_CODE
    if not p.exists():
        return {"present": False, "ok": False, "status": None, "open_protocol_gaps": [g["id"] for g in open_protocol_gaps(out)]}
    lock = json.loads(p.read_text(encoding="utf-8"))
    integ = integrity_report(lock["code_lock"])
    v3 = json.loads((d / LOCK_V3).read_text(encoding="utf-8"))
    res = {"present": True, "status": lock["status"], "lock_sha256": lock["lock_sha256"], "lock_sha256_ok": _verify_seal(lock),
           "previous_lock_unchanged": _file_sha(d / lock["previous_lock_file"]) == lock["previous_lock_file_sha256"],
           "v6_chain_ok": (d / LOCK_V6).exists() and _v6_chain_ok(d, json.loads((d / LOCK_V6).read_text(encoding="utf-8"))),
           "amendment_chain_ok": verify_amendment_2(out)["ok"],
           "protocol_sha_matches_v3": lock["protocol_sha256"] == v3["protocol_sha256"],
           **{k: integ[k] for k in INTEGRITY_PARTS if k != "libraries_changed"},
           "libraries_match": not integ["libraries_changed"], "integrity_ok": integ["ok"],
           "n_pinned": {k: len(lock["code_lock"].get(k) or {})
                        for k in ("files", "dependency_sources", "artifacts", "libraries")},
           "open_protocol_gaps": [g["id"] for g in lock["open_protocol_gaps"]]}
    res["ok"] = bool(res["lock_sha256_ok"] and res["previous_lock_unchanged"] and res["v6_chain_ok"]
                     and res["amendment_chain_ok"]
                     and res["protocol_sha_matches_v3"] and res["integrity_ok"])
    return res


PRE_E10_REQUIRED = ("experiments/v4/pre_e10_diagnostic/summary.json", "experiments/v4/pre_e10_diagnostic/units")


def missing_local_files() -> list:
    """Files / directories the preflight needs that Git does not provide (hashes are checked by the locks afterwards;
    individual dev feature caches are covered by the code-lock integrity report)."""
    missing = [p for p in ARTIFACT_FILES if not _resolve(p).is_file()]
    missing += [p for p in ARTIFACT_TREES if not _resolve(p).is_dir()]
    missing += [p for p in PRE_E10_REQUIRED if not _resolve(p).exists()]
    from src.utils.config import load_config
    raw = load_config()["paths"]["raw_dir"]
    if not _raw_dir().is_dir():
        missing.append(raw)
    return sorted(missing)


def preflight(out: str = OUT, run_tests: bool = False, video_content: bool = True) -> dict:
    """Checks only; never runs an experiment."""
    import shutil
    import subprocess
    import tempfile
    from safedrive_v4.frame_al import pre_e10_diagnostic as D
    missing = missing_local_files()
    if missing:                                    # nothing can be verified without them: BLOCKED, never a partial PASS
        return {"ready_to_run": False, "missing_local_files": missing,
                "blocking": [f"{len(missing)} required local files / directories are missing (not in Git): provide and "
                             "verify them with scripts/e10_artifacts.py"]}
    res = {"protocol_lock_v1": verify(out), "amendment_lock_v2": verify_amendment(out),
           "amendment_lock_v3": verify_amendment_2(out), "code_lock_v7": verify_code_lock(out),
           "dev_video_inventory": dev_video_inventory_status(content=video_content),
           "git_tracking": git_tracking_status(),
           "line_endings": {k: v for k, v in line_ending_status().items() if k != "rules"},
           "dependency_closure": closure_status(), "e10_main_absent": not _resolve("experiments/v4/e10_main").exists()}
    g = subprocess.run(["git", "status", "--porcelain", "--", "experiments/v4/e9_main"], capture_output=True, text=True,
                       cwd=str(_resolve(".")))
    res["e9_artifacts_unchanged_vs_git"] = g.returncode == 0 and g.stdout.strip() == ""
    tmp = Path(tempfile.mkdtemp(prefix="pre_e10_check_"))
    shutil.copytree(_resolve("experiments/v4/pre_e10_diagnostic/units"), tmp / "units")
    D.summarise(str(tmp))
    res["pre_e10_summary_reproduces"] = ((tmp / "summary.json").read_bytes()
                                         == _resolve("experiments/v4/pre_e10_diagnostic/summary.json").read_bytes())
    if run_tests:
        t = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_frame_al_e10_analysis.py",
                            "tests/test_frame_al_e10_prereg.py", "tests/test_frame_al_pre_e10.py", "tests/test_n3_07a_b1_b4.py",
                            "tests/test_frame_al_r_runner.py", "tests/test_frame_al_e10_gate.py",
                            "tests/test_frame_al_e9_compat.py", "tests/test_frame_al_e10_load.py",
                            "tests/test_frame_al_e10_orchestrator.py", "tests/test_frame_al_e10_inventory.py"],
                           capture_output=True, text=True, cwd=str(_resolve(".")))
        lines = t.stdout.strip().splitlines()
        res["tests"] = {"returncode": t.returncode, "summary": lines[-1] if lines else ""}
    code = res["code_lock_v7"]
    res["registered_units"] = {"checked": False}
    if code.get("ok") and code.get("status") == STATUS_READY and res["dev_video_inventory"]["ok"]:
        from safedrive_v4.frame_al import e10_orchestrator as O
        from safedrive_v4.frame_al import r_runner as R
        try:                                       # checks only: lock gate + the 40 registered units and protocol v3 settings
            R.check_official(str(_resolve(out) / LOCK_CODE))
            plan = O.registered_plan(_resolve(out))
            res["registered_units"] = {"checked": True, "n_units": len(plan["units"]), "arms": plan["arms"],
                                       "budgets": plan["budgets"], "n_members": plan["n_members"],
                                       "ok": len(plan["units"]) == 40}
        except (R.E10NotRegistered, O.OrchestrationStopped) as e:
            res["registered_units"] = {"checked": True, "ok": False, "reason": str(e)[:300]}
    res["run_authorization"] = "not checked: running E10 needs a separate explicit authorization; preflight never runs anything"
    res["ready_to_run"] = bool(res["dependency_closure"]["ok"] and res["git_tracking"]["ok"] and res["line_endings"]["ok"]
                               and res["protocol_lock_v1"]["ok"] and res["amendment_lock_v2"]["ok"] and res["amendment_lock_v3"]["ok"]
                               and code.get("ok") and code.get("status") == STATUS_READY and not code.get("open_protocol_gaps")
                               and res["dev_video_inventory"]["ok"] and res["registered_units"].get("ok") is True
                               and res["e10_main_absent"] and res["e9_artifacts_unchanged_vs_git"]
                               and res["pre_e10_summary_reproduces"] and (not run_tests or res["tests"]["returncode"] == 0))
    blocking = []
    if not res["ready_to_run"]:
        blocking += [f"{gid}: open protocol gap" for gid in code.get("open_protocol_gaps", [])]
        if not res["dependency_closure"]["ok"]:
            blocking.append("dependency closure incomplete")
        if not res["git_tracking"]["ok"]:
            blocking.append("a pinned source is ignored by Git or not in the index")
        if not res["line_endings"]["ok"]:
            blocking.append("a pinned file has no byte-reproducing .gitattributes rule")
        if not res["amendment_lock_v2"]["ok"]:
            blocking.append("amended protocol lock (v2) missing or invalid")
        if not res["amendment_lock_v3"]["ok"]:
            blocking.append("amended protocol lock (v3) missing or invalid")
        if not res["dev_video_inventory"]["ok"]:
            blocking.append("dev video inventory: " + "; ".join(res["dev_video_inventory"]["problems"]))
        if not code["present"]:
            blocking.append("no code lock (v7)")
        else:
            if code.get("status") != STATUS_READY:
                blocking.append(f"code lock status {code.get('status')}")
            if not code.get("ok"):
                blocking.append("code lock (v7) does not verify")
            elif code.get("status") == STATUS_READY and res["dev_video_inventory"]["ok"] \
                    and res["registered_units"].get("ok") is not True:
                blocking.append("registered units / protocol settings do not verify")
        for key, text in (("e10_main_absent", "experiments/v4/e10_main exists"),
                          ("e9_artifacts_unchanged_vs_git", "E9 artifacts differ from git"),
                          ("pre_e10_summary_reproduces", "PRE-E10 summary does not reproduce")):
            if not res[key]:
                blocking.append(text)
        if run_tests and res["tests"]["returncode"] != 0:
            blocking.append("tests failed")
    res["blocking"] = blocking
    return res


# ====================================================================== dev video inventory (code lock v7)
# FrameStudy (N3-07A, locked, not modified) keeps a dev video only if a file named <video_id><video ext> exists under
# paths.raw_dir: the official inputs depend on that directory listing. The inventory pins it: exactly the registered dev videos
# (dev split ids with a dev feature cache = FrameStudy.dev), each with relative path, file name, size and the SHA-256 of its
# raw bytes (hashed, never decoded). Held-out videos are never listed; their files are only counted (no path, no name).
DEV_VIDEO_INVENTORY = f"{OUT}/dev_video_inventory.json"
CONTENT_RECORDED = "CONTENT_SHA256_RECORDED"
CONTENT_NOT_VERIFIED = "CONTENT_INTEGRITY_NOT_VERIFIED"


class InventoryBlocked(RuntimeError):
    """The dev video inventory does not verify."""


def _raw_dir() -> Path:
    from src.utils.config import load_config
    return _resolve(load_config()["paths"]["raw_dir"])


def _video_ext() -> tuple:
    from src.data.dataset_loader import VIDEO_EXT
    return tuple(VIDEO_EXT)


def _splits() -> dict:
    return json.loads(_resolve("data/processed/splits_full.json").read_text(encoding="utf-8"))


def _heldout_ids() -> frozenset:
    sp = _splits()
    return frozenset(sp["test"]) | frozenset(sp.get("test_ext", []))


def _registered_dev_ids() -> frozenset:
    """Same rule as FrameStudy.dev: dev split ids that have a dev feature cache (no raw video needed to compute it)."""
    return frozenset(Path(p).name.split(".")[0] for p in dev_cache_files())


def _load_inventory() -> dict | None:
    p = _resolve(DEV_VIDEO_INVENTORY)
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def _hash_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inventory_body(raw_dir: Path, ids, groups: dict, folds: dict, content: bool = True) -> dict:
    """The manifest for `ids` (paths found by name under raw_dir; content hashed only if `content`)."""
    raw_dir, ext = Path(raw_dir), _video_ext()
    found = {}
    for f in raw_dir.rglob("*"):
        if f.suffix.lower() in ext and f.stem in ids:
            found.setdefault(f.stem, []).append(f)
    bad = sorted(v for v in ids if len(found.get(v, [])) != 1)
    if bad:
        raise InventoryBlocked(f"{len(bad)} registered dev videos are missing or not unique, e.g. {bad[:5]}")
    videos = []
    for v in sorted(ids):
        f = found[v][0]
        videos.append({"video_id": v, "path": f.relative_to(raw_dir).as_posix(), "file_name": f.name, "bytes": f.stat().st_size,
                       "sha256": _hash_file(f) if content else None, "split_group": groups.get(v), "fold": folds.get(v)})
    body = {"id": "E10-dev-video-inventory", "raw_dir": "paths.raw_dir of configs/default.yaml", "video_extensions": list(ext),
            "selection_rule": "dev split ids (splits_full train + val + dev_new) that have a dev feature cache = FrameStudy.dev",
            "fold_source": "n3_07a.data.FrameStudy.fold (v3 video-level folds, rng 13)", "held_out": "never listed",
            "content_integrity": CONTENT_RECORDED if content else CONTENT_NOT_VERIFIED,
            "content_note": "sha256 of the raw file bytes; videos are never decoded",
            "n_videos": len(videos), "videos": videos}
    return {**body, "manifest_sha256": _sha(body)}


def build_dev_video_inventory(out: str = OUT) -> dict:
    """Write the inventory once (never overwritten). Needs the raw dev videos (original machine)."""
    p = _resolve(DEV_VIDEO_INVENTORY)
    if p.exists():
        raise FileExistsError("the dev video inventory exists; it is never overwritten")
    from safedrive_v4.n3_07a.data import FrameStudy
    study = FrameStudy()
    ids = _registered_dev_ids()
    if set(study.dev) != set(ids):
        raise InventoryBlocked("FrameStudy.dev differs from the registered dev ids")
    sp = _splits()
    groups = {v: g for g in ("train", "val", "dev_new") for v in sp.get(g, [])}
    inv = inventory_body(_raw_dir(), ids, groups, {v: study.fold[v] for v in ids})
    if set(x["video_id"] for x in inv["videos"]) & _heldout_ids():
        raise InventoryBlocked("a held-out video would be listed")
    p.write_bytes(json.dumps(inv, indent=1).encode("utf-8"))
    return inv


def check_dev_video_inventory(inv: dict | None, raw_dir: Path, expected_ids, heldout_ids, content: bool = False,
                              exact: bool = False) -> dict:
    """Verify the inventory against the registration and the files. content=True also hashes every listed video.
    exact=True (a provisioned copy): no other video file may exist under raw_dir (in particular no held-out video).
    Otherwise other files are allowed (the original data directory) and only COUNTED: held-out files are never named."""
    problems = []
    res = {"present": inv is not None, "n_expected": len(expected_ids)}
    if inv is None:
        return {**res, "ok": False, "status": "BLOCKED", "problems": ["the dev video inventory file is missing"]}
    body = {k: v for k, v in inv.items() if k != "manifest_sha256"}
    if _sha(body) != inv.get("manifest_sha256"):
        problems.append("the inventory was modified (manifest_sha256 does not verify)")
    videos = inv.get("videos") or []
    ids = [x.get("video_id") for x in videos]
    names = [x.get("file_name") for x in videos]
    if len(ids) != len(set(ids)) or len(names) != len(set(names)):
        problems.append("duplicate video id or file name in the inventory")
    if set(ids) & set(heldout_ids):
        problems.append(f"{len(set(ids) & set(heldout_ids))} held-out videos are listed in the inventory")
    if set(ids) != set(expected_ids) or inv.get("n_videos") != len(ids):
        problems.append(f"inventory ids differ from the registered dev videos (missing {len(set(expected_ids) - set(ids))}, "
                        f"not registered {len(set(ids) - set(expected_ids))})")
    ext = _video_ext()
    for x in videos:
        rel = Path(str(x.get("path", "")))
        if rel.is_absolute() or ".." in rel.parts or rel.name != x.get("file_name") or rel.stem != x.get("video_id") \
                or rel.suffix.lower() not in ext:
            problems.append(f"invalid path entry for {x.get('video_id')}")
            break
    want_content = all(isinstance(x.get("sha256"), str) and len(x["sha256"]) == 64 for x in videos) and \
        inv.get("content_integrity") == CONTENT_RECORDED
    raw_dir = Path(raw_dir)
    on_disk = {}
    if raw_dir.is_dir():
        for f in raw_dir.rglob("*"):
            if f.suffix.lower() in ext and f.is_file():
                on_disk.setdefault(f.stem, []).append(f)
    listed = set(ids)
    duplicated = sorted(v for v in listed if len(on_disk.get(v, [])) > 1)
    # not at the listed path: "misplaced" if the same name exists elsewhere, "missing" otherwise (never searched for or used)
    absent = [x["video_id"] for x in videos if not (raw_dir / x["path"]).is_file()]
    misplaced = sorted(v for v in absent if on_disk.get(v))
    missing = [v for v in absent if not on_disk.get(v)]
    wrong_size = [x["video_id"] for x in videos if (raw_dir / x["path"]).is_file()
                  and (raw_dir / x["path"]).stat().st_size != x.get("bytes")]
    wrong_hash, hashed = [], 0
    if content and want_content:
        for x in videos:
            f = raw_dir / x["path"]
            if f.is_file() and x["video_id"] not in wrong_size:
                hashed += 1
                if _hash_file(f) != x["sha256"]:
                    wrong_hash.append(x["video_id"])
    extra = [v for v in on_disk if v not in listed]
    n_heldout = sum(len(on_disk[v]) for v in extra if v in heldout_ids)
    n_other = sum(len(on_disk[v]) for v in extra if v not in heldout_ids)
    if not raw_dir.is_dir():
        problems.append("the raw video directory is missing")
    for key, val, text in (("missing", missing, "listed dev videos are missing"),
                           ("duplicated", duplicated, "dev videos exist more than once (same name)"),
                           ("misplaced", misplaced, "dev videos are not at the listed path"),
                           ("wrong_size", wrong_size, "dev videos have a different size"),
                           ("wrong_content", wrong_hash, "dev videos have different content (sha256)")):
        res[key] = val[:10]
        res[f"n_{key}"] = len(val)
        if val:
            problems.append(f"{len(val)} {text}, e.g. {val[:3]}")
    res["heldout_video_files_present"] = n_heldout              # a count only: never a name, path or label
    res["other_video_files_present"] = n_other
    if exact and n_heldout:
        problems.append(f"{n_heldout} held-out video files are present in a provisioned copy")
    if exact and n_other:
        problems.append(f"{n_other} video files that are not in the inventory are present in a provisioned copy")
    if content and not want_content:
        res["content_integrity"] = CONTENT_NOT_VERIFIED
    elif content:
        res["content_integrity"] = "VERIFIED" if not wrong_hash and hashed == len(videos) else "FAILED"
    else:
        res["content_integrity"] = "NOT_CHECKED (names and sizes only)"
    res["n_listed"], res["n_content_hashed"] = len(videos), hashed
    res["inventory_integrity"] = "VERIFIED" if not problems else "FAILED"
    res["problems"], res["ok"] = problems, not problems
    res["status"] = "PASS" if not problems else "BLOCKED"
    res["manifest_sha256"] = inv.get("manifest_sha256")
    return res


def dev_video_inventory_status(content: bool = False, exact: bool = False) -> dict:
    return check_dev_video_inventory(_load_inventory(), _raw_dir(), _registered_dev_ids(), _heldout_ids(), content, exact)


def main(argv=None) -> None:
    argv = argv if argv is not None else sys.argv[1:]
    if "--build" in argv:
        lock = build()
        print(json.dumps({"status": lock["status"], "lock_sha256": lock["lock_sha256"],
                          "pools": lock["provenance"]["pool_digest_per_fold"]}, indent=1))
    elif "--verify" in argv:
        print(json.dumps(verify(), indent=1))
    elif "--amend" in argv:
        lock = build_amendment()
        print(json.dumps({"status": lock["status"], "lock_sha256": lock["lock_sha256"], "protocol_sha256": lock["protocol_sha256"]},
                         indent=1))
    elif "--amend-2" in argv:
        lock = build_amendment_2()
        print(json.dumps({"status": lock["status"], "lock_sha256": lock["lock_sha256"], "protocol_sha256": lock["protocol_sha256"]},
                         indent=1))
    elif "--verify-amendment-2" in argv:
        print(json.dumps(verify_amendment_2(), indent=1))
    elif "--verify-amendment" in argv:
        print(json.dumps(verify_amendment(), indent=1))
    elif "--build-dev-video-inventory" in argv:
        inv = build_dev_video_inventory()
        print(json.dumps({"n_videos": inv["n_videos"], "manifest_sha256": inv["manifest_sha256"],
                          "content_integrity": inv["content_integrity"]}, indent=1))
    elif "--preflight" in argv:
        print(json.dumps(preflight(run_tests="--with-tests" in argv), indent=1, default=str))
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
