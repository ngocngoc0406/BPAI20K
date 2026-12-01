"""E10 analysis, implementing the FROZEN protocol (experiments/v4/e10_preregistration/protocol.json; docs/SAFEDRIVE_V4_E10_
PREREGISTRATION.md). It reads r_runner unit files (+ their evaluation-prediction npz) and writes analysis.json. It never runs a
unit, never reads held-out data and refuses to write into E9 / PRE-E10 / preregistration directories.

Implemented exactly as registered:
  unit            (fold k, seed s), all 40 units of the seed manifest must be present (missing / extra units -> E10InputError)
  primary metric  AUC-mAP = trapezoid over log2(budget) of mAP, normalised by the log2 range (n3_07a.analysis.auc_log2)
  secondary       final mAP (3200), AP per horizon (AUC and final; descriptive), dangerous frames, video coverage, overlap
  exhaustion      a shortfall drops that budget point and all later points for ALL arms of the unit (final mAP -> excluded, listed)
  overlap rule    J_u = cumulative Jaccard of the top_p and uh labelled sets at the largest budget reached by both arms;
                  J = median over the 40 units; threshold 0.90; computed BEFORE any P1 effect; J > 0.90 -> P1 NOT_IDENTIFIABLE
  comparisons     primary {P1: uh - top_p, P2: uh - random} (AUC-mAP), Holm; secondary {S1: top_p - random (AUC-mAP),
                  F1/F2/F3: the three pairs on final mAP}, separate Holm
  CI              two-level bootstrap within fold: one multiplicity vector over the fold's evaluation VIDEOS shared by every arm
                  and seed, then a resample of the fold's seeds; folds fixed strata; 10,000 replicates; seed 20261201; percentile
                  95 %; p = 2 min(P*(d<=0), P*(d>=0)); the number of COMPLETED replicates is checked to equal 10,000
  sensitivity     per fold, leave-one-fold-out, seed-only bootstrap (10,000, same stream), Wilcoxon on the 40 pairs (secondary)
  decisions       supported: Holm p < 0.05 and CI lower > 0; harm: CI upper < 0; otherwise no evidence (never equivalence)

Amendment 1 (approved before the run; lock v2):
  G1  NA rule: a unit whose common 100-frame seed set has no dangerous frame, so that NO arm can train (degenerate model, NA mAP at
      the seed budget in all three arms, identical NA pattern in all arms), is NA_COMMON_SEED: it stays in the registered list,
      is reported (fold, seed, reason) and is excluded SYNCHRONOUSLY for all arms from the inferential mAP / AUC comparisons
      (bootstrap and paired tests use the valid units only). No seed replacement, NA is never 0, no budget truncation. Any other
      NA (one arm only, non-identical across arms, not starting at the seed budget, other reasons) -> E10ProtocolGap.
      Statistics that remain defined (overlap, dangerous frames, video coverage, per-budget values) keep every unit; each
      statistic reports its denominator. A fold without any valid unit stops the analysis (E10ProtocolGap): the registered
      estimand (mean over folds) would be undefined and no minimum-unit rule is registered.
  G2  prediction artifacts: r_unit_k{k}_s{s}_preds.npz is mandatory, keyed "<arm>|<budget>", sha256 recorded in the unit JSON and
      verified before analysis; never overwritten.
Amendment 2 (approved before the run; lock v3):
  minimum valid units: every fold needs >= 8 of its 10 registered units valid AND the total needs >= 32 of 40 valid (both).
  Checked BEFORE the bootstrap and any hypothesis test; otherwise the analysis stops with code INSUFFICIENT_VALID_UNITS (per-fold
  valid / NA counts reported; a descriptive report with denominators is still produced). Seeds are never replaced, no unit is
  added or removed beyond G1, no fold is re-run, the estimand is unchanged; INSUFFICIENT_VALID_UNITS is not evidence against
  any hypothesis.
Fail-closed loading (approved hardening):
  load_run(expect_mode="OFFICIAL") requires the registered provenance (missing -> refused) and a verified code lock; it never
  skips a check: seed manifest, budgets, held-out list and provenance must equal the registered ones; pool and evaluation
  digests are RECOMPUTED from the pinned data for every fold; every unit must match its registration (fold, seed, keys, arms,
  budgets, ensemble size, label definition, lock, code, authorization record, pool, evaluation windows and labels).
  The only other accepted mode is SYNTHETIC (software tests). analyse() / write_*() give or save the official label only for a
  run that passed this validation, with the registered bootstrap and minimum-unit settings.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from safedrive_v4.n3_07a.analysis import auc_log2, boot_p, holm
from safedrive_v4.n3_07a.evaluation import HORIZONS, weighted_ap, weighted_map

LABEL_OFFICIAL = "E10 confirmatory analysis (simulation, Nexar dev labels)"
LABEL_UNVALIDATED = "NOT OFFICIAL - unvalidated input, not an E10 result"
ARMS = ("random", "top_p", "uh")
BUDGETS = (100, 200, 400, 800, 1600, 3200)
BOOT_SEED = 20261201
N_BOOT = 10_000
OVERLAP_THRESHOLD = 0.90
PRIMARY = {"P1": ("uh", "top_p", "auc"), "P2": ("uh", "random", "auc")}
SECONDARY = {"S1": ("top_p", "random", "auc"), "F1": ("uh", "top_p", "final"), "F2": ("uh", "random", "final"),
             "F3": ("top_p", "random", "final")}
PAIRS = sorted({(a, b) for a, b, _ in list(PRIMARY.values()) + list(SECONDARY.values())})
PREREG = "experiments/v4/e10_preregistration"
FORBIDDEN_OUT = ("e9_main", "pre_e10_diagnostic", "e10_preregistration")


class E10InputError(ValueError):
    pass


class E10ProtocolGap(RuntimeError):
    """A situation the frozen protocol does not specify (decision needed; nothing is invented)."""


MIN_VALID_PER_FOLD = 8
MIN_VALID_TOTAL = 32


class E10InsufficientValidUnits(RuntimeError):
    """Registered stop (amendment 2): not enough valid units. Not a result about any hypothesis. `.report` holds the counts and
    the descriptive statistics (with denominators)."""
    code = "INSUFFICIENT_VALID_UNITS"

    def __init__(self, message: str, report: dict):
        super().__init__(f"{self.code}: {message}")
        self.report = report


def check_min_valid(valid_per_fold: dict, registered_per_fold: dict, min_per_fold: int = MIN_VALID_PER_FOLD,
                    min_total: int = MIN_VALID_TOTAL) -> dict:
    """Both conditions must hold: every fold >= min_per_fold valid units, and the total >= min_total."""
    failing = {str(k): {"valid": v, "registered": registered_per_fold[k], "na": registered_per_fold[k] - v}
               for k, v in valid_per_fold.items() if v < min_per_fold}
    total = sum(valid_per_fold.values())
    return {"ok": not failing and total >= min_total, "valid_total": total, "registered_total": sum(registered_per_fold.values()),
            "min_per_fold": min_per_fold, "min_total": min_total, "total_ok": total >= min_total, "folds_failing": failing,
            "valid_per_fold": {str(k): v for k, v in valid_per_fold.items()}}


def _resolve(p) -> Path:
    from src.utils.config import resolve
    return resolve(str(p))


def _jacc(a, b) -> float | None:
    A, B = set(a), set(b)
    return len(A & B) / len(A | B) if A | B else None


# ------------------------------------------------------------------ loading / validation

def is_official(run_or_result) -> bool:
    v = run_or_result.get("validation") if isinstance(run_or_result, dict) else getattr(run_or_result, "validation", None)
    return bool(v and v.get("official") is True)


def _official_context(seed_manifest, provenance, heldout_ids, budgets) -> dict:
    """Everything the official validation compares against, taken from the verified lock chain. Caller values are only accepted
    if they are identical to the registered ones."""
    if provenance is None:
        raise E10InputError("official analysis requires the registered provenance (missing provenance is never skipped)")
    from safedrive_v4.frame_al import e10_prereg as P
    from safedrive_v4.frame_al import r_runner as R
    from safedrive_v4.frame_al.heldout_guard import heldout_ids as _ho
    lock = R.check_official()                                       # READY code lock, chain, integrity of every pinned item
    lock_dir = _resolve(R.E10_LOCK).parent
    reg = json.loads((lock_dir / P.LOCK_V3).read_text(encoding="utf-8"))["provenance"]
    for key in ("eval_set_sha256_per_fold", "pool_digest_per_fold"):
        if provenance.get(key) != reg[key]:
            raise E10InputError(f"the given provenance differs from the registered one ({key})")
    manifest = P.seed_manifest()
    if seed_manifest is not None and seed_manifest != manifest:
        raise E10InputError("the given seed keys differ from the registered seed manifest")
    if list(budgets) != list(BUDGETS):
        raise E10InputError("official analysis uses the registered budgets only")
    held = _ho()
    if heldout_ids is not None and frozenset(heldout_ids) != held:
        raise E10InputError("official analysis uses the registered held-out list only")
    return {"lock": lock, "lock_dir": lock_dir, "provenance": reg, "seed_manifest": manifest, "heldout": held}


def _validate_official_units(units: dict, ctx: dict) -> dict:
    """Digests are recomputed from the pinned data (no training, no inference), then every unit is matched against them."""
    from safedrive_v4.frame_al import r_runner as R
    lock, reg = ctx["lock"], ctx["provenance"]
    if sorted(units) != sorted((k, s) for k in (1, 2, 3, 4) for s in range(10)):
        raise E10InputError("official analysis needs exactly the 40 registered units")
    pools, evals = {}, {}
    for k in (1, 2, 3, 4):
        want = {"pool_digest": reg["pool_digest_per_fold"][str(k)]["digest"],
                "n_candidates": reg["pool_digest_per_fold"][str(k)]["n_candidates"],
                "eval_set_sha256": reg["eval_set_sha256_per_fold"][str(k)]}
        _, (cs, _, _), es = R.official_inputs(k, want)              # raises if the rebuilt digests differ
        pools[k] = (set(cs.table.frame_id), want)
        evals[k] = {"y": np.asarray(es.y).astype(np.int8), "g": np.asarray(es.g).astype(str),
                    "video": np.asarray(es.video).astype(str)}
    auths = set()
    for (k, s), u in sorted(units.items()):
        j, preds, name = u["json"], u["preds"], f"k{k}_s{s}"

        def bad(why):
            raise E10InputError(f"unit {name}: {why}")

        try:
            R.check_registration(ctx["lock_dir"], j["eval_fold"], j["seed"], j["seed_keys"], j["budgets"], j["arms"],
                                 j.get("n_members"), j.get("label_definition"))
        except R.E10NotRegistered as e:
            bad(str(e))
        frames, want = pools[k]
        if j.get("label") != "OFFICIAL" or j.get("lock_sha256") != lock["lock_sha256"]:
            bad("not an official result of the current code lock")
        if j.get("code_sha256") != R.code_hashes():
            bad("produced by different code")
        if not (isinstance(j.get("authorization_sha256"), str) and len(j["authorization_sha256"]) == 64):
            bad("no run-authorization record")
        auths.add(j["authorization_sha256"])
        if j.get("candidate_digest") != want["pool_digest"] or j.get("n_candidates") != want["n_candidates"]:
            bad("candidate pool differs from the registered one")
        if j.get("eval_set_sha256") != want["eval_set_sha256"]:
            bad("evaluation set differs from the registered one")
        for key, ref in evals[k].items():
            if not np.array_equal(np.asarray(preds[key]).astype(ref.dtype), ref):
                bad(f"evaluation '{key}' in the predictions differs from the registered evaluation set")
        if j.get("eval_predictions_file") != f"r_unit_{name}_preds.npz":
            bad("unexpected prediction file name")
        if set(j.get("arms_results") or {}) != set(ARMS):
            bad("arms differ from the protocol")
        seed_set = j.get("seed_set") or []
        if len(seed_set) != BUDGETS[0]:
            bad("seed set size differs from the protocol")
        for arm, r in j["arms_results"].items():
            sel = r.get("selected") or []
            if [e.get("budget") for e in r.get("evals") or []] != list(BUDGETS):
                bad(f"{arm}: evaluated budgets differ from the protocol")
            if [x.get("round") for x in r.get("rounds") or []] != list(range(1, len(BUDGETS))):
                bad(f"{arm}: rounds differ from the protocol")
            if sel[:BUDGETS[0]] != seed_set or sel != seed_set + [f for x in r["rounds"] for f in x["selected_ids"]]:
                bad(f"{arm}: selected frames are inconsistent with the seed set and rounds")
            if len(sel) != len(set(sel)) or not set(sel) <= frames:
                bad(f"{arm}: a selected frame is duplicated or not in the registered pool")
            total = BUDGETS[0]
            for x in r["rounds"]:
                total += len(x["selected_ids"])
                if total > BUDGETS[x["round"]] or (total != BUDGETS[x["round"]]
                                                   and not any(y["exhausted"] for y in r["rounds"][:x["round"]])):
                    bad(f"{arm}: number of selected frames differs from the budget without a recorded shortfall")
    if len(auths) != 1:
        raise E10InputError("the units were produced under different run authorizations")
    return {"official": True, "lock_sha256": lock["lock_sha256"], "authorization_sha256": auths.pop(), "units": len(units),
            "digests_recomputed_for_folds": [1, 2, 3, 4]}


def load_run(run_dir, seed_manifest: dict | None = None, expect_mode: str = "OFFICIAL", provenance: dict | None = None,
             heldout_ids: frozenset | None = None, budgets=BUDGETS) -> "Run":
    if expect_mode not in ("OFFICIAL", "SYNTHETIC"):
        raise E10InputError(f"unknown analysis mode {expect_mode!r} (only OFFICIAL, or SYNTHETIC for software tests)")
    ctx = None
    if expect_mode == "OFFICIAL":
        ctx = _official_context(seed_manifest, provenance, heldout_ids, budgets)
        seed_manifest, provenance, heldout_ids, budgets = ctx["seed_manifest"], ctx["provenance"], ctx["heldout"], BUDGETS
    run_dir = Path(run_dir)
    if seed_manifest is None:
        seed_manifest = json.loads((_resolve(PREREG) / "seed_manifest.json").read_text(encoding="utf-8"))
    if heldout_ids is None:
        from safedrive_v4.frame_al.heldout_guard import heldout_ids as _ho
        heldout_ids = _ho()
    want = seed_manifest["units"]
    have = {p.stem.replace("r_unit_", ""): p for p in run_dir.glob("r_unit_k*_s*.json")}
    missing, extra = sorted(set(want) - set(have)), sorted(set(have) - set(want))
    if missing or extra:
        raise E10InputError(f"units missing {missing[:5]} ({len(missing)}) / unexpected {extra[:5]} ({len(extra)})")
    units = {}
    for key, p in have.items():
        u = json.loads(p.read_text(encoding="utf-8"))
        k, s = u["eval_fold"], u["seed"]
        if f"k{k}_s{s}" != key or u["seed_keys"] != want[key]:
            raise E10InputError(f"{p.name}: fold / seed / seed keys differ from the seed manifest")
        if u["mode"] != expect_mode:
            raise E10InputError(f"{p.name}: mode {u['mode']} (expected {expect_mode})")
        if expect_mode == "SYNTHETIC" and u.get("label") == "OFFICIAL":
            raise E10InputError(f"{p.name}: mode label conflicts with an official result")
        if list(u["budgets"]) != list(budgets) or list(u["arms"]) != list(ARMS) or u["label_definition"] != "nexar-interval-v1":
            raise E10InputError(f"{p.name}: budgets / arms / label definition differ from the protocol")
        if provenance is not None:
            if u["eval_set_sha256"] != provenance["eval_set_sha256_per_fold"][str(k)]:
                raise E10InputError(f"{p.name}: evaluation set differs from the registered one")
            if u["candidate_digest"] != provenance["pool_digest_per_fold"][str(k)]["digest"]:
                raise E10InputError(f"{p.name}: candidate pool differs from the registered one")
        npz = run_dir / u["eval_predictions_file"]
        if hashlib.sha256(npz.read_bytes()).hexdigest() != u["eval_predictions_sha256"]:
            raise E10InputError(f"{npz.name}: sha256 mismatch")
        z = np.load(npz, allow_pickle=False)
        preds = {f: z[f] for f in z.files}
        if set(preds["video"].tolist()) & set(heldout_ids):
            raise E10InputError(f"{npz.name}: held-out video in the evaluation predictions")
        sel_vids = {f.split("@")[0] for r in u["arms_results"].values() for f in r["selected"]}
        if sel_vids & set(heldout_ids):
            raise E10InputError(f"{p.name}: held-out video selected")
        want_keys = {"y", "g", "video"} | {f"{arm}|{b}" for arm in ARMS for b in budgets}
        if set(preds) != want_keys:
            raise E10InputError(f"{npz.name}: prediction keys differ from <arm>|<budget> for the registered arms / budgets")
        for arm in ARMS:
            for b in budgets:
                if len(preds[f"{arm}|{b}"]) != len(preds["y"]):
                    raise E10InputError(f"{npz.name}: prediction length mismatch {arm}|{b}")
        units[(k, s)] = {"json": u, "preds": preds, "file": p.name}
    for k in {k for k, _ in units}:
        vs = {tuple(units[(k, s)]["preds"]["video"]) for kk, s in units if kk == k}
        if len({units[(kk, s)]["json"]["eval_set_sha256"] for kk, s in units if kk == k}) != 1 or len(vs) != 1:
            raise E10InputError(f"fold {k}: evaluation set differs between seeds")
    if expect_mode == "OFFICIAL":
        return Run(units, budgets, validation=_validate_official_units(units, ctx))
    return Run(units, budgets)


class Run:
    def __init__(self, units: dict, budgets=BUDGETS, excluded: frozenset = frozenset(), validation: dict | None = None):
        self.validation = validation
        self.units = units
        self.budgets = list(budgets)
        self.excluded = frozenset(excluded)
        self.folds = sorted({k for k, _ in units})
        self.all_seeds = {k: sorted(s for kk, s in units if kk == k) for k in self.folds}
        self.seeds = {k: [s for s in self.all_seeds[k] if (k, s) not in self.excluded] for k in self.folds}   # valid units
        empty = [k for k in self.folds if not self.seeds[k]]
        if empty:
            raise E10ProtocolGap(f"fold(s) {empty} have no valid unit: the registered estimand (mean over folds) is undefined; "
                                 "no minimum-unit rule is registered (decision needed)")
        self.vids = {k: sorted(set(units[(k, self.all_seeds[k][0])]["preds"]["video"].tolist())) for k in self.folds}

    def valid_keys(self) -> list:
        return [(k, s) for k in self.folds for s in self.seeds[k]]

    # -------------------------------------------------------------- exhaustion / NA
    def exhausted_at(self, u) -> dict:
        out = {}
        for arm, r in u["json"]["arms_results"].items():
            ex = [self.budgets[x["round"]] for x in r["rounds"] if x["exhausted"]]      # round r selects up to budgets[r]
            out[arm] = min(ex) if ex else None
        return out

    def common_budgets(self, u) -> list:
        ex = [b for b in self.exhausted_at(u).values() if b is not None]
        return [b for b in self.budgets if not ex or b < min(ex)]

    def na_points(self) -> list:
        out = []
        for (k, s), u in sorted(self.units.items()):
            cb = set(self.common_budgets(u))
            for arm, r in u["json"]["arms_results"].items():
                for e in r["evals"]:
                    if e["budget"] in cb and e["mAP"] is None:
                        out.append({"unit": f"k{k}_s{s}", "arm": arm, "budget": e["budget"], "reason": e.get("na_reason")})
        return out

    def classify_na(self) -> dict:
        """G1: NA_COMMON_SEED units, or protocol errors for any other NA."""
        seed_b = self.budgets[0]
        common, errors = [], []
        by_unit = {}
        for x in self.na_points():
            by_unit.setdefault(x["unit"], []).append(x)
        for key, pts in sorted(by_unit.items()):
            k, s = (int(v[1:]) for v in key.split("_"))
            u = self.units[(k, s)]
            pattern = {arm: sorted(x["budget"] for x in pts if x["arm"] == arm) for arm in ARMS}
            ev0 = {arm: next(e for e in u["json"]["arms_results"][arm]["evals"] if e["budget"] == seed_b) for arm in ARMS}
            ok = (all(pattern[a] for a in ARMS) and len({tuple(v) for v in pattern.values()}) == 1
                  and pattern[ARMS[0]][0] == seed_b
                  and all(ev0[a]["mAP"] is None and ev0[a].get("train_positives") == 0
                          and str(ev0[a].get("na_reason", "")).startswith("degenerate") for a in ARMS)
                  and all(str(x.get("reason", "")).startswith("degenerate") for x in pts))
            if ok:
                common.append({"unit": key, "fold": k, "seed": s, "status": "NA_COMMON_SEED",
                               "reason": "common seed set without dangerous frame: single-class training set in every arm",
                               "na_budgets": pattern[ARMS[0]]})
            else:
                errors.append({"unit": key, "pattern": pattern, "points": pts})
        return {"na_common_seed": common, "errors": errors}

    # -------------------------------------------------------------- per-unit values
    def unit_values(self, u, arm: str, w: np.ndarray | None = None) -> tuple[float | None, float | None]:
        bs = self.common_budgets(u)
        if w is None:
            ev = {e["budget"]: e["mAP"] for e in u["json"]["arms_results"][arm]["evals"]}
            vals = [ev[b] for b in bs]
        else:
            P = u["preds"]
            vals = [weighted_map(P["y"], P[f"{arm}|{b}"], P["g"], w) for b in bs]
        if any(v is None for v in vals):
            return None, None
        auc = auc_log2(bs, vals)
        final = vals[-1] if bs and bs[-1] == self.budgets[-1] and np.isfinite(vals[-1]) else None
        return auc, final

    def all_values(self, weights_by_fold: dict | None = None) -> dict:
        """Valid units only (NA_COMMON_SEED units are excluded for all arms at once)."""
        out = {}
        for (k, s) in self.valid_keys():
            u = self.units[(k, s)]
            w = None
            if weights_by_fold is not None:
                vw = weights_by_fold[k]
                w = np.array([vw[v] for v in u["preds"]["video"]], float)
            out[(k, s)] = {arm: self.unit_values(u, arm, w) for arm in ARMS}
        return out

    @staticmethod
    def diffs(values: dict, a: str, b: str) -> dict:
        out = {}
        for key, v in values.items():
            A, B = v[a], v[b]
            out[key] = tuple(None if A[i] is None or B[i] is None else A[i] - B[i] for i in (0, 1))
        return out

    def estimate(self, d: dict, seed_draw: dict | None = None, folds=None) -> dict:
        res = {}
        for i, m in enumerate(("auc", "final")):
            fm = []
            for k in (folds or self.folds):
                ss = seed_draw[k] if seed_draw else self.seeds[k]
                vals = [d[(k, s)][i] for s in ss if d[(k, s)][i] is not None]
                if vals:
                    fm.append(np.mean(vals))
            res[m] = float(np.mean(fm)) if fm else None
        return res

    # -------------------------------------------------------------- overlap (decided before any effect)
    def overlap(self) -> dict:
        per_unit, per_budget, per_round = {}, {str(b): [] for b in self.budgets}, []
        for (k, s), u in sorted(self.units.items()):
            A = u["json"]["arms_results"]
            ex = self.exhausted_at(u)
            reach = [b for b in self.budgets if all(ex[a] is None or b < ex[a] for a in ("top_p", "uh"))]
            for b in reach:
                per_budget[str(b)].append(_jacc(A["top_p"]["selected"][:b], A["uh"]["selected"][:b]))
            bmax = reach[-1]
            per_unit[f"k{k}_s{s}"] = {"fold": k, "seed": s, "budget": bmax,
                                      "J": _jacc(A["top_p"]["selected"][:bmax], A["uh"]["selected"][:bmax])}
            for a, b in zip(A["top_p"]["rounds"], A["uh"]["rounds"]):
                per_round.append({"unit": f"k{k}_s{s}", "round": a["round"], "batch_jaccard": _jacc(a["selected_ids"], b["selected_ids"])})
        Js = [v["J"] for v in per_unit.values()]
        J = float(np.median(Js))
        fold_means = {str(k): float(np.mean([v["J"] for v in per_unit.values() if v["fold"] == k])) for k in self.folds}
        return {"J": J, "threshold": OVERLAP_THRESHOLD, "above_threshold": J > OVERLAP_THRESHOLD,
                "P1_status": "NOT_IDENTIFIABLE" if J > OVERLAP_THRESHOLD else "DECIDABLE",
                "J_mean_of_fold_means": float(np.mean(list(fold_means.values()))), "J_per_fold_mean": fold_means,
                "J_per_unit": per_unit,
                "J_cumulative_per_budget": {b: (float(np.median(v)) if v else None) for b, v in per_budget.items()},
                "batch_jaccard_per_round": per_round}

    # -------------------------------------------------------------- bootstrap
    def bootstrap(self, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
        rng = np.random.default_rng(seed)
        base = self.all_values()
        bd = {p: self.diffs(base, *p) for p in PAIRS}
        keys = ["all", "seed_only"] + [f"fold{k}" for k in self.folds] + [f"loo{k}" for k in self.folds]
        reps = {p: {key: [] for key in keys} for p in PAIRS}
        fails = {p: {"auc": 0, "final": 0} for p in PAIRS}           # unit values lost inside a replicate (never silent)
        for _ in range(n_boot):
            wbf = {}
            for k in self.folds:                                             # evaluation VIDEOS (not frames) of each fold
                nv = len(self.vids[k])
                cnt = np.bincount(rng.integers(0, nv, nv), minlength=nv)
                wbf[k] = dict(zip(self.vids[k], cnt.astype(float)))
            sd = {k: list(rng.choice(self.seeds[k], len(self.seeds[k]), replace=True)) for k in self.folds}
            vals = self.all_values(wbf)
            for p in PAIRS:
                d = self.diffs(vals, *p)
                for key, dv in d.items():
                    for i, m in enumerate(("auc", "final")):
                        if dv[i] is None and bd[p][key][i] is not None:
                            fails[p][m] += 1
                reps[p]["all"].append(self.estimate(d, sd))
                reps[p]["seed_only"].append(self.estimate(bd[p], sd))
                for k in self.folds:
                    reps[p][f"fold{k}"].append(self.estimate(d, sd, [k]))
                    reps[p][f"loo{k}"].append(self.estimate(d, sd, [f for f in self.folds if f != k]))
        return {"base": bd, "reps": reps, "fails": fails, "n_boot_requested": n_boot, "seed": seed}

    def summarise_pair(self, boot: dict, p: tuple, metric: str) -> dict:
        from scipy.stats import wilcoxon
        i = 0 if metric == "auc" else 1
        base = boot["base"][p]
        reps = boot["reps"][p]

        def summ(key):
            v = np.array([r[metric] for r in reps[key] if r[metric] is not None], float)
            return {"ci95": [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] if len(v) else None,
                    "p": boot_p(v) if len(v) else None, "n_boot_completed": int(len(v))}

        excluded = sorted(f"k{k}_s{s}" for (k, s), d in base.items() if d[i] is None)
        dd = np.array([d[i] for d in base.values() if d[i] is not None], float)
        res = {"pair": list(p), "metric": metric, "estimate": self.estimate(base)[metric], **summ("all"),
               "excluded_units": excluded, "n_units": len(base) - len(excluded),
               "seed_only": summ("seed_only"),
               "per_fold": {str(k): {"estimate": self.estimate(base, folds=[k])[metric], **summ(f"fold{k}"),
                                     "sd_over_seeds": float(np.std([base[(k, s)][i] for s in self.seeds[k] if base[(k, s)][i] is not None], ddof=1))
                                     if sum(base[(k, s)][i] is not None for s in self.seeds[k]) > 1 else None} for k in self.folds},
               "leave_one_fold_out": {str(k): {"estimate": self.estimate(base, folds=[f for f in self.folds if f != k])[metric],
                                               **summ(f"loo{k}")} for k in self.folds},
               "wilcoxon": ({"p": float(wilcoxon(dd).pvalue), "n": int(len(dd)), "note": "units are not independent (secondary)"}
                            if len(dd) >= 6 and np.any(dd != 0) else {"p": None, "n": int(len(dd))})}
        res["unit_values_lost_in_replicates"] = boot["fails"][p][metric]
        if res["unit_values_lost_in_replicates"]:
            raise E10ProtocolGap(f"{p} {metric}: {res['unit_values_lost_in_replicates']} unit value(s) not computable inside bootstrap "
                                 "replicates (e.g. a resampled horizon without positives); the protocol does not specify this")
        if res["n_boot_completed"] != boot["n_boot_requested"] or res["seed_only"]["n_boot_completed"] != boot["n_boot_requested"]:
            raise E10ProtocolGap(f"{p} {metric}: only {res['n_boot_completed']} / {boot['n_boot_requested']} bootstrap replicates "
                                 "completed (the protocol does not specify incomplete replicates)")
        return res

    # -------------------------------------------------------------- descriptive
    def descriptive(self) -> dict:
        out = {}
        for arm in ARMS:
            per_b = {}
            for b in self.budgets:
                rows = [e for u in self.units.values() for e in u["json"]["arms_results"][arm]["evals"]
                        if e["budget"] == b and b in self.common_budgets(u)]
                f = lambda key: ({"mean": float(np.mean([r[key] for r in rows if r.get(key) is not None])),  # noqa: E731
                                  "sd": float(np.std([r[key] for r in rows if r.get(key) is not None], ddof=1)),
                                  "n": sum(r.get(key) is not None for r in rows)}
                                 if sum(r.get(key) is not None for r in rows) > 1 else None)
                per_b[str(b)] = {key: f(key) for key in ("mAP", "ap_h0.5", "ap_h1.0", "ap_h1.5", "train_positives", "videos_covered")}
                per_b[str(b)]["n_units_at_budget"] = len(rows)                 # denominator before NA removal (all units)
            hor = {}
            for h in HORIZONS:
                aucs = []
                for u in self.units.values():
                    bs = self.common_budgets(u)
                    ev = {e["budget"]: e.get(f"ap_h{h}") for e in u["json"]["arms_results"][arm]["evals"]}
                    vals = [ev[b] for b in bs]
                    if all(v is not None for v in vals):
                        aucs.append(auc_log2(bs, vals))
                hor[str(h)] = {"mean": float(np.mean(aucs)), "n": len(aucs)} if aucs else None
            out[arm] = {"per_budget": per_b, "auc_ap_per_horizon_mean": hor}
        return out


def _decide(r: dict, p_holm: float | None) -> str:
    if r["ci95"] is None:
        return "no evidence"
    if p_holm is not None and p_holm < 0.05 and r["ci95"][0] > 0:
        return "supported"
    if r["ci95"][1] < 0:
        return "harm"
    return "no evidence"


def analyse(run: Run, n_boot: int = N_BOOT, seed: int = BOOT_SEED, label: str | None = None,
            min_per_fold: int = MIN_VALID_PER_FOLD, min_total: int = MIN_VALID_TOTAL) -> dict:
    official = is_official(run)
    if label is None:
        label = LABEL_OFFICIAL if official else LABEL_UNVALIDATED
    if official and (label, n_boot, seed, min_per_fold, min_total) != (LABEL_OFFICIAL, N_BOOT, BOOT_SEED, MIN_VALID_PER_FOLD,
                                                                        MIN_VALID_TOTAL):
        raise E10InputError("an official analysis uses the registered label, bootstrap and minimum-unit settings only")
    if not official and label == LABEL_OFFICIAL:
        raise E10InputError("the official label requires a run that passed the official validation (load_run, OFFICIAL)")
    validation = dict(run.validation) if official else {"official": False}
    na = run.classify_na()
    if na["errors"]:
        raise E10ProtocolGap(f"NA not covered by the G1 rule (NA_COMMON_SEED) in {len(na['errors'])} unit(s), e.g. {na['errors'][0]}")
    excluded = frozenset((x["fold"], x["seed"]) for x in na["na_common_seed"])
    registered = {k: len([1 for kk, _ in run.units if kk == k]) for k in sorted({k for k, _ in run.units})}
    valid = {k: registered[k] - sum(1 for kk, _ in excluded if kk == k) for k in registered}
    mv = check_min_valid(valid, registered, min_per_fold, min_total)      # BEFORE any bootstrap / hypothesis test
    if not mv["ok"]:
        desc_run = Run.__new__(Run)                                        # descriptive statistics only (no estimand needed)
        desc_run.validation = run.validation
        desc_run.units, desc_run.budgets, desc_run.excluded = run.units, run.budgets, excluded
        desc_run.folds = sorted(registered)
        report = {"label": label, "validation": validation, "status": E10InsufficientValidUnits.code, "min_valid_check": mv,
                  "na_common_seed": na["na_common_seed"], "units_registered": len(run.units), "units_valid": mv["valid_total"],
                  "units_na_common_seed": len(excluded), "overlap": run.overlap(), "descriptive": desc_run.descriptive(),
                  "note": "not enough valid units for the registered analysis; this is NOT evidence for or against any hypothesis; "
                          "no bootstrap or hypothesis test was run",
                  "denominators": {"overlap": f"all {len(run.units)} registered units", "descriptive": "per budget: n reported"}}
        raise E10InsufficientValidUnits(f"valid units per fold {mv['valid_per_fold']}, total {mv['valid_total']} / "
                                        f"{mv['registered_total']} (need >= {min_per_fold} per fold and >= {min_total} in total); "
                                        f"failing folds {mv['folds_failing']}", report)
    run = Run(run.units, run.budgets, excluded, run.validation)       # synchronous exclusion for all arms; seeds never replaced
    ov = run.overlap()                                                # overlap decided BEFORE any effect is computed (all units)
    boot = run.bootstrap(n_boot, seed)
    prim = {q: run.summarise_pair(boot, (a, b), m) for q, (a, b, m) in PRIMARY.items()}
    sec = {q: run.summarise_pair(boot, (a, b), m) for q, (a, b, m) in SECONDARY.items()}
    for fam in (prim, sec):
        adj = holm({q: r["p"] for q, r in fam.items()})
        for q, r in fam.items():
            r["p_holm"] = adj[q]
            r["decision"] = _decide(r, adj[q])
    if ov["above_threshold"]:
        prim["P1"]["decision_statistical_descriptive_only"] = prim["P1"]["decision"]
        prim["P1"]["decision"] = "NOT_IDENTIFIABLE"
        prim["P1"]["note"] = ("J > 0.90: not identifiable in this configuration; no equivalence claim; no claim that U-H has no "
                              "value; CI / p are descriptive only")
    exh = {f"k{k}_s{s}": run.exhausted_at(u) for (k, s), u in run.units.items() if any(run.exhausted_at(u).values())}
    return {"label": label, "validation": validation, "units": len(run.units), "units_registered": len(run.units),
            "units_valid": len(run.valid_keys()), "units_na_common_seed": len(excluded), "na_common_seed": na["na_common_seed"],
            "min_valid_check": mv,
            "valid_units_per_fold": {str(k): len(run.seeds[k]) for k in run.folds},
            "denominators": {"inferential_mAP_AUC": "valid units (excluding NA_COMMON_SEED; final mAP also excludes exhausted units, "
                                                    "see excluded_units / n_units)",
                             "overlap": f"all {len(run.units)} registered units",
                             "descriptive": "per budget: n reported per statistic"},
            "folds": run.folds, "budgets": run.budgets,
            "overlap": ov, "overlap_evaluated_before_effects": True,
            "primary": prim, "secondary": sec, "descriptive": run.descriptive(),
            "exhaustion": exh, "na_points": run.na_points(), "bootstrap": {"n_boot": n_boot, "seed": seed, "unit": "evaluation videos within fold, "
                                                              "then seeds within fold; folds fixed strata"}}


def _check_official_report(res: dict) -> None:
    """A report carrying the official label is saved only if it comes from a validated run under the current code lock."""
    if res.get("label") != LABEL_OFFICIAL and not is_official(res):
        return
    if res.get("label") != LABEL_OFFICIAL or not is_official(res):
        raise E10InputError("inconsistent official report: label and validation record disagree; nothing written")
    from safedrive_v4.frame_al import r_runner as R
    if R.check_official()["lock_sha256"] != res["validation"].get("lock_sha256"):
        raise E10InputError("the report was validated under a different code lock; nothing written")


def write_insufficient_report(exc: E10InsufficientValidUnits, out_dir) -> Path:
    """Saves the descriptive report of a stopped analysis (analysis_insufficient_valid_units.json)."""
    _check_official_report(exc.report)
    out_dir = Path(out_dir)
    norm = str(out_dir.resolve()).replace("\\", "/")
    if any(f"/{x}" in norm for x in FORBIDDEN_OUT):
        raise SystemExit(f"refusing to write into a protected directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "analysis_insufficient_valid_units.json"
    p.write_text(json.dumps(exc.report, indent=1, default=float), encoding="utf-8")
    return p


def write_analysis(res: dict, out_dir) -> Path:
    _check_official_report(res)
    out_dir = Path(out_dir)
    norm = str(out_dir.resolve()).replace("\\", "/")
    if any(f"/{x}" in norm for x in FORBIDDEN_OUT):
        raise SystemExit(f"refusing to write the E10 analysis into a protected directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "analysis.json"
    p.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return p


def weighted_ap_parity_check(y, s, g) -> bool:
    """With unit weights, the weighted mAP equals nexar_map (the stored metric): used in tests."""
    from src.evaluation.metrics import nexar_map
    return abs(weighted_map(y, s, g, np.ones(len(y))) - nexar_map(y, s, g, list(HORIZONS))["mAP"]) < 1e-12 and \
        weighted_ap is not None
