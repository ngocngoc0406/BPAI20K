"""B4: statistical analysis of an E9 run directory (protocol lock §6 + amendments A4 / A5).

Estimand (conditional on the dataset): Delta = mean over evaluation folds of (mean over seeds of the paired unit difference
A - B), for AUC-mAP (trapezoid over log2(budget), normalised by the log2 range) and final mAP (largest registered budget).
Dependence: seeds of one fold share the candidate pool and the evaluation set; folds share pool videos. Folds are therefore kept
as fixed strata (never resampled, never treated as replicates); within each fold the bootstrap resamples (i) the seeds and (ii)
the evaluation VIDEOS (one multiplicity vector per fold and replicate, applied to every seed and strategy), and the metric is
recomputed from the stored predictions with weighted AP. Given the dataset, fold estimates are independent (disjoint evaluation
videos, distinct seed keys), so stratified resampling is valid for this conditional estimand; it does NOT cover variation over
other datasets / pools (stated limitation).
p = min(1, 2 min(P*(D <= 0), P*(D >= 0))); Holm over the primary family {Q1, Q2}; Holm separately for the exploratory family.
Secondary: seed-only bootstrap (videos fixed) and a Wilcoxon signed-rank test on the unit differences (dependence noted).
Also: per-fold results, leave-one-fold-out, learning curves (overall, per fold, per horizon), cost vs quality.
Usage: python -m safedrive_v4.n3_07a.analysis <run_dir> [--boot 2000]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from safedrive_v4.n3_07a.evaluation import HORIZONS, weighted_map  # noqa: E402

PRIMARY = {"Q1": ("I2_uncertainty", "I1_random"), "Q2": ("I6_unc_div_rar", "I1_random")}
EXPLORATORY = {"I3_vs_I1": ("I3_diversity", "I1_random"), "I4_vs_I1": ("I4_class_balanced", "I1_random"),
               "I5_vs_I1": ("I5_unc_div", "I1_random"), "Q3a_I5_vs_I2": ("I5_unc_div", "I2_uncertainty"),
               "Q3b_I6_vs_I2": ("I6_unc_div_rar", "I2_uncertainty")}
NONINF_MARGIN = -0.010
BOOT_SEED = 20261130


def auc_log2(budgets, values) -> float | None:
    b = np.asarray(budgets, float)
    v = np.asarray(values, float)
    if len(b) < 2 or not np.all(np.isfinite(v)):
        return None
    x = np.log2(b)
    return float(np.trapezoid(v, x) / (x[-1] - x[0]))


def holm(pvals: dict) -> dict:
    """Holm step-down adjusted p-values (monotone, capped at 1)."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, run, out = len(items), 0.0, {}
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def boot_p(d: np.ndarray) -> float:
    d = np.asarray(d, float)
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))


class Run:
    def __init__(self, run_dir: str | Path):
        self.dir = Path(run_dir)
        self.manifest = json.loads((self.dir / "run_manifest.json").read_text(encoding="utf-8"))
        msha = __import__("hashlib").sha256((self.dir / "run_manifest.json").read_bytes()).hexdigest()
        self.units = {}
        for p in sorted(self.dir.glob("unit_k*_s*.json")):
            u = json.loads(p.read_text(encoding="utf-8"))
            if not u.get("complete") or u.get("manifest_sha256") != msha:
                raise RuntimeError(f"{p.name}: incomplete or from another manifest")
            pr = np.load(self.dir / f"{p.stem}_preds.npz", allow_pickle=False)
            u["_preds"] = {k: pr[k] for k in pr.files}
            self.units[(u["eval_fold"], u["seed"])] = u
        cfg = self.manifest["config"]
        self.budgets, self.strategies = cfg["budgets"], cfg["strategies"]
        self.folds = sorted({k for k, _ in self.units})
        self.seeds = {k: sorted(s for kk, s in self.units if kk == k) for k in self.folds}
        for (k, s), u in self.units.items():                         # evaluation set identical across seeds of a fold
            assert u["eval_set_sha256"] == self.units[(k, self.seeds[k][0])]["eval_set_sha256"], "evaluation set differs within fold"

    # --------------------------------------------------------------- per unit
    def common_budgets(self, u) -> list:
        ex = [r["exhausted_at"] for r in u["strategies"].values() if r["exhausted_at"] is not None]
        return [b for b in self.budgets if not ex or b < min(ex)]                      # amendment A5

    def unit_values(self, u, strat, weights=None, horizon=None) -> tuple[float | None, float | None]:
        """(AUC-mAP, final mAP) of one strategy in one unit, optionally with evaluation-window weights."""
        bs = self.common_budgets(u)
        ev = {e["budget"]: e for e in u["strategies"][strat]["evals"]}
        y, g = u["_preds"]["y"], u["_preds"]["g"]
        vals = []
        for b in bs:
            if ev[b]["mAP"] is None:                                 # amendment A4: NA
                return None, None
            p = u["_preds"][f"{strat}|{b}"]
            if horizon is not None:
                keep = (g == f"h{horizon}") | (g == "neg")
                w = (weights if weights is not None else np.ones(len(y)))[keep]
                from safedrive_v4.n3_07a.evaluation import weighted_ap
                vals.append(weighted_ap(y[keep], p[keep], w))
            elif weights is None:
                vals.append(ev[b]["mAP"])
            else:
                vals.append(weighted_map(y, p, g, weights))
        final = vals[-1] if bs and bs[-1] == self.budgets[-1] else None
        return auc_log2(bs, vals), final

    def unit_diffs(self, a, b, weights_by_fold=None, horizon=None) -> dict:
        out = {}
        for (k, s), u in self.units.items():
            w = None
            if weights_by_fold is not None:
                vw = weights_by_fold[k]
                w = np.array([vw[v] for v in u["_preds"]["video"]], float)
            A, B = self.unit_values(u, a, w, horizon), self.unit_values(u, b, w, horizon)
            out[(k, s)] = (None if A[0] is None or B[0] is None else A[0] - B[0],
                           None if A[1] is None or B[1] is None else A[1] - B[1])
        return out

    # --------------------------------------------------------------- comparisons
    def compare(self, a: str, b: str, n_boot: int = 2000, seed: int = BOOT_SEED) -> dict:
        from scipy.stats import wilcoxon
        base = self.unit_diffs(a, b)
        excluded = {m: [f"k{k}s{s}" for (k, s), d in base.items() if d[i] is None] for i, m in enumerate(("auc", "final"))}

        def estimate(diffs, seed_draw=None, folds=None):
            res = {}
            for i, m in enumerate(("auc", "final")):
                fm = []
                for k in (folds or self.folds):
                    ss = seed_draw[k] if seed_draw else self.seeds[k]
                    vals = [diffs[(k, s)][i] for s in ss if diffs[(k, s)][i] is not None]
                    if vals:
                        fm.append(np.mean(vals))
                res[m] = float(np.mean(fm)) if fm else None
            return res

        point = estimate(base)
        per_fold_point = {k: estimate(base, folds=[k]) for k in self.folds}
        rng = np.random.default_rng(seed)
        vids = {k: sorted(set(self.units[(k, self.seeds[k][0])]["_preds"]["video"])) for k in self.folds}
        reps = {"all": [], "seed_only": [], **{f"fold{k}": [] for k in self.folds}, **{f"loo{k}": [] for k in self.folds}}
        for _ in range(n_boot):
            wbf = {}
            for k in self.folds:
                cnt = np.bincount(rng.integers(0, len(vids[k]), len(vids[k])), minlength=len(vids[k]))
                wbf[k] = dict(zip(vids[k], cnt.astype(float)))
            sd = {k: list(rng.choice(self.seeds[k], len(self.seeds[k]), replace=True)) for k in self.folds}
            d = self.unit_diffs(a, b, wbf)
            reps["all"].append(estimate(d, sd))
            reps["seed_only"].append(estimate(base, sd))
            for k in self.folds:
                reps[f"fold{k}"].append(estimate(d, sd, [k]))
                reps[f"loo{k}"].append(estimate(d, sd, [f for f in self.folds if f != k]))

        def summ(key, m):
            v = np.array([r[m] for r in reps[key] if r[m] is not None])
            if not len(v):
                return {"ci95": None, "p": None, "n_boot": 0}
            return {"ci95": [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))], "p": boot_p(v), "n_boot": int(len(v))}

        res = {"a": a, "b": b, "point": point, "excluded_units": excluded, "n_units": len(self.units)}
        for m in ("auc", "final"):
            res[m] = {"estimate": point[m], **summ("all", m), "seed_only": summ("seed_only", m)}
            dd = np.array([d[0 if m == "auc" else 1] for d in base.values() if d[0 if m == "auc" else 1] is not None])
            res[m]["wilcoxon"] = ({"p": float(wilcoxon(dd).pvalue), "n": int(len(dd)), "note": "units are not independent"}
                                  if len(dd) >= 6 and np.any(dd != 0) else {"p": None, "n": int(len(dd))})
            def _sd(k, i=(0 if m == "auc" else 1)):
                v = [base[(k, s)][i] for s in self.seeds[k] if base[(k, s)][i] is not None]
                return float(np.std(v, ddof=1)) if len(v) > 1 else None
            res[m]["per_fold"] = {k: {"estimate": per_fold_point[k][m], **summ(f"fold{k}", m), "sd_over_seeds": _sd(k)}
                                  for k in self.folds}
            res[m]["leave_one_fold_out"] = {k: {"estimate": estimate(base, folds=[f for f in self.folds if f != k])[m], **summ(f"loo{k}", m)}
                                            for k in self.folds} if len(self.folds) > 1 else {}
        res["per_horizon_auc"] = {h: estimate(self.unit_diffs(a, b, horizon=h))["auc"] for h in HORIZONS}
        return res

    # --------------------------------------------------------------- curves and cost
    def curves(self) -> dict:
        out = {}
        for st in self.strategies:
            mat = {b: [] for b in self.budgets}
            per_fold = {k: {b: [] for b in self.budgets} for k in self.folds}
            hor = {h: {b: [] for b in self.budgets} for h in HORIZONS}
            found = {b: [] for b in self.budgets}
            for (k, s), u in self.units.items():
                r = u["strategies"][st]
                for e in r["evals"]:
                    if e["mAP"] is not None:
                        mat[e["budget"]].append(e["mAP"])
                        per_fold[k][e["budget"]].append(e["mAP"])
                        for h in HORIZONS:
                            hor[h][e["budget"]].append(e[f"ap_h{h}"])
                    found[e["budget"]].append(e["train_positives"])
            f = lambda xs: {"mean": float(np.mean(xs)), "sd": float(np.std(xs, ddof=1)) if len(xs) > 1 else None, "n": len(xs)} if xs else None  # noqa: E731
            out[st] = {"mAP": {b: f(v) for b, v in mat.items()}, "per_fold": {k: {b: f(v) for b, v in d.items()} for k, d in per_fold.items()},
                       "per_horizon": {h: {b: f(v) for b, v in d.items()} for h, d in hor.items()},
                       "risk_frames_labelled": {b: f(v) for b, v in found.items()}}
        return out

    def cost_quality(self, curves: dict) -> dict:
        """Frames needed (log-linear interpolation of the mean curve) to reach the random strategy's mean mAP at the largest budget."""
        ref = curves["I1_random"]["mAP"][self.budgets[-1]]
        out = {"reference": "I1_random mean mAP at the largest budget", "target_mAP": ref["mean"] if ref else None, "frames_to_target": {}}
        if not ref:
            return out
        for st, c in curves.items():
            xs = [(b, c["mAP"][b]["mean"]) for b in self.budgets if c["mAP"][b]]
            hit = None
            for (b0, m0), (b1, m1) in zip(xs, xs[1:]):
                if m0 < ref["mean"] <= m1:
                    hit = float(2 ** (np.log2(b0) + (ref["mean"] - m0) / (m1 - m0) * (np.log2(b1) - np.log2(b0))))
                    break
            if hit is None and xs and xs[0][1] >= ref["mean"]:
                hit = float(xs[0][0])
            out["frames_to_target"][st] = hit
        return out


def analyse(run_dir: str | Path, n_boot: int = 2000) -> dict:
    R = Run(run_dir)
    prim = {q: R.compare(a, b, n_boot) for q, (a, b) in PRIMARY.items() if a in R.strategies and b in R.strategies}
    expl = {q: R.compare(a, b, n_boot) for q, (a, b) in EXPLORATORY.items() if a in R.strategies and b in R.strategies}
    for fam in (prim, expl):
        ps = {q: r["auc"]["p"] for q, r in fam.items() if r["auc"]["p"] is not None}
        adj = holm(ps)
        for q, r in fam.items():
            r["auc"]["p_holm"] = adj.get(q)
    dec = {}
    if "Q1" in prim:
        r = prim["Q1"]["auc"]
        dec["Q1"] = ("supported" if r["p_holm"] is not None and r["p_holm"] < 0.05 and r["ci95"][0] > 0 else
                     "harm" if r["ci95"] and r["ci95"][1] < 0 else "no evidence")
    if "Q2" in prim:
        r, f = prim["Q2"]["auc"], prim["Q2"]["final"]
        nonin = f["ci95"] is not None and f["ci95"][0] > NONINF_MARGIN
        dec["Q2"] = ("supported" if r["p_holm"] is not None and r["p_holm"] < 0.05 and r["ci95"][0] > 0 and nonin else
                     "harm" if r["ci95"] and r["ci95"][1] < 0 else "no evidence")
        dec["Q2_final_noninferior"] = nonin
    if str(R.manifest.get("mode", "")).startswith("PILOT"):
        dec = {k: f"PILOT - not evidence (rule output would be: {v})" for k, v in dec.items()}
    curves = R.curves()
    return {"run": str(run_dir), "mode": R.manifest["mode"], "primary_u": R.manifest["primary_u"], "folds": R.folds,
            "units": len(R.units), "budgets": R.budgets, "primary": prim, "exploratory": expl, "decisions": dec,
            "curves": curves, "cost_quality": R.cost_quality(curves),
            "exhaustion_units": sum(1 for u in R.units.values() if any(r["exhausted_at"] for r in u["strategies"].values())),
            "notes": ["folds are fixed strata; conditional on the dataset", "Wilcoxon treats units as independent (they are not)"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    res = analyse(a.run_dir, a.boot)
    out = Path(a.run_dir) / "analysis.json"
    out.write_text(json.dumps(res, indent=1, default=lambda o: float(o) if isinstance(o, np.floating) else str(o)), encoding="utf-8")
    print(json.dumps({"mode": res["mode"], "units": res["units"], "decisions": res["decisions"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
