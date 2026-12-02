"""N3-07A E9: re-run of the SECONDARY seed-only bootstrap with the registered 10,000 replicates.

Why: the protocol lock (`statistics.secondary`) registers "seed-only bootstrap 10000", but `n3_07a/analysis.py` computed the
seed-only reps inside the primary loop, i.e. with n_boot = 2000. This script recomputes ONLY that secondary analysis.

Fidelity to the original procedure:
  * same data (the 40 finished units, read through `analysis.Run`, which checks completeness + manifest sha);
  * same estimand (mean over folds of the within-fold mean paired difference) and the same `estimate` logic;
  * same resampling unit (seeds within each fold, evaluation videos fixed), same percentile CI and `boot_p`;
  * same seed (BOOT_SEED = 20261130) and the SAME random stream as `Run.compare`: every replicate first draws the per-fold
    video multiplicities (consumed, unused here) and then the per-fold seed draws. Hence replicates 1..2000 are identical to
    the seed-only replicates already stored in analysis.json, which is checked exactly (reproducibility check).

It never writes analysis.json, never re-runs units and never touches the primary analysis / Holm / decisions.
Output: <run_dir>/seed_only_bootstrap_10000.json

    python -m safedrive_v4.evaluation.e9_seed_only_bootstrap experiments/v4/e9_main
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from safedrive_v4.n3_07a.analysis import BOOT_SEED, EXPLORATORY, PRIMARY, Run, boot_p  # noqa: E402

N_REGISTERED = 10_000
N_ORIGINAL = 2_000
METRICS = ("auc", "final")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _estimate(R: Run, diffs: dict, seed_draw: dict) -> dict:
    """Identical to the `estimate` closure of Run.compare (all folds)."""
    res = {}
    for i, m in enumerate(METRICS):
        fm = []
        for k in R.folds:
            vals = [diffs[(k, s)][i] for s in seed_draw[k] if diffs[(k, s)][i] is not None]
            if vals:
                fm.append(np.mean(vals))
        res[m] = float(np.mean(fm)) if fm else None
    return res


def seed_only_reps(R: Run, a: str, b: str, n_boot: int, seed: int = BOOT_SEED) -> list[dict]:
    base = R.unit_diffs(a, b)
    rng = np.random.default_rng(seed)
    vids = {k: sorted(set(R.units[(k, R.seeds[k][0])]["_preds"]["video"])) for k in R.folds}
    reps = []
    for _ in range(n_boot):
        for k in R.folds:                                    # same draw order as Run.compare (video multiplicities first)
            rng.integers(0, len(vids[k]), len(vids[k]))
        sd = {k: list(rng.choice(R.seeds[k], len(R.seeds[k]), replace=True)) for k in R.folds}
        reps.append(_estimate(R, base, sd))
    return reps


def summarise(reps: list[dict], m: str) -> dict:
    v = np.array([r[m] for r in reps if r[m] is not None])
    if not len(v):
        return {"ci95": None, "p": None, "n_boot": 0}
    return {"ci95": [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))], "p": boot_p(v), "n_boot": int(len(v))}


def run(run_dir: str | Path) -> dict:
    run_dir = Path(run_dir)
    ana_path = run_dir / "analysis.json"
    ana = json.loads(ana_path.read_text(encoding="utf-8"))
    if ana.get("mode") != "MAIN":
        raise RuntimeError("expects the MAIN analysis")
    R = Run(run_dir)
    lock = json.loads(Path("experiments/v4/n3_07a_protocol_lock.json").read_text(encoding="utf-8"))
    out = {"what": "secondary seed-only bootstrap re-run with the registered number of replicates",
           "registered": lock["statistics"]["secondary"][0],
           "n_boot": N_REGISTERED, "seed": BOOT_SEED,
           "method": "resample seeds within each fold with replacement (evaluation videos fixed); folds fixed strata; "
                     "estimand = mean over folds of within-fold mean paired difference; percentile 95 % CI; "
                     "p = 2*min(P*(d<=0), P*(d>=0)); random stream identical to analysis.Run.compare",
           "inputs": {"run_manifest_sha256": _sha(run_dir / "run_manifest.json"),
                      "analysis_json_sha256": _sha(ana_path),
                      "units_sha256": hashlib.sha256("".join(_sha(p) for p in sorted(run_dir.glob("unit_k*_s*")))
                                                     .encode()).hexdigest(),
                      "analysis_py_sha256": _sha(Path("safedrive_v4/n3_07a/analysis.py")),
                      "script_sha256": _sha(Path(__file__))},
           "comparisons": {}, "reproducibility": {}}
    for fam_name, fam in (("primary", PRIMARY), ("exploratory", EXPLORATORY)):
        for q, (a, b) in fam.items():
            reps = seed_only_reps(R, a, b, N_REGISTERED)
            entry = {"family": fam_name, "a": a, "b": b}
            for m in METRICS:
                old = ana[fam_name][q][m]["seed_only"]
                first = summarise(reps[:N_ORIGINAL], m)
                same = (first["n_boot"] == old["n_boot"] and first["p"] == old["p"]
                        and np.allclose(first["ci95"], old["ci95"], rtol=0, atol=1e-12))
                out["reproducibility"][f"{q}.{m}"] = same
                if not same:
                    raise RuntimeError(f"{q}.{m}: first {N_ORIGINAL} replicates do not reproduce analysis.json ({first} vs {old})")
                entry[m] = {"estimate": ana[fam_name][q][m]["estimate"],
                            "seed_only_10000": summarise(reps, m),
                            "seed_only_2000_analysis_json": old}
            out["comparisons"][q] = entry
    out["all_reproduced"] = all(out["reproducibility"].values())
    return out


def main(argv=None) -> None:
    run_dir = Path((argv or sys.argv[1:])[0])
    res = run(run_dir)
    dst = run_dir / f"seed_only_bootstrap_{N_REGISTERED}.json"
    dst.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({q: {m: c[m]["seed_only_10000"] for m in METRICS} for q, c in res["comparisons"].items()}, indent=1))
    print("all_reproduced", res["all_reproduced"], "->", dst)


if __name__ == "__main__":
    main()
