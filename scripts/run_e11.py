"""E11 runner / lock / analysis (docs/N3_07A_E11_PREREGISTRATION.md).

  python scripts/run_e11.py lock       write experiments/v4/e11/e11_lock.json (sha256 of the code + preregistration); refuses to overwrite
  python scripts/run_e11.py run        run every missing unit (verifies the lock first; never overwrites a unit)
  python scripts/run_e11.py analyse    registered analysis -> experiments/v4/e11/analysis.json
"""
from __future__ import annotations

import ctypes
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safedrive_v4.n3_ext import e11  # noqa: E402

OUT = ROOT / e11.OUT
LOCK = OUT / "e11_lock_v2.json"     # v2: same code moved to safedrive_v4/n3_ext (see code_as_run/README.md)
LOCKED = ["safedrive_v4/n3_ext/e11.py", "safedrive_v4/n3_ext/hard_groups.py", "docs/N3_07A_E11_PREREGISTRATION.md",
          "scripts/run_e11.py"]


def _fsha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def lock():
    if LOCK.exists():
        sys.exit("lock exists; not overwritten")
    OUT.mkdir(parents=True, exist_ok=True)
    LOCK.write_text(json.dumps({"files": {f: _fsha(ROOT / f) for f in LOCKED}}, indent=1), encoding="utf-8")
    print("locked", LOCK)


def verify():
    lk = json.loads(LOCK.read_text(encoding="utf-8"))
    bad = [f for f, h in lk["files"].items() if _fsha(ROOT / f) != h]
    if bad:
        sys.exit(f"locked files changed: {bad}")
    return _fsha(LOCK)


def run():
    lsha = verify()
    from safedrive_v4.n3_07a.data import FrameStudy
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)       # keep awake, this process only
    study = FrameStudy()
    hg = e11.fit_groups(study)
    for k in e11.FOLDS:
        for s in e11.SEEDS:
            jp, npz = OUT / f"unit_k{k}_s{s}.json", OUT / f"unit_k{k}_s{s}_preds.npz"
            if jp.exists():
                continue
            res, preds = e11.run_unit(study, hg, k, s)
            res["lock_sha256"], res["thresholds"] = lsha, hg.q
            buf = io.BytesIO()
            np.savez_compressed(buf, **preds)
            npz.write_bytes(buf.getvalue())
            jp.write_text(json.dumps(res, indent=1), encoding="utf-8")
            print(f"k{k} s{s} {res['seconds']} s", {a: round(e11.auc_map(v["evals"]) or float("nan"), 4) for a, v in res["arms"].items()},
                  flush=True)


def _boot(d: np.ndarray, folds: np.ndarray, n=10000, seed=20261203):
    rng = np.random.default_rng(seed)
    idx = {f: np.flatnonzero(folds == f) for f in np.unique(folds)}
    bs = np.empty(n)
    for i in range(n):
        bs[i] = np.mean(np.concatenate([d[rng.choice(ix, len(ix))] for ix in idx.values()]))
    est = float(d.mean())
    lo, hi = np.quantile(bs, [0.025, 0.975])
    p = float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))
    return {"estimate": est, "ci95": [float(lo), float(hi)], "p": max(p, 1 / n)}


def _holm(ps: dict) -> dict:
    keys = sorted(ps, key=ps.get)
    m, out, run_max = len(keys), {}, 0.0
    for i, k in enumerate(keys):
        run_max = max(run_max, min(1.0, (m - i) * ps[k]))
        out[k] = run_max
    return out


def analyse():
    verify()
    units = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT.glob("unit_k*_s*.json"))]
    excluded = [f"k{u['fold']}_s{u['seed']}" for u in units if any(e11.auc_map(u["arms"][a]["evals"]) is None for a in e11.ARMS)]
    units = [u for u in units if f"k{u['fold']}_s{u['seed']}" not in excluded]
    folds = np.array([u["fold"] for u in units])
    auc = {a: np.array([e11.auc_map(u["arms"][a]["evals"]) for u in units]) for a in e11.ARMS}
    rh = {a: np.array([u["arms"][a]["evals"][-1]["recall_fpr10_hard"] for u in units], float) for a in e11.ARMS}
    comps = {"P1": auc["mi"] - auc["top_p"], "P2": rh["hard_quota"] - rh["top_p"],
             "S1": auc["hard_quota"] - auc["top_p"], "S2": auc["mi"] - auc["random"], "S3": rh["mi"] - rh["top_p"]}
    res = {k: _boot(v, folds) for k, v in comps.items()}
    for fam in (("P1", "P2"), ("S1", "S2", "S3")):
        h = _holm({k: res[k]["p"] for k in fam})
        for k in fam:
            r = res[k]
            r["p_holm"] = h[k]
            r["decision"] = ("SUPPORTED" if r["p_holm"] < 0.05 and r["ci95"][0] > 0 else
                             "HARMFUL" if r["ci95"][1] < 0 else "NO_EVIDENCE")
    desc = {}
    for a in e11.ARMS:
        ev = [u["arms"][a]["evals"] for u in units]
        desc[a] = {"auc_map": float(auc[a].mean()), "recall_hard_3200": float(np.nanmean(rh[a])),
                   "recall_all_3200": float(np.mean([e[-1]["recall_fpr10"] for e in ev])),
                   "mAP_by_budget": {b: float(np.mean([e[i]["mAP"] for e in ev])) for i, b in enumerate(e11.BUDGETS)},
                   "train_pos_3200": float(np.mean([e[-1]["train_pos"] for e in ev])),
                   "train_hard_3200": float(np.mean([e[-1]["train_hard"] for e in ev]))}
    out = {"label": "E11 registered analysis (simulation, Nexar dev labels)", "units": len(units), "excluded": excluded,
           "comparisons": res, "descriptive": desc}
    (OUT / "analysis.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"lock": lock, "run": run, "analyse": analyse}[sys.argv[1]]()
