"""Round 2 Appendix B: lockbox (LB, 20 %) and 4 development folds (DEV80) by video, stratified by label x light (§1).
Reads only the video ids, labels and light conditions (annotation file); no cache, no metric. Writes
experiments/v4/ai_core_benchmark/round2_split.json (never overwritten).

    python -m safedrive_v4.evaluation.round2_split
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

OUT = ROOT / "experiments/v4/ai_core_benchmark/round2_split.json"


def main() -> int:
    from src.data.dataset_loader import load_dataset
    from src.preprocessing.feature_cache import cache_path
    from src.utils.config import load_config, resolve
    if OUT.exists():
        raise SystemExit(f"{OUT} exists: never overwritten")
    sp = json.loads((ROOT / "data/processed/splits_full.json").read_text(encoding="utf-8"))
    held = set(sp["test"]) | set(sp.get("test_ext", []))
    c = load_config()
    fdir = resolve(c["paths"]["features_dir"])
    dev = sorted(v for v in sp["train"] + sp["val"] + sp.get("dev_new", []) if cache_path(fdir, v).exists())
    assert not (set(dev) & held)
    keep = set(dev)
    recs = {r.video_id: r for r in load_dataset(resolve(c["paths"]["annotations"]), resolve(c["paths"]["raw_dir"])) if r.video_id in keep}
    strata = defaultdict(list)
    for v in dev:
        strata[(int(recs[v].label), str(recs[v].meta.get("light_conditions")))].append(v)
    rng = np.random.default_rng(20261202)
    lb, dev80 = [], []
    for key in sorted(strata):
        vs = sorted(strata[key])
        if len(vs) < 5:
            dev80 += vs
            continue
        k = int(round(0.2 * len(vs)))
        pick = set(rng.choice(vs, k, replace=False).tolist())
        lb += [v for v in vs if v in pick]
        dev80 += [v for v in vs if v not in pick]
    lb, dev80 = sorted(lb), sorted(dev80)
    rng2 = np.random.default_rng(2026)
    folds = {}
    for key in sorted(strata):
        vs = sorted(v for v in strata[key] if v in set(dev80))
        perm = rng2.permutation(len(vs))
        for j, i in enumerate(perm):
            folds[vs[i]] = j % 4
    fold_lists = {str(k): sorted(v for v, f in folds.items() if f == k) for k in range(4)}
    h = lambda x: hashlib.sha256(json.dumps(x).encode()).hexdigest()  # noqa: E731
    res = {"lockbox": lb, "dev80": dev80, "dev80_folds": fold_lists,
           "sha256": {"lockbox": h(lb), "dev80": h(dev80), "folds": h(fold_lists)},
           "counts": {"lockbox": len(lb), "dev80": len(dev80), "folds": {k: len(v) for k, v in fold_lists.items()},
                      "strata": {f"{a}|{b}": len(v) for (a, b), v in sorted(strata.items())},
                      "lockbox_negative": sum(1 for v in lb if recs[v].label == 0),
                      "dev80_negative": sum(1 for v in dev80 if recs[v].label == 0)},
           "seeds": {"lockbox": 20261202, "folds": 2026}, "reads": "video ids, labels and light conditions only"}
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({"sha256": res["sha256"], "counts": res["counts"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
