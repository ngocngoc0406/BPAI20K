"""N3-07A step 3 (exploratory, dev only): does "find more like this" surface dangerous frames, including perception-hard ones?

For each pool (folds 1-4, track S), query = known dangerous frames (all / perception-hard H), k = 10 neighbours from other videos.
Report: share of neighbours that are dangerous (vs the pool base rate), and for H queries the share inside H that is dangerous
(vs the H base rate). Labels are used ONLY to score the retrieved lists (simulation oracle). Output experiments/v4/n3_step3/summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safedrive_v4.n3_ext import e11  # noqa: E402
from safedrive_v4.frame_al.dev_pool import pool_candidates  # noqa: E402
from safedrive_v4.n3_ext.hard_groups import raw_proxies  # noqa: E402
from safedrive_v4.n3_ext.similar import SimilarFrames  # noqa: E402
from safedrive_v4.n3_07a import labels as L  # noqa: E402
from safedrive_v4.n3_07a.data import FrameStudy  # noqa: E402

K = 10
NQ = 300


def main():
    study = FrameStudy()
    hg = e11.fit_groups(study)
    rng = np.random.default_rng(7)
    rows = []
    for fold in e11.FOLDS:
        cs, oracle, _ = pool_candidates(study, fold, "S", check_features=False)
        tab = cs.table
        y = np.array([L.label_of(oracle._status[f]) == 1 for f in tab.frame_id])
        H = hg.assign(raw_proxies(study, tab.video_id, tab.step))[list(e11.HARD)].any(axis=1).values
        sf = SimilarFrames(cs.X, tab.frame_id, tab.video_id)
        pos = {f: i for i, f in enumerate(tab.frame_id)}
        for name, mask in (("dangerous_all", y), ("dangerous_hard", y & H)):
            q = rng.choice(np.flatnonzero(mask), min(NQ, int(mask.sum())), replace=False)
            hit, hit_h, in_h = [], [], []
            for i in q:
                nb = [pos[f] for f, _ in sf.query(tab.frame_id[i], K)]
                hit.append(y[nb].mean())
                in_h.append(H[nb].mean())
                hh = [j for j in nb if H[j]]
                if hh:
                    hit_h.append(y[hh].mean())
            rows.append({"fold": fold, "query": name, "n_queries": len(q), "neighbour_dangerous": float(np.mean(hit)),
                         "base_dangerous": float(y.mean()), "neighbour_in_H": float(np.mean(in_h)), "base_H": float(H.mean()),
                         "neighbour_dangerous_within_H": float(np.mean(hit_h)) if hit_h else None,
                         "base_dangerous_within_H": float(y[H].mean())})
        print(rows[-2:], flush=True)
    out = {"label": "N3-07A step 3, exploratory, dev only", "k": K, "rows": rows}
    for name in ("dangerous_all", "dangerous_hard"):
        r = [x for x in rows if x["query"] == name]
        out[name] = {k: float(np.mean([x[k] for x in r if x[k] is not None])) for k in r[0] if k not in ("fold", "query")}
    d = ROOT / "experiments/v4/n3_step3"
    d.mkdir(parents=True, exist_ok=True)
    (d / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("dangerous_all", "dangerous_hard")}, indent=1))


if __name__ == "__main__":
    main()
