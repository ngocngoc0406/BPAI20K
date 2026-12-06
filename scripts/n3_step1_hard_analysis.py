"""N3-07A step 1: descriptive hard-image analysis of the finished E10 run (dev only, no new model, no held-out).

A. Which K2 hard groups do Random / Top-p / U-H put into the labelled set (vs the pool base rate)?
B. Where do the final models (budget 3200) still fail? Per-group ROC-AUC and recall at a fold-wide threshold (FPR 10 %).

Descriptive / exploratory only: E10 artifacts are read, never modified; this is not a preregistered test.
Output: experiments/v4/n3_step1/summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safedrive_v4.n3_ext.hard_groups import GROUPS, GROUP_VI, HardGroups, raw_proxies  # noqa: E402
from safedrive_v4.n3_07a.data import FrameStudy  # noqa: E402

E10 = ROOT / "experiments/v4/e10_main"
OUT = ROOT / "experiments/v4/n3_step1"
ARMS = ("random", "top_p", "uh")
BUDGETS = (800, 3200)
FPR = 0.10


def main():
    study = FrameStudy()
    ref = study.frames(study.dev, min_step=10)                        # all dev keyframes with t >= 1 s, label-free
    raw = raw_proxies(study, ref.video_id, ref.step)
    hg = HardGroups.fit(raw)
    G = hg.assign(raw)
    G.index = ref.frame_id.values
    status = study.status_table(ref)
    pos = (status == "interval_positive")

    pools = {}
    for k in (1, 2, 3, 4):
        cand, _ = study.candidate_pool(k, "S")
        pools[k] = list(cand.frame_id)

    comp = {a: {b: [] for b in BUDGETS} for a in ARMS}
    comp_pos = {a: {b: [] for b in BUDGETS} for a in ARMS}
    base, base_pos = [], []
    ev_rows = []
    for jf in sorted(E10.glob("r_unit_k*_s*.json")):
        u = json.loads(jf.read_text(encoding="utf-8"))
        k = u["eval_fold"]
        P = G.loc[pools[k]]
        base.append(P.mean())
        base_pos.append(G.loc[[f for f in pools[k] if pos[f]]].mean())
        for a in ARMS:
            sel = u["arms_results"][a]["selected"]
            for b in BUDGETS:
                ids = sel[:b]
                comp[a][b].append(G.loc[ids].mean())
                comp_pos[a][b].append(pd.Series(np.mean([pos[f] for f in ids]), index=["dangerous"]))
        z = np.load(jf.with_name(u["eval_predictions_file"]), allow_pickle=True)
        ev = study.eval_windows(k)
        assert [s.video_id for s in ev] == list(z["video"]) and np.array_equal([s.label for s in ev], z["y"])
        steps = [int(round(s.t_end * 10)) for s in ev]
        EG = hg.assign(raw_proxies(study, z["video"], steps))
        y = z["y"].astype(int)
        for a in ARMS:
            p = z[f"{a}|3200"].astype(float)
            if not np.isfinite(p).all():
                continue
            thr = np.quantile(p[y == 0], 1 - FPR)
            for g in ("all",) + GROUPS:
                m = np.ones(len(y), bool) if g == "all" else EG[g].values
                yy, pp = y[m], p[m]
                if yy.sum() < 3 or (yy == 0).sum() < 3:
                    continue
                ev_rows.append({"unit": jf.stem, "arm": a, "group": g, "auc": roc_auc_score(yy, pp),
                                "recall_fpr10": float((pp[yy == 1] >= thr).mean()), "n_pos": int(yy.sum()), "n_neg": int((yy == 0).sum())})

    def avg(lst):
        return pd.concat(lst, axis=1).mean(axis=1)

    A = pd.DataFrame({"pool_all": avg(base), "pool_dangerous": avg(base_pos)})
    for a in ARMS:
        for b in BUDGETS:
            A[f"{a}@{b}"] = avg(comp[a][b])
    D = {f"{a}@{b}": float(avg(comp_pos[a][b]).iloc[0]) for a in ARMS for b in BUDGETS}
    E = pd.DataFrame(ev_rows)
    B = E.groupby(["group", "arm"]).agg(auc=("auc", "mean"), recall_fpr10=("recall_fpr10", "mean"), n_pos=("n_pos", "mean"),
                                        n_neg=("n_neg", "mean"), units=("unit", "nunique")).reset_index()
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"label": "N3-07A step 1, exploratory, dev only (E10 artifacts read-only)", "thresholds": hg.q,
           "n_reference_frames": len(ref), "group_names_vi": GROUP_VI,
           "A_composition_share": A.round(4).to_dict(), "A_dangerous_share": D,
           "B_eval_by_group": B.round(4).to_dict("records")}
    (OUT / "summary.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    pd.set_option("display.width", 200)
    print(A.round(3))
    print(D)
    print(B.pivot(index="group", columns="arm", values=["auc", "recall_fpr10"]).round(3))
    print(B[B.arm == "uh"][["group", "n_pos", "n_neg"]].round(1))


if __name__ == "__main__":
    main()
