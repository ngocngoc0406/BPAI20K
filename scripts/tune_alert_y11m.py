"""Dev-only: re-tune the alarm logic (k consecutive steps, EMA alpha; thresholds from FA/h budgets) for V3 on yolo11m features,
and compare with V3 on yolov8n features at the same FA/h budgets.

  python -m scripts.tune_alert_y11m

(k, alpha) is chosen by NESTED cross-validation over the study's 5 video folds: for each outer fold, the pair that maximises
S = mean recall@{5,10,20} FA/h on the other 4 folds is applied to that fold. Both arms get the same treatment, and the product
setting (k=3, alpha=1) is reported too. Thresholds follow the existing protocol (lowest threshold whose FA/h on the scored
videos is <= budget). Held-out data is never loaded; src/ is not modified.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from compare_y11m_v3 import ALPHA, GROUPS, K, LABELS, W, make_study  # noqa: E402
from src.evaluation.streaming import evaluate_at, ema, per_video_table, score_from_table  # noqa: E402

EXP = ROOT / "data/n3_night/exp_y11m"
KS = [1, 2, 3, 4, 5, 6]
ALPHAS = [1.0, 0.7, 0.5, 0.35, 0.2]
LEVELS = np.r_[np.linspace(0.80, 1.0, 161)]


def oof_streams(name, fdir):
    cache = EXP / f"oof_{name}.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    st = make_study(fdir)
    assert not st.test and not st.test_ext
    r = st.run(GROUPS, W, LABELS)
    obj = dict(streams=r["streams"], fold={v: st.fold[v] for v in st.dev},
               recs={v: (st.recs[v].label, st.recs[v].time_of_event, st.recs[v].meta.get("light_conditions")) for v in st.dev})
    cache.write_bytes(pickle.dumps(obj))
    return obj


class Rec:
    def __init__(self, t):
        self.label, self.time_of_event, self.light = t


def tables(obj):
    recs = {v: Rec(t) for v, t in obj["recs"].items()}
    out = {}
    for k in KS:
        for a in ALPHAS:
            neg = np.concatenate([ema(np.asarray(s["score"], float), a) for v, s in obj["streams"].items() if recs[v].label == 0])
            grid = np.unique(np.r_[np.quantile(neg, LEVELS), [neg.max() + 1e-6]])
            grid = np.interp(np.linspace(0, len(grid) - 1, len(LEVELS) + 1), np.arange(len(grid)), grid)  # fixed length, increasing
            out[(k, a)] = per_video_table(obj["streams"], recs, grid, k, W, a)
    return out, recs


def nested(tabs, fold, ids):
    """Per outer fold, pick (k, alpha) on the other folds; assemble a mixed per-video table (rows indexed by grid level)."""
    f = np.array([fold[v] for v in ids])
    choice, rows = {}, {}
    for o in range(5):
        w = (f != o).astype(float)
        best = max(tabs, key=lambda c: score_from_table(tabs[c], w))
        choice[o] = best
    base = tabs[(K, ALPHA)]
    mixed = {key: base[key].copy() if isinstance(base[key], np.ndarray) else list(base[key]) for key in base}
    for i in range(len(ids)):
        c = tabs[choice[f[i]]]
        mixed["fa"][i], mixed["hit"][i] = c["fa"][i], c["hit"][i]
    return mixed, choice


def recalls(tab):
    return [round(score_from_table(tab, budgets=(b,)), 3) for b in (5, 10, 20)]


def edr(obj, recs, k, a, budget=10):
    """EDR at the FA/h budget for a single (k, alpha), thresholds as in the protocol."""
    tab = tables_single(obj, recs, k, a)
    fah = tab["fa"][~tab["is_pos"]].sum(0) / tab["hours"][~tab["is_pos"]].sum()
    j = np.where(fah <= budget)[0][0]
    r = evaluate_at(obj["streams"], recs, float(tab["grid"][j]), k, W, a)
    return {x: round(r[f"edr@{x}s"], 3) for x in ("1", "2", "3")} | {"median_lead_s": round(r["median_lead_s"], 2), "fa_per_hour": round(r["fa_per_hour"], 2)}


_single = {}


def tables_single(obj, recs, k, a):
    return _single[(id(obj), k, a)]


def main():
    arms = {"A_yolov8n": oof_streams("A_yolov8n", "data/processed/features"),
            "B_yolo11m": oof_streams("B_yolo11m", "data/processed/features_y11m")}
    ids = None
    res, tabs_all, recs_all = {}, {}, {}
    for name, obj in arms.items():
        tabs, recs = tables(obj)
        for key, t in tabs.items():
            _single[(id(obj), *key)] = t
        ids = tabs[(K, ALPHA)]["ids"] if ids is None else ids
        assert tabs[(K, ALPHA)]["ids"] == ids, "arms must score the same videos in the same order"
        mixed, choice = nested(tabs, obj["fold"], ids)
        full_best = max(tabs, key=lambda c: score_from_table(tabs[c]))
        tabs_all[name], recs_all[name] = dict(product=tabs[(K, ALPHA)], tuned=mixed), recs
        res[name] = dict(
            product=dict(k=K, alpha=ALPHA, S=round(score_from_table(tabs[(K, ALPHA)]), 3), recall_5_10_20=recalls(tabs[(K, ALPHA)]),
                         edr_at_10FA=edr(obj, recs, K, ALPHA)),
            tuned_nested=dict(choices={int(o): list(c) for o, c in choice.items()}, S=round(score_from_table(mixed), 3), recall_5_10_20=recalls(mixed)),
            best_on_all_dev_optimistic=dict(k=full_best[0], alpha=full_best[1], S=round(score_from_table(tabs[full_best]), 3),
                                            edr_at_10FA=edr(obj, recs, *full_best)))
        uniq = set(choice.values())
        if len(uniq) == 1:
            res[name]["tuned_nested"]["edr_at_10FA"] = edr(obj, recs, *uniq.pop())
    rng = np.random.default_rng(0)
    n = len(ids)
    W_ = [np.bincount(rng.integers(0, n, n), minlength=n).astype(float) for _ in range(2000)]

    def paired(a, b):
        d = np.array([score_from_table(a, w) - score_from_table(b, w) for w in W_])
        return dict(point=round(score_from_table(a) - score_from_table(b), 3), ci95=[round(float(np.quantile(d, .025)), 3), round(float(np.quantile(d, .975)), 3)],
                    p_better=round(float((d > 0).mean()), 3))

    A, B = tabs_all["A_yolov8n"], tabs_all["B_yolo11m"]
    res["paired_S"] = {"B_tuned - A_product": paired(B["tuned"], A["product"]), "B_tuned - A_tuned": paired(B["tuned"], A["tuned"]),
                       "B_product - A_product": paired(B["product"], A["product"]), "A_tuned - A_product": paired(A["tuned"], A["product"])}
    (EXP / "alert_tuning.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
