"""Evaluate the frozen product V3 and locked candidates on the external Nexar test clips (rules: docs/SAFEDRIVE_V4_PERF_PLAN.md,
Giai đoạn 3). Candidates must already be locked (experiments/v4/lock/<name>/lock.json); nothing is trained or tuned here.

  python -m scripts.ext_confirm --split private --candidates v3_rel2_early,...      # EXT-CONFIRM: run once
  python -m scripts.ext_confirm --split public  --candidates ...                     # EXT-DEV (development use allowed)
  python -m scripts.ext_confirm --split all     --candidates ...                     # 1,344 clips: comparison with published AP / AUC

Clip score = max of the stream over the last 1.0 s of the clip. Metrics: clip AP / AUC, the official Nexar mAP (scorer copied from
Nexar's evaluate_submission.py: AP per time_to_accident group, averaged), recall at the dev-OOF 10 FA/h threshold; paired clip bootstrap.
"""
import argparse
import json
import pickle
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_newinfo_study as NI  # noqa: E402
from src.prediction.tabular_predictor import TabularPredictor  # noqa: E402
from src.preprocessing.feature_cache import load_features  # noqa: E402

EXT = ROOT / "data/processed/ext"
OUT = ROOT / "experiments/v4/ext"
LAST_S = 1.0


def nexar_map(sol: pd.DataFrame, sub: pd.DataFrame) -> float:
    """Identical to Nexar's evaluate_submission.score."""
    merged = sol.merge(sub, on="id", how="left").fillna(0)
    return float(np.mean([average_precision_score(merged.loc[merged["group"] == g, "target"], merged.loc[merged["group"] == g, "score"])
                          for g in merged["group"].unique()]))


def clip_scores(recs, model, kind, sources=()):
    feats = {r["video_id"]: load_features(ROOT / "data/processed/features_ext/clean" / f"{r['video_id']}.npz") for r in recs}
    raw = NI.load_raw(SimpleNamespace(feats=feats), [r["video_id"] for r in recs], list(sources)) if sources else {}
    out = {}
    for r in recs:
        v, f = r["video_id"], feats[r["video_id"]]
        idx = np.arange(0, len(f.times), 2)
        t = f.times[idx]
        if kind == "v3":
            p = model.predict_video(f, 2)["p_mean"]
        else:
            p = model.score(f, {s: raw[s][v] for s in sources}, t)
        m = t >= t[-1] - LAST_S
        out[v] = {"clip": float(np.max(p[m])), "times": t, "score": np.asarray(p)}
    return out


def metrics(recs, sc, thr10=None):
    y = np.array([r["label"] for r in recs])
    s = np.array([sc[r["video_id"]]["clip"] for r in recs])
    res = {"n": len(y), "n_pos": int(y.sum()), "AP": float(average_precision_score(y, s)), "AUC": float(roc_auc_score(y, s))}
    sol = pd.DataFrame({"id": [int(r["video_id"][3:]) for r in recs], "target": y,
                        "group": [r["time_to_accident"] if r["label"] == 1 else r["neg_group"] for r in recs]})
    if sol["group"].notna().all():
        res["nexar_mAP"] = nexar_map(sol, pd.DataFrame({"id": sol["id"], "score": s}))
    if thr10 is not None:
        hit = []
        for r in recs:
            if r["label"] == 1:
                from src.evaluation.early_warning import alarm_onsets
                st = sc[r["video_id"]]
                keep = st["times"] >= 1.0
                hit.append(len(alarm_onsets(st["times"][keep], st["score"][keep], thr10, 3)) > 0)
        res["clip_recall_at_dev_10FA_thr"] = float(np.mean(hit))
    return res, y, s


def source_groups(recs):
    """Clips cut from the same source video (Nexar's time_to_accident_test_map rows) form one bootstrap cluster."""
    m = pd.read_csv(ROOT / "data/raw/nexar_test/time_to_accident_test_map.csv", dtype=str)
    g = {}
    for k, row in enumerate(m.values.tolist()):
        for x in row:
            if isinstance(x, str):
                g[int(x)] = k
    return np.array([g.get(int(r["video_id"][3:]), -1 - i) for i, r in enumerate(recs)])


def paired(y, a, b, groups, n=2000, seed=0):
    """Cluster (source video) bootstrap of AP / AUC differences."""
    rng = np.random.default_rng(seed)
    d = {"AP": [], "AUC": []}
    ug = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in ug}
    for _ in range(n):
        i = np.concatenate([members[g] for g in rng.choice(ug, len(ug))])
        if y[i].min() == y[i].max():
            continue
        d["AP"].append(average_precision_score(y[i], a[i]) - average_precision_score(y[i], b[i]))
        d["AUC"].append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    return {k: {"point": float((average_precision_score if k == "AP" else roc_auc_score)(y, a) - (average_precision_score if k == "AP" else roc_auc_score)(y, b)),
                "ci95": [float(np.quantile(v, .025)), float(np.quantile(v, .975))]} for k, v in d.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["public", "private", "all"])
    ap.add_argument("--candidates", default="")
    a = ap.parse_args()
    recs = json.loads((EXT / "records.json").read_text(encoding="utf-8"))
    sol = pd.read_csv(ROOT / "data/raw/nexar_test/solution.csv")
    grp = dict(zip(sol["id"], sol["group"]))
    for r in recs:
        r["neg_group"] = grp.get(int(r["video_id"][3:]))
    if a.split != "all":
        recs = [r for r in recs if r["split"] == f"test-{a.split}"]
    dup = json.loads((EXT / "dedup.json").read_text())["dups"] if (EXT / "dedup.json").exists() else []
    recs = [r for r in recs if r["video_id"] not in {d["video_id"] for d in dup}
            and (ROOT / "data/processed/features_ext/clean" / f"{r['video_id']}.npz").exists()]
    res = {"split": a.split, "created": datetime.now().isoformat(timespec="seconds"), "n_excluded_duplicates": len(dup), "models": {}}
    v3 = TabularPredictor.load(ROOT / "models/safedrive_v3")
    sc = {"v3_product": clip_scores(recs, v3, "v3")}
    res["models"]["v3_product"], y, s_base = metrics(recs, sc["v3_product"])
    for name in [c for c in a.candidates.split(",") if c]:
        lock = json.loads((ROOT / f"experiments/v4/lock/{name}/lock.json").read_text(encoding="utf-8"))
        cand = pickle.loads((ROOT / f"experiments/v4/lock/{name}/members.pkl").read_bytes())
        sc[name] = clip_scores(recs, cand, "cand", lock["recipe"]["sources"])
        m, _, s = metrics(recs, sc[name], lock["thresholds_dev_oof"]["10"] if "10" in lock["thresholds_dev_oof"] else lock["thresholds_dev_oof"][10])
        m["vs_v3_product"] = paired(y, s, s_base, source_groups(recs))
        m["confirmed"] = m["vs_v3_product"]["AP"]["ci95"][0] > 0 and m["vs_v3_product"]["AUC"]["ci95"][0] > 0
        res["models"][name] = m
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"ext_{a.split}.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
