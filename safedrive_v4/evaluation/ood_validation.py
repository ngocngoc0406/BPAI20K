"""AI-core audit H1: does the OOD scorer carry information? DEV ONLY, cross-fitted by fold. Evaluation only: the OOD scorer is
NOT wired into the warning policy and no threshold is adopted here.

    python -m safedrive_v4.evaluation.ood_validation --tag h1_dev

Protocol (v3 dev protocol; same dev-only study as regression_benchmark, no held-out file is opened):
  for each evaluation fold k (5 video-level folds, rng 13):
    training windows = v3 training draws of the other folds (3 draws, rng 600 + k) -> X_tr
    OOD scorer       = safedrive_v4.uncertainty.reliability.OODScorer (unchanged) fitted on X_tr
    ensemble         = BaggedEnsemble("lgbm", 5, seed = 300 + k) fitted on X_tr (the v3 bundle recipe, replicated per fold for
                       evaluation only; v3 itself is not touched)
    evaluated on     = the v3 OOF evaluation windows of fold k (seed 5000 + k) and the 5 Hz stream windows of fold k videos
  Platt calibration of the members for fold k is fitted on the OTHER folds' (raw ensemble mean, label) pairs.
  Model error on a window = (calibrated p_mean >= 0.5) != label  (definition of audit A4).
  Signals compared as error detectors: OOD percentile, ensemble entropy (total), mutual information (epistemic), aleatoric.
  Calibration of a signal = logistic map signal -> P(error) fitted on the other folds' windows, applied to fold k (ECE, Brier,
  reliability table). Flag thresholds are chosen on the other folds (flag rates 1 / 5 / 10 %) and the nominal percentile 0.99 is
  reported as-is (NOT assumed valid). Paired difference OOD vs entropy: video-level bootstrap (2,000 replicates, seed 2027).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from safedrive_v4.evaluation import regression_benchmark as RB  # noqa: E402

OUT_DIR = "experiments/v4/ai_core_benchmark"
FLAG_RATES = (0.01, 0.05, 0.10)
NOMINAL = 0.99
N_BOOT, BOOT_SEED = 2000, 2027
SEEDS = {**RB.SEEDS, "ensemble_per_fold": "300 + fold", "bootstrap": BOOT_SEED}


def _auroc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else None


def _auprc(y, s):
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, s)) if y.sum() > 0 else None


def _logit_map(s_tr, e_tr):
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=1e6, max_iter=1000).fit(s_tr.reshape(-1, 1), e_tr)
    return lambda s: m.predict_proba(np.asarray(s).reshape(-1, 1))[:, 1]


def collect(st) -> dict:
    """Per-window (evaluation windows) and per-step (streams) signals, every value from a model / scorer that never saw it."""
    from safedrive_v4.evaluation.ablation import LABELS, V3_GROUPS
    from safedrive_v4.uncertainty.reliability import OODScorer
    from src.prediction.light_models import BaggedEnsemble, Calibrator, summarize_probs
    from src.prediction.windows import train_samples
    cfg = st.cfg_for(LABELS)
    raw, win, streams = {}, {}, {}
    for k in range(5):
        tr_recs = [st.recs[v] for v in st.dev if st.fold[v] != k]
        r2 = np.random.default_rng(600 + k)
        tr = sum((train_samples(tr_recs, st.feats, cfg, r2) for _ in range(3)), [])
        X_tr, y_tr = st.matrix(tr, 1.0, V3_GROUPS)
        ood = OODScorer().fit(X_tr)
        ens = BaggedEnsemble("lgbm", 5, seed=300 + k).fit(X_tr, y_tr, np.array([s.video_id for s in tr]))
        ev = st.oof_ev[k]
        X_ev, y_ev = st.matrix(ev, 1.0, V3_GROUPS)
        ps = ens.predict_samples(X_ev)
        raw[k] = {"ps": ps, "y": y_ev}
        win[k] = {"ood": ood.percentile(X_ev), "y": y_ev, "g": np.array([s.group for s in ev]),
                  "vid": np.array([s.video_id for s in ev]), "t": np.array([s.t_end for s in ev]),
                  "ood_feature_z": _top_z(ood, X_ev, st.names(V3_GROUPS))}
        for v in [v for v in st.dev if st.fold[v] == k]:
            f = st.feats[v]
            idx = np.arange(0, len(f.times), st.stride)
            Xs = st.matrix_video(v, f.times[idx], 1.0, V3_GROUPS)
            streams[v] = {"ood": ood.percentile(Xs), "ps": ens.predict_samples(Xs), "fold": k}
        print(f"fold {k} done", flush=True)
    for k in range(5):                                   # cross-fitted Platt: fitted on the other folds only
        o = [j for j in range(5) if j != k]
        cal = Calibrator("platt").fit(np.concatenate([raw[j]["ps"].mean(0) for j in o]), np.concatenate([raw[j]["y"] for j in o]))
        s = summarize_probs(cal(raw[k]["ps"]))
        win[k].update(p=s["p_mean"], entropy=s["entropy"], mi=s["mutual_info"], aleatoric=s["aleatoric"])
        win[k]["err"] = ((win[k]["p"] >= 0.5) != (win[k]["y"] == 1)).astype(int)
        for v, sv in streams.items():
            if sv["fold"] == k:
                ss = summarize_probs(cal(sv.pop("ps")))
                sv.update(p=ss["p_mean"], entropy=ss["entropy"])
    return {"win": win, "streams": streams}


def _top_z(ood, X, names, top=3):
    """For each window: the features with the largest robust |z| (what drives the OOD distance)."""
    z = np.abs(np.clip((X - ood.med) / ood.scale, -20, 20))
    idx = np.argsort(-z, 1)[:, :top]
    return [[names[j] for j in row] for row in idx]


SIGNALS = ("ood", "entropy", "mi", "aleatoric")


def error_detection(win: dict) -> dict:
    out = {}
    for name in SIGNALS:
        per_fold, cal_rows = {}, []
        for k in range(5):
            w = win[k]
            per_fold[str(k)] = {"auroc": _auroc(w["err"], w[name]), "auprc": _auprc(w["err"], w[name]),
                                "error_base_rate": float(w["err"].mean()), "n": int(len(w["err"]))}
            o = [j for j in range(5) if j != k]
            f = _logit_map(np.concatenate([win[j][name] for j in o]), np.concatenate([win[j]["err"] for j in o]))
            cal_rows.append((f(w[name]), w["err"], w[name]))
        pe = np.concatenate([a for a, _, _ in cal_rows])
        e = np.concatenate([b for _, b, _ in cal_rows])
        s = np.concatenate([c for _, _, c in cal_rows])
        bins = np.quantile(s, np.linspace(0, 1, 11))
        rel = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (s >= lo) & (s <= hi)
            if m.any():
                rel.append({"signal_range": [float(lo), float(hi)], "n": int(m.sum()), "observed_error_rate": float(e[m].mean()),
                            "predicted_error_rate": float(pe[m].mean())})
        cov = {}
        order = np.argsort(s)
        for c in (1.0, 0.9, 0.8, 0.7, 0.5):
            cov[f"{c:.1f}"] = float(e[order[: int(round(c * len(order)))]].mean())
        from src.uncertainty.calibration import brier, ece
        out[name] = {"auroc_pooled": _auroc(e, s), "auprc_pooled": _auprc(e, s), "error_base_rate": float(e.mean()),
                     "auroc_per_fold": per_fold,
                     "calibration_of_P_error_crossfit": {"ece": ece(pe, e), "brier": brier(pe, e),
                                                         "brier_of_base_rate": float(e.mean() * (1 - e.mean()))},
                     "reliability_table_deciles": rel, "error_rate_at_coverage": cov}
    return out


def flagging(win: dict, data: dict, recs: dict) -> dict:
    """Thresholds chosen on the other folds (target flag rates) + the nominal 0.99: flag rate, precision, recall (FP / FN)."""
    out = {}
    rules = {f"crossfit_rate_{int(100 * r)}pct": r for r in FLAG_RATES}
    rules["nominal_0.99_not_assumed_valid"] = None
    for rule, rate in rules.items():
        tp = fp = fn = tn = 0
        fp_groups, fn_groups, fp_features = defaultdict(int), defaultdict(int), defaultdict(int)
        thr_used = []
        for k in range(5):
            o = [j for j in range(5) if j != k]
            thr = NOMINAL if rate is None else float(np.quantile(np.concatenate([win[j]["ood"] for j in o]), 1 - rate))
            thr_used.append(thr)
            w = win[k]
            fl = w["ood"] >= thr
            tp += int((fl & (w["err"] == 1)).sum())
            fp += int((fl & (w["err"] == 0)).sum())
            fn += int((~fl & (w["err"] == 1)).sum())
            tn += int((~fl & (w["err"] == 0)).sum())
            for i in np.where(fl & (w["err"] == 0))[0]:
                fp_groups[str(w["g"][i])] += 1
                for f in w["ood_feature_z"][i]:
                    fp_features[f] += 1
            for i in np.where(~fl & (w["err"] == 1))[0]:
                fn_groups[str(w["g"][i])] += 1
        n = tp + fp + fn + tn
        out[rule] = {"thresholds_per_fold": thr_used, "flag_rate": (tp + fp) / n, "precision_error_given_flag": tp / max(tp + fp, 1),
                     "recall_of_errors": tp / max(tp + fn, 1), "error_rate_unflagged": fn / max(fn + tn, 1),
                     "error_base_rate": (tp + fn) / n, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                     "false_positives_by_window_group": dict(fp_groups), "false_negatives_by_window_group": dict(fn_groups),
                     "features_driving_false_positive_flags_top10": dict(sorted(fp_features.items(), key=lambda x: -x[1])[:10])}
    # per-video OOD rate on the 5 Hz streams (nominal and the cross-fit 5 % threshold of the video's fold)
    thr5 = {k: float(np.quantile(np.concatenate([win[j]["ood"] for j in range(5) if j != k]), 0.95)) for k in range(5)}
    per_video = {}
    for v, s in data.items():
        per_video[v] = {"fold": s["fold"], "label": int(recs[v].label), "n_steps": int(len(s["ood"])),
                        "share_ood_nominal_0.99": float((s["ood"] >= NOMINAL).mean()),
                        "share_ood_crossfit_5pct": float((s["ood"] >= thr5[s["fold"]]).mean()),
                        **{c: (recs[v].meta or {}).get(c) for c in ("light_conditions", "weather", "scene")}}
    shares = np.array([p["share_ood_nominal_0.99"] for p in per_video.values()])
    shares5 = np.array([p["share_ood_crossfit_5pct"] for p in per_video.values()])
    by_cond = {}
    for c in ("light_conditions", "weather", "scene"):
        g = defaultdict(list)
        for p in per_video.values():
            g[str(p[c])].append((p["share_ood_nominal_0.99"], p["share_ood_crossfit_5pct"]))
        by_cond[c] = {k: {"n_videos": len(x), "mean_share_nominal": float(np.mean([a for a, _ in x])),
                          "mean_share_crossfit_5pct": float(np.mean([b for _, b in x]))} for k, x in sorted(g.items())}
    out["per_video_streams"] = {"summary": {"n_videos": len(shares),
                                            "share_nominal_p50_p90_max": [float(np.percentile(shares, q)) for q in (50, 90, 100)],
                                            "videos_with_any_nominal_ood_step": int((shares > 0).sum()),
                                            "share_crossfit_5pct_p50_p90_max": [float(np.percentile(shares5, q)) for q in (50, 90, 100)]},
                                "by_condition": by_cond, "per_video": dict(sorted(per_video.items()))}
    return out


def paired_bootstrap(win: dict) -> dict:
    """AUROC(OOD) - AUROC(entropy) for error detection, video-level bootstrap within folds (pooled windows)."""
    vids = np.concatenate([win[k]["vid"] for k in range(5)])
    e = np.concatenate([win[k]["err"] for k in range(5)])
    s = {n: np.concatenate([win[k][n] for k in range(5)]) for n in ("ood", "entropy", "mi")}
    uv, inv = np.unique(vids, return_inverse=True)
    rows = [np.where(inv == i)[0] for i in range(len(uv))]
    rng = np.random.default_rng(BOOT_SEED)
    d_ent, d_mi = [], []
    for _ in range(N_BOOT):
        pick = np.concatenate([rows[i] for i in rng.integers(0, len(uv), len(uv))])
        a = _auroc(e[pick], s["ood"][pick])
        b = _auroc(e[pick], s["entropy"][pick])
        c = _auroc(e[pick], s["mi"][pick])
        if None not in (a, b, c):
            d_ent.append(a - b)
            d_mi.append(a - c)
    from scipy.stats import spearmanr
    return {"auroc_ood_minus_entropy": {"point": _auroc(e, s["ood"]) - _auroc(e, s["entropy"]),
                                        "ci95": [float(np.percentile(d_ent, 2.5)), float(np.percentile(d_ent, 97.5))],
                                        "share_replicates_ood_better": float(np.mean(np.array(d_ent) > 0))},
            "auroc_ood_minus_mutual_info": {"point": _auroc(e, s["ood"]) - _auroc(e, s["mi"]),
                                            "ci95": [float(np.percentile(d_mi, 2.5)), float(np.percentile(d_mi, 97.5))]},
            "spearman_ood_entropy": float(spearmanr(s["ood"], s["entropy"]).statistic),
            "n_boot": len(d_ent), "unit": "video (within the pooled cross-fitted windows)"}


def run(tag: str) -> dict:
    t0 = time.perf_counter()
    st = RB.dev_only_study()
    data = collect(st)
    win = data["win"]
    from safedrive_v4.evaluation.ablation import LABELS, V3_GROUPS
    r = st.run(V3_GROUPS, 1.0, LABELS, "lgbm")                     # A0 single-model OOF: sanity anchor of the study
    res = {"tag": tag, "created": datetime.now().isoformat(timespec="seconds"), "data": "dev only (1,276 videos)",
           "scope": "H1 evaluation only: OOD is NOT wired into the warning policy and no threshold is adopted",
           "a0_anchor_dev_oof_mAP": {"value": r["oof_mAP"], "exact": abs(r["oof_mAP"] - RB.A0_OOF_MAP) < 1e-12},
           "n_windows": int(sum(len(win[k]["err"]) for k in range(5))),
           "ensemble_window_quality": {"mean_p_error_rate": float(np.mean(np.concatenate([win[k]["err"] for k in range(5)])))},
           "error_detection": error_detection(win), "ood_vs_entropy": paired_bootstrap(win),
           "flagging": flagging(win, data["streams"], st.recs),
           "definitions": {"error": "(cross-fit Platt-calibrated ensemble p_mean >= 0.5) != label, on the v3 OOF evaluation windows",
                           "ood": "OODScorer.percentile: share of the fold's TRAINING windows with a smaller robust diagonal "
                                  "Mahalanobis distance (fitted per fold on training windows only)",
                           "entropy / mi / aleatoric": "summarize_probs of the 5 calibrated ensemble members",
                           "auprc": "error = positive class; compare with error_base_rate",
                           "calibration": "logistic map signal -> P(error) fitted on the other folds, evaluated on fold k",
                           "flag thresholds": "chosen on the other folds' OOD values for target flag rates; nominal 0.99 reported "
                                              "for reference only"},
           "seeds": SEEDS, "provenance": {k: v for k, v in RB.provenance(st).items() if k != "seeds"}}
    res["provenance"]["code_sha256"]["safedrive_v4/evaluation/ood_validation.py"] = RB._sha_file(Path(__file__))
    res["provenance"]["code_sha256"]["safedrive_v4/uncertainty/reliability.py"] = RB._sha_file(ROOT / "safedrive_v4/uncertainty/reliability.py")
    res["heldout_files_opened"] = len(RB._heldout_opened)
    res["seconds"] = round(time.perf_counter() - t0, 1)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    a = ap.parse_args(argv)
    sp = json.loads((ROOT / "data/processed/splits_full.json").read_text(encoding="utf-8"))
    RB._install_heldout_audit(set(sp["test"]) | set(sp.get("test_ext", [])))
    out = ROOT / OUT_DIR / f"{a.tag}.json"
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    res = run(a.tag)
    out.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    ed = res["error_detection"]
    print(json.dumps({"tag": a.tag, "heldout_files_opened": res["heldout_files_opened"], "a0_anchor": res["a0_anchor_dev_oof_mAP"],
                      "auroc": {n: ed[n]["auroc_pooled"] for n in SIGNALS}, "auprc": {n: ed[n]["auprc_pooled"] for n in SIGNALS},
                      "error_base_rate": ed["ood"]["error_base_rate"], "ood_vs_entropy": res["ood_vs_entropy"]["auroc_ood_minus_entropy"],
                      "nominal_0.99": {k: res["flagging"]["nominal_0.99_not_assumed_valid"][k] for k in
                                       ("flag_rate", "precision_error_given_flag", "recall_of_errors")},
                      "seconds": res["seconds"], "out": str(out)}, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
