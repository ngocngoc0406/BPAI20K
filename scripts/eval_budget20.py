"""Final dev validation, parts B + C (pre-registered in docs/SAFEDRIVE_V4_FINAL_DEV_VALIDATION_PREREG.md).

  python -m scripts.eval_budget20 [--vmae]          # --vmae adds the arms of streams_all_vmae_bag5.pkl

B: every arm at 5/10/20 FA/h with the frozen V3 rule (safedrive_v4.temporal.evaluate.video_table / at_budgets, unchanged):
   recall, realised FA/h, EDR@1/2/3 s, median + mean lead when hit; paired video bootstrap vs V3 (1000, seed 0) for S,
   recall@10/20, EDR@2s@10/20, and best VideoMAE candidates vs rdd all:late.
C: data analysis for V3 and the best arm: label ceiling, AUC(tau) (all negative-video points), missed / late / early at
   10 and 20 FA/h by light / weather / scene / human-lead group / central track present in the last 2 s, and the
   'no observable signal' group (peak score in the 5 s before the event <= median per-video peak on negative videos).
Output: experiments/v4/video/final_dev_validation.json. Dev only; held-out is never loaded.
"""
import argparse
import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from compare_y11m_v3 import make_study  # noqa: E402
from safedrive_v4.temporal import evaluate as E  # noqa: E402

NI = ROOT / "experiments/v4/newinfo"
OUT = ROOT / "experiments/v4/video"
TAUS = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
KEYS = [("S", None), ("recall", 10), ("recall", 20), ("edr@2s", 10), ("edr@2s", 20)]


def metrics(tab):
    m = E.at_budgets(tab)
    pos = tab["is_pos"]
    out = {"S": round(m["S"], 4)}
    for b in E.BUDGETS:
        neg = ~pos
        fah = tab["fa"][neg].sum(0) / tab["hours"][neg].sum()
        j = np.where(fah <= b)[0][0]
        L = tab["lead"][pos, j]
        hit = L[~np.isnan(L)]
        out[b] = {k: round(v, 4) for k, v in m[b].items()}
        out[b]["mean_lead_s"] = round(float(hit.mean()), 3) if len(hit) else None
        out[b]["n_hit"] = int(len(hit))
    return out


def val(m, k, b):
    return m["S"] if b is None else m[b][k]


def paired(ta, tb, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    nv = len(ta["ids"])
    A0, B0 = E.at_budgets(ta), E.at_budgets(tb)
    names = [k if b is None else f"{k}@{b}" for k, b in KEYS]
    d = {nm: [] for nm in names}
    for _ in range(n):
        w = np.bincount(rng.integers(0, nv, nv), minlength=nv).astype(float)
        A, B = E.at_budgets(ta, w), E.at_budgets(tb, w)
        for (k, b), nm in zip(KEYS, names):
            d[nm].append(val(A, k, b) - val(B, k, b))
    return {nm: dict(point=round(val(A0, k, b) - val(B0, k, b), 4),
                     ci95=[round(float(np.quantile(d[nm], .025)), 4), round(float(np.quantile(d[nm], .975)), 4)],
                     p_better=round(float((np.array(d[nm]) > 0).mean()), 3)) for (k, b), nm in zip(KEYS, names)}


def at_time(s, t):
    tt, sc = np.asarray(s["times"]), np.asarray(s["score"])
    i = np.searchsorted(tt, t, side="right") - 1
    return float(sc[i]) if i >= 0 else np.nan


def central_track(f, t0, t1):
    tr = f.tracks
    if not len(tr):
        return False
    tt = f.times[np.clip(tr[:, 0].astype(int), 0, len(f.times) - 1)]
    cx = (tr[:, 4] + tr[:, 6]) / 2
    return bool(((tt >= t0) & (tt < t1) & (np.abs(cx - 0.5) < 0.2)).any())


def analyse(st, ids, streams, tab, name):
    recs = st.recs
    pos_ids = [v for v in ids if recs[v].label == 1]
    neg_ids = [v for v in ids if recs[v].label == 0]
    negpts = np.concatenate([np.asarray(streams[v]["score"])[np.asarray(streams[v]["times"]) >= 1.0] for v in neg_ids])
    auc = {}
    for tau in TAUS:
        p = np.array([at_time(streams[v], recs[v].time_of_event - tau) for v in pos_ids])
        p = p[~np.isnan(p)]
        auc[tau] = round(float(roc_auc_score(np.r_[np.ones(len(p)), np.zeros(len(negpts))], np.r_[p, negpts])), 3)
    negpeak = np.median([float(np.max(np.asarray(streams[v]["score"])[np.asarray(streams[v]["times"]) >= 1.0])) for v in neg_ids])
    peak = {}
    for v in pos_ids:
        t, s = np.asarray(streams[v]["times"]), np.asarray(streams[v]["score"])
        e = recs[v].time_of_event
        m = (t >= max(1.0, e - E.MAX_LEAD)) & (t < e)
        peak[v] = float(s[m].max()) if m.any() else np.nan
    nosig = {v for v, p in peak.items() if not (p > negpeak)}
    neg = ~tab["is_pos"]
    fah = tab["fa"][neg].sum(0) / tab["hours"][neg].sum()
    res = {"model": name, "auc_score_at_event_minus_tau_vs_all_negative_points": auc,
           "no_observable_signal": {"threshold_median_negative_peak": round(float(negpeak), 4), "n": len(nosig),
                                    "share_of_positives": round(len(nosig) / len(pos_ids), 3)}}
    for b in (10, 20):
        j = np.where(fah <= b)[0][0]
        lead = {v: tab["lead"][tab["ids"].index(v), j] for v in pos_ids}
        cat = {v: ("missed" if np.isnan(l) else ("late_<2s" if l < 2 else "early_>=2s")) for v, l in lead.items()}
        groups = defaultdict(lambda: defaultdict(Counter))
        for v in pos_ids:
            r = recs[v]
            hl = r.time_of_event - r.time_of_alert if r.time_of_alert is not None else None
            g = {"light": str(r.meta.get("light_conditions")), "weather": str(r.meta.get("weather")), "scene": str(r.meta.get("scene")),
                 "human_lead": "none" if hl is None else ("<1s" if hl < 1 else ("1-2s" if hl < 2 else ">=2s")),
                 "central_track_last2s": str(central_track(st.feats[v], r.time_of_event - 2, r.time_of_event)),
                 "observable_signal": str(v not in nosig)}
            for k, gv in g.items():
                groups[k][gv][cat[v]] += 1
        missed = [v for v in pos_ids if cat[v] == "missed"]
        res[f"at_{b}FAh"] = {"threshold": float(tab["grid"][j]), "fa_per_hour": round(float(fah[j]), 2), "outcome": dict(Counter(cat.values())),
                             "missed_without_observable_signal": sum(v in nosig for v in missed),
                             "groups": {k: {gv: dict(c) for gv, c in d.items()} for k, d in groups.items()}}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vmae", action="store_true")
    a = ap.parse_args()
    st = make_study("data/processed/features")
    assert not st.test and not st.test_ext, "held-out must not be loaded"
    ids = sorted(st.dev)
    full = pickle.loads((NI / "streams_all_full_bag5.pkl").read_bytes())
    rdd = pickle.loads((NI / "streams_all_rdd_bag5.pkl").read_bytes())
    arms = {"v3": rdd["v3"], "ctrl:late_v3seed": rdd["ctrl:late_v3seed"], "rel2:early": rdd["rel2:early"],
            "full_bag5 all:late (rel2+depth+dino+mb, pre-declared, 0.181)": full["all:late"],
            "rdd_bag5 all:late (rel2+depth+dino, post hoc, 0.192)": rdd["all:late"]}
    checks = {}
    if a.vmae:
        vm = pickle.loads((NI / "streams_all_vmae_bag5.pkl").read_bytes())
        checks["v3_stream_identical_to_rdd_run"] = bool(all(np.array_equal(vm["v3"][v]["score"], rdd["v3"][v]["score"]) for v in ids))
        for k in vm:
            if k not in ("v3",):
                arms[f"vmae_run {k}"] = vm[k]
    checks["v3_stream_identical_full_vs_rdd"] = bool(all(np.array_equal(full["v3"][v]["score"], rdd["v3"][v]["score"]) for v in ids))
    print(checks, flush=True)
    tabs = {n: E.video_table(s, st.recs, ids) for n, s in arms.items()}
    rows = []
    for n, t in tabs.items():
        r = {"arm": n, **metrics(t)}
        if n != "v3":
            r["vs_v3"] = paired(t, tabs["v3"])
        rows.append(r)
        print(n, r["S"], r[20], (r.get("vs_v3") or {}).get("recall@20"), flush=True)
    vs_rdd = {}
    if a.vmae:
        ref = "rdd_bag5 all:late (rel2+depth+dino, post hoc, 0.192)"
        for n in ("vmae_run vmae:late", "vmae_run all:late"):
            if n in tabs:
                vs_rdd[n] = paired(tabs[n], tabs[ref])
    recs = st.recs
    pos = [v for v in ids if recs[v].label == 1]
    hl = np.array([recs[v].time_of_event - recs[v].time_of_alert for v in pos if recs[v].time_of_alert is not None])
    best = max((n for n in tabs if n != "v3"), key=lambda n: E.at_budgets(tabs[n])["S"])
    res = {"scope": "internal OOF evaluation on 1,276 dev videos only (no held-out, no EXT-CONFIRM)", "checks": checks,
           "label_ceiling": {"n_pos": len(pos), "n_with_alert": int(len(hl)), "share_alert_lead_>=2s": round(float((hl >= 2).mean()), 3),
                             "share_alert_lead_>=1s": round(float((hl >= 1).mean()), 3),
                             "alert_lead_quantiles_10_25_50_75_90": [round(float(x), 2) for x in np.quantile(hl, [.1, .25, .5, .75, .9])]},
           "arms": rows, "vmae_candidates_vs_rdd_all_late": vs_rdd,
           "analysis": [analyse(st, ids, arms["v3"], tabs["v3"], "v3"), analyse(st, ids, arms[best], tabs[best], best)]}
    OUT.mkdir(parents=True, exist_ok=True)
    name = "final_dev_validation" + ("" if a.vmae else "_pre_vmae")
    (OUT / f"{name}.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print("EVALDONE", name)


if __name__ == "__main__":
    main()
