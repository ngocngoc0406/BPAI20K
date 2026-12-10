"""Is there enough information in the dev videos to anticipate a collision >= 2 s ahead?  (dev only, OOF streams, no new labels)

  python -m scripts.temporal_info_analysis

Uses only human Nexar labels (time_of_event, time_of_alert) and OOF streams already computed (V3 5-seed bag and the best
new-info arm). Output: experiments/v4/video/analysis.json
  * human alert lead (event - earliest alert): how often do PEOPLE see the danger >= 2 s before the event?
  * separability vs time-to-event: AUC of the score at (event - tau) against scores of negative videos, per tau
  * outcome at 10 FA/h: missed / late (< 2 s) / early (>= 2 s), by light / weather / scene and by human alert lead
  * false alarms: which negative videos produce alarms
"""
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

OUT = ROOT / "experiments/v4/video"
TAUS = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]


def at_time(s, t):
    tt, sc = np.asarray(s["times"]), np.asarray(s["score"])
    i = np.searchsorted(tt, t, side="right") - 1
    return float(sc[i]) if i >= 0 else np.nan


def analyse(st, ids, streams, name):
    recs = st.recs
    tab = E.video_table(streams, recs, ids)
    neg = ~tab["is_pos"]
    fah = tab["fa"][neg].sum(0) / tab["hours"][neg].sum()
    j = np.where(fah <= 10)[0][0]
    pos_ids = [v for v in ids if recs[v].label == 1]
    neg_ids = [v for v in ids if recs[v].label == 0]
    rng = np.random.default_rng(0)
    negs = np.concatenate([rng.choice(np.asarray(streams[v]["score"])[np.asarray(streams[v]["times"]) >= 1.0], 5) for v in neg_ids])
    sep = {}
    for tau in TAUS:
        p = np.array([at_time(streams[v], recs[v].time_of_event - tau) for v in pos_ids])
        p = p[~np.isnan(p)]
        sep[tau] = round(float(roc_auc_score(np.r_[np.ones(len(p)), np.zeros(len(negs))], np.r_[p, negs])), 3)
    lead = {v: tab["lead"][tab["ids"].index(v), j] for v in pos_ids}
    cat = {v: ("missed" if np.isnan(l) else ("late_<2s" if l < 2 else "early_>=2s")) for v, l in lead.items()}
    by = {}
    for key in ("light_conditions", "weather", "scene"):
        g = defaultdict(Counter)
        for v in pos_ids:
            g[str(recs[v].meta.get(key))][cat[v]] += 1
        by[key] = {k: dict(c) for k, c in g.items()}
    hl = {v: recs[v].time_of_event - recs[v].time_of_alert for v in pos_ids if recs[v].time_of_alert is not None}
    g = defaultdict(Counter)
    for v, h in hl.items():
        g["human_lead<1s" if h < 1 else ("human_lead_1-2s" if h < 2 else "human_lead>=2s")][cat[v]] += 1
    fa_v = [(v, int(tab["fa"][tab["ids"].index(v), j])) for v in neg_ids]
    fa_meta = defaultdict(lambda: [0, 0.0])
    for v, n in fa_v:
        k = str(recs[v].meta.get("light_conditions"))
        fa_meta[k][0] += n
        fa_meta[k][1] += tab["hours"][tab["ids"].index(v)]
    return {"model": name, "threshold_10FAh": float(tab["grid"][j]), "outcome_10FAh": dict(Counter(cat.values())),
            "auc_score_at_event_minus_tau_vs_negatives": sep, "outcome_by_meta": by, "outcome_by_human_alert_lead": {k: dict(c) for k, c in g.items()},
            "false_alarms_per_hour_by_light": {k: round(a / max(h, 1e-9), 1) for k, (a, h) in fa_meta.items()},
            "negative_videos_with_any_alarm": round(float(np.mean([n > 0 for _, n in fa_v])), 3),
            "lead_s_quantiles_when_hit": [round(float(x), 2) for x in np.nanquantile([l for l in lead.values()], [0.25, 0.5, 0.75])]}


def main():
    st = make_study("data/processed/features")
    assert not st.test and not st.test_ext
    ids = sorted(st.dev)
    recs = st.recs
    pos = [v for v in ids if recs[v].label == 1]
    hl = np.array([recs[v].time_of_event - recs[v].time_of_alert for v in pos if recs[v].time_of_alert is not None])
    res = {"n_dev": len(ids), "n_pos": len(pos),
           "human_alert_lead_s": {"quantiles_10_25_50_75_90": [round(float(x), 2) for x in np.quantile(hl, [.1, .25, .5, .75, .9])],
                                  "share_>=2s": round(float((hl >= 2).mean()), 3), "share_>=1s": round(float((hl >= 1).mean()), 3)},
           "max_lead_counted_s": E.MAX_LEAD}
    S = pickle.loads((ROOT / "experiments/v4/newinfo/streams_all_rdd_bag5.pkl").read_bytes())
    res["models"] = [analyse(st, ids, S["v3"], "V3 (5-seed bag, OOF)"), analyse(st, ids, S["all:late"], "V3+rel2+depth+dino late (OOF)")]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analysis.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
