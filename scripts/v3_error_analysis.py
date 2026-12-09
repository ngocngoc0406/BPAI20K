"""Why does V3 miss or warn late? Dev OOF streams of the V3 recipe vs the 10 FA/h threshold, per positive video.

  python -m scripts.v3_error_analysis
"""
import collections
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from compare_y11m_v3 import make_study  # noqa: E402
from safedrive_v4.temporal import evaluate as E  # noqa: E402
from src.evaluation.early_warning import alarm_onsets  # noqa: E402
from src.features.motion_features import MOTION_FEATURES as MF  # noqa: E402


def main():
    st = make_study("data/processed/features")
    ids = list(st.dev)
    streams = pickle.loads((ROOT / "experiments/v4/temporal/streams/v3.pkl").read_bytes())["streams"][2.0]
    tab = E.video_table(streams, st.recs, ids)
    fah = tab["fa"][~tab["is_pos"]].sum(0) / tab["hours"][~tab["is_pos"]].sum()
    j10 = np.where(fah <= 10)[0][0]
    thr = float(tab["grid"][j10])
    neg_peaks = np.array([streams[v]["score"][streams[v]["times"] >= 1].max() for v in ids if st.recs[v].label == 0])
    rows = []
    for v in ids:
        r = st.recs[v]
        if r.label != 1:
            continue
        s, f = streams[v], st.feats[v]
        t, sc = s["times"], s["score"]
        te = r.time_of_event
        pre = (t >= max(1.0, te - 5)) & (t < te)
        post = (t >= te) & (t < te + 1.5)
        ons = [o for o in alarm_onsets(t[(t >= 1) & (t < te)], sc[(t >= 1) & (t < te)], thr, 3) if o >= te - 5]
        fm = (f.times >= te - 2) & (f.times < te)
        cat = ("warned>=2s" if ons and te - ons[0] >= 2 else "warned<2s" if ons else
               "late:only_after_event" if post.any() and sc[post].max() >= thr else
               "near_miss:peak_above_thr_but<k" if pre.any() and sc[pre].max() >= thr else "missed:score_low")
        rows.append(dict(v=v, cat=cat, light=r.meta.get("light_conditions"), weather=r.meta.get("weather"), scene=r.meta.get("scene"),
                         peak_pre=float(sc[pre].max()) if pre.any() else 0.0, peak_rank_vs_neg=float((neg_peaks < (sc[pre].max() if pre.any() else 0)).mean()),
                         t_peak_before_event=float(te - t[pre][np.argmax(sc[pre])]) if pre.any() else None,
                         n_obj_2s=float(f.motion[fm, MF.index("n_objects")].mean()) if fm.any() else 0.0,
                         n_veh_2s=float(f.motion[fm, MF.index("n_vehicles")].mean()) if fm.any() else 0.0,
                         lead_area_2s=float(f.motion[fm, MF.index("lead_area")].max()) if fm.any() else 0.0,
                         loom_2s=float(f.motion[fm, MF.index("looming_center")].max()) if fm.any() else 0.0,
                         alert_lead=(te - r.time_of_alert) if r.time_of_alert is not None else None))
    out = {"threshold_at_10FA": thr, "n_pos": len(rows), "categories": dict(collections.Counter(r["cat"] for r in rows))}
    by = lambda key: {k: dict(collections.Counter(r["cat"] for r in rows if r[key] == k)) for k in sorted({r[key] for r in rows}, key=str)}  # noqa: E731
    out["by_light"], out["by_weather"], out["by_scene"] = by("light"), by("weather"), by("scene")
    for c in sorted(set(r["cat"] for r in rows)):
        g = [r for r in rows if r["cat"] == c]
        out.setdefault("profile", {})[c] = {k: round(float(np.median([r[k] for r in g if r[k] is not None])), 3)
                                           for k in ("peak_rank_vs_neg", "t_peak_before_event", "n_obj_2s", "n_veh_2s", "lead_area_2s", "loom_2s", "alert_lead")}
    tp = [r["t_peak_before_event"] for r in rows if r["t_peak_before_event"] is not None]
    out["peak_timing_before_event_s"] = {"<0.5": float(np.mean(np.array(tp) < .5)), "0.5-1": float(np.mean((np.array(tp) >= .5) & (np.array(tp) < 1))),
                                         "1-2": float(np.mean((np.array(tp) >= 1) & (np.array(tp) < 2))), ">=2": float(np.mean(np.array(tp) >= 2))}
    al = np.array([r["alert_lead"] for r in rows if r["alert_lead"] is not None])
    out["annotated_alert_lead_s"] = {"n": len(al), "median": float(np.median(al)), "share>=2s": float((al >= 2).mean())}
    out["no_vehicle_in_last_2s"] = float(np.mean([r["n_veh_2s"] < 0.5 for r in rows]))
    (ROOT / "experiments/v4/v3_error_analysis.json").write_text(json.dumps({**out, "rows": rows}, indent=1, default=float), encoding="utf-8")
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
