"""Compare two regression-benchmark runs (same dev protocol), e.g. before / after the C1 fix.

    python -m safedrive_v4.evaluation.regression_compare baseline_pre_c1 after_c1

Reads experiments/v4/ai_core_benchmark/<tag>.json. Step-level comparison expands the stored per-video level sequences (run-length
encoded, one entry per 5 Hz stream step). Event times come from the dev annotations (held-out rows are dropped right after
parsing; only dev ids are kept). Nothing is recomputed from a model.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from safedrive_v4.evaluation.regression_benchmark import OUT_DIR, classify  # noqa: E402

ALERT = {"MODERATE", "HIGH"}


def _load(tag: str) -> dict:
    return json.loads((ROOT / OUT_DIR / f"{tag}.json").read_text(encoding="utf-8"))


def _expand(rle: list) -> np.ndarray:
    return np.array([lv for lv, n in rle for _ in range(n)])


def _onsets(t: np.ndarray, lv: np.ndarray, alert: set) -> list:
    on = np.isin(lv, list(alert))
    return [float(t[i]) for i in range(len(on)) if on[i] and (i == 0 or not on[i - 1])]


def _dev_records(ids: set) -> dict:
    from src.data.dataset_loader import load_dataset
    from src.utils.config import load_config, resolve
    c = load_config()
    return {r.video_id: r for r in load_dataset(resolve(c["paths"]["annotations"]), resolve(c["paths"]["raw_dir"]))
            if r.video_id in ids}


def _times(ids: list, stride: float) -> dict:
    from src.preprocessing.feature_cache import cache_path, load_features
    from src.utils.config import load_config, resolve
    fdir = resolve(load_config()["paths"]["features_dir"])
    out = {}
    for v in ids:
        t = load_features(cache_path(fdir, v)).times
        out[v] = np.asarray(t)[::stride]
    return out


def compare(before_tag: str, after_tag: str) -> dict:
    b, a = _load(before_tag), _load(after_tag)
    same_protocol = {k: b["provenance"][k] == a["provenance"][k] for k in
                     ("splits_full_sha256", "annotations_csv_sha256_raw_bytes", "dev_feature_caches", "dev_sl_channel_caches",
                      "dev_ids_digest", "libraries")}
    same_protocol["benchmark_code"] = (b["provenance"]["code_sha256"]["safedrive_v4/evaluation/regression_benchmark.py"]
                                       == a["provenance"]["code_sha256"]["safedrive_v4/evaluation/regression_benchmark.py"])
    code_changed = sorted(k for k in b["provenance"]["code_sha256"]
                          if b["provenance"]["code_sha256"][k] != a["provenance"]["code_sha256"].get(k))
    v3_identical = (b["operating_points_v3_protocol"] == a["operating_points_v3_protocol"]
                    and b["stream_event_classification_audit_definition"] == a["stream_event_classification_audit_definition"]
                    and b["a0_reproduced"] == a["a0_reproduced"])
    vids = sorted(b["decision_layer_per_video_levels"])
    stride = int(round(10.0 / b["decision_layer"]["policy"]["step_rate_hz"]))
    times = _times(vids, stride)
    recs = _dev_records(set(vids))
    trans = Counter()
    pos_change, neg = Counter(), {"before_episodes": 0, "after_episodes": 0, "hours": 0.0, "videos_more": 0, "videos_fewer": 0}
    restored_episodes = {"positive_videos": 0, "negative_videos": 0}
    examples = {}
    for v in vids:
        lb = _expand(b["decision_layer_per_video_levels"][v]["levels_rle"])
        la = _expand(a["decision_layer_per_video_levels"][v]["levels_rle"])
        t = times[v][:len(lb)]
        assert len(lb) == len(la) == len(t), v
        trans.update(zip(lb.tolist(), la.tolist()))
        ob, oa = _onsets(t, lb, ALERT), _onsets(t, la, ALERT)
        # an "after" alert episode is restored if none of its steps was an alert before
        on_a = np.isin(la, list(ALERT))
        starts = [i for i in range(len(on_a)) if on_a[i] and (i == 0 or not on_a[i - 1])]
        restored = 0
        for s in starts:
            e = s
            while e + 1 < len(on_a) and on_a[e + 1]:
                e += 1
            if not np.isin(lb[s:e + 1], list(ALERT)).any():
                restored += 1
        r = recs[v]
        if r.label == 1 and r.time_of_event is not None:
            cb, lead_b = classify(t, ob, float(r.time_of_event))
            ca, lead_a = classify(t, oa, float(r.time_of_event))
            norm = lambda c: "missed" if c.startswith("miss") else c  # noqa: E731
            pos_change[(norm(cb), norm(ca))] += 1
            restored_episodes["positive_videos"] += restored
            if norm(cb) != norm(ca) and len(examples) < 10:
                examples[v] = {"before": cb, "after": ca, "lead_before_s": lead_b, "lead_after_s": lead_a,
                               "event_time_s": float(r.time_of_event)}
        elif r.label == 0:
            neg["before_episodes"] += len(ob)
            neg["after_episodes"] += len(oa)
            neg["hours"] += float(t[-1] - t[0]) / 3600.0
            neg["videos_more"] += int(len(oa) > len(ob))
            neg["videos_fewer"] += int(len(oa) < len(ob))
            restored_episodes["negative_videos"] += restored
    neg["before_per_hour"] = neg["before_episodes"] / neg["hours"]
    neg["after_per_hour"] = neg["after_episodes"] / neg["hours"]
    keys = ("timely", "late_only", "missed", "recall_timely", "late_rate", "miss_rate")
    side = {}
    for name in ("alert_moderate_or_high", "alert_high", "alert_insufficient_evidence"):
        mb, ma = b["decision_layer"][name], a["decision_layer"][name]
        side[name] = {"before": {k: mb[k] for k in keys} | {"lead_p50_s": (mb["lead_time_s"] or {}).get("p50"),
                                                          "neg_episodes_per_hour": mb["negatives"]["episodes_per_hour"]},
                      "after": {k: ma[k] for k in keys} | {"lead_p50_s": (ma["lead_time_s"] or {}).get("p50"),
                                                         "neg_episodes_per_hour": ma["negatives"]["episodes_per_hour"]}}
    db, da = b["decision_layer"], a["decision_layer"]
    return {"before": before_tag, "after": after_tag, "same_protocol": same_protocol, "code_changed_between_runs": code_changed,
            "v3_risk_streams_identical": v3_identical,
            "step_levels": {"before": db["step_level_counts"], "after": da["step_level_counts"], "n_steps": db["n_steps"]},
            "step_transitions_before_to_after": {f"{x} -> {y}": n for (x, y), n in sorted(trans.items()) if x != y},
            "blocked_before": {"moderate_steps_shown_as_insufficient": trans[("INSUFFICIENT_EVIDENCE", "MODERATE")],
                               "high_steps_hidden": trans[("INSUFFICIENT_EVIDENCE", "HIGH")],
                               "low_steps_shown_as_insufficient": trans[("INSUFFICIENT_EVIDENCE", "LOW")],
                               "high_steps_flagged_cautious_by_sl": db["high_cautious_due_to_sl_steps"],
                               "insufficient_due_to_sl_steps": db["insufficient_due_to_sl_steps"]},
            "after_checks": {"insufficient_due_to_sl_steps": da["insufficient_due_to_sl_steps"],
                             "high_cautious_due_to_sl_steps": da["high_cautious_due_to_sl_steps"]},
            "restored_alert_episodes": restored_episodes,
            "positive_outcome_changes_moderate_or_high": {f"{x} -> {y}": n for (x, y), n in sorted(pos_change.items())},
            "positive_outcome_change_examples": examples,
            "false_alarms_moderate_or_high_on_negatives": neg,
            "decision_alerts": side}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("before")
    ap.add_argument("after")
    a = ap.parse_args(argv)
    out = ROOT / OUT_DIR / f"compare_{a.before}__{a.after}.json"
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    res = compare(a.before, a.after)
    out.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "positive_outcome_change_examples"}, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
