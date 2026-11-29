"""N3-07A feasibility audit for IMAGE/FRAME-level selection (read-only: reads videos' headers, feature caches and labels;
trains NO model, scores NO frame, reads NO held-out label for any decision; held-out videos are only counted).

Checks:
  video structure (fps, frame count, resolution, decodability of first/middle/last frame on a sample of dev videos);
  10 Hz keyframe grid of the feature caches and its mapping to video frame indices;
  label status of every dev keyframe (see LABEL_STATUS);
  availability of label-free difficulty proxies per keyframe.
Output: experiments/v4/n3_07a_feasibility_audit.json
Usage: python -m safedrive_v4.evaluation.n3_07a_audit [--sample 60]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

LABEL_STATUS = {
    "labeled_risk": "event video, t in [time_of_alert, time_of_event] (Nexar's annotated anticipation interval)",
    "labeled_risk_L7": "event video, t in [time_of_event - 2.0, time_of_event - 0.3] (v3 training-positive rule; overlaps labeled_risk)",
    "confirmed_normal_clip": "keyframe of a video whose clip-level human label is 'no collision / near-miss' (confirmed at CLIP level, not per frame)",
    "unknown_pre_alert": "event video, t < time_of_alert: NOT labeled; must not be assumed normal",
    "unknown_post_event": "event video, t > time_of_event: aftermath; NOT labeled",
    "no_window": "t < 1.0 s: no complete 1 s model window (cannot be scored)",
}


def status(r, t: float) -> str:
    if t < 1.0:
        return "no_window"
    if r.label == 0:
        return "confirmed_normal_clip"
    if t > r.time_of_event:
        return "unknown_post_event"
    if t >= r.time_of_alert:
        return "labeled_risk"
    return "unknown_pre_alert"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=60)
    a = ap.parse_args()
    import cv2
    from run_ew_study import Study
    from safedrive_v4.config import resolve
    st = Study("full", False)
    dev = st.dev
    held_n = len(st.test) + len(st.test_ext)
    # 1. video structure on a fixed random sample of dev videos (seed 20261129)
    rng = np.random.default_rng(20261129)
    sample = sorted(rng.choice(dev, min(a.sample, len(dev)), replace=False))
    vids = []
    for v in sample:
        cap = cv2.VideoCapture(str(st.recs[v].path))
        fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ok = []
        for idx in (0, n // 2, max(n - 2, 0)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok.append(bool(cap.read()[0]))
        cap.release()
        times = st.feats[v].times
        last_idx = int(round(times[-1] * fps)) if fps else -1
        vids.append({"video": v, "fps": fps, "frames": n, "w": w, "h": h, "duration_s": n / fps if fps else None,
                     "decodable_first_mid_last": ok, "cache_steps": len(times), "cache_dt_median": float(np.median(np.diff(times))),
                     "cache_last_t": float(times[-1]), "last_keyframe_index": last_idx, "keyframe_index_in_range": 0 <= last_idx < n})
    # 2. label status of every dev keyframe
    cnt, per_label = Counter(), {0: Counter(), 1: Counter()}
    l7 = 0
    steps_total = 0
    for v in dev:
        r, t = st.recs[v], st.feats[v].times
        steps_total += len(t)
        for x in t:
            s = status(r, float(x))
            cnt[s] += 1
            per_label[r.label][s] += 1
        if r.label == 1:
            l7 += int(((t >= r.time_of_event - 2.0) & (t <= r.time_of_event - 0.3)).sum())
    # 3. label-free difficulty proxies available per keyframe (names only + coverage)
    f0 = st.feats[dev[0]]
    proxies = {
        "night_low_light": "clip metadata light_conditions (Dark/Twilight) + per-step brightness channel of the cache (pixel)",
        "rain_fog_glare": "clip metadata weather (Rain/Snow/Fog); glare: saturated-pixel share needs frame decode (not cached)",
        "motion_blur": "NOT cached: Laplacian variance needs frame decode (cheap, deterministic, label-free); frame-difference channel as weak proxy",
        "occlusion": "scene-graph OCCLUDING edges per step (v4 precomputed channels) + box overlap from tracks",
        "small_objects": "min / median normalised box area of tracks at the step (cache tracks)",
        "dense_traffic": "number of tracked road users at the step (cache tracks)",
        "complex_interaction": "number of interaction relations (CUTTING_IN, CROSSING, INTERACTING_WITH, POTENTIAL_CONFLICT) at the step (SG channels)",
        "rare_scenario": "inverse frequency of the clip's light x weather x scene combination + rare-rule firing (R01/R04/R05)",
        "model_disagreement": "std / mutual information between ensemble members of the CURRENT research model (never the frozen v3: it was trained on all dev labels)",
    }
    tr = f0.tracks
    out = {
        "note": "read-only feasibility audit; no model trained; held-out only counted",
        "dev_videos": len(dev), "dev_event_videos": int(sum(st.recs[v].label for v in dev)), "held_out_videos_not_used": held_n,
        "raw_videos_found": sum(1 for v in dev if Path(st.recs[v].path).exists()),
        "video_sample": {"n": len(vids), "fps_values": dict(Counter(round(x["fps"], 2) for x in vids)),
                         "resolutions": dict(Counter(f"{x['w']}x{x['h']}" for x in vids)),
                         "duration_s_median": float(np.median([x["duration_s"] for x in vids])),
                         "all_decodable": all(all(x["decodable_first_mid_last"]) for x in vids),
                         "keyframe_mapping_ok": all(x["keyframe_index_in_range"] for x in vids),
                         "cache_dt_median": float(np.median([x["cache_dt_median"] for x in vids])), "videos": vids},
        "keyframes": {"grid_hz": round(1 / float(np.median([x["cache_dt_median"] for x in vids])), 2), "total_dev": steps_total,
                      "status_counts": dict(cnt), "status_share": {k: v / steps_total for k, v in cnt.items()},
                      "by_clip_label": {str(k): dict(v) for k, v in per_label.items()}, "labeled_risk_L7_count": l7,
                      "definitions": LABEL_STATUS},
        "cache_fields": {"times": list(f0.times.shape), "motion": list(f0.motion.shape), "diff": None if f0.diff is None else list(f0.diff.shape),
                         "ego": None if f0.ego is None else list(f0.ego.shape), "tracks_columns": "[step, track_id, cls, conf, x1, y1, x2, y2]",
                         "tracks_rows_example": int(len(tr)), "visual_cnn": list(f0.visual.shape)},
        "difficulty_proxies": proxies,
    }
    resolve("experiments/v4/n3_07a_feasibility_audit.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("dev_videos", "dev_event_videos", "raw_videos_found", "held_out_videos_not_used")}))
    print(json.dumps({k: v for k, v in out["video_sample"].items() if k != "videos"}))
    print(json.dumps({k: v for k, v in out["keyframes"].items() if k != "definitions"}, indent=1))
    print(json.dumps(out["cache_fields"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
