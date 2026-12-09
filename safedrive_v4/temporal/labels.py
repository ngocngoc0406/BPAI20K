"""Step labels for multi-horizon anticipation and a validity audit of the Nexar time annotations."""
from __future__ import annotations

import numpy as np

HORIZONS = (1.0, 2.0, 3.0, 5.0)


def step_targets(times: np.ndarray, label: int, t_event: float | None, horizons=HORIZONS):
    """y[t, h] = 1 iff the video is positive and the event happens within (0, h] seconds after t.
    mask[t] = False for steps at/after the event of a positive video (never used for training or scoring)."""
    times = np.asarray(times, float)
    y = np.zeros((len(times), len(horizons)), np.float32)
    mask = np.ones(len(times), bool)
    if label == 1 and t_event is not None:
        lead = t_event - times
        mask = lead > 0
        for j, h in enumerate(horizons):
            y[:, j] = (lead > 0) & (lead <= h)
    return y, mask


def audit(recs: dict, feats: dict) -> dict:
    """Checks the time annotations before training: event inside the clip, alert not after event, enough history."""
    issues = {"event_outside_clip": [], "alert_after_event": [], "event_before_2s": [], "positive_without_event": [],
              "negative_with_event": []}
    for v, r in recs.items():
        f = feats.get(v)
        if f is None:
            continue
        dur = float(f.times[-1])
        if r.label == 1:
            if r.time_of_event is None:
                issues["positive_without_event"].append(v)
                continue
            if not 0 < r.time_of_event <= dur + 0.5:
                issues["event_outside_clip"].append(v)
            if r.time_of_alert is not None and r.time_of_alert > r.time_of_event:
                issues["alert_after_event"].append(v)
            if r.time_of_event < 2.0:
                issues["event_before_2s"].append(v)
        elif r.time_of_event is not None:
            issues["negative_with_event"].append(v)
    return {k: {"n": len(x), "ids": sorted(x)[:20]} for k, x in issues.items()}
