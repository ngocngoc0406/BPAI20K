"""Label status of a keyframe = label of the 1 s model window ENDING at the keyframe time t (protocol lock §1).

The status depends only on the window END time t (anticipation semantics: "at time t, should the system warn?"), exactly as
the v3 evaluation windows are labelled by their end time. Rules (closed intervals, tolerance 1e-6 s):
  ineligible_no_window   t < 1.0 s (the 10-step window would be left-padded; v3 pads, E9 excludes)
  interval_positive      event clip and time_of_alert <= t <= time_of_event   (Nexar's human-annotated anticipation interval)
  clip_weak_negative     normal clip (human clip-level label "no collision / near-miss"); a WEAK, clip-derived label: no
                         human looked at this frame individually
  unknown_pre_alert      event clip and t < time_of_alert  (never converted to negative)
  unknown_post_event     event clip and t > time_of_event  (never converted to negative or positive)
  unknown_no_interval    event clip without alert or event time (none in dev; kept for safety)
Partial overlap: a window that ends inside [alert, event] is positive even if it starts before the alert; a window that starts
inside the interval but ends after the event is unknown_post_event.
"""
from __future__ import annotations

import math

TOL = 1e-6
MIN_T = 1.0
POSITIVE, NEGATIVE = 1, 0
KNOWN = ("interval_positive", "clip_weak_negative")
UNKNOWN = ("unknown_pre_alert", "unknown_post_event", "unknown_no_interval")
INELIGIBLE = ("ineligible_no_window",)
LABEL_SOURCE = {"interval_positive": "nexar_interval (frame-level by construction from a human temporal interval)",
                "clip_weak_negative": "nexar_clip (clip-derived weak label)"}


def status(clip_label: int, time_of_alert, time_of_event, t: float) -> str:
    if t < MIN_T - TOL:
        return "ineligible_no_window"
    if clip_label == 0:
        return "clip_weak_negative"
    if time_of_event is None or time_of_alert is None or (isinstance(time_of_event, float) and math.isnan(time_of_event)):
        return "unknown_no_interval"
    if t > time_of_event + TOL:
        return "unknown_post_event"
    if t >= time_of_alert - TOL:
        return "interval_positive"
    return "unknown_pre_alert"


def label_of(st: str) -> int | None:
    """Training label for known statuses only; unknown / ineligible -> None (never 0)."""
    return POSITIVE if st == "interval_positive" else NEGATIVE if st == "clip_weak_negative" else None
