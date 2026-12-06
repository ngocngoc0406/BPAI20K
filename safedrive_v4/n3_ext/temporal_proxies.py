"""Causal, unlabelled detector/track proxies; none of these is an observed error."""
from collections import Counter

import numpy as np
import pandas as pd


def temporal_proxies(features) -> pd.DataFrame:
    names = list(features.meta["motion_features"])
    boxes = {}
    for step, tid, cls, conf, x1,y1,x2,y2 in features.tracks:
        boxes.setdefault(int(step), {})[int(tid)] = (int(cls), conf, np.array([x1,y1,x2,y2]))
    previous, previous_delta, seen = {}, {}, set()
    rows=[]
    for t in range(len(features.times)):
        current = boxes.get(t,{})
        common = current.keys() & previous.keys()
        delta = {i:current[i][2]-previous[i][2] for i in common}
        jitter = [np.mean(np.abs(delta[i]-previous_delta[i])) for i in delta.keys() & previous_delta.keys()]
        interior_lost = sum(np.all(previous[i][2][:2]>.05) and np.all(previous[i][2][2:]<.95)
                            for i in previous.keys()-current.keys())
        rows.append(dict(box_jitter=np.mean(jitter) if jitter else 0,
            class_instability=sum(current[i][0]!=previous[i][0] for i in common)/max(1,len(common)),
            conf_instability=sum(abs(current[i][1]-previous[i][1]) for i in common)/max(1,len(common)),
            disappearance=interior_lost/max(1,len(previous)),
            reappearing=sum(i in seen for i in current.keys()-previous.keys())/max(1,len(current)),
            small_share=sum((v[2][2]-v[2][0])*(v[2][3]-v[2][1])<.01 for v in current.values())/max(1,len(current)),
            classes=len({v[0] for v in current.values()}),objects=len(current),
            brightness=float(features.motion[t,names.index("brightness")]) if "brightness" in names else np.nan))
        seen.update(current)
        previous, previous_delta = current,delta
    return pd.DataFrame(rows)
