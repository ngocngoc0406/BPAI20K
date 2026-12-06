"""N3-07A step 4 (exploratory, dev only): CREATE hard images and measure what they do to perception and to the frozen v3 model.

20 dev event videos + 20 dev normal videos (deterministic: sha1 order). Each video is re-encoded three ways and re-extracted with the
v3 FeatureExtractor (same settings as the app): identity (control for re-encoding), dark (gamma 2.2, x0.35, sensor noise),
blur (horizontal motion blur, 15 px). The frozen v3 model (read-only) scores windows ending at t_event - {0.5, 1.0, 1.5} s (event
videos) and at the same offsets from a fixed random anchor (normal videos, the v3 eval_samples rule, seed 4242).

Reported per transform: objects per frame, mean detection confidence, share of frames in the perception-hard set H, mean p on event
windows, ROC-AUC event vs normal windows. Output experiments/v4/n3_step4/summary.json. Temporary videos live in the scratch dir
given as argv[1] and are deleted after extraction.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safedrive_v4.n3_ext import e11  # noqa: E402
from safedrive_v4.frame_al.candidates import default_extractor, frozen_feature_config_ok  # noqa: E402
from safedrive_v4.n3_ext.hard_groups import HardGroups  # noqa: E402
from safedrive_v4.n3_07a.data import FrameStudy  # noqa: E402

N_EACH = 20
HS = (0.5, 1.0, 1.5)


def t_dark(f, rng):
    x = (f.astype(np.float32) / 255.0) ** 2.2 * 0.35
    x = x + rng.normal(0, 0.02, x.shape).astype(np.float32)
    return np.clip(x * 255, 0, 255).astype(np.uint8)


_K = np.zeros((15, 15), np.float32)
_K[7, :] = 1 / 15


def t_blur(f, rng):
    return cv2.filter2D(f, -1, _K)


TRANSFORMS = {"identity": lambda f, rng: f, "dark": t_dark, "blur": t_blur}


def rewrite(src: Path, dst: Path, fn, seed: int):
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    rng = np.random.default_rng(seed)
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.write(fn(f, rng))
    cap.release()
    out.release()


def raw_from_feat(feat, light, weather):
    import pandas as pd
    names = feat.meta["motion_features"]
    M = feat.motion
    d = {c: M[:, names.index(c)] for c in ("n_objects", "max_area", "mean_det_conf", "n_two_wheelers", "n_new_tracks",
                                            "n_lost_tracks", "max_lateral_in", "max_pair_closing")}
    df = pd.DataFrame(d)
    df["light"], df["weather"] = light, weather
    return df


def main():
    tmp = Path(sys.argv[1])
    tmp.mkdir(parents=True, exist_ok=True)
    frozen_feature_config_ok()
    from src.prediction.tabular_predictor import TabularPredictor
    v3 = TabularPredictor.load(ROOT / "models/safedrive_v3")
    study = FrameStudy()
    hg = e11.fit_groups(study)
    order = sorted(study.dev, key=lambda v: hashlib.sha1(v.encode()).hexdigest())
    ev = [v for v in order if study.recs[v].label == 1 and study.recs[v].available and (study.recs[v].time_of_event or 0) > 3][:N_EACH]
    nm = [v for v in order if study.recs[v].label == 0 and study.recs[v].available][:N_EACH]
    fx = default_extractor()
    rng = np.random.default_rng(4242)
    anchors = {}
    for v in nm:
        dur = float(study.feats(v).times[-1])
        anchors[v] = float(rng.uniform(min(6.0, dur), dur))
    res = {k: {"n_objects": [], "conf": [], "hard": [], "p_event": [], "p_normal": []} for k in TRANSFORMS}
    for v in ev + nm:
        study.check_dev(v)
        r = study.recs[v]
        for name, fn in TRANSFORMS.items():
            dst = tmp / f"{v}_{name}.mp4"
            rewrite(Path(r.path), dst, fn, int(v))
            feat, _ = fx.extract(dst, f"aug_{v}_{name}")
            dst.unlink()
            raw = raw_from_feat(feat, r.meta.get("light_conditions"), r.meta.get("weather"))
            G = hg.assign(raw)
            res[name]["n_objects"].append(float(raw.n_objects.mean()))
            res[name]["conf"].append(float(raw.mean_det_conf[raw.n_objects > 0].mean()) if (raw.n_objects > 0).any() else np.nan)
            res[name]["hard"].append(float(G[list(e11.HARD)].any(axis=1).mean()))
            if r.label == 1:
                t = np.array([r.time_of_event - h for h in HS])
                res[name]["p_event"] += list(map(float, v3.predict_at(feat, t)["p_mean"]))
            else:
                t = np.array([anchors[v] - (h - HS[0]) for h in HS])
                res[name]["p_normal"] += list(map(float, v3.predict_at(feat, t)["p_mean"]))
        print(v, {k: round(res[k]["n_objects"][-1], 2) for k in TRANSFORMS}, flush=True)
    from sklearn.metrics import roc_auc_score
    summ = {}
    for k, d in res.items():
        y = np.r_[np.ones(len(d["p_event"])), np.zeros(len(d["p_normal"]))]
        summ[k] = {"objects_per_frame": float(np.mean(d["n_objects"])), "det_conf": float(np.nanmean(d["conf"])),
                   "hard_share": float(np.mean(d["hard"])), "p_event_mean": float(np.mean(d["p_event"])),
                   "p_normal_mean": float(np.mean(d["p_normal"])),
                   "auc_event_vs_normal": float(roc_auc_score(y, np.r_[d["p_event"], d["p_normal"]]))}
    out = {"label": "N3-07A step 4, exploratory, dev only, frozen v3 read-only", "videos": {"event": ev, "normal": nm},
           "summary": summ, "raw": res}
    d = ROOT / "experiments/v4/n3_step4"
    d.mkdir(parents=True, exist_ok=True)
    (d / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
