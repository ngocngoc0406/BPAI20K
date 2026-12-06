"""N3-07A step 6 (exploratory, dev only): can a pre-detection low-light enhancement recover what step 4 showed is lost?

Frozen v3 detector + risk model untouched (read-only); only the pixels fed to the v3 FeatureExtractor change
(safedrive_v4/n3_ext/enhance.py, gated: frames with mean luminance >= 0.15 pass through unchanged).

Set S (synthetic): the same 40 dev videos as step 4; variants dark (identical to step 4, same seed: reproducibility check) and
dark_enh (dark, then enhance).
Set N (real night): dev videos with light_conditions Dark (Twilight is almost never gated), sha1 order; up to 20 event
(time_of_event > 3) + 20 normal; variants orig (re-encoded, control) and enh.
Set D (do-no-harm): the step-4 originals (mostly daytime); variants orig (= step-4 identity results, reused: same re-encode and
extractor) and enh.
Gate check: share of frames that would be enhanced in the step-4 originals (mostly daytime), every 10th frame.

Scoring exactly as step 4 (windows ending t_event - {0.5,1,1.5} s; normal anchors seed 4242). Delta AUC with a 2000x bootstrap over
videos (paired). Output experiments/v4/n3_step6/summary.json. argv[1] = scratch dir for temporary videos.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safedrive_v4.n3_ext import e11  # noqa: E402
from safedrive_v4.n3_ext.enhance import enhance, needs_enhance  # noqa: E402
from safedrive_v4.frame_al.candidates import default_extractor, frozen_feature_config_ok  # noqa: E402
from safedrive_v4.n3_07a.data import FrameStudy  # noqa: E402

_spec = importlib.util.spec_from_file_location("step4", ROOT / "scripts/n3_step4_synthetic_hard.py")
step4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(step4)

HS = step4.HS
N_EACH = 20
OUT = ROOT / "experiments/v4/n3_step6"


def t_dark_enh(f, rng):
    return enhance(step4.t_dark(f, rng))


SETS = {"N": {"orig": lambda f, rng: f, "enh": lambda f, rng: enhance(f)},     # real night first (the decisive set)
        "S": {"dark": step4.t_dark, "dark_enh": t_dark_enh},
        "D": {"orig": None, "enh": lambda f, rng: enhance(f)}}   # orig = step-4 identity (same re-encode), reused


def gate_share(path: str, every: int = 10) -> float:
    cap = cv2.VideoCapture(path)
    i = n = k = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % every == 0:
            n += 1
            k += needs_enhance(f)
        i += 1
    cap.release()
    return k / max(n, 1)


def auc(pe, pn):
    from sklearn.metrics import roc_auc_score
    y = np.r_[np.ones(len(pe)), np.zeros(len(pn))]
    return float(roc_auc_score(y, np.r_[pe, pn]))


def boot_delta(per_video, a, b, n=2000, seed=20261204):
    """per_video: list of (label, {variant: [p,p,p]}). Paired bootstrap over videos of AUC(b) - AUC(a)."""
    rng = np.random.default_rng(seed)
    ev = [d for lab, d in per_video if lab == 1]
    nm = [d for lab, d in per_video if lab == 0]
    out = []
    for _ in range(n):
        E = [ev[i] for i in rng.integers(0, len(ev), len(ev))]
        N = [nm[i] for i in rng.integers(0, len(nm), len(nm))]
        f = lambda v: auc(sum((d[v] for d in E), []), sum((d[v] for d in N), []))  # noqa: E731
        out.append(f(b) - f(a))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def main():
    if sys.platform == "win32":                        # keep the machine awake during the long extraction
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    tmp = Path(sys.argv[1])
    tmp.mkdir(parents=True, exist_ok=True)
    frozen_feature_config_ok()
    from src.prediction.tabular_predictor import TabularPredictor
    v3 = TabularPredictor.load(ROOT / "models/safedrive_v3")
    study = FrameStudy()
    hg = e11.fit_groups(study)
    s4 = json.loads((ROOT / "experiments/v4/n3_step4/summary.json").read_text(encoding="utf-8"))
    order = sorted(study.dev, key=lambda v: hashlib.sha1(v.encode()).hexdigest())

    def night(lab, cond):
        return [v for v in order if study.recs[v].available and study.recs[v].label == lab
                and study.recs[v].meta.get("light_conditions") == cond and (lab == 0 or (study.recs[v].time_of_event or 0) > 3)]
    vids = {"S": (s4["videos"]["event"], s4["videos"]["normal"]),
            "N": (night(1, "Dark")[:N_EACH], night(0, "Dark")[:N_EACH]),
            "D": (s4["videos"]["event"], s4["videos"]["normal"])}

    fx = default_extractor()
    results = {}
    for sname, variants in SETS.items():
        ev, nm = vids[sname]
        rng = np.random.default_rng(4242)
        anchors = {}
        for v in nm:
            dur = float(study.feats(v).times[-1])
            anchors[v] = float(rng.uniform(min(6.0, dur), dur))
        agg = {k: {"n_objects": [], "conf": [], "hard": [], "p_event": [], "p_normal": []} for k in variants}
        per_video = []
        for v in ev + nm:
            study.check_dev(v)
            r = study.recs[v]
            pv = {}
            for name, fn in variants.items():
                if fn is None:                          # reuse step-4 identity for this video
                    s4r = s4["raw"]["identity"]
                    i = (ev + nm).index(v)
                    a = agg[name]
                    a["n_objects"].append(s4r["n_objects"][i])
                    a["conf"].append(s4r["conf"][i])
                    a["hard"].append(s4r["hard"][i])
                    if r.label == 1:
                        p = s4r["p_event"][3 * i:3 * i + 3]
                    else:
                        j = i - len(ev)
                        p = s4r["p_normal"][3 * j:3 * j + 3]
                    a["p_event" if r.label == 1 else "p_normal"] += p
                    pv[name] = p
                    continue
                dst = tmp / f"{v}_{name}.mp4"
                step4.rewrite(Path(r.path), dst, fn, int(v))
                feat, _ = fx.extract(dst, f"aug6_{v}_{name}")
                dst.unlink()
                raw = step4.raw_from_feat(feat, r.meta.get("light_conditions"), r.meta.get("weather"))
                G = hg.assign(raw)
                a = agg[name]
                a["n_objects"].append(float(raw.n_objects.mean()))
                a["conf"].append(float(raw.mean_det_conf[raw.n_objects > 0].mean()) if (raw.n_objects > 0).any() else np.nan)
                a["hard"].append(float(G[list(e11.HARD)].any(axis=1).mean()))
                if r.label == 1:
                    t = np.array([r.time_of_event - h for h in HS])
                else:
                    t = np.array([anchors[v] - (h - HS[0]) for h in HS])
                p = list(map(float, v3.predict_at(feat, t)["p_mean"]))
                a["p_event" if r.label == 1 else "p_normal"] += p
                pv[name] = p
            per_video.append((int(r.label), pv))
            print(sname, v, {k: round(agg[k]["n_objects"][-1], 2) for k in variants}, flush=True)
        names = list(variants)
        summ = {k: {"objects_per_frame": float(np.mean(d["n_objects"])), "det_conf": float(np.nanmean(d["conf"])),
                    "hard_share": float(np.mean(d["hard"])), "p_event_mean": float(np.mean(d["p_event"])),
                    "p_normal_mean": float(np.mean(d["p_normal"])), "auc_event_vs_normal": auc(d["p_event"], d["p_normal"])}
                for k, d in agg.items()}
        summ["delta_auc"] = summ[names[1]]["auc_event_vs_normal"] - summ[names[0]]["auc_event_vs_normal"]
        summ["delta_auc_ci95"] = boot_delta(per_video, names[0], names[1])
        results[sname] = {"videos": {"event": ev, "normal": nm}, "summary": summ, "raw": agg}
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "partial.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
        print(sname, json.dumps(summ), flush=True)

    s4d = s4["summary"]["dark"]
    results["S"]["repro_vs_step4"] = {k: [s4d[k], results["S"]["summary"]["dark"][k]] for k in s4d}
    results["S"]["step4_identity"] = s4["summary"]["identity"]
    allv = s4["videos"]["event"] + s4["videos"]["normal"]
    gates = [gate_share(study.recs[v].path) for v in allv]
    ngates = [gate_share(study.recs[v].path) for v in vids["N"][0] + vids["N"][1]]
    out = {"label": "N3-07A step 6, exploratory, dev only, frozen v3 read-only",
           "enhance": {"thr": 0.15, "target": 0.45, "clahe_clip": 2.0, "clahe_tile": 8},
           "gate_share_step4_originals": float(np.mean(gates)), "gate_share_night_originals": float(np.mean(ngates)),
           "sets": results}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v["summary"] for k, v in results.items()}, indent=1))
    print("gate share (step4 originals / night originals):", out["gate_share_step4_originals"], out["gate_share_night_originals"])


if __name__ == "__main__":
    main()
