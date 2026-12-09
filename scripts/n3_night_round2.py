"""Coordinator (dev only): round-2 night image package for CVAT box labelling.

  python -m scripts.n3_night_round2 --k-mi 30 --k-random 20

- Night = dev videos with light_conditions "Dark". Round-1 frames (data/n3_night/coordinator/key.csv) are excluded.
- Two strata: `mi` (model-disagreement, same model as round 1) and `random` (unbiased sample for the detector evaluation).
  The stratum is coordinator-only; annotators see neutral ids N051.. in shuffled order.
- Output goes to data/n3_night_r2/ (round 1 is never touched): anh/*.jpg, anh_vong2.zip, coordinator/key.csv, manifest.json.
"""
import argparse
import csv
import json
import secrets
import zipfile
from pathlib import Path

import cv2
import numpy as np

from safedrive_v4.frame_al import candidates as C
from safedrive_v4.n3_07a.data import FrameStudy, source_frame_index
from safedrive_v4.n3_07a.uncertainty import metrics
from safedrive_v4.n3_ext.hard_groups import raw_proxies
from safedrive_v4.n3_ext.studio import describe, select
from scripts.n3_night_disagreement import pilot_model

ROOT = Path(__file__).resolve().parents[1]
R1 = ROOT / "data/n3_night/coordinator/key.csv"
OUT = ROOT / "data/n3_night_r2"
FIRST_ID = 51


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k-mi", type=int, default=30)
    ap.add_argument("--k-random", type=int, default=20)
    ap.add_argument("--cap", type=int, default=4, help="max frames per video over BOTH rounds")
    args = ap.parse_args()
    if OUT.exists():
        raise SystemExit(f"{OUT} already exists: refusing to overwrite a round-2 package")

    r1 = [r["frame_id"] for r in csv.DictReader(R1.open(encoding="utf-8-sig"))]
    model, cfg = pilot_model()
    study = FrameStudy()
    night = sorted(v for v in study.dev if study.recs[v].meta.get("light_conditions") == "Dark")
    cs = C.from_dev_cache(study, night)
    tab = cs.table.reset_index(drop=True)
    m = metrics(model.predict_samples(cs.X))
    pool = describe(tab, raw_proxies(study, tab.video_id, tab.step), m["p_mean"], m["U-MI"])
    held = [f for f in r1 if f not in set(pool.frame_id)]
    if held:
        raise SystemExit(f"round-1 frames missing from the pool: {held[:3]}")

    a = select(pool, "mi", args.k_mi, cfg["seed"], r1, cap=args.cap, gap=1.0).assign(stratum="mi")
    b = select(pool, "random", args.k_random, cfg["seed"] + 1, list(r1) + list(a.frame_id), cap=args.cap, gap=2.0).assign(stratum="random")
    picks = a._append(b, ignore_index=True) if hasattr(a, "_append") else a.append(b, ignore_index=True)
    if len(picks) != args.k_mi + args.k_random or picks.frame_id.duplicated().any() or set(picks.frame_id) & set(r1):
        raise SystemExit("selection failed sanity checks")

    rng = np.random.default_rng(secrets.randbits(32))
    picks["task_id"] = [f"N{FIRST_ID + i:03d}" for i in rng.permutation(len(picks))]
    picks = picks.sort_values("task_id").reset_index(drop=True)
    (OUT / "anh").mkdir(parents=True)
    (OUT / "coordinator").mkdir()
    for r in picks.itertuples():
        study.check_dev(r.video_id)
        f = study.feats(r.video_id)
        idx = source_frame_index(r.step, f.meta["source_fps"], f.fps, f.meta.get("start_s", 0))
        cap = cv2.VideoCapture(str(study.recs[r.video_id].path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            raise SystemExit(f"cannot decode {r.frame_id}")
        (OUT / "anh" / f"{r.task_id}.jpg").write_bytes(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes())
    picks[["task_id", "stratum", "frame_id", "video_id", "t", "mi", "risk", "context"]].to_csv(OUT / "coordinator/key.csv", index=False)
    with zipfile.ZipFile(OUT / "anh_vong2.zip", "w") as z:
        for r in picks.itertuples():
            z.write(OUT / "anh" / f"{r.task_id}.jpg", f"{r.task_id}.jpg")
    r1_videos = {f.split("_")[0] if "_" in f else f[:5] for f in r1}
    (OUT / "coordinator/manifest.json").write_text(json.dumps(dict(
        k=len(picks), k_mi=args.k_mi, k_random=args.k_random, cap_total_per_video=args.cap, videos=int(picks.video_id.nunique()),
        night_videos=len(night), new_videos_vs_round1=int(len(set(picks.video_id) - set(pool[pool.frame_id.isin(r1)].video_id))),
        model="pilot round-0 FrameEnsemble", stratum_counts=picks.stratum.value_counts().to_dict()), indent=2), encoding="utf-8")
    print(json.dumps(json.loads((OUT / "coordinator/manifest.json").read_text()), indent=1))


if __name__ == "__main__":
    main()
