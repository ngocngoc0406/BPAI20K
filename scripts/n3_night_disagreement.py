"""Coordinator (dev only): top-K night frames on which the pilot ensemble disagrees most (U-MI), exported as one blind image
package per annotator for an independent re-labelling round.

  python -m scripts.n3_night_disagreement --k 50 --annotators A B C D

- Night = dev videos with light_conditions "Dark" (FrameStudy drops held-out ids; from_dev_cache double-checks).
- Model = the pilot's round-0 FrameEnsemble (configs/n3_studio_pilot.json, initial labels from its manifest): no new labels.
- Diversity: at most 2 frames per video, at least 1 s apart (studio.select, strategy "mi").
- Every annotator gets the SAME K images under the same task ids, in a different shuffled order, with no score or source.
- Coordinator-only files (mapping task_id -> frame, MI, risk) go to data/n3_night/coordinator/ (data/ is never committed).
"""
import argparse
import csv
import io
import json
import secrets
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from safedrive_v4.frame_al import candidates as C
from safedrive_v4.frame_al.dev_pool import pool_candidates
from safedrive_v4.n3_07a.data import FrameStudy, source_frame_index
from safedrive_v4.n3_07a.model import FrameEnsemble
from safedrive_v4.n3_07a.uncertainty import metrics
from safedrive_v4.n3_ext.hard_groups import raw_proxies
from safedrive_v4.n3_ext.k3_validation import ANSWER_FIELDS
from safedrive_v4.n3_ext.studio import describe, select

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/n3_night"


def pilot_model():
    cfg = json.loads((ROOT / "configs/n3_studio_pilot.json").read_text(encoding="utf-8"))
    initial = json.loads((ROOT / "experiments/v4/n3_studio/manifest.json").read_text(encoding="utf-8"))["initial"]
    study = FrameStudy(max_videos=cfg["max_videos"])
    cs, oracle, _ = pool_candidates(study, cfg["fold"])
    labels = oracle.fork().reveal(initial, 0)
    pos = pd.Series(np.arange(len(cs.table)), index=cs.table.frame_id)
    ii = pos.loc[list(labels)].values
    return FrameEnsemble(cfg["ensemble_members"], cfg["seed"]).fit(cs.X[ii], list(labels.values()), cs.table.video_id.values[ii]), cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--annotators", nargs="+", default=["A", "B", "C", "D"])
    ap.add_argument("--per-video", type=int, default=2)
    args = ap.parse_args()

    model, cfg = pilot_model()
    study = FrameStudy()
    night = sorted(v for v in study.dev if study.recs[v].meta.get("light_conditions") == "Dark")
    cs = C.from_dev_cache(study, night)
    tab = cs.table.reset_index(drop=True)
    m = metrics(model.predict_samples(cs.X))
    pool = describe(tab, raw_proxies(study, tab.video_id, tab.step), m["p_mean"], m["U-MI"])
    picks = select(pool, "mi", args.k, cfg["seed"], (), cap=args.per_video, gap=1.0).reset_index(drop=True)
    if len(picks) < args.k:
        raise SystemExit(f"only {len(picks)} night frames available for K={args.k}")

    salt = secrets.token_hex(16)
    rng = np.random.default_rng(secrets.randbits(32))
    picks["task_id"] = [f"N{i + 1:03d}" for i in rng.permutation(len(picks))]   # neutral ids: no rank, no source
    images = {}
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
        images[r.task_id] = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()

    (OUT / "coordinator").mkdir(parents=True, exist_ok=True)
    cols = ["task_id", "frame_id", "video_id", "t", "mi", "risk", "context"]
    picks.sort_values("mi", ascending=False)[cols].to_csv(OUT / "coordinator/key.csv", index=False)
    (OUT / "coordinator/manifest.json").write_text(json.dumps(dict(
        k=len(picks), annotators=args.annotators, night_videos=len(night), night_frames=len(pool),
        videos_selected=int(picks.video_id.nunique()), per_video_cap=args.per_video, model="pilot round-0 FrameEnsemble",
        pilot_config=cfg, salt_sha256=__import__("hashlib").sha256(salt.encode()).hexdigest()), indent=2), encoding="utf-8")

    header = ["order", "task_id", *ANSWER_FIELDS, "notes"]
    for who in args.annotators:
        order = list(rng.permutation(picks.task_id.values))
        sheet = io.StringIO()
        w = csv.writer(sheet)
        w.writerow(header)
        for i, tid in enumerate(order, 1):
            w.writerow([i, tid] + [""] * (len(ANSWER_FIELDS) + 1))
        d = OUT / f"goi_{who}"
        (d / "images").mkdir(parents=True, exist_ok=True)
        for tid in order:
            (d / "images" / f"{tid}.jpg").write_bytes(images[tid])
        (d / f"phieu_{who}.csv").write_text(sheet.getvalue(), encoding="utf-8-sig")
        with zipfile.ZipFile(OUT / f"goi_{who}.zip", "w") as z:
            for tid in order:
                z.writestr(f"images/{tid}.jpg", images[tid])
            z.writestr(f"phieu_{who}.csv", "﻿" + sheet.getvalue())
            z.writestr("HUONG_DAN_GAN_NHAN.md", GUIDE)
        (d / "HUONG_DAN_GAN_NHAN.md").write_text(GUIDE, encoding="utf-8")
    print(json.dumps(dict(k=len(picks), night_videos=len(night), night_frames=len(pool), videos=int(picks.video_id.nunique()),
                          mi_min=float(picks.mi.min()), mi_max=float(picks.mi.max()), out=str(OUT)), indent=1))


GUIDE = (ROOT / "docs/N3_DEM_HUONG_DAN_GAN_NHAN.md").read_text(encoding="utf-8")

if __name__ == "__main__":
    main()
