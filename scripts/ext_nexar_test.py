"""External labelled Nexar clips (test-public = EXT-DEV, test-private = EXT-CONFIRM; roles fixed in
docs/SAFEDRIVE_V4_PERF_PLAN.md, Giai đoạn 3). The project's own held-out videos are never touched.

  python -m scripts.ext_nexar_test records      -> data/processed/ext/records.json (labels from Nexar's CSVs, human labels)
  python -m scripts.ext_nexar_test dedup        -> perceptual-hash check against every train video (content duplicates)
  python -m scripts.ext_nexar_test extract [--split public|private]   V3 feature cache (frozen extractor, --no-cnn mode)
  python -m scripts.ext_nexar_test rel2         -> rel2 channels for the cached clips

Clip time axis: each clip ends `time_to_accident` s before the event, so in clip time the event is at duration + tta.
Video ids are prefixed (tp_/tq_) so they never collide with train ids.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RAW = ROOT / "data/raw/nexar_test"
OUT = ROOT / "data/processed/ext"
FEAT = ROOT / "data/processed/features_ext"
PREFIX = {"test-public": "tp_", "test-private": "tq_"}


def records():
    import cv2
    rows = []
    for split, pre in PREFIX.items():
        for lab_dir, lab in (("positive", 1), ("negative", 0)):
            md = pd.read_csv(RAW / split / lab_dir / "metadata.csv")
            for d in md.to_dict("records"):
                p = RAW / split / lab_dir / d["file_name"]
                if not p.exists():
                    continue
                cap = cv2.VideoCapture(str(p))
                dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 30.0)
                cap.release()
                tta = float(d["time_to_accident"]) if pd.notna(d.get("time_to_accident")) else None
                te = dur + tta if lab == 1 and tta is not None else None
                ta = None
                if lab == 1 and pd.notna(d.get("time_of_alert")) and pd.notna(d.get("time_of_event")):
                    ta = te - (float(d["time_of_event"]) - float(d["time_of_alert"]))   # same alert lead, in clip time
                rows.append(dict(video_id=pre + Path(d["file_name"]).stem, split=split, path=str(p.relative_to(ROOT)), label=lab,
                                 duration=round(dur, 3), time_to_accident=tta, time_of_event=te, time_of_alert=ta,
                                 light_conditions=d.get("light_conditions"), weather=d.get("weather"), scene=d.get("scene")))
    sol = pd.read_csv(RAW / "solution.csv")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "records.json").write_text(json.dumps(rows, indent=1, default=str), encoding="utf-8")
    df = pd.DataFrame(rows)
    print(df.groupby(["split", "label"]).size(), "\nsolution.csv rows:", len(sol))
    print("duration s:", df.duration.describe().round(2).to_dict())
    print("tta:", df[df.label == 1].time_to_accident.value_counts().to_dict())


def _ahash(frame):
    import cv2
    g = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (16, 9), interpolation=cv2.INTER_AREA)
    return (g > g.mean()).ravel()


def _hashes(path, n=6):
    import cv2
    cap = cv2.VideoCapture(str(path))
    N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for i in np.linspace(0, max(N - 2, 0), n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok:
            out.append(_ahash(f))
    cap.release()
    return np.array(out)


def dedup():
    """A clip is a duplicate candidate if its middle frame's hash is within 8 bits of any frame hash of a train video."""
    train = sorted((ROOT / "data/raw/nexar/train").rglob("*.mp4"))
    cache = OUT / "train_hashes.npz"
    if cache.exists():
        z = np.load(cache)
        H, owner = z["H"], z["owner"]
    else:
        H, owner = [], []
        for i, p in enumerate(train):
            h = _hashes(p, n=40)
            H.append(h)
            owner += [p.stem] * len(h)
            if i % 200 == 0:
                print("train", i, flush=True)
        H, owner = np.concatenate(H), np.array(owner)
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, H=H, owner=owner)
    if not (OUT / "records.json").exists():
        print("train hashes cached; run `records` after the download, then `dedup` again")
        return
    recs = json.loads((OUT / "records.json").read_text(encoding="utf-8"))
    dups = []
    for i, r in enumerate(recs):
        h = _hashes(ROOT / r["path"], n=3)
        if not len(h):
            continue
        d = (h[:, None, :] != H[None]).sum(-1)              # (3, n_train_frames)
        best = d.min(1)
        if (best <= 8).sum() >= 2:
            dups.append(dict(video_id=r["video_id"], train=str(owner[d.min(0).argmin()]), dist=best.tolist()))
        if i % 200 == 0:
            print("clip", i, len(dups), flush=True)
    (OUT / "dedup.json").write_text(json.dumps({"n_clips": len(recs), "n_dup_candidates": len(dups), "dups": dups}, indent=1))
    print("duplicate candidates:", len(dups))


def extract(split):
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    from src.features.extractor import FeatureExtractor
    from src.preprocessing.feature_cache import cache_path, save_features
    from src.utils.config import load_config
    cfg = load_config()
    recs = [r for r in json.loads((OUT / "records.json").read_text(encoding="utf-8")) if split in (None, r["split"].split("-")[1])]
    fx = FeatureExtractor(cfg, use_cnn=False)
    fdir = FEAT
    done = 0
    for r in recs:
        out = cache_path(fdir, r["video_id"])
        if out.exists():
            continue
        feats, _ = fx.extract(ROOT / r["path"], r["video_id"])
        save_features(feats, out)
        done += 1
        if done % 25 == 0:
            print(done, "clips", flush=True)
    print("DONE extract", split, done, flush=True)


def rel2():
    from safedrive_v4.temporal.rel2 import derive_rel2
    d = ROOT / "data/processed/features_rel2"
    for p in sorted((FEAT / "clean").glob("*.npz")):
        q = d / f"{p.stem}.npy"
        if not q.exists():
            f = np.load(p)
            np.save(q, derive_rel2(f["times"], f["tracks"], f["ego"]))
    print("DONE rel2")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--split", default=None)
    a = ap.parse_args()
    {"records": records, "dedup": dedup, "rel2": rel2}.get(a.cmd, lambda: extract(a.split))()
