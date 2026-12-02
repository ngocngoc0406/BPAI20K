"""Precompute decoded difficulty proxies (brightness, Laplacian variance, saturated share) for every 2 Hz keyframe of every DEV
video (data preparation only: no model, no label). Output (outside git, like other derived data):
  data/processed/n3_07a/decoded_proxies.npz  arrays frame_id, brightness, lap_var, sat_share  + manifest.json (sha256, counts)
Usage: python -m safedrive_v4.n3_07a.decoded
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

OUT = "data/processed/n3_07a/decoded_proxies.npz"


def load(path: str | None = None) -> dict:
    from safedrive_v4.config import resolve
    p = resolve(path or OUT)
    d = np.load(p, allow_pickle=False)
    return {f: (float(b), float(l), float(s)) for f, b, l, s in zip(d["frame_id"], d["brightness"], d["lap_var"], d["sat_share"])}


def main() -> int:
    from safedrive_v4.config import resolve
    from safedrive_v4.n3_07a.data import FrameStudy
    from safedrive_v4.n3_07a.features import decode_proxies
    st = FrameStudy()
    t0 = time.perf_counter()
    ids, b, l, s, missing = [], [], [], [], 0
    for k, v in enumerate(st.dev):
        fr = st.frames([v])
        d = decode_proxies(st.recs[v].path, fr.frame_index.tolist())
        for fid, fi in zip(fr.frame_id, fr.frame_index):
            if fi in d:
                ids.append(fid)
                b.append(d[fi][0]); l.append(d[fi][1]); s.append(d[fi][2])
            else:
                missing += 1
        if k % 200 == 0:
            print(f"{k}/{len(st.dev)} {time.perf_counter() - t0:.0f}s", flush=True)
    out = resolve(OUT)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, frame_id=np.array(ids), brightness=np.array(b, np.float32), lap_var=np.array(l, np.float32),
                        sat_share=np.array(s, np.float32))
    man = {"videos": len(st.dev), "frames": len(ids), "missing_frames": missing, "seconds": time.perf_counter() - t0,
           "sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "definition": "grey of the source frame resized to 640x360 (INTER_AREA): "
           "brightness = mean/255; lap_var = var(Laplacian ksize 3); sat_share = share of grey >= 250"}
    (out.parent / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(json.dumps(man, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
