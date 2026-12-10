"""Verify VideoMAE features (schema, coverage, determinism) and write a provenance/hash manifest.

  python -m scripts.vmae_verify --ids pilot|all [--recompute 3]

Checks per video: npz keys {steps, emb}; emb (N, 384) float16 finite; steps = 0, 5, 10, ... (every 0.5 s on the 10 Hz grid)
and covering the V3 feature grid (N == ceil(T / 5)). --recompute re-embeds a few videos with the SAME preprocessing as
scripts/extract_videomae.py and reports the max abs / cosine difference (fp16 GPU kernels are not bit-exact).
Writes experiments/v4/video/vmae_manifest_<ids>.json: checkpoint id + resolved snapshot revision + weight sha256,
preprocessing constants, script sha256, per-video npz sha256. Held-out is never loaded.
"""
import argparse
import hashlib
import json
import math
import sys
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import extract_videomae as X  # noqa: E402

OUTD = ROOT / "experiments/v4/video"


def sha(p, n=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(n), b""):
            h.update(b)
    return h.hexdigest()


def embed(m, path):
    import torch
    from extract_vision_features import frames_on_grid
    buf, clips, steps = deque(maxlen=X.NF), [], []
    for k, fr in frames_on_grid(path, fps=10.0, every=1, width=320):
        buf.append(X.prep(fr))
        if k % X.EVERY == 0:
            seq = list(buf)
            clips.append(np.stack([seq[0]] * (X.NF - len(seq)) + seq))
            steps.append(k)
    out = []
    for i in range(0, len(clips), X.BATCH):
        x = torch.from_numpy(np.stack(clips[i:i + X.BATCH])).cuda().half()
        with torch.inference_mode():
            out.append(m(pixel_values=x).last_hidden_state.mean(1).float().cpu().numpy())
    return np.array(steps, np.int32), np.concatenate(out).astype(np.float16)


def checkpoint_info():
    from huggingface_hub import snapshot_download
    d = Path(snapshot_download(X.MODEL, local_files_only=True))
    w = sorted(list(d.glob("*.safetensors")) + list(d.glob("*.bin")))
    return {"model_id": X.MODEL, "snapshot_revision": d.name, "weights": {p.name: sha(p) for p in w},
            "config_sha256": sha(d / "config.json")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="pilot")
    ap.add_argument("--recompute", type=int, default=0)
    a = ap.parse_args()
    from compare_y11m_v3 import make_study
    st = make_study("data/processed/features")
    assert not st.test and not st.test_ext, "held-out must not be loaded"
    ids = sorted(json.loads((ROOT / "data/processed/features_vis/pilot_ids.json").read_text())) if a.ids == "pilot" else sorted(st.dev)
    bad, files, nclips = [], {}, 0
    for v in ids:
        p = X.OUT / f"{v}.npz"
        if not p.exists():
            bad.append((v, "missing"))
            continue
        z = np.load(p)
        s, e = z["steps"], z["emb"]
        T = len(st.feats[v].times)
        prob = []
        if set(z.files) != {"steps", "emb"}:
            prob.append("keys")
        if e.dtype != np.float16 or e.ndim != 2 or e.shape[1] != 384 or len(e) != len(s):
            prob.append(f"shape {e.shape} {e.dtype}")
        if not np.isfinite(e.astype(np.float32)).all():
            prob.append("nonfinite")
        if not np.array_equal(s, np.arange(len(s)) * X.EVERY):
            prob.append("steps")
        if len(s) != math.ceil(T / X.EVERY):
            prob.append(f"coverage N={len(s)} T={T}")
        if prob:
            bad.append((v, ";".join(prob)))
        files[v] = sha(p)
        nclips += len(s)
    rec = {}
    if a.recompute:
        import torch
        from transformers import VideoMAEModel
        m = VideoMAEModel.from_pretrained(X.MODEL, torch_dtype=torch.float16).cuda().eval()
        for v in [x for x in ids if x in files][:: max(1, len(files) // a.recompute)][:a.recompute]:
            s2, e2 = embed(m, st.recs[v].path)
            z = np.load(X.OUT / f"{v}.npz")
            e1, e2f = z["emb"].astype(np.float32), e2.astype(np.float32)
            cos = (e1 * e2f).sum(1) / (np.linalg.norm(e1, axis=1) * np.linalg.norm(e2f, axis=1) + 1e-9)
            rec[v] = {"steps_equal": bool(np.array_equal(s2, z["steps"])), "max_abs_diff": float(np.abs(e1 - e2f).max()),
                      "min_cosine": float(cos.min()), "bit_exact": bool(np.array_equal(e2, z["emb"]))}
            print(v, rec[v], flush=True)
    man = {"ids": a.ids, "n_videos": len(ids), "n_files": len(files), "n_clips": nclips, "problems": bad,
           "recompute": rec, "checkpoint": checkpoint_info(),
           "preprocessing": {"grid_fps": 10.0, "decode_width": 320, "clip_frames": X.NF, "every_steps": X.EVERY,
                             "resize": "224x224 INTER_AREA, whole frame (no crop)", "color": "BGR->RGB",
                             "norm_mean": X.MEAN.tolist(), "norm_std": X.STD.tolist(), "dtype": "fp16",
                             "pool": "mean of last_hidden_state over tokens", "pad": "repeat first frame (causal)"},
           "script_sha256": {"extract_videomae.py": sha(ROOT / "scripts/extract_videomae.py")},
           "files_sha256": files}
    OUTD.mkdir(parents=True, exist_ok=True)
    (OUTD / f"vmae_manifest_{a.ids}.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print("VERIFY", a.ids, "files", len(files), "problems", len(bad), bad[:5])


if __name__ == "__main__":
    main()
