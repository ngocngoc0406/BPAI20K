"""Causal VideoMAE embeddings for dev videos (new information source 'vmae').

  python -m scripts.extract_videomae --ids pilot|all

For every 0.5 s (every 5th step of the 10 Hz feature grid) the clip = the LAST 16 frames on the 10 Hz grid (1.6 s of past
video; padded by repeating the first frame at the start) -> VideoMAE-small (Kinetics-400 fine-tuned, MCG-NJU) -> mean of the
last hidden states (384-d). Causal: only frames <= t are used. Frames are squashed to 224x224 (whole field of view).
Output: data/processed/features_vmae/<id>.npz {steps, emb (N, 384) float16}. Resumable. Held-out is never loaded.
"""
import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from extract_vision_features import frames_on_grid  # noqa: E402

OUT = ROOT / "data/processed/features_vmae"
MODEL = "MCG-NJU/videomae-small-finetuned-kinetics"
EVERY, NF, BATCH = 5, 16, 16
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def prep(fr):
    a = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    return ((a - MEAN) / STD).transpose(2, 0, 1)


def main():
    from transformers import VideoMAEModel
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="pilot")
    a = ap.parse_args()
    from compare_y11m_v3 import make_study
    st = make_study("data/processed/features")
    assert not st.test and not st.test_ext, "held-out must not be loaded"
    ids = sorted(json.loads((ROOT / "data/processed/features_vis/pilot_ids.json").read_text())) if a.ids == "pilot" else sorted(st.dev)
    OUT.mkdir(parents=True, exist_ok=True)
    m = VideoMAEModel.from_pretrained(MODEL, torch_dtype=torch.float16).cuda().eval()
    t0, done = time.perf_counter(), 0
    for n, v in enumerate(ids):
        p = OUT / f"{v}.npz"
        if p.exists():
            continue
        buf, clips, steps, embs = deque(maxlen=NF), [], [], []

        def flush():
            if clips:
                x = torch.from_numpy(np.stack(clips)).cuda().half()
                with torch.inference_mode():
                    embs.append(m(pixel_values=x).last_hidden_state.mean(1).float().cpu().numpy())
                clips.clear()

        for k, fr in frames_on_grid(st.recs[v].path, fps=10.0, every=1, width=320):
            buf.append(prep(fr))
            if k % EVERY == 0:
                seq = list(buf)
                seq = [seq[0]] * (NF - len(seq)) + seq
                clips.append(np.stack(seq))
                steps.append(k)
                if len(clips) >= BATCH:
                    flush()
        flush()
        if steps:
            np.savez_compressed(p, steps=np.array(steps, np.int32), emb=np.concatenate(embs).astype(np.float16))
        done += 1
        if done % 25 == 0:
            print(f"{n + 1}/{len(ids)} {time.perf_counter() - t0:.0f}s", flush=True)
    print("VMAEDONE", len(ids), round(time.perf_counter() - t0))


if __name__ == "__main__":
    main()
