"""New input information for SafeDrive V4 (dev only): relative depth + pretrained visual embeddings, on the V3 time grid.

  python -m scripts.extract_vision_features --set pilot|all [--limit N]

Per video, every 2nd step of the 10 Hz feature grid (= the 5 Hz stream grid, same frame choice as the V3 extractor: first source
frame reaching each grid time, resized to width 640) is encoded on the GPU (fp16) by
  * Depth Anything V2 Small (relative disparity; NOT metric distance) -> per-track median disparity, corridor statistics,
  * DINOv2 Small -> CLS token, mean patch token inside tracked-object boxes, mean patch token in the ego corridor,
  * MobileNetV3-Small (ImageNet) -> global embedding,
  * DIS optical flow (320x180) between consecutive 5 Hz frames, minus the camera motion predicted by the cached homography
    (motion segmentation): residual-motion statistics in the ego corridor, in object boxes, in the side bands and background.
Disparity is normalised per frame by the median of the bottom road strip, so values are scale-free (relative).
Output: data/processed/features_vis/<id>.npz (git-ignored). Held-out videos are never read (dev ids only).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

OUT = ROOT / "data/processed/features_vis"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
DA_HW, DINO_HW, MB_HW = (252, 448), (224, 392), (224, 224)
CORR = (0.30, 0.70, 0.45, 0.90)          # ego corridor box (x0, x1, y0, y1), normalised image coordinates
ROAD = (0.30, 0.70, 0.90, 1.00)          # bottom strip used to normalise relative disparity


def pilot_ids(st, n=400, seed=77):
    rng = np.random.default_rng(seed)
    out = []
    for k in range(5):
        for lab in (0, 1):
            vs = sorted(v for v in st.dev if st.fold[v] == k and st.recs[v].label == lab)
            out += list(rng.choice(vs, n // 10, replace=False))
    return sorted(out)


def frames_on_grid(path, fps=10.0, every=2, width=640):
    cap = cv2.VideoCapture(str(path))
    src = cap.get(cv2.CAP_PROP_FPS) or 30.0
    k, idx, next_t = 0, 0, 0.0
    while True:
        if not cap.grab():
            break
        t = idx / src
        if t + 1e-6 >= next_t:
            if k % every == 0:
                ok, fr = cap.retrieve()
                if not ok:
                    break
                h, w = fr.shape[:2]
                yield k, cv2.resize(fr, (width, int(round(h * width / w))), interpolation=cv2.INTER_AREA)
            k += 1
            next_t = k / fps
        idx += 1
    cap.release()


def to_tensor(frames, hw):
    a = np.stack([cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (hw[1], hw[0]), interpolation=cv2.INTER_AREA) for f in frames])
    a = ((a.astype(np.float32) / 255.0) - MEAN) / STD
    return torch.from_numpy(a).permute(0, 3, 1, 2).contiguous().cuda().half()


class Encoders:
    def __init__(self):
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
        from transformers import AutoModel, AutoModelForDepthEstimation
        self.da = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf").cuda().half().eval()
        self.dino = AutoModel.from_pretrained("facebook/dinov2-small").cuda().half().eval()
        mb = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        self.mb = torch.nn.Sequential(mb.features, mb.avgpool, torch.nn.Flatten()).cuda().half().eval()

    @torch.no_grad()
    def __call__(self, frames):
        disp = self.da(pixel_values=to_tensor(frames, DA_HW)).predicted_depth.float()          # (B, H, W), larger = closer
        if disp.shape[-2:] != DA_HW:
            disp = torch.nn.functional.interpolate(disp[:, None], DA_HW, mode="bilinear")[:, 0]
        tok = self.dino(pixel_values=to_tensor(frames, DINO_HW)).last_hidden_state.float()      # (B, 1 + 16*28, 384)
        mb = self.mb(to_tensor(frames, MB_HW)).float()
        return disp.cpu().numpy(), tok.cpu().numpy(), mb.cpu().numpy()


def region(a, box):
    H, W = a.shape[:2]
    x0, x1 = int(np.floor(box[0] * W)), int(np.ceil(box[2] * W))
    y0, y1 = int(np.floor(box[1] * H)), int(np.ceil(box[3] * H))
    x0, y0 = max(min(x0, W - 1), 0), max(min(y0, H - 1), 0)
    return a[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)]


FLOW_WH = (320, 180)
FLOW_NAMES = ["r_mag_corr", "r_mag_corr_p90", "r_moving_frac_corr", "r_div_corr", "r_inward_left", "r_inward_right",
              "r_mag_obj", "r_mag_bg", "h_valid"]
_dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
_gx, _gy = np.meshgrid((np.arange(FLOW_WH[0]) + .5) / FLOW_WH[0], (np.arange(FLOW_WH[1]) + .5) / FLOW_WH[1])


def residual_flow(prev, cur, H, valid, boxes):
    """prev/cur: gray FLOW_WH frames; H: normalised homography prev -> cur. Returns FLOW_NAMES values."""
    fl = _dis.calc(prev, cur, None)
    u, w = fl[..., 0] / FLOW_WH[0], fl[..., 1] / FLOW_WH[1]
    if valid:
        q = H @ np.stack([_gx.ravel(), _gy.ravel(), np.ones(_gx.size)])
        q = q[:2] / np.where(np.abs(q[2]) < 1e-9, 1e-9, q[2])
        u = u - (q[0].reshape(_gx.shape) - _gx)
        w = w - (q[1].reshape(_gy.shape) - _gy)
    mag = np.hypot(u, w)
    cm = (_gx > CORR[0]) & (_gx < CORR[1]) & (_gy > CORR[2]) & (_gy < CORR[3])
    du = np.gradient(u * FLOW_WH[0], axis=1)
    dv = np.gradient(w * FLOW_WH[1], axis=0)
    om = np.zeros_like(cm)
    for b in boxes:
        om |= (_gx >= b[0]) & (_gx <= b[2]) & (_gy >= b[1]) & (_gy <= b[3])
    lb = (_gx > .08) & (_gx < CORR[0]) & (_gy > .4) & (_gy < .9)
    rb = (_gx > CORR[1]) & (_gx < .92) & (_gy > .4) & (_gy < .9)
    bg = ~om & ~cm
    return [mag[cm].mean(), np.quantile(mag[cm], .9), (mag[cm] > 0.01).mean(), (du + dv)[cm].mean(),
            u[lb].mean(), -u[rb].mean(), mag[om].mean() if om.any() else 0.0, mag[bg].mean(), float(valid)]


def process(v, path, tracks, enc, ego, batch=24):
    steps, frames = [], []
    res = {"steps": [], "corr": [], "glob": [], "cls": [], "obj": [], "corrtok": [], "mb": [], "flow": []}
    prev = {"g": None, "s": None}
    trk_disp = np.full(len(tracks), np.nan, np.float32)
    rows_at = {}
    for i, s in enumerate(tracks[:, 0].astype(int)):
        rows_at.setdefault(s, []).append(i)

    def flush():
        disp, tok, mb = enc(frames)
        gh, gw = DINO_HW[0] // 14, DINO_HW[1] // 14
        for b, s in enumerate(steps):
            d = disp[b]
            road = np.median(region(d, (ROAD[0], ROAD[2], ROAD[1], ROAD[3]))) + 1e-3
            d = d / road
            c = region(d, (CORR[0], CORR[2], CORR[1], CORR[3]))
            res["corr"].append([np.median(c), np.quantile(c, .9), c.max(), np.quantile(d, .99)])
            res["glob"].append([d.mean(), d.std()])
            grid = tok[b, 1:].reshape(gh, gw, -1)
            mask = np.zeros((gh, gw), bool)
            for i in rows_at.get(s, []):
                box = tracks[i, 4:8]
                trk_disp[i] = np.median(region(d, box))
                r = (slice(int(box[1] * gh), max(int(np.ceil(box[3] * gh)), int(box[1] * gh) + 1)),
                     slice(int(box[0] * gw), max(int(np.ceil(box[2] * gw)), int(box[0] * gw) + 1)))
                mask[r] = True
            res["cls"].append(tok[b, 0])
            res["obj"].append(grid[mask].mean(0) if mask.any() else np.zeros(grid.shape[-1], np.float32))
            res["corrtok"].append(region(grid, (CORR[0], CORR[2], CORR[1], CORR[3])).reshape(-1, grid.shape[-1]).mean(0))
            res["mb"].append(mb[b])
            res["steps"].append(s)
        steps.clear(), frames.clear()

    for s, fr in frames_on_grid(path):
        g = cv2.cvtColor(cv2.resize(fr, FLOW_WH, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        if prev["g"] is None or s - prev["s"] != 2 or s >= len(ego):
            res["flow"].append([0.0] * len(FLOW_NAMES))
        else:
            H = ego[s, 6:15].astype(np.float64).reshape(3, 3) @ ego[s - 1, 6:15].astype(np.float64).reshape(3, 3)
            valid = bool(ego[s, 28] > 0 and ego[s - 1, 28] > 0)
            res["flow"].append(residual_flow(prev["g"], g, H, valid, [tracks[i, 4:8] for i in rows_at.get(s, [])]))
        prev.update(g=g, s=s)
        steps.append(s), frames.append(fr)
        if len(frames) >= batch:
            flush()
    if frames:
        flush()
    np.savez_compressed(OUT / f"{v}.npz", steps=np.array(res["steps"], np.int32), trk_disp=trk_disp,
                        corr=np.array(res["corr"], np.float32), glob=np.array(res["glob"], np.float32),
                        cls=np.array(res["cls"], np.float16), obj=np.array(res["obj"], np.float16),
                        corrtok=np.array(res["corrtok"], np.float16), mb=np.array(res["mb"], np.float16),
                        flow=np.array(res["flow"], np.float32))


def main():
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="pilot")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.set == "ext":                 # external Nexar test clips (records + V3 cache from scripts/ext_nexar_test.py)
        recs = json.loads((ROOT / "data/processed/ext/records.json").read_text(encoding="utf-8"))
        enc = Encoders()
        done = 0
        for r in recs:
            c = ROOT / "data/processed/features_ext/clean" / f"{r['video_id']}.npz"
            if (OUT / f"{r['video_id']}.npz").exists() or not c.exists():
                continue
            f = np.load(c)
            process(r["video_id"], ROOT / r["path"], f["tracks"], enc, f["ego"])
            done += 1
            if done % 50 == 0:
                print(done, "clips", flush=True)
        print(f"DONE {done} ext clips", flush=True)
        return
    from compare_y11m_v3 import make_study
    st = make_study("data/processed/features")
    assert not st.test and not st.test_ext
    ids = pilot_ids(st) if a.set == "pilot" else sorted(st.dev)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pilot_ids.json").write_text(json.dumps(pilot_ids(st)))
    if a.limit:
        ids = ids[:a.limit]
    enc = Encoders()
    t0, done = time.perf_counter(), 0
    for v in ids:
        if (OUT / f"{v}.npz").exists():
            continue
        process(v, st.recs[v].path, st.feats[v].tracks, enc, st.feats[v].ego)
        done += 1
        if done % 20 == 0:
            print(f"{done} videos, {(time.perf_counter() - t0) / done:.1f} s/video", flush=True)
    print(f"DONE {done} videos in {(time.perf_counter() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
