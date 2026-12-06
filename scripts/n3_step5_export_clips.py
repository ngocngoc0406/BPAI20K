"""Coordinator: export one blind clip per K3 task (the 3 s before the keyframe + 0.5 s after), named <task_id>.mp4, into
data/n3_k3/clips/. The last frame shown with a red border = the keyframe to judge. Only dev videos (FrameStudy guard)."""
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from safedrive_v4.n3_07a.data import FrameStudy  # noqa: E402

base = ROOT / "data/n3_k3"
key = json.loads((base / "coordinator/coordinator_key.json").read_text(encoding="utf-8"))["tasks"]
study = FrameStudy()
out = base / "clips"
out.mkdir(exist_ok=True)
for tid, k in key.items():
    v = k["video_id"]
    study.check_dev(v)
    fi = int(k["frame_id"].split("@")[1])           # step on the 10 Hz grid
    cap = cv2.VideoCapture(str(study.recs[v].path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    kf = int(round(fi / 10 * fps))
    a, b = max(kf - int(3 * fps), 0), kf + int(0.5 * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, a)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    wr = cv2.VideoWriter(str(out / f"{tid}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(a, b + 1):
        ok, f = cap.read()
        if not ok:
            break
        if abs(i - kf) <= 1:
            cv2.rectangle(f, (0, 0), (w - 1, h - 1), (0, 0, 255), 12)
        wr.write(f)
    wr.release()
    cap.release()
print(len(list(out.glob("*.mp4"))), "clips")
