"""Low-light pre-detection enhancement (N3-07A step 6, exploratory).

The frozen v3 detector (yolov8n, 640) and risk model are untouched: this only changes the pixels handed to the detector. A frame is
enhanced only when its mean luminance (Lab L, 0..1) is below ``thr``; brighter frames pass through bit-identical.

Threshold 0.15 was chosen from luminance distributions only (no labels, no outcomes): dev frames below 0.15 are 77 % of "Dark" clips,
3 % of "Twilight" and 15 % of "Normal" (dashcam frames are dark on average; median 0.27). 0.30 would have touched half of daytime.

Enhancement: gamma chosen so the mean luminance moves toward ``target`` (gamma clipped to [0.3, 1]), then CLAHE on the L channel.
"""
from __future__ import annotations

import cv2
import numpy as np

THR = 0.15
TARGET = 0.45
CLAHE_CLIP = 2.0
CLAHE_TILE = 8

_clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=(CLAHE_TILE, CLAHE_TILE))


def mean_luma(frame_bgr: np.ndarray) -> float:
    return float(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)[..., 0].mean() / 255.0)


def needs_enhance(frame_bgr: np.ndarray, thr: float = THR) -> bool:
    return mean_luma(frame_bgr) < thr


def enhance(frame_bgr: np.ndarray, thr: float = THR, target: float = TARGET) -> np.ndarray:
    m = mean_luma(frame_bgr)
    if m >= thr:
        return frame_bgr
    gamma = float(np.clip(np.log(target) / np.log(max(m, 1e-3)), 0.3, 1.0))
    lut = np.clip(((np.arange(256) / 255.0) ** gamma) * 255.0, 0, 255).astype(np.uint8)
    g = cv2.LUT(frame_bgr, lut)
    lab = cv2.cvtColor(g, cv2.COLOR_BGR2LAB)
    lab[..., 0] = _clahe.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
