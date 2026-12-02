"""AI-core audit P2 (verification only): what physical quantity is the scene-graph scale growth g, and which one do the
obj -> ego relations need?  Synthetic scenes with KNOWN camera and object motion; no product code is changed.

    python -m safedrive_v4.evaluation.p2_motion_semantics --tag p2_motion_semantics

World and camera: pinhole camera at height 1.3 m, no pitch, horizontal field of view 90 deg, 1280x720 aspect, normalised image
coordinates (x/w, y/h) like the v3 caches; x right, y down, z forward; ego yaw about the vertical axis; 10 Hz steps.
Objects are 3-D boxes on the road (car 1.8 x 1.5 x 4.5 m, pedestrian 0.6 x 1.7 x 0.4 m); the detector box is the image
bounding box of the 8 projected corners (no detector noise: the semantics are tested, not the noise).

Ground-truth quantities at each step (central difference over +-1 step):
  g_cam    = -dZ/dt / Z, Z = depth of the object's centre in CAMERA coordinates. Image size ~ 1/Z, so g_cam = d ln(size)/dt =
             1 / time-to-contact (Lee's tau). This is "approaching the ego" (positive) / "moving away from the ego" (negative).
  g_scene  = the part of g_cam produced by the object's OWN world motion (ego motion removed): -(v_obj . z_cam) / Z.
             0 for a parked car, whatever the ego does.
Builder quantity: the unchanged SceneGraphBuilder (default config, two_point, k = 3) fed with the synthetic boxes and a camera
transform M (step-1 -> step, normalised coordinates), with M from:
  none            identity (no compensation)                                  -> raw two-point image growth
  rotation_ideal  K R K^-1 (exact rotation-only homography: compensates yaw, not translation)
  road_ideal      K (R + t n^T / h) K^-1 (exact homography of the road plane)
  est_road / est_urban / est_open   emulation of the v3 estimator: RANSAC homography (cv2.findHomography, 2 px, 320x180 px,
                  0.3 px point noise) on background points visible in both frames, objects (+10 %) and the bottom 12 % hood band
                  masked, from road-plane points only / road + building facades (6-10 m to the side, up to 8 m high) /
                  road + distant scenery (150-300 m).
Objects are placed so that at the evaluated step they are 10-20 m away (image area above the builder's min_area gate 0.002;
the area is reported). Each estimator call records whether v3's validity check (|det(H[:2,:2]) - 1| < 0.5) rejected the
homography (the builder then receives the identity).
Expected relation (same thresholds as the builder): APPROACHING if g_cam > 0.15, MOVING_AWAY if g_cam < -0.15, else none.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

OUT_DIR = "experiments/v4/ai_core_benchmark"
H_CAM, HFOV, ASPECT, DT = 1.3, 90.0, 1280 / 720, 0.1
FX = 0.5 / np.tan(np.radians(HFOV / 2))            # in image widths
FY = FX * ASPECT                                    # in image heights (square pixels)
K = np.array([[FX, 0, 0.5], [0, FY, 0.5], [0, 0, 1.0]])
KI = np.linalg.inv(K)
SIZES = {"car": (1.8, 1.5, 4.5), "pedestrian": (0.6, 1.7, 0.4)}
VARIANTS = ("none", "rotation_ideal", "road_ideal", "est_road", "est_urban", "est_open")


def Ry(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def ego_pose(t: float, v: float, yaw_rate: float) -> tuple[np.ndarray, float]:
    """Ego position (x, 0, z) and yaw at time t: constant speed and yaw rate (circular arc)."""
    if abs(yaw_rate) < 1e-9:
        return np.array([0.0, 0.0, v * t]), 0.0
    psi = yaw_rate * t
    r = v / yaw_rate
    return np.array([r * (1 - np.cos(psi)), 0.0, r * np.sin(psi)]), psi


def to_cam(Xw: np.ndarray, p: np.ndarray, psi: float) -> np.ndarray:
    return (Ry(psi).T @ (np.atleast_2d(Xw) - p).T).T


def project(Xc: np.ndarray) -> np.ndarray:
    z = np.maximum(Xc[:, 2], 1e-3)
    return np.c_[0.5 + FX * Xc[:, 0] / z, 0.5 + FY * Xc[:, 1] / z]


def obj_state(o: dict, t: float) -> tuple[np.ndarray, float]:
    """Object centre (on the road) and heading at time t (constant velocity, or following the ego arc when o['follow'])."""
    if o.get("follow"):
        p, psi = ego_pose(t + o["lead_s"], o["speed"], o["yaw_rate"])
        return p + np.array([0, H_CAM, 0]), psi
    pos = np.array([o["x"], H_CAM, o["z"]]) + t * np.array([o["vx"], 0.0, o["vz"]])
    return pos, float(np.arctan2(o["vx"], o["vz"])) if (o["vx"] or o["vz"]) else 0.0


def corners(o: dict, t: float) -> np.ndarray:
    c, psi = obj_state(o, t)
    w, h, l = SIZES[o["kind"]]
    pts = np.array([[sx * w / 2, -sy * h, sz * l / 2] for sx in (-1, 1) for sy in (0, 1) for sz in (-1, 1)])
    return (Ry(psi) @ pts.T).T + c


def bbox(o: dict, t: float, ego: dict) -> np.ndarray:
    p, psi = ego_pose(t, ego["v"], ego["yaw_rate"])
    uv = project(to_cam(corners(o, t), p, psi))
    return np.array([uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()])


def truth(o: dict, t: float, ego: dict) -> dict:
    def depth(tt):
        p, psi = ego_pose(tt, ego["v"], ego["yaw_rate"])
        return float(to_cam(obj_state(o, tt)[0], p, psi)[0, 2])
    Z = depth(t)
    dZ = (depth(t + DT) - depth(t - DT)) / (2 * DT)
    p, psi = ego_pose(t, ego["v"], ego["yaw_rate"])
    v_obj = (obj_state(o, t + DT)[0] - obj_state(o, t - DT)[0]) / (2 * DT)
    zc = Ry(psi) @ np.array([0, 0, 1.0])
    return {"Z_m": Z, "g_cam": -dZ / Z, "g_scene": -float(v_obj @ zc) / Z}


# ------------------------------------------------------------------ camera transforms
def rel_motion(t0: float, t1: float, ego: dict) -> tuple[np.ndarray, np.ndarray]:
    p0, a0 = ego_pose(t0, ego["v"], ego["yaw_rate"])
    p1, a1 = ego_pose(t1, ego["v"], ego["yaw_rate"])
    return Ry(a1).T @ Ry(a0), Ry(a1).T @ (p0 - p1)          # X1 = R X0 + t (camera coordinates)


def H_ideal(kind: str, t0: float, t1: float, ego: dict) -> np.ndarray:
    R, tr = rel_motion(t0, t1, ego)
    if kind == "rotation_ideal":
        M = K @ R @ KI
    else:                                                  # road plane n^T X = h with n = (0, 1, 0) (y down)
        M = K @ (R + np.outer(tr, np.array([0, 1.0, 0])) / H_CAM) @ KI
    return M / M[2, 2]


def background(kind: str, rng: np.random.Generator) -> np.ndarray:
    road = np.c_[rng.uniform(-7, 7, 400), np.full(400, H_CAM), rng.uniform(3, 45, 400)]
    if kind == "est_road":
        pts = [road]
    elif kind == "est_urban":
        side = rng.choice([-1, 1], 400) * rng.uniform(6, 10, 400)
        pts = [road, np.c_[side, H_CAM - rng.uniform(0, 8, 400), rng.uniform(5, 70, 400)]]
    else:
        pts = [road, np.c_[rng.uniform(-150, 150, 300), H_CAM - rng.uniform(0, 40, 300), rng.uniform(150, 300, 300)]]
    return np.vstack(pts)


def H_est(kind: str, t0: float, t1: float, ego: dict, objs: list, rng: np.random.Generator, Xw: np.ndarray) -> np.ndarray:
    import cv2
    out = []
    for t in (t0, t1):
        p, psi = ego_pose(t, ego["v"], ego["yaw_rate"])
        Xc = to_cam(Xw, p, psi)
        uv = project(Xc)
        ok = (Xc[:, 2] > 0.5) & (uv[:, 0] > 0) & (uv[:, 0] < 1) & (uv[:, 1] > 0) & (uv[:, 1] < 0.88)
        for o in objs:                                     # detected road users are masked (padded 10 %)
            b = bbox(o, t, ego)
            pw, ph = 0.1 * (b[2] - b[0]), 0.1 * (b[3] - b[1])
            ok &= ~((uv[:, 0] > b[0] - pw) & (uv[:, 0] < b[2] + pw) & (uv[:, 1] > b[1] - ph) & (uv[:, 1] < b[3] + ph))
        out.append((uv, ok))
    sel = out[0][1] & out[1][1]
    if sel.sum() < 12:
        return np.eye(3), "too_few_points"
    S = np.diag([320.0, 180.0, 1.0])
    a = out[0][0][sel] * [320, 180] + rng.normal(0, 0.3, (sel.sum(), 2))
    b = out[1][0][sel] * [320, 180] + rng.normal(0, 0.3, (sel.sum(), 2))
    H, _ = cv2.findHomography(a.astype(np.float32), b.astype(np.float32), cv2.RANSAC, 2.0)
    if H is None:
        return np.eye(3), "ransac_failed"
    if abs(np.linalg.det(H[:2, :2]) - 1) >= 0.5:               # same validity check as v3 -> identity
        return np.eye(3), "rejected_by_v3_det_check"
    M = np.linalg.inv(S) @ H @ S
    return M / M[2, 2], "ok"


# ------------------------------------------------------------------ scenarios
CASES = [
    ("C01 camera still, car still", {"v": 0, "yaw_rate": 0}, {"kind": "car", "x": 0, "z": 20, "vx": 0, "vz": 0}),
    ("C02 camera still, car approaching 5 m/s", {"v": 0, "yaw_rate": 0}, {"kind": "car", "x": 0, "z": 26, "vx": 0, "vz": -5}),
    ("C03 camera still, car moving away 5 m/s", {"v": 0, "yaw_rate": 0}, {"kind": "car", "x": 0, "z": 14, "vx": 0, "vz": 5}),
    ("C04 ego 10 m/s, parked car ahead", {"v": 10, "yaw_rate": 0}, {"kind": "car", "x": 0, "z": 32, "vx": 0, "vz": 0}),
    ("C05 ego 10 m/s, lead car same speed (constant gap)", {"v": 10, "yaw_rate": 0}, {"kind": "car", "x": 0, "z": 20, "vx": 0, "vz": 10}),
    ("C06 ego 10 m/s, slower lead 5 m/s (closing)", {"v": 10, "yaw_rate": 0}, {"kind": "car", "x": 0, "z": 26, "vx": 0, "vz": 5}),
    ("C07 ego 10 m/s, faster lead 15 m/s (opening)", {"v": 10, "yaw_rate": 0}, {"kind": "car", "x": 0, "z": 14, "vx": 0, "vz": 15}),
    ("C08 ego 10 m/s, oncoming car in the left lane", {"v": 10, "yaw_rate": 0}, {"kind": "car", "x": -3.5, "z": 42, "vx": 0, "vz": -10}),
    ("C09 ego 8 m/s turning 0.2 rad/s, parked car ahead", {"v": 8, "yaw_rate": 0.2}, {"kind": "car", "x": 0, "z": 30, "vx": 0, "vz": 0}),
    ("C10 ego 8 m/s turning 0.2 rad/s, lead on the same arc and speed", {"v": 8, "yaw_rate": 0.2},
     {"kind": "car", "follow": True, "lead_s": 2.5, "speed": 8, "yaw_rate": 0.2}),
    ("C11 camera still, pedestrian crossing 1.5 m/s", {"v": 0, "yaw_rate": 0}, {"kind": "pedestrian", "x": -2, "z": 10, "vx": 1.5, "vz": 0}),
    ("C12 ego 10 m/s, pedestrian crossing 1.5 m/s", {"v": 10, "yaw_rate": 0}, {"kind": "pedestrian", "x": -2.5, "z": 24, "vx": 1.5, "vz": 0}),
    ("C13 ego 3 m/s (slow), lead same speed", {"v": 3, "yaw_rate": 0}, {"kind": "car", "x": 0, "z": 12, "vx": 0, "vz": 3}),
    ("C14 ego 20 m/s (highway), lead same speed", {"v": 20, "yaw_rate": 0}, {"kind": "car", "x": 0, "z": 20, "vx": 0, "vz": 20}),
]


def run_case(name: str, ego: dict, o: dict, variant: str, cfg: dict, steps: int = 16, seed: int = 0) -> dict:
    from safedrive_v4.scene_graph.builder import SceneGraphBuilder
    rng = np.random.default_rng(seed)
    Xw = background(variant, rng) if variant.startswith("est_") else None
    b = SceneGraphBuilder(cfg, 10.0)
    flow = 0.03 if ego["v"] > 0 else 0.0
    rec = []
    fallback = {}
    for s in range(steps):
        t = s * DT
        box = bbox(o, t, ego)
        if s == 0 or variant == "none":
            M = None
        elif variant in ("rotation_ideal", "road_ideal"):
            M = H_ideal(variant, t - DT, t, ego)
        else:
            M, why = H_est(variant, t - DT, t, ego, [o], rng, Xw)
            fallback[why] = fallback.get(why, 0) + 1
        cls = 0 if o["kind"] == "pedestrian" else 2
        snap = b.update(s, t, np.array([[1, cls, 0.9, *box]]), M, {"flow_mag_mean": flow, "flow_dx_median": 0.0,
                                                                     "brightness": 0.5, "mean_det_conf": 0.9})
        n = snap.nodes.get("obj:1")
        rels = sorted({e.relation_type for e in snap.edges if e.source_node == "obj:1" and e.target_node == "ego"})
        rec.append({"step": s, "g_builder": None if n is None else n.scale_growth, "relations": rels,
                    "truncated": bool(box[0] < 0.01 or box[2] > 0.99 or box[3] > 0.995), "box": box.tolist()})
    s_eval = steps - 4                                  # evaluated after warm-up (k = 3) and persistence (2 of 3)
    tr = truth(o, s_eval * DT, ego)
    gb = rec[s_eval]["g_builder"]
    exp = "APPROACHING" if tr["g_cam"] > 0.15 else "MOVING_AWAY" if tr["g_cam"] < -0.15 else "none"
    got = [r for r in rec[s_eval]["relations"] if r in ("APPROACHING", "MOVING_AWAY")]
    return {"case": name, "variant": variant, "step": s_eval, **tr, "g_builder": gb,
            "g_builder_minus_g_cam": None if gb is None else gb - tr["g_cam"],
            "g_builder_minus_g_scene": None if gb is None else gb - tr["g_scene"],
            "expected_radial_relation_ego_relative": exp, "builder_radial_relation": got[0] if got else "none",
            "box_at_eval": rec[s_eval]["box"], "truncated": rec[s_eval]["truncated"],
            "box_area_at_eval": float((rec[s_eval]["box"][2] - rec[s_eval]["box"][0]) * (rec[s_eval]["box"][3] - rec[s_eval]["box"][1])),
            "estimator_outcome_steps": fallback}


def real_dev_homography_stats() -> dict:
    """DEV caches only: how often v3's homography is valid, and the zoom it applies around the corridor (0.5, 0.6)."""
    from safedrive_v4.evaluation import regression_benchmark as RB
    from src.features.ego_motion import EGO_LAYOUT
    from src.features.motion_features import MOTION_FEATURES
    from src.preprocessing.feature_cache import cache_path, load_features
    from src.utils.config import load_config as v3cfg, resolve
    sp = json.loads((ROOT / "data/processed/splits_full.json").read_text(encoding="utf-8"))
    held = set(sp["test"]) | set(sp.get("test_ext", []))
    RB._install_heldout_audit(held)
    fdir = resolve(v3cfg()["paths"]["features_dir"])
    dev = sorted(v for v in sp["train"] + sp["val"] + sp.get("dev_new", []) if cache_path(fdir, v).exists())
    assert not (set(dev) & held)
    fi = MOTION_FEATURES.index("flow_mag_mean")
    zm, zs, valid_m, n_m, valid_s, n_s = [], [], 0, 0, 0, 0
    p = np.array([0.5, 0.6])
    for v in dev:
        f = load_features(cache_path(fdir, v))
        if f.ego is None:
            continue
        for st in range(1, len(f.times)):
            moving = float(f.motion[st, fi]) > 0.01
            ok = f.ego[st, EGO_LAYOUT["h_valid"]] > 0.5
            if moving:
                n_m += 1
                valid_m += ok
            else:
                n_s += 1
                valid_s += ok
            if not ok:
                continue
            M = f.ego[st, EGO_LAYOUT["H"]].astype(float).reshape(3, 3)
            e = 1e-3
            q = np.array([[p[0], p[1], 1], [p[0] + e, p[1], 1], [p[0], p[1] + e, 1]]) @ M.T
            q = q[:, :2] / q[:, 2:3]
            J = np.c_[(q[1] - q[0]) / e, (q[2] - q[0]) / e]
            z = 0.5 * np.log(max(abs(np.linalg.det(J)), 1e-9)) * 10.0       # log-scale rate per second
            (zm if moving else zs).append(z)
    return {"videos": len(dev), "heldout_files_opened": len(RB._heldout_opened),
            "h_valid_share_ego_moving": valid_m / max(n_m, 1), "h_valid_share_ego_still": valid_s / max(n_s, 1),
            "steps_moving": n_m, "steps_still": n_s,
            "zoom_rate_at_corridor_per_s_moving": {"median": float(np.median(zm)), "p25": float(np.percentile(zm, 25)),
                                                    "p75": float(np.percentile(zm, 75)), "mean": float(np.mean(zm))},
            "zoom_rate_at_corridor_per_s_still": {"median": float(np.median(zs)), "mean": float(np.mean(zs))},
            "definition": "0.5 ln|det J| x 10 of the cached normalised homography at image point (0.5, 0.6); a static background "
                          "point there expands at this rate, so the two-point g of an object at that point is reduced by about it"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    a = ap.parse_args(argv)
    from safedrive_v4.config import config_hash, load_config
    t0 = time.perf_counter()
    out = ROOT / OUT_DIR / f"{a.tag}.json"
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    cfg = load_config()
    rows = [run_case(n, e, o, v, cfg) for n, e, o in CASES for v in VARIANTS]
    summ = {}
    for v in VARIANTS:
        rr = [r for r in rows if r["variant"] == v and r["g_builder"] is not None]
        gb = np.array([r["g_builder"] for r in rr])
        gc = np.array([r["g_cam"] for r in rr])
        gs = np.array([r["g_scene"] for r in rr])
        summ[v] = {"cases": len(rr), "mean_abs_error_vs_g_cam": float(np.mean(np.abs(gb - gc))),
                   "mean_abs_error_vs_g_scene": float(np.mean(np.abs(gb - gs))),
                   "radial_relation_matches_ego_relative_truth": int(sum(r["builder_radial_relation"] == r["expected_radial_relation_ego_relative"] for r in rr)),
                   "sign_matches_g_cam_when_abs_g_cam_ge_0.15": f"{sum(np.sign(r['g_builder']) == np.sign(r['g_cam']) for r in rr if abs(r['g_cam']) >= 0.15)}/{sum(abs(r['g_cam']) >= 0.15 for r in rr)}"}
    import cv2
    res = {"tag": a.tag, "created": datetime.now().isoformat(timespec="seconds"),
           "scope": "verification only (synthetic scenes); no product code changed; the default builder config is used unchanged",
           "definitions": __doc__, "camera": {"height_m": H_CAM, "hfov_deg": HFOV, "aspect": ASPECT, "fx_widths": FX, "dt_s": DT},
           "scene_graph_config_hash": config_hash(cfg), "summary_by_transform": summ, "cases": rows,
           "real_dev_homography": real_dev_homography_stats(),
           "provenance": {"code_sha256": {p: __import__("hashlib").sha256((ROOT / p).read_bytes()).hexdigest() for p in (
               "safedrive_v4/evaluation/p2_motion_semantics.py", "safedrive_v4/scene_graph/builder.py",
               "safedrive_v4/configs/v4_default.json", "src/features/ego_motion.py", "data/processed/splits_full.json")},
               "opencv": cv2.__version__, "numpy": np.__version__, "python": sys.version.split()[0]}}
    res["seconds"] = round(time.perf_counter() - t0, 1)
    out.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(json.dumps({"out": str(out), "summary": summ}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
