"""AI-core audit P2b (verification only): what is the scene-graph image velocity v = (vx, vy), and which velocity do the lateral
relations need?  Synthetic scenes with KNOWN camera and object motion (same geometry as P2); no product code is changed.

    python -m safedrive_v4.evaluation.p2b_lateral_semantics --tag p2b_lateral_semantics

Builder quantity: the unchanged SceneGraphBuilder (default config, two_point, k = 3) velocity_estimate (image units / s), with
the same six camera transforms as P2 (none, rotation_ideal, road_ideal, est_road, est_urban, est_open).

Three ground-truth velocities of the box centre (x = image widths, central difference over +-1 step):
  v_img      true derivative of the object's image position (what the camera actually sees, ego frame). The right input for
             POTENTIAL_CONFLICT, which extrapolates the IMAGE position 1.5 s ahead (constant-velocity image prediction).
  lat_ego    fx * dX_cam/dt / Z: lateral motion relative to the ego camera frame (includes the ego's own yaw: a parked object
             moves laterally in the ego frame while the ego turns), WITHOUT the looming term (x - 0.5) * g that forward
             approach adds to image motion. "Is the object entering the ego's current heading corridor sideways?"
  lat_own    fx * (v_obj_world . x_cam) / Z: the object's OWN world lateral velocity seen along the camera x axis (0 for a parked
             car; ego yaw removed). "Is the object itself moving sideways (cutting in / crossing)?"
             On straight ego paths lat_ego == lat_own; they differ only while the ego turns.
Analytic candidate computed outside the builder (not in product code): vx_scale = vx_raw - (cx - 0.5) * g_raw, i.e. raw image
velocity minus the looming term predicted from the object's OWN scale growth (image x = 0.5 + fx X / Z gives
dx/dt = fx Xdot / Z + (x - 0.5) * g_cam).
Expected relations use the builder's own rules and thresholds with the TRUE velocity substituted:
  CUTTING_IN_FRONT_OF (vehicle in an adjacent region, lat_in = -sign(x - 0.5) vx > 0.08, gap to corridor < lat_in * 1.5 s)
  and CROSSING_PATH (pedestrian / bicycle in corridor or adjacent, |vx| > 0.10, in corridor or lat_in > 0) with lat_own
  (the object's own sideways motion); POTENTIAL_CONFLICT (image position + v * 1.5 s inside the bottom corridor zone, or
  tau < 2 s in the corridor) with v_img.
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

from safedrive_v4.evaluation.p2_motion_semantics import (DT, FX, VARIANTS, H_est, H_ideal, Ry, background, bbox,  # noqa: E402
                                                         ego_pose, obj_state, to_cam)

OUT_DIR = "experiments/v4/ai_core_benchmark"

CASES = [
    # straight ego path: lat_ego == lat_own
    ("L01 camera still, car cutting in from the right 2 m/s", {"v": 0, "yaw_rate": 0},
     {"kind": "car", "x": 6.4, "z": 9, "vx": -2.0, "vz": 0}),
    ("L02 ego 10 m/s, adjacent car same speed, no lateral motion", {"v": 10, "yaw_rate": 0},
     {"kind": "car", "x": 3.5, "z": 8, "vx": 0, "vz": 10}),
    ("L03 ego 10 m/s, adjacent car same speed cutting in 2 m/s", {"v": 10, "yaw_rate": 0},
     {"kind": "car", "x": 6.0, "z": 8, "vx": -2.0, "vz": 10}),
    ("L03b ego 10 m/s, slower adjacent car 6 m/s cutting in 2 m/s", {"v": 10, "yaw_rate": 0},
     {"kind": "car", "x": 6.0, "z": 13, "vx": -2.0, "vz": 6}),
    ("L04 ego 10 m/s, parked car in the adjacent lane", {"v": 10, "yaw_rate": 0},
     {"kind": "car", "x": 3.5, "z": 20, "vx": 0, "vz": 0}),
    ("L05 ego 10 m/s, slower adjacent car 6 m/s, no lateral motion", {"v": 10, "yaw_rate": 0},
     {"kind": "car", "x": 3.5, "z": 13, "vx": 0, "vz": 6}),
    ("L06 camera still, pedestrian crossing 1.5 m/s", {"v": 0, "yaw_rate": 0},
     {"kind": "pedestrian", "x": -2.6, "z": 7, "vx": 1.5, "vz": 0}),
    ("L07 ego 10 m/s, pedestrian running across 2 m/s", {"v": 10, "yaw_rate": 0},
     {"kind": "pedestrian", "x": -2.5, "z": 21, "vx": 2.0, "vz": 0}),
    ("L08 ego 10 m/s, pedestrian standing at the roadside", {"v": 10, "yaw_rate": 0},
     {"kind": "pedestrian", "x": -2.5, "z": 22, "vx": 0, "vz": 0}),
    ("L09 ego 6 m/s, pedestrian walking along the roadside 1.5 m/s", {"v": 6, "yaw_rate": 0},
     {"kind": "pedestrian", "x": -2.5, "z": 17, "vx": 0, "vz": 1.5}),
    # turning ego: lat_ego != lat_own
    ("L10 ego 8 m/s turning left 0.2 rad/s, parked car ahead-left", {"v": 8, "yaw_rate": -0.2},
     {"kind": "car", "x": -3.0, "z": 22, "vx": 0, "vz": 0}),
    ("L11 ego 8 m/s turning 0.2 rad/s, lead on the same arc and speed", {"v": 8, "yaw_rate": 0.2},
     {"kind": "car", "follow": True, "lead_s": 1.2, "speed": 8, "yaw_rate": 0.2}),
    ("L12 ego 8 m/s turning 0.2 rad/s, pedestrian standing ahead-right", {"v": 8, "yaw_rate": 0.2},
     {"kind": "pedestrian", "x": 2.5, "z": 16, "vx": 0, "vz": 0}),
]


def truths(o: dict, t: float, ego: dict) -> dict:
    def cam(tt):
        p, psi = ego_pose(tt, ego["v"], ego["yaw_rate"])
        return to_cam(obj_state(o, tt)[0], p, psi)[0]

    def centre(tt):
        b = bbox(o, tt, ego)
        return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
    c0, cm, cp = cam(t), cam(t - DT), cam(t + DT)
    Z = c0[2]
    v_img = (centre(t + DT) - centre(t - DT)) / (2 * DT)
    lat_ego = FX * (cp[0] - cm[0]) / (2 * DT) / Z
    p, psi = ego_pose(t, ego["v"], ego["yaw_rate"])
    v_obj = (obj_state(o, t + DT)[0] - obj_state(o, t - DT)[0]) / (2 * DT)
    lat_own = FX * float(v_obj @ (Ry(psi) @ np.array([1.0, 0, 0]))) / Z
    return {"Z_m": float(Z), "v_img": v_img.tolist(), "lat_ego": float(lat_ego), "lat_own": float(lat_own),
            "g_cam": float(-((cp[2] - cm[2]) / (2 * DT)) / Z)}


def expected(cfg_sg: dict, kind: str, cx: float, cy: float, area: float, vx_lat: float, v_img: list, g_cam: float) -> dict:
    """The builder's own rules with true velocities substituted (see module doc)."""
    c = cfg_sg
    dx = cx - 0.5
    in_corr = abs(dx) < c["corridor_half_width"] and cy > c["corridor_top_y"]
    in_adj = c["corridor_half_width"] <= abs(dx) < c["adjacent_outer"] and cy > c["corridor_top_y"] - 0.05
    lat_in = float(-np.sign(dx) * vx_lat)
    vehicle = kind == "car"
    cut = in_adj and vehicle and lat_in > c["cutin_lateral_min"] and (abs(dx) - c["corridor_half_width"]) < lat_in * c["cutin_horizon_s"]
    cross = (not vehicle) and (in_corr or in_adj) and abs(vx_lat) > c["crossing_lateral_min"] and (in_corr or lat_in > 0)
    H = c["conflict_horizon_s"]
    fx, fy = cx + v_img[0] * H, cy + v_img[1] * H
    reaches = abs(fx - 0.5) < c["corridor_half_width"] and fy > 0.75
    tau = 1.0 / g_cam if g_cam > c["approach_growth_min"] else None
    pc = (reaches and (in_corr or in_adj)) or (in_corr and tau is not None and tau < 2.0)
    out = []
    if cut:
        out.append("CUTTING_IN_FRONT_OF")
    if cross:
        out.append("CROSSING_PATH")
    if pc:
        out.append("POTENTIAL_CONFLICT")
    return {"relations": out, "region": "corridor" if in_corr else "adjacent" if in_adj else "none", "lat_in_true": lat_in}


LAT_RELS = ("CUTTING_IN_FRONT_OF", "CROSSING_PATH", "POTENTIAL_CONFLICT")


def run_case(name: str, ego: dict, o: dict, variant: str, cfg: dict, steps: int = 16, seed: int = 0) -> dict:
    from safedrive_v4.scene_graph.builder import SceneGraphBuilder
    rng = np.random.default_rng(seed)
    Xw = background(variant, rng) if variant.startswith("est_") else None
    b = SceneGraphBuilder(cfg, 10.0)
    flow = 0.03 if ego["v"] > 0 else 0.0
    rels_at, node_at = {}, {}
    for s in range(steps):
        t = s * DT
        box = bbox(o, t, ego)
        if s == 0 or variant == "none":
            M = None
        elif variant in ("rotation_ideal", "road_ideal"):
            M = H_ideal(variant, t - DT, t, ego)
        else:
            M, _ = H_est(variant, t - DT, t, ego, [o], rng, Xw)
        cls = 0 if o["kind"] == "pedestrian" else 2
        snap = b.update(s, t, np.array([[1, cls, 0.9, *box]]), M, {"flow_mag_mean": flow, "flow_dx_median": 0.0,
                                                                     "brightness": 0.5, "mean_det_conf": 0.9})
        rels_at[s] = sorted({e.relation_type for e in snap.edges if e.source_node == "obj:1" and e.relation_type in LAT_RELS})
        node_at[s] = snap.nodes.get("obj:1")
    s_eval = steps - 4
    n = node_at[s_eval]
    tr = truths(o, s_eval * DT, ego)
    cx, cy = n.center_point
    v = n.velocity_estimate
    exp_own = expected(cfg["scene_graph"], o["kind"], cx, cy, n.attrs["area"], tr["lat_own"], tr["v_img"], tr["g_cam"])
    exp_ego = expected(cfg["scene_graph"], o["kind"], cx, cy, n.attrs["area"], tr["lat_ego"], tr["v_img"], tr["g_cam"])
    # expected set: cut-in / crossing from lat_own, potential conflict from v_img (identical in both)
    exp_set = sorted(set(r for r in exp_own["relations"] if r != "POTENTIAL_CONFLICT") |
                     set(r for r in exp_own["relations"] if r == "POTENTIAL_CONFLICT"))
    return {"case": name, "variant": variant, "step": s_eval, **tr, "region": exp_own["region"],
            "builder_v": None if v is None else list(v), "builder_g": n.scale_growth,
            "builder_vx_minus_v_img_x": None if v is None else v[0] - tr["v_img"][0],
            "builder_vx_minus_lat_own": None if v is None else v[0] - tr["lat_own"],
            "builder_vy_minus_v_img_y": None if v is None else v[1] - tr["v_img"][1],
            "builder_relations": rels_at[s_eval], "expected_relations": exp_set,
            "expected_relations_if_lateral_means_ego_frame": exp_ego["relations"],
            "match": rels_at[s_eval] == exp_set, "center": [cx, cy], "area": n.attrs["area"], "kind": o["kind"],
            "trace_last3": [{"center": list(node_at[s].center_point), "v": list(node_at[s].velocity_estimate),
                             "g": node_at[s].scale_growth, "area": node_at[s].attrs["area"]}
                            for s in range(s_eval - 2, s_eval + 1)] if variant == "none" else None}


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
    # analytic candidate (outside the builder): raw image velocity minus the looming term from the object's own scale growth
    raw = {r["case"]: r for r in rows if r["variant"] == "none"}
    for r in rows:
        rr = raw[r["case"]]
        if rr["builder_v"] is not None and rr["builder_g"] is not None:
            r["candidate_vx_scale_corrected"] = rr["builder_v"][0] - (rr["center"][0] - 0.5) * rr["builder_g"]
    summ = {}
    for v in VARIANTS:
        rr = [r for r in rows if r["variant"] == v and r["builder_v"] is not None]
        summ[v] = {"cases": len(rr), "relations_match_expected": int(sum(r["match"] for r in rr)),
                   "mean_abs_vx_minus_v_img_x": float(np.mean([abs(r["builder_vx_minus_v_img_x"]) for r in rr])),
                   "mean_abs_vy_minus_v_img_y": float(np.mean([abs(r["builder_vy_minus_v_img_y"]) for r in rr])),
                   "mean_abs_vx_minus_lat_own": float(np.mean([abs(r["builder_vx_minus_lat_own"]) for r in rr])),
                   "mean_abs_vx_minus_lat_ego": float(np.mean([abs(r["builder_v"][0] - r["lat_ego"]) for r in rr]))}
    rr = [r for r in rows if r["variant"] == "none" and "candidate_vx_scale_corrected" in r]
    summ["candidate_vx_scale_corrected (from none)"] = {
        "cases": len(rr), "mean_abs_minus_lat_own": float(np.mean([abs(r["candidate_vx_scale_corrected"] - r["lat_own"]) for r in rr])),
        "mean_abs_minus_lat_ego": float(np.mean([abs(r["candidate_vx_scale_corrected"] - r["lat_ego"]) for r in rr])),
        "mean_abs_minus_lat_own_straight_cases": float(np.mean([abs(r["candidate_vx_scale_corrected"] - r["lat_own"]) for r in rr
                                                                 if not r["case"].startswith(("L10", "L11", "L12"))]))}
    # analytic hybrid (outside the builder, no compensation): POTENTIAL_CONFLICT / tau from the raw image velocity and raw g,
    # CUTTING_IN / CROSSING from the scale-corrected lateral velocity; builder persistence rule (hit now and >= 2 of 3 steps)
    sg = cfg["scene_graph"]
    hyb_rows = []
    for name, rr in raw.items():
        hits = []
        for tr_ in rr["trace_last3"]:
            vxc = tr_["v"][0] - (tr_["center"][0] - 0.5) * tr_["g"]
            hits.append(set(expected(sg, rr["kind"], tr_["center"][0], tr_["center"][1], tr_["area"], vxc, tr_["v"], tr_["g"])["relations"]))
        emitted = sorted(rel for rel in LAT_RELS if rel in hits[-1] and sum(rel in h for h in hits) >= 2)
        hyb_rows.append({"case": name, "hybrid_relations": emitted, "expected_relations": rr["expected_relations"],
                         "match": emitted == rr["expected_relations"]})
    summ["analytic_hybrid (raw v for PC / tau, scale-corrected vx for cut-in / crossing)"] = {
        "cases": len(hyb_rows), "relations_match_expected": int(sum(h["match"] for h in hyb_rows)),
        "per_relation": {rel: {"expected": sum(rel in h["expected_relations"] for h in hyb_rows),
                               "emitted_correctly": sum(rel in h["expected_relations"] and rel in h["hybrid_relations"] for h in hyb_rows),
                               "missed": sum(rel in h["expected_relations"] and rel not in h["hybrid_relations"] for h in hyb_rows),
                               "false": sum(rel not in h["expected_relations"] and rel in h["hybrid_relations"] for h in hyb_rows)}
                         for rel in LAT_RELS},
        "cases_detail": hyb_rows}
    for v in VARIANTS:                                                   # per relation: false positives / misses
        rr = [r for r in rows if r["variant"] == v]
        summ[v]["per_relation"] = {rel: {"expected": sum(rel in r["expected_relations"] for r in rr),
                                         "emitted_correctly": sum(rel in r["expected_relations"] and rel in r["builder_relations"] for r in rr),
                                         "missed": sum(rel in r["expected_relations"] and rel not in r["builder_relations"] for r in rr),
                                         "false": sum(rel not in r["expected_relations"] and rel in r["builder_relations"] for r in rr)}
                                   for rel in LAT_RELS}
    import cv2
    res = {"tag": a.tag, "created": datetime.now().isoformat(timespec="seconds"),
           "scope": "verification only (synthetic scenes); no product code changed; the default builder config is used unchanged",
           "definitions": __doc__, "scene_graph_config_hash": config_hash(cfg), "summary_by_transform": summ, "cases": rows,
           "provenance": {"code_sha256": {p: __import__("hashlib").sha256((ROOT / p).read_bytes()).hexdigest() for p in (
               "safedrive_v4/evaluation/p2b_lateral_semantics.py", "safedrive_v4/evaluation/p2_motion_semantics.py",
               "safedrive_v4/scene_graph/builder.py", "safedrive_v4/configs/v4_default.json")},
               "opencv": cv2.__version__, "numpy": np.__version__, "python": sys.version.split()[0]}}
    res["seconds"] = round(time.perf_counter() - t0, 1)
    out.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(json.dumps({"out": str(out), "summary": summ}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
