"""AI-core round 2, step 0 (descriptive, dev only, no pre-registration needed): decompose scene-graph relation flicker.

    python experiments/v4/ai_core_benchmark/flicker_decomposition.py --tag flicker_decomposition [--workers 10]

The UNCHANGED default builder (configs/v4_default.json, two_point) is run on the cached dev tracks (1,276 videos; held-out caches
are never opened). Nothing in detector, tracker, builder, pipeline, policy or V3 is changed.

Flicker event (same definition as audits A2 / C2 / M3): a relation key (source, target, relation) is valid at step e-1, not valid
at e, and valid again at e' with e' - e <= 3 steps.  Identity-change events are added: the key of object A turns off at e and is
NOT re-validated within 3 steps, but the SAME relation with the same partner turns on for another object B within W_ID = 10
steps (1 s; 3 steps also reported), where B is the same physical object by box continuity: B's first box observed at or after
A's last observed box has IoU >= 0.3 with it, or centre distance <= 0.5 sqrt(area_A) and sqrt-area ratio in [0.67, 1.5].
Each event gets exactly one class:
  (a) track gap        object A has no detection at >= 1 step of the off interval [e, e'-1]
  (b) ID change        identity-change event (above)
  (c) signal crossing  A is detected at every step of the off interval and at e-3 (velocity defined), every gate holds (velocity,
                       conf >= 0.3, area >= 0.002, region / lead requirement), and the relation's kinematic condition is what
                       failed. For APPROACHING / MOVING_AWAY this is g crossing +-0.15; for the other relations it is their own
                       kinematic signal (CUTTING_IN: lateral speed / time to corridor; POTENTIAL_CONFLICT: predicted position /
                       tau; SAME_DIRECTION: |g| < 0.05; INTERACTING_WITH: closing speed / time to meet; ...).
  (d) other            a gate failed with a continuous track (conf, area, region exit, lead change, pair not in the top 6), or
                       the velocity was unavailable because of a gap in the k = 3 look-back (detected during the off interval
                       but not at e-3), or anything not covered above.
For (c) on APPROACHING / MOVING_AWAY:
  amplitude    max(g) - min(g) of the builder g over [e-3, e'] of that object, and the depth of the dip below the threshold
               (APPROACHING: 0.15 - min g over the off interval; MOVING_AWAY: max g - (-0.15))
  jitter link  g recomputed with the builder's formula and camera compensation from (i) the raw cached boxes (must reproduce the
               builder) and (ii) boxes from a causal constant-velocity Kalman filter per track on (cx, cy, log w, log h)
               (measurement noise from M3: sigma log w = log h = 0.012, sigma centre = 0.007 sqrt(area); process noise:
               acceleration sd 0.3 / s^2 for log size, 0.05 / s^2 for the centre; sensitivity: process noise x4). An event is
               "jitter-associated" if the Kalman g stays on the valid side of the threshold at every step of the off interval
               (the relation would not have turned off on the g condition).
Confidence intervals: cluster bootstrap over videos (2,000 resamples, 95 %).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

OUT_DIR = "experiments/v4/ai_core_benchmark"
KIN = ("APPROACHING", "MOVING_AWAY", "CUTTING_IN_FRONT_OF", "CROSSING_PATH", "POTENTIAL_CONFLICT", "INTERACTING_WITH",
       "SAME_DIRECTION", "FOLLOWING")
RADIAL = ("APPROACHING", "MOVING_AWAY")
FLICK, W_ID, K = 3, 10, 3
_OPENED: list = []


def _init(held):
    hs = set(held)

    def hook(ev, args):
        if ev == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
            n = os.fsdecode(os.fspath(args[0])).replace("\\", "/").rsplit("/", 1)[-1]
            if n.split(".")[0] in hs and n.endswith((".npz", ".mp4")):
                _OPENED.append(n)
    sys.addaudithook(hook)


# ------------------------------------------------------------------ Kalman (causal) and builder-formula g
def kalman_boxes(steps: np.ndarray, boxes: np.ndarray, q_scale: float = 1.0) -> np.ndarray:
    """Causal constant-velocity Kalman filter per coordinate on (cx, cy, log w, log h); returns filtered boxes at the observed steps."""
    cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
    lw, lh = np.log(np.maximum(boxes[:, 2] - boxes[:, 0], 1e-4)), np.log(np.maximum(boxes[:, 3] - boxes[:, 1], 1e-4))
    size = np.sqrt(np.maximum((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]), 1e-6))
    Z = np.c_[cx, cy, lw, lh]
    R = np.c_[(0.007 * size) ** 2, (0.007 * size) ** 2, np.full(len(Z), 0.012 ** 2), np.full(len(Z), 0.012 ** 2)]
    acc = np.array([0.05, 0.05, 0.3, 0.3]) * np.sqrt(q_scale)
    out = np.empty_like(Z)
    for j in range(4):
        x = np.array([Z[0, j], 0.0])
        P = np.diag([R[0, j], 1.0])
        last = steps[0]
        out[0, j] = x[0]
        for i in range(1, len(Z)):
            dt = (steps[i] - last) / 10.0
            last = steps[i]
            F = np.array([[1, dt], [0, 1]])
            Q = acc[j] ** 2 * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
            x = F @ x
            P = F @ P @ F.T + Q
            S = P[0, 0] + R[i, j]
            Kg = P[:, 0] / S
            x = x + Kg * (Z[i, j] - x[0])
            P = P - np.outer(Kg, P[0, :])
            out[i, j] = x[0]
    w, h = np.exp(out[:, 2]), np.exp(out[:, 3])
    return np.c_[out[:, 0] - w / 2, out[:, 1] - h / 2, out[:, 0] + w / 2, out[:, 1] + h / 2]


def _apply(M, pts):
    p = np.c_[pts, np.ones(len(pts))] @ M.T
    return p[:, :2] / np.where(np.abs(p[:, 2:3]) < 1e-9, 1e-9, p[:, 2:3])


def g_builder_formula(box, past, A) -> float:
    """SceneGraphBuilder two_point g: past box warped by the accumulated transform A, area ratio over k / fps."""
    quad = np.array([[past[0], past[1]], [past[2], past[1]], [past[2], past[3]], [past[0], past[3]]], float)
    q = _apply(A, quad)
    a_hat = 0.5 * abs(np.dot(q[:, 0], np.roll(q[:, 1], 1)) - np.dot(q[:, 1], np.roll(q[:, 0], 1)))
    area = max(box[2] - box[0], 1e-4) * max(box[3] - box[1], 1e-4)
    return float(np.clip((np.sqrt(area) / max(np.sqrt(max(a_hat, 1e-8)), 1e-4) - 1.0) / (K / 10.0), -5, 5))


# ------------------------------------------------------------------ per video
def work(args) -> dict:
    vid, cache, label = args
    from safedrive_v4.config import load_config
    from safedrive_v4.evaluation.tracker_audit_m3 import area, iou, split_tracks
    from safedrive_v4.scene_graph.builder import build_video
    from safedrive_v4.scene_graph.schema import REGION_IDS
    from src.features.ego_motion import EGO_LAYOUT
    from src.preprocessing.feature_cache import load_features
    cfg = load_config()
    c = cfg["scene_graph"]
    f = load_features(cache)
    n = len(f.times)
    T = split_tracks(f.tracks)
    present = {tid: set(int(s) for s in d["steps"]) for tid, d in T.items()}
    boxat = {(tid, int(s)): d["box"][i] for tid, d in T.items() for i, s in enumerate(d["steps"])}
    kal = {}
    for qs in (1.0, 4.0):
        kal[qs] = {}
        for tid, d in T.items():
            kb = kalman_boxes(d["steps"], d["box"], qs)
            for i, s in enumerate(d["steps"]):
                kal[qs][(tid, int(s))] = kb[i]
    Hs = [np.eye(3)] + [f.ego[s, EGO_LAYOUT["H"]].astype(float).reshape(3, 3) if f.ego is not None else np.eye(3) for s in range(1, n)]

    def accum(s):
        A = np.eye(3)
        for i in range(s - K + 1, s + 1):
            A = Hs[i] @ A
        return A

    def g_from(src: dict, tid: int, s: int):
        b, p = src.get((tid, s)), src.get((tid, s - K))
        return None if b is None or p is None else g_builder_formula(b, p, accum(s))

    on, last_off, pend = {}, {}, {}
    nodes_at, keys_at = {}, {}
    events = []
    repro = [0, 0]
    for snap in build_video(f, cfg):
        s = snap.step
        nodes = {nd.object_id: nd for nd in snap.nodes.values() if nd.object_id is not None}
        corridor = [nd for nd in nodes.values() if nd.region == REGION_IDS[0]]
        lead = max(corridor, key=lambda o: o.attrs["y2"]).object_id if corridor else None
        nodes_at[s] = {tid: (nd.scale_growth, nd.velocity_estimate is not None, (nd.confidence or 0) >= c["min_conf"],
                             nd.attrs["area"] >= c["min_area"], nd.region, tid == lead) for tid, nd in nodes.items()}
        for tid, nd in nodes.items():                              # g reproduction check (raw boxes, builder formula)
            g2 = g_from(boxat, tid, s)
            if g2 is not None and nd.scale_growth is not None:
                repro[1] += 1
                repro[0] += abs(g2 - nd.scale_growth) < 1e-4
        keys = {(e.source_node, e.target_node, e.relation_type) for e in snap.edges if e.relation_type in KIN}
        keys_at[s] = keys
        for k in keys - set(on):
            if k in last_off and s - last_off[k] <= FLICK:
                events.append({"kind": "same_key", "key": k, "off": last_off[k], "on": s})
                pend.pop(k, None)
            on[k] = s
        for k in list(on):
            if k not in keys:
                on.pop(k)
                last_off[k] = s
                pend[k] = s
    # identity-change events: off without same-key re-on within 3 steps; same relation + partner turns on for another object
    obj_of = lambda k: [int(x.split(":")[1]) for x in k[:2] if x.startswith("obj:")]  # noqa: E731
    onsets = defaultdict(list)                                     # (rel, partner-pattern) -> [(step, obj, key)]
    for s in sorted(keys_at):
        prev = keys_at.get(s - 1, set())
        for k in keys_at[s] - prev:
            ob = obj_of(k)
            if len(ob) == 1:
                partner = k[1] if k[0].startswith("obj:") else k[0]
                onsets[(k[2], partner, k[0].startswith("obj:"))].append((s, ob[0], k))
    id_events = {3: 0, W_ID: 0}
    for k, e in pend.items():
        ob = obj_of(k)
        if len(ob) != 1:
            continue
        A = ob[0]
        partner = k[1] if k[0].startswith("obj:") else k[0]
        lastA = max([x for x in present.get(A, set()) if x < e], default=None)
        if lastA is None:
            continue
        bA = boxat[(A, lastA)]
        for (s2, B, k2) in onsets.get((k[2], partner, k[0].startswith("obj:")), []):
            if B == A or not (e <= s2 <= e + W_ID):
                continue
            firstB = min([x for x in present.get(B, set()) if x >= lastA], default=None)
            if firstB is None:
                continue
            bB = boxat[(B, firstB)]
            sa, sb = np.sqrt(area(bA)), np.sqrt(area(bB))
            ca = np.array([(bA[0] + bA[2]) / 2, (bA[1] + bA[3]) / 2])
            cb = np.array([(bB[0] + bB[2]) / 2, (bB[1] + bB[3]) / 2])
            same = iou(bA, bB) >= 0.3 or (np.linalg.norm(ca - cb) <= 0.5 * sa and 0.67 <= sb / sa <= 1.5)
            if same:
                events.append({"kind": "id_change", "key": k, "off": e, "on": s2, "within3": s2 - e <= 3})
                break
    # classify
    out_ev = []
    for ev in events:
        k, e, e2 = ev["key"], ev["off"], ev["on"]
        rel = k[2]
        if ev["kind"] == "id_change":
            out_ev.append((rel, "b", "id_change_within_3" if ev["within3"] else "id_change_4_to_10", None))
            continue
        objs = obj_of(k)
        gap = any(x not in present.get(o, set()) for o in objs for x in range(e, e2))
        if gap:
            out_ev.append((rel, "a", "", None))
            continue
        lookback_gap = any((e - K) not in present.get(o, set()) or not nodes_at[e].get(o, (None, False))[1] for o in objs)
        if lookback_gap:
            out_ev.append((rel, "d", "velocity_unavailable_lookback_gap", None))
            continue
        sub = ""
        cls = "c"
        for o in objs:
            g, vel, conf_ok, area_ok, region, is_lead = nodes_at[e][o]
            if not conf_ok:
                cls, sub = "d", "conf_gate"
                break
            if not area_ok:
                cls, sub = "d", "area_gate"
                break
            if rel in ("APPROACHING", "MOVING_AWAY", "CUTTING_IN_FRONT_OF", "CROSSING_PATH", "POTENTIAL_CONFLICT") and region is None:
                cls, sub = "d", "region_exit"
                break
            if rel in ("FOLLOWING", "SAME_DIRECTION") and not is_lead:
                cls, sub = "d", "lead_change"
                break
        detail = None
        if cls == "c" and rel in RADIAL:
            o = objs[0]
            gs = [nodes_at[x][o][0] for x in range(e - 3, e2 + 1) if x in nodes_at and o in nodes_at[x] and nodes_at[x][o][0] is not None]
            goff = [nodes_at[x][o][0] for x in range(e, e2) if o in nodes_at.get(x, {}) and nodes_at[x][o][0] is not None]
            sign = 1 if rel == "APPROACHING" else -1
            # did the g condition fail? (otherwise another kinematic reason, e.g. the corridor / adjacent requirement)
            failed_g = any(sign * gg <= 0.15 for gg in goff)
            if not failed_g:
                cls, sub = "d", "radial_other_condition"
            else:
                kj = {}
                for qs in (1.0, 4.0):
                    kg = [g_from(kal[qs], o, x) for x in range(e, e2)]
                    kj[qs] = bool(kg) and all(v is not None and sign * v > 0.15 for v in kg)
                detail = {"amplitude": float(max(gs) - min(gs)) if gs else None,
                          "dip": float(0.15 - min(goff)) if sign > 0 else float(max(goff) + 0.15),
                          "jitter_assoc": kj[1.0], "jitter_assoc_q4": kj[4.0]}
                sub = "g_crossing"
        elif cls == "c":
            sub = "kinematic_signal"
        out_ev.append((rel, cls, sub, detail))
    minutes = float(f.times[-1]) / 60.0
    return {"vid": vid, "label": label, "minutes": minutes, "events": out_ev, "g_repro": repro, "heldout_opened": len(_OPENED)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    from safedrive_v4.evaluation import regression_benchmark as RB
    from safedrive_v4.evaluation.tracker_audit_m3 import boot_ratio
    from src.data.dataset_loader import load_dataset
    from src.preprocessing.feature_cache import cache_path
    from src.utils.config import load_config, resolve
    t0 = time.perf_counter()
    sp = json.loads((ROOT / "data/processed/splits_full.json").read_text(encoding="utf-8"))
    held = set(sp["test"]) | set(sp.get("test_ext", []))
    RB._install_heldout_audit(held)
    out = ROOT / OUT_DIR / f"{a.tag}.json"
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    c = load_config()
    fdir = resolve(c["paths"]["features_dir"])
    dev = sorted(v for v in sp["train"] + sp["val"] + sp.get("dev_new", []) if cache_path(fdir, v).exists())
    assert not (set(dev) & held)
    if a.limit:
        dev = dev[: a.limit]
    labs = {r.video_id: int(r.label) for r in load_dataset(resolve(c["paths"]["annotations"]), resolve(c["paths"]["raw_dir"])) if r.video_id in set(dev)}
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(sorted(held),)) as ex:
        rows = list(ex.map(work, [(v, str(cache_path(fdir, v)), labs[v]) for v in dev], chunksize=4))
    V = len(rows)
    res = {}
    for rel in ("ALL",) + KIN:
        ev = [[x for x in r["events"] if rel == "ALL" or x[0] == rel] for r in rows]
        tot = np.array([len(x) for x in ev], float)
        cls = {k: boot_ratio([sum(1 for x in e if x[1] == k) for e in ev], tot) for k in "abcd"}
        sub = Counter(f"{x[1]}:{x[2]}" for e in ev for x in e)
        block = {"events": int(tot.sum()), "share": cls, "subclass_counts": dict(sub.most_common())}
        if rel in ("ALL",) + RADIAL:
            det = [x[3] for e in ev for x in e if x[3] is not None]
            if det:
                amp = np.array([d["amplitude"] for d in det if d["amplitude"] is not None])
                dip = np.array([d["dip"] for d in det])
                gc_n = [sum(1 for x in e if x[3] is not None) for e in ev]
                block["c_g_crossing"] = {
                    "events": len(det),
                    "amplitude_g_per_s_quantiles_p25_p50_p75_p90": [float(np.percentile(amp, q)) for q in (25, 50, 75, 90)],
                    "dip_below_threshold_quantiles_p25_p50_p75_p90": [float(np.percentile(dip, q)) for q in (25, 50, 75, 90)],
                    "dip_le_0.05_share": float(np.mean(dip <= 0.05)), "dip_le_0.10_share": float(np.mean(dip <= 0.10)),
                    "jitter_associated_share": boot_ratio([sum(1 for x in e if x[3] is not None and x[3]["jitter_assoc"]) for e in ev], gc_n),
                    "jitter_associated_share_kalman_q4": boot_ratio([sum(1 for x in e if x[3] is not None and x[3]["jitter_assoc_q4"]) for e in ev], gc_n)}
        res[rel] = block
    rep = np.array([r["g_repro"] for r in rows]).sum(0)
    resj = {"tag": a.tag, "created": datetime.now().isoformat(timespec="seconds"),
            "scope": "descriptive decomposition on dev only (not pre-registered); default builder unchanged; no tuning",
            "definitions": __doc__, "videos": V, "minutes": float(sum(r["minutes"] for r in rows)),
            "g_formula_reproduces_builder_share": float(rep[0] / max(rep[1], 1)), "g_formula_checked_node_steps": int(rep[1]),
            "results": res,
            "provenance": {"code_sha256": {p: RB._sha_file(ROOT / p) for p in (
                "experiments/v4/ai_core_benchmark/flicker_decomposition.py", "safedrive_v4/scene_graph/builder.py",
                "safedrive_v4/configs/v4_default.json", "safedrive_v4/evaluation/tracker_audit_m3.py", "data/processed/splits_full.json")},
                "videos_digest": RB._sha(dev), "python": sys.version.split()[0]},
            "heldout_files_opened": len(RB._heldout_opened) + sum(r["heldout_opened"] for r in rows)}
    resj["seconds"] = round(time.perf_counter() - t0, 1)
    out.write_text(json.dumps(resj, indent=1, default=lambda x: x.item() if hasattr(x, "item") else float(x)), encoding="utf-8")
    print(json.dumps({"out": str(out), "videos": V, "g_repro": resj["g_formula_reproduces_builder_share"],
                      "heldout": resj["heldout_files_opened"], "seconds": resj["seconds"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
