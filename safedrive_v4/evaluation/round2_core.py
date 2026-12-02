"""Round 2 (pre-registered, docs/AI_CORE_ROUND2_PREREGISTRATION.md): shared core for flicker stabilisation.

Post-processing layer only: reads the UNCHANGED default builder's snapshots and the cached v3 tracks, re-evaluates relation rules
outside the builder. Nothing in detector / tracker / builder / pipeline / policy / V3 is modified.
  B  (APPROACHING, MOVING_AWAY, POTENTIAL_CONFLICT): stabilised raw two-point signals B1..B5, fixed threshold grids (BF), B0.
  A  (CUTTING_IN_FRONT_OF, CROSSING_PATH, INTERACTING_WITH): relation-level hold A1 / A2 / A2b on the builder's own signals, A0.
  F0 (FOLLOWING): descriptive lead-change statistics.
"""
from __future__ import annotations

import time
from collections import defaultdict, deque

import numpy as np

K, FPS, DT = 3, 10.0, 0.1
G_MIN, PC_TAU, PC_H, PC_HALF, PC_BOTTOM = 0.15, 2.0, 1.5, 0.20, 0.75
STATIC, FLICK, W_ID, MAX_GAP_EP = 0.05, 3, 10, 10
B_RELS = ("APPROACHING", "MOVING_AWAY", "POTENTIAL_CONFLICT")
A_RELS = ("CUTTING_IN_FRONT_OF", "CROSSING_PATH", "INTERACTING_WITH")
T_GRID = [round(0.15 + 0.01 * i, 2) for i in range(26)]
TAU_GRID = [round(2.0 - 0.1 * i, 1) for i in range(11)]
COST_BINS = np.linspace(0, 20, 20001)        # ms


def b_configs() -> list[dict]:
    out = [{"id": "B0", "m": "B0"}]
    out += [{"id": f"B1_a{a}", "m": "B1", "alpha": a} for a in (0.3, 0.5, 0.7)]
    out += [{"id": f"B2_m{m}", "m": "B2", "win": m} for m in (3, 5)]
    out += [{"id": f"B3_off{o}_d{d}", "m": "B3", "off": o, "d": d} for o in (0.05, 0.10) for d in (2, 3)]
    out += [{"id": f"B4_q{q}", "m": "B4", "q": q} for q in (0.25, 1.0, 4.0)]
    out += [{"id": f"B5_a{a}_off{o}", "m": "B5", "alpha": a, "off": o, "d": 2} for a in (0.5, 0.7) for o in (0.05, 0.10)]
    return out


def a_configs() -> list[dict]:
    out = [{"id": "A0", "m": "A0"}]
    out += [{"id": f"{m}_N{n}", "m": m, "N": n} for m in ("A1", "A2", "A2b") for n in (2, 3)]
    return out


# ------------------------------------------------------------------ geometry helpers
def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return float(i / u) if u > 0 else 0.0


def barea(b) -> float:
    return max(b[2] - b[0], 1e-4) * max(b[3] - b[1], 1e-4)


def same_object(ba, bb) -> bool:
    sa, sb = np.sqrt(barea(ba)), np.sqrt(barea(bb))
    ca = np.array([(ba[0] + ba[2]) / 2, (ba[1] + ba[3]) / 2])
    cb = np.array([(bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2])
    return iou(ba, bb) >= 0.3 or (np.linalg.norm(ca - cb) <= 0.5 * sa and 0.67 <= sb / sa <= 1.5)


def truncated(b) -> bool:
    return bool(b[0] < 0.01 or b[2] > 0.99 or b[3] > 0.995)


def split_tracks(tr: np.ndarray) -> dict:
    by = defaultdict(list)
    for r in tr:
        if r[1] >= 0:
            by[int(r[1])].append(r)
    out = {}
    for tid, rows in by.items():
        a = np.array(sorted(rows, key=lambda r: r[0]), float)
        out[tid] = {"steps": a[:, 0].astype(int), "cls": a[:, 2].astype(int), "conf": a[:, 3], "box": a[:, 4:8]}
    return out


# ------------------------------------------------------------------ extraction from the unchanged builder
def extract(feat, cfg, tracks=None) -> dict:
    """Per node-step records and builder edges. tracks: optional replacement track array (injection copies)."""
    import dataclasses
    from safedrive_v4.scene_graph.builder import build_video
    from safedrive_v4.scene_graph.schema import REGION_IDS
    f2 = feat if tracks is None else dataclasses.replace(feat, tracks=np.asarray(tracks, np.float32), derived={})
    c = cfg["scene_graph"]
    reg = {REGION_IDS[0]: 0, REGION_IDS[1]: 1, REGION_IDS[2]: 2, None: -1}
    nodes = {}                      # (tid, s) -> record
    order = defaultdict(list)       # s -> [tid in node order]
    edges = defaultdict(set)        # rel -> {(s, src, dst)}
    lead = {}
    n_steps = 0
    for snap in build_video(f2, cfg):
        s = snap.step
        n_steps = s + 1
        objs = [n for n in snap.nodes.values() if n.object_id is not None]
        corr = [o for o in objs if o.region == REGION_IDS[0]]
        lead[s] = max(corr, key=lambda o: o.attrs["y2"]).object_id if corr else None
        for o in objs:
            v = o.velocity_estimate
            nodes[(o.object_id, s)] = {
                "type": o.node_type, "conf": float(o.confidence or 0.0), "area": float(o.attrs["area"]),
                "cx": float(o.center_point[0]), "cy": float(o.center_point[1]), "y2": float(o.attrs["y2"]),
                "region": reg.get(o.region, -1), "vel": v is not None,
                "g_b": None if o.scale_growth is None else float(o.scale_growth),
                "vx_b": None if v is None else float(v[0]), "vy_b": None if v is None else float(v[1]),
                "ok": v is not None and (o.confidence or 0) >= c["min_conf"] and o.attrs["area"] >= c["min_area"]}
            order[s].append(o.object_id)
        for e in snap.edges:
            if e.relation_type in B_RELS + A_RELS + ("FOLLOWING",):
                edges[e.relation_type].add((s, e.source_node, e.target_node))
    return {"nodes": nodes, "order": dict(order), "edges": dict(edges), "lead": lead, "n_steps": n_steps}


# ------------------------------------------------------------------ raw signals, references, Kalman
def raw_signals(T: dict) -> dict:
    """Two-point raw g, vx, vy per (tid, s): defined iff a box exists at s and s-3 (no camera transform)."""
    out = {}
    for tid, d in T.items():
        pos = {int(s): d["box"][i] for i, s in enumerate(d["steps"])}
        for s, b in pos.items():
            p = pos.get(s - K)
            if p is None:
                continue
            g = float(np.clip((np.sqrt(barea(b) / barea(p)) - 1.0) / (K / FPS), -5, 5))
            vx = ((b[0] + b[2]) / 2 - (p[0] + p[2]) / 2) / (K / FPS)
            vy = ((b[1] + b[3]) / 2 - (p[1] + p[3]) / 2) / (K / FPS)
            out[(tid, s)] = (g, float(vx), float(vy))
    return out


def references(T: dict) -> dict:
    """Non-causal reference (C2 definition) g_ref, vx_ref, vy_ref per (tid, s): evaluation only."""
    out = {}
    for tid, d in T.items():
        rows = [(int(s), d["box"][i]) for i, s in enumerate(d["steps"]) if not truncated(d["box"][i])]
        if len(rows) < 4:
            continue
        st = np.array([r[0] for r in rows]) / FPS
        b = np.array([r[1] for r in rows])
        ls = 0.5 * np.log(np.maximum((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]), 1e-8))
        cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
        for s in d["steps"]:
            t = s / FPS
            a = (st >= t - 1.0 - 1e-9) & (st <= t - 0.5 + 1e-9)
            z = (st >= t + 0.5 - 1e-9) & (st <= t + 1.0 + 1e-9)
            if a.sum() >= 2 and z.sum() >= 2:
                out[(tid, int(s))] = ((ls[z].mean() - ls[a].mean()) / 1.5, (cx[z].mean() - cx[a].mean()) / 1.5,
                                      (cy[z].mean() - cy[a].mean()) / 1.5)
    return out


def kalman_boxes(steps: np.ndarray, boxes: np.ndarray, q: float) -> dict:
    """§3.2 B4: causal constant-velocity Kalman per coordinate, reset at every gap; returns {step: filtered box}."""
    out = {}
    acc = np.array([0.05, 0.05, 0.3, 0.3]) * np.sqrt(q)
    state = None
    prev = None
    for i, s in enumerate(steps):
        b = boxes[i]
        w, h = b[2] - b[0], b[3] - b[1]
        if not (np.all(np.isfinite(b)) and w > 0 and h > 0):
            state, prev = None, None                      # invalid box = no observation = gap
            continue
        A = max(w * h, 1e-6)
        z = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, np.log(w), np.log(h)])
        R = np.array([(0.007 * np.sqrt(A)) ** 2] * 2 + [0.012 ** 2] * 2)
        if state is None or prev is None or s != prev + 1:
            state = [(np.array([z[j], 0.0]), np.diag([R[j], 1.0])) for j in range(4)]
        else:
            new = []
            for j in range(4):
                x, P = state[j]
                F = np.array([[1, DT], [0, 1]])
                Q = acc[j] ** 2 * np.array([[DT ** 4 / 4, DT ** 3 / 2], [DT ** 3 / 2, DT ** 2]])
                x = F @ x
                P = F @ P @ F.T + Q
                S = P[0, 0] + R[j]
                Kg = P[:, 0] / S
                x = x + Kg * (z[j] - x[0])
                P = P - np.outer(Kg, P[0, :])
                new.append((x, P))
            state = new
        prev = s
        cxk, cyk, lw, lh = (state[j][0][0] for j in range(4))
        W, H = np.exp(lw), np.exp(lh)
        out[int(s)] = np.array([cxk - W / 2, cyk - H / 2, cxk + W / 2, cyk + H / 2])
    return out


def two_point_from(boxes: dict) -> dict:
    out = {}
    for s, b in boxes.items():
        p = boxes.get(s - K)
        if p is None:
            continue
        out[s] = (float(np.clip((np.sqrt(barea(b) / barea(p)) - 1.0) / (K / FPS), -5, 5)),
                  ((b[0] + b[2]) / 2 - (p[0] + p[2]) / 2) / (K / FPS), ((b[1] + b[3]) / 2 - (p[1] + p[3]) / 2) / (K / FPS))
    return out


# ------------------------------------------------------------------ B: per-step causal stabilisation (timed)
def pc_condition(cx, cy, region, g, vx, vy, half=PC_HALF, bottom=PC_BOTTOM, tau_max=PC_TAU) -> bool:
    fx, fy = cx + vx * PC_H, cy + vy * PC_H
    reaches = abs(fx - 0.5) < half and fy > bottom
    low_tau = region == 0 and g > G_MIN and min(1.0 / g, 10.0) < tau_max
    return bool((reaches and region in (0, 1, 2)) or low_tau)


def b_conditions(cfg_b: dict, T: dict, nodes: dict, raw: dict, tim: list | None = None) -> dict:
    """Kinematic condition per (rel, tid, s) for one B configuration (True / False); only at steps where the signal exists.
    Stabiliser state resets at the start of every continuous run of a track (§3.2)."""
    m = cfg_b["m"]
    cond = {r: {} for r in B_RELS}
    kal = None
    for tid, d in T.items():
        steps = [int(s) for s in d["steps"]]
        if m == "B4":
            kb = kalman_boxes(d["steps"], d["box"], cfg_b["q"])
            kal = two_point_from(kb)
        ema = med = None
        hyst = {}
        prev = None
        for s in steps:
            t0 = time.perf_counter()
            if prev is None or s != prev + 1:              # new continuous run: reset every stabiliser state
                ema, med = None, deque(maxlen=cfg_b.get("win", 1))
                hyst = {r: ["OFF", cfg_b.get("d", 0)] for r in B_RELS}
            prev = s
            sig = kal.get(s) if m == "B4" else raw.get((tid, s))
            nd = nodes.get((tid, s))
            if sig is None or nd is None:
                if tim is not None:
                    tim.append(time.perf_counter() - t0)
                continue
            g, vx, vy = sig
            if m in ("B1", "B5"):
                a = cfg_b["alpha"]
                ema = np.array(sig) if ema is None else a * np.array(sig) + (1 - a) * ema
                g, vx, vy = ema
            elif m == "B2":
                med.append(sig)
                g, vx, vy = np.median(np.array(med), axis=0)
            if m in ("B3", "B5"):
                th_off = cfg_b["off"]
                lam = th_off / G_MIN
                for r in B_RELS:
                    st = hyst[r]
                    if r == "APPROACHING":
                        on_c, off_c = g > G_MIN, g < th_off
                    elif r == "MOVING_AWAY":
                        on_c, off_c = -g > G_MIN, -g < th_off
                    else:
                        on_c = pc_condition(nd["cx"], nd["cy"], nd["region"], g, vx, vy)
                        off_c = not pc_condition(nd["cx"], nd["cy"], nd["region"], g, vx, vy, half=PC_HALF + (G_MIN - th_off),
                                                 bottom=PC_BOTTOM - (G_MIN - th_off), tau_max=PC_TAU / lam)
                    if st[0] == "OFF" and on_c and st[1] >= cfg_b["d"]:
                        st[0], st[1] = "ON", 0
                    elif st[0] == "ON" and off_c and st[1] >= cfg_b["d"]:
                        st[0], st[1] = "OFF", 0
                    else:
                        st[1] += 1
                    cond[r][(tid, s)] = st[0] == "ON"
            else:
                cond["APPROACHING"][(tid, s)] = g > G_MIN
                cond["MOVING_AWAY"][(tid, s)] = g < -G_MIN
                cond["POTENTIAL_CONFLICT"][(tid, s)] = pc_condition(nd["cx"], nd["cy"], nd["region"], g, vx, vy)
            if tim is not None:
                tim.append(time.perf_counter() - t0)
            cond.setdefault("_sig", {})[(tid, s)] = (g, vx, vy)
    return cond


def threshold_conditions(nodes: dict, raw: dict, t: float | None = None, tau: float | None = None, builder: bool = False) -> dict:
    """B0 / BF (fixed thresholds) on raw signals, or B0 on the builder's own signals (replication check)."""
    cond = {r: {} for r in B_RELS}
    for (tid, s), nd in nodes.items():
        if builder:
            if nd["g_b"] is None or nd["vx_b"] is None:
                continue
            g, vx, vy = nd["g_b"], nd["vx_b"], nd["vy_b"]
        else:
            sig = raw.get((tid, s))
            if sig is None:
                continue
            g, vx, vy = sig
        th = G_MIN if t is None else t
        cond["APPROACHING"][(tid, s)] = g > th
        cond["MOVING_AWAY"][(tid, s)] = g < -th
        cond["POTENTIAL_CONFLICT"][(tid, s)] = pc_condition(nd["cx"], nd["cy"], nd["region"], g, vx, vy,
                                                            tau_max=PC_TAU if tau is None else tau)
    return cond


def b_valid_fast(cond: dict, nodes: dict) -> dict:
    out = {}
    for r in B_RELS:
        hits = {}
        for (tid, s), c in cond[r].items():
            nd = nodes.get((tid, s))
            if nd is None or not nd["ok"]:
                continue
            hits[(tid, s)] = bool(c) if r == "POTENTIAL_CONFLICT" else (bool(c) and nd["region"] in (0, 1, 2))
        out[r] = {(tid, s) for (tid, s), h in hits.items()
                  if h and (1 + hits.get((tid, s - 1), False) + hits.get((tid, s - 2), False)) >= 2}
    return out


# ------------------------------------------------------------------ B metrics per video
def labels(nodes: dict, ref: dict) -> dict:
    """Surrogate labels per (rel, tid, s) in {+1, -1}; borderline / no reference excluded. Only gated, eligible node-steps."""
    out = {r: {} for r in B_RELS}
    for (tid, s), nd in nodes.items():
        rf = ref.get((tid, s))
        if rf is None or not nd["ok"]:
            continue
        g, vx, vy = rf
        if nd["region"] in (0, 1, 2):
            if g > G_MIN:
                out["APPROACHING"][(tid, s)] = 1
            elif abs(g) < STATIC:
                out["APPROACHING"][(tid, s)] = -1
            if g < -G_MIN:
                out["MOVING_AWAY"][(tid, s)] = 1
            elif abs(g) < STATIC:
                out["MOVING_AWAY"][(tid, s)] = -1
        pc = pc_condition(nd["cx"], nd["cy"], nd["region"], g, vx, vy)
        if pc:
            out["POTENTIAL_CONFLICT"][(tid, s)] = 1
        elif abs(g) < STATIC:
            out["POTENTIAL_CONFLICT"][(tid, s)] = -1
    return out


def episodes(lab: dict) -> dict:
    """Reference episodes: maximal runs of consecutive positive-label steps of one track, length >= 3."""
    out = {}
    for r, d in lab.items():
        bytid = defaultdict(list)
        for (tid, s), y in d.items():
            if y == 1:
                bytid[tid].append(s)
        eps = []
        for tid, st in bytid.items():
            st.sort()
            i = 0
            while i < len(st):
                j = i
                while j + 1 < len(st) and st[j + 1] == st[j] + 1:
                    j += 1
                if j - i + 1 >= 3:
                    eps.append((tid, st[i], st[j]))
                i = j + 1
        out[r] = eps
    return out


def segments_and_flicker(valid: set, boxes: dict, first_obs: dict) -> tuple[int, int, int, list, list]:
    """Per-key flicker (re-on <= 3 steps) + identity-change events (§2.2). Returns ends, flicker, id_events, onsets, ends list."""
    bytid = defaultdict(list)
    for tid, s in valid:
        bytid[tid].append(s)
    onsets, ends = [], []
    for tid, st in bytid.items():
        st.sort()
        for i, s in enumerate(st):
            if i == 0 or st[i - 1] != s - 1:
                onsets.append((s, tid))
            if i == len(st) - 1 or st[i + 1] != s + 1:
                ends.append((s + 1, tid))
    on_by_tid = defaultdict(list)
    for s, tid in onsets:
        on_by_tid[tid].append(s)
    flick = 0
    unmatched = []
    for e, tid in ends:
        if any(e < s2 <= e + FLICK for s2 in on_by_tid[tid]):
            flick += 1
        else:
            unmatched.append((e, tid))
    idev = 0
    for e, a in unmatched:
        obs_a = [s for s in boxes_steps(boxes, a) if s < e]
        if not obs_a:
            continue
        ba = boxes[(a, max(obs_a))]
        for s2, b in onsets:
            if b == a or not (e <= s2 <= e + W_ID):
                continue
            fb = min([s for s in boxes_steps(boxes, b) if s >= max(obs_a)], default=None)
            if fb is not None and same_object(ba, boxes[(b, fb)]):
                idev += 1
                break
    return len(ends), flick, idev, onsets, ends


_BS_CACHE: dict = {}


def boxes_steps(boxes: dict, tid: int) -> list:
    key = (id(boxes), tid)
    if key not in _BS_CACHE:
        _BS_CACHE[key] = sorted(s for t2, s in boxes if t2 == tid)
    return _BS_CACHE[key]


def b_video_stats(valid: dict, lab: dict, eps: dict, boxes: dict, times: np.ndarray, is_neg: bool, tev, minutes: float) -> dict:
    out = {}
    for r in B_RELS:
        v = valid[r]
        nends, flick, idev, onsets, ends = segments_and_flicker(v, boxes, {})
        L = lab[r]
        fp = sum(1 for k, y in L.items() if y == -1 and k in v)
        nn = sum(1 for y in L.values() if y == -1)
        tp = sum(1 for k, y in L.items() if y == 1 and k in v)
        npos = sum(1 for y in L.values() if y == 1)
        contrary = sum(1 for s, tid in onsets if L.get((tid, s)) == -1)
        lat_on, lat_off = {}, {}
        for (tid, a, b) in eps[r]:
            det = next((s for s in range(a - 10, b + 1) if (tid, s) in v), None)
            if det is None:
                continue
            lat_on[f"{tid}:{a}"] = (det - a) / FPS
            e = det
            while (tid, e) in v:
                e += 1
            lat_off[f"{tid}:{a}"] = (e - (b + 1)) / FPS
        early = None
        if r == "APPROACHING" and tev is not None:
            ts = [float(times[min(s, len(times) - 1)]) for s, _ in [(s, t) for t, s in v]]
            w = [t for t in ts if tev - 5.0 <= t < tev]
            early = min(w) if w else -1.0
        out[r] = {"ends": nends, "flicker": flick, "id_events": idev, "fp": fp, "neg": nn, "tp": tp, "pos": npos,
                  "onsets": len(onsets), "contrary_onsets": contrary, "lat_on": lat_on, "lat_off": lat_off, "early": early,
                  "edge_steps": len(v)}
    out["_meta"] = {"neg_video": is_neg, "minutes": minutes, "has_event": tev is not None}
    return out


# ------------------------------------------------------------------ A: builder rule replication and hold state machines
VEHICLE_LIKE = {"Car", "Bus", "Truck", "Motorcycle"}


def a_candidates(ext: dict, cfg) -> dict:
    """Per step: {key: hit} for CUT / CROSS / INT, exactly the builder's candidates (evaluated keys) and conditions."""
    c = cfg["scene_graph"]
    nodes, order = ext["nodes"], ext["order"]
    out = {}
    for s, tids in order.items():
        cand = {}
        objs = [(tid, nodes[(tid, s)]) for tid in tids]
        for tid, nd in objs:
            if not nd["ok"]:
                continue
            dx = nd["cx"] - 0.5
            vx = nd["vx_b"]
            lat_in = float(-np.sign(dx) * vx)
            in_corr, in_adj = nd["region"] == 0, nd["region"] in (1, 2)
            gap = abs(dx) - c["corridor_half_width"]
            cut = (in_adj and nd["type"] in VEHICLE_LIKE and lat_in > c["cutin_lateral_min"] and gap < lat_in * c["cutin_horizon_s"])
            cand[("CUTTING_IN_FRONT_OF", f"obj:{tid}", "ego")] = bool(cut)
            cross = (nd["type"] in {"Pedestrian", "Bicycle"} and (in_corr or in_adj) and abs(vx) > c["crossing_lateral_min"]
                     and (in_corr or lat_in > 0))
            cand[("CROSSING_PATH", f"obj:{tid}", "ego")] = bool(cross)
        mov = sorted([(tid, nd) for tid, nd in objs if nd["vel"] and nd["conf"] >= c["min_conf"]], key=lambda x: -x[1]["area"])[:6]
        for i, (ta, a) in enumerate(mov):
            for tb, b in mov[i + 1:]:
                d = np.subtract((b["cx"], b["cy"]), (a["cx"], a["cy"]))
                dist = float(np.linalg.norm(d))
                closing = float(-np.dot(d, np.subtract((b["vx_b"], b["vy_b"]), (a["vx_b"], a["vy_b"]))) / max(dist, 1e-6))
                ttr = dist / closing if closing > 1e-3 else c["tau_cap_s"]
                cand[("INTERACTING_WITH", f"obj:{ta}", f"obj:{tb}")] = bool(closing > 0.05 and ttr < c["interaction_ttr_s"])
        out[s] = cand
    return out


def key_objs(key) -> list[int]:
    return [int(x.split(":")[1]) for x in key[1:] if x.startswith("obj:")]


def run_a(method: str, N: int, cands: dict, ext: dict, T: dict, n_steps: int, tim: list | None = None) -> dict:
    """Displayed relation-steps of one A method (§4.2). A0 reproduces the builder exactly (persistence: hit now and >= 2 of 3,
    a non-evaluated key appends a miss). A1 / A2 / A2b: when a displayed key loses an object, the key enters HOLD: the
    persistence buffer is frozen, nothing is evaluated, no box is predicted. Same ID back within N steps (A2b: also a new track
    whose first box matches the lost object's last box) -> the hold continues while the velocity is undefined (look-back in
    the gap, total hold < N + 3 steps), then the rule is evaluated with the frozen buffer. Never back -> closed: logical end =
    gap start; A2 / A2b displayed the hold steps online (type 3), A1 (output delayed by N) did not."""
    nodes = ext["nodes"]
    first_obs = {tid: int(d["steps"][0]) for tid, d in T.items()}
    first_box = {tid: d["box"][0] for tid, d in T.items()}
    pos = {tid: {int(s): i for i, s in enumerate(d["steps"])} for tid, d in T.items()}
    last_box = {}
    states = {}
    disp = {r: set() for r in A_RELS}
    type3 = {r: 0 for r in A_RELS}
    waitsig = {r: 0 for r in A_RELS}
    held_returned = {r: 0 for r in A_RELS}
    created_unobserved = 0
    end_delays = {r: [] for r in A_RELS}
    transfers = []

    def pres(o, s):
        return (o, s) in nodes

    def close(st, rel, returned):
        nonlocal created_unobserved
        if returned:
            for hs in st["hold"]:
                disp[rel].add((hs, st["chain"]))
            held_returned[rel] += len(st["hold"])
        elif method in ("A2", "A2b"):
            for hs in st["hold"]:
                disp[rel].add((hs, st["chain"]))
            type3[rel] += len(st["hold"])
            end_delays[rel].append(len(st["hold"]) / FPS)
        st["dq"].append(False)
        st["mode"], st["hold"], st["disp"], st["returned"] = "normal", [], False, False

    for s in range(n_steps):
        t0 = time.perf_counter()
        cand = cands.get(s, {})
        for key in cand:
            if key not in states:
                states[key] = {"dq": deque(maxlen=3), "disp": False, "mode": "normal", "gap": None, "hold": [], "chain": key,
                               "absent": 0, "returned": False}
        for key in list(states.keys()):
            st = states.get(key)
            if st is None:
                continue
            rel = key[0]
            objs = key_objs(key)
            allp = all(pres(o, s) for o in objs)
            if method == "A0" or st["mode"] == "normal":
                if key in cand:
                    st["dq"].append(cand[key])
                    valid = cand[key] and sum(st["dq"]) >= 2
                    if valid and not st["disp"] and not allp:
                        created_unobserved += 1
                    st["disp"] = valid
                elif method != "A0" and st["disp"] and not allp:
                    st["mode"], st["gap"], st["hold"], st["absent"], st["returned"] = "hold", s, [s], 1, False
                    continue
                elif method != "A0" and st["disp"] and allp and any(
                        not nodes[(o, s)]["vel"] and any(not pres(o, x) for x in range(s - K, s)) for o in objs):
                    # velocity undefined only because the k = 3 look-back falls in a gap (§4.2): keep holding, buffer frozen
                    waitsig[rel] += 1
                    disp[rel].add((s, st["chain"]))
                    continue
                else:
                    st["dq"].append(False)
                    st["disp"] = False
                if st["disp"]:
                    disp[rel].add((s, st["chain"]))
                continue
            # ---- HOLD
            if method == "A2b" and not allp and rel != "INTERACTING_WITH" and objs[0] in last_box:
                o = objs[0]
                best = None
                for tb, fs in first_obs.items():
                    if tb != o and st["gap"] <= fs <= min(s, st["gap"] + N) and pres(tb, s) and same_object(last_box[o], first_box[tb]):
                        sc = iou(last_box[o], first_box[tb])
                        if best is None or sc > best[0] or (sc == best[0] and fs < first_obs[best[1]]):
                            best = (sc, tb)
                if best is not None:
                    tb = best[1]
                    nk = (rel, f"obj:{tb}", key[2])
                    transfers.append((rel, o, tb, s))
                    if nk in states:
                        del states[nk]
                    states[nk] = st
                    del states[key]
                    key, objs, allp = nk, [tb], True
            if key in cand:                                      # resolved: evaluate with the frozen buffer
                close_ret = True
                for hs in st["hold"]:
                    disp[rel].add((hs, st["chain"]))
                held_returned[rel] += len(st["hold"])
                st["dq"].append(cand[key])
                valid = cand[key] and sum(st["dq"]) >= 2
                st["mode"], st["hold"], st["disp"] = "normal", [], valid
                if valid:
                    disp[rel].add((s, st["chain"]))
                continue
            if not allp:
                st["absent"] += 1
                if st["absent"] <= N and s - st["gap"] < N + 3 and not st["returned"]:
                    st["hold"].append(s)
                    continue
                close(st, rel, st["returned"])
                continue
            st["returned"] = True
            vel_missing = any(not nodes[(o, s)]["vel"] for o in objs)
            if vel_missing and s - st["gap"] < N + 3:
                st["hold"].append(s)
                waitsig[rel] += 1
                continue
            close(st, rel, True)                                  # present with velocity but not evaluable (gate) or limit
        for tid, pz in pos.items():
            i = pz.get(s)
            if i is not None:
                last_box[tid] = T[tid]["box"][i]
        if tim is not None:
            tim.append(time.perf_counter() - t0)
    for key, st in states.items():                                # video ends during a hold: never returned
        if st["mode"] == "hold":
            close(st, key[0], st["returned"])
    return {"disp": disp, "type3": type3, "wait_signal_steps": waitsig, "held_returned": held_returned,
            "created_unobserved": created_unobserved, "end_delay_visible_minus_logical": end_delays, "transfers": transfers}


def a_flicker(disp_rel: set, T_boxes: dict) -> tuple[int, int, int, int, list]:
    """Flicker on the displayed timeline of key chains (+ identity-change events for single-object relations)."""
    bych = defaultdict(list)
    for s, ch in disp_rel:
        bych[ch].append(s)
    onsets, ends = [], []
    for ch, st in bych.items():
        st.sort()
        for i, s in enumerate(st):
            if i == 0 or st[i - 1] != s - 1:
                onsets.append((s, ch))
            if i == len(st) - 1 or st[i + 1] != s + 1:
                ends.append((s + 1, ch))
    on_by = defaultdict(list)
    for s, ch in onsets:
        on_by[ch].append(s)
    flick, unmatched = 0, []
    for e, ch in ends:
        if any(e < s2 <= e + FLICK for s2 in on_by[ch]):
            flick += 1
        else:
            unmatched.append((e, ch))
    idev = 0
    for e, ch in unmatched:
        if ch[0] == "INTERACTING_WITH":
            continue
        a = key_objs(ch)[0]
        obs = [s for s in boxes_steps(T_boxes, a) if s < e]
        if not obs:
            continue
        ba = T_boxes[(a, max(obs))]
        for s2, ch2 in onsets:
            if ch2[0] != ch[0] or ch2 == ch or not (e <= s2 <= e + W_ID):
                continue
            b = key_objs(ch2)[0]
            fb = min([s for s in boxes_steps(T_boxes, b) if s >= max(obs)], default=None)
            if fb is not None and same_object(ba, T_boxes[(b, fb)]):
                idev += 1
                break
    return len(ends), flick, idev, len(onsets), onsets


# ------------------------------------------------------------------ F0
def f0_stats(ext: dict, T: dict) -> dict:
    nodes, lead = ext["nodes"], ext["lead"]
    out = []
    steps = sorted(lead)
    for i in range(1, len(steps)):
        s, p = steps[i], steps[i - 1]
        old, new = lead[p], lead[s]
        if old is None or new is None or old == new or p != s - 1:
            continue
        cands = sorted([nodes[(t, s)]["y2"] for (t, ss) in nodes if ss == s and nodes[(t, ss)]["region"] == 0], reverse=True)
        diff = cands[0] - cands[1] if len(cands) >= 2 else None
        old_in_corr = (old, s) in nodes and nodes[(old, s)]["region"] == 0
        old_absent = (old, s) not in nodes
        L = 0
        x = s
        while lead.get(x) == new:
            L += 1
            x += 1
        out.append({"y2_diff": diff, "old_in_corridor": bool(old_in_corr), "old_absent": bool(old_absent), "new_len": L})
    return {"changes": out}


def cost_hist(tim: list) -> np.ndarray:
    return np.histogram(np.array(tim) * 1000.0, bins=COST_BINS)[0]


# ------------------------------------------------------------------ F: lead selection with hysteresis (§5)
def f_configs() -> list[dict]:
    return [{"id": "F0", "m": "F0"}] + [{"id": f"F1_d{d}_m{m}", "m": "F1", "delta": d, "mm": m} for d in (0.01, 0.02, 0.04) for m in (2, 3)]


def reference_lead(ext: dict, T: dict) -> dict:
    """Non-causal reference lead: corridor object with the largest y2 averaged over +-5 steps (evaluation only)."""
    nodes = ext["nodes"]
    y2 = defaultdict(dict)
    for (tid, s), nd in nodes.items():
        y2[tid][s] = nd["y2"]
    out = {}
    for s in range(ext["n_steps"]):
        cand = [tid for tid in ext["order"].get(s, []) if nodes[(tid, s)]["region"] == 0]
        if not cand:
            continue
        out[s] = max(cand, key=lambda t: np.mean([y2[t][q] for q in range(s - 5, s + 6) if q in y2[t]]))
    return out


def run_f(cfg_f: dict, ext: dict, cfg, tim: list | None = None) -> dict:
    """Lead per step and displayed FOLLOWING keys (builder rule: lead, ok gate, |lat_in| < 0.1; persistence 2 of 3)."""
    nodes, order = ext["nodes"], ext["order"]
    lead_of, cur = {}, None
    streak = {}
    dq = defaultdict(lambda: deque(maxlen=3))
    disp = set()
    keys_seen = set()
    for s in range(ext["n_steps"]):
        t0 = time.perf_counter()
        corr = [(tid, nodes[(tid, s)]) for tid in order.get(s, []) if nodes[(tid, s)]["region"] == 0]
        if cfg_f["m"] == "F0":
            cur = max(corr, key=lambda x: x[1]["y2"])[0] if corr else None
        else:
            ids = {tid for tid, _ in corr}
            if cur not in ids:
                cur = max(corr, key=lambda x: x[1]["y2"])[0] if corr else None
                streak = {}
            else:
                y_cur = nodes[(cur, s)]["y2"]
                new_streak = {}
                for tid, nd in corr:
                    if tid != cur and nd["y2"] > y_cur + cfg_f["delta"]:
                        new_streak[tid] = streak.get(tid, 0) + 1
                streak = new_streak
                ready = [tid for tid, k in streak.items() if k >= cfg_f["mm"]]
                if ready:
                    cur = max(ready, key=lambda t: nodes[(t, s)]["y2"])
                    streak = {}
        lead_of[s] = cur
        cand = {}
        if cur is not None:
            nd = nodes[(cur, s)]
            if nd["ok"]:
                lat_in = float(-np.sign(nd["cx"] - 0.5) * nd["vx_b"])
                cand[("FOLLOWING", "ego", f"obj:{cur}")] = abs(lat_in) < 0.1
        keys_seen.update(cand)
        for k in keys_seen:
            dq[k].append(cand.get(k, False))
            if cand.get(k, False) and sum(dq[k]) >= 2:
                disp.add((s, k))
        if tim is not None:
            tim.append(time.perf_counter() - t0)
    return {"lead": lead_of, "disp": disp}


def f_metrics(res: dict, ref_lead: dict, boxes: dict) -> dict:
    lead = res["lead"]
    agree = sum(1 for s in ref_lead if lead.get(s) == ref_lead[s])
    delays = []
    rs = sorted(ref_lead)
    for i in range(1, len(rs)):
        s, p = rs[i], rs[i - 1]
        if s == p + 1 and ref_lead[s] != ref_lead[p]:
            new = ref_lead[s]
            d = next((q for q in range(s - 10, s + 31) if lead.get(q) == new), None)
            if d is not None:
                delays.append((d - s) / FPS)
    nends, fl, idev, nons, _ = a_flicker(set(res["disp"]), boxes)
    return {"agree": agree, "steps": len(ref_lead), "delays": delays, "ends": nends, "flicker": fl, "id_events": idev, "onsets": nons}
