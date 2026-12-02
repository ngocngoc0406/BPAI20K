"""AI-core audit C2: scene-graph kinematics before / after on DEV (evaluation only; the default config is not changed).

    python -m safedrive_v4.evaluation.scene_graph_c2 --tag c2_dev

Videos: the audit A2 sample (300 dev videos, rng 3 over the sorted dev ids with a cache), read directly from the dev feature
caches (no held-out cache is opened; annotation rows of held-out videos are dropped right after parsing).
Configurations: legacy = configs/v4_default.json (two-point kinematics, reproduces A2), c2_lsq = causal_lsq without hysteresis
(exit thresholds = entry thresholds, no grace), c2_full = configs/v4_c2_scene_graph.json.

Metrics (definitions also in the output):
  stability   per relation: occurrences / min, segments, lifetime median and p10, flicker share (re-appears <= 0.3 s after
              disappearing), APPROACHING and MOVING_AWAY on the same pair at the same step (contradiction count)
  coverage    share of object-steps with a velocity estimate / a scale-growth estimate
  direction   NON-CAUSAL reference used for evaluation only: g_ref(t) = [mean log sqrt(area) of the track's untruncated boxes in
              [t+0.5, t+1.0] s] - [same in [t-1.0, t-0.5] s], divided by 1.5 s (a wide-baseline difference, different from both
              estimators). On object-steps with |g_ref| >= 0.15 / s: sign agreement of the causal estimate; precision of
              APPROACHING (g_ref > 0) and MOVING_AWAY (g_ref < 0) edges
  latency     SceneGraphBuilder.update wall time per step (same machine, same process, configurations interleaved per video)
  early       positive dev videos with an event time: first valid APPROACHING edge of a corridor / adjacent object and first
              R02 finding (low image TTC) in [t_event - 5 s, t_event): share with evidence, lead time; paired per-video delay
  subgroups   short track (< 1 s old), lost track (gap > 0.15 s within the last 1 s), ego turning (|flow_dx_median| > 0.02),
              lateral motion (|reference lateral speed| >= 0.1 image widths / s)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from safedrive_v4.evaluation import regression_benchmark as RB  # noqa: E402

OUT_DIR = "experiments/v4/ai_core_benchmark"
C2_CONFIG = "safedrive_v4/configs/v4_c2_scene_graph.json"
KINEMATIC = ("APPROACHING", "MOVING_AWAY", "CUTTING_IN_FRONT_OF", "CROSSING_PATH", "POTENTIAL_CONFLICT", "INTERACTING_WITH",
             "SAME_DIRECTION", "FOLLOWING")
G_CLEAR, LAT_CLEAR, TURN = 0.15, 0.10, 0.02


def configs() -> dict:
    from safedrive_v4.config import load_config
    legacy = load_config()
    full = load_config(ROOT / C2_CONFIG)
    lsq = json.loads(json.dumps(full))
    sg = lsq["scene_graph"]
    sg.update(approach_exit_growth=sg["approach_growth_min"], away_exit_growth=sg["away_growth_min"], exit_grace_steps=0)
    return {"legacy": legacy, "c2_lsq": lsq, "c2_full": full}


def dev_sample():
    from src.data.dataset_loader import load_dataset
    from src.preprocessing.feature_cache import cache_path, load_features
    from src.utils.config import load_config, resolve
    c = load_config()
    sp = json.loads(resolve("data/processed/splits_full.json").read_text(encoding="utf-8"))
    fdir = resolve(c["paths"]["features_dir"])
    dev = sorted(v for v in sp["train"] + sp["val"] + sp.get("dev_new", []) if cache_path(fdir, v).exists())
    gv = sorted(np.random.default_rng(3).choice(dev, 300, replace=False).tolist())      # == audit A2 sample (as a set)
    keep = set(gv)
    recs = {r.video_id: r for r in load_dataset(resolve(c["paths"]["annotations"]), resolve(c["paths"]["raw_dir"]))
            if r.video_id in keep}
    return gv, {v: load_features(cache_path(fdir, v)) for v in gv}, recs


def reference(feat) -> dict:
    """Non-causal wide-baseline reference per (track id, step): (g_ref, vx_ref) from untruncated boxes (evaluation only)."""
    by = defaultdict(list)
    for r in feat.tracks:
        tid = int(r[1])
        b = r[4:8]
        if tid < 0 or b[0] < 0.01 or b[2] > 0.99 or b[3] > 0.995:
            continue
        by[tid].append((float(feat.times[int(r[0])]), int(r[0]), 0.5 * np.log(max((b[2] - b[0]) * (b[3] - b[1]), 1e-8)),
                        float((b[0] + b[2]) / 2)))
    out = {}
    for tid, rows in by.items():
        rows.sort()
        t = np.array([x[0] for x in rows])
        ls = np.array([x[2] for x in rows])
        cx = np.array([x[3] for x in rows])
        for i, (ti, si, _, _) in enumerate(rows):
            a = (t >= ti - 1.0 - 1e-9) & (t <= ti - 0.5 + 1e-9)
            b = (t >= ti + 0.5 - 1e-9) & (t <= ti + 1.0 + 1e-9)
            if a.sum() >= 2 and b.sum() >= 2:
                out[(tid, si)] = ((ls[b].mean() - ls[a].mean()) / 1.5, (cx[b].mean() - cx[a].mean()) / 1.5)
    return out


def evaluate(name: str, cfg: dict, vids: list, feats: dict, recs: dict, timer: dict) -> dict:
    from safedrive_v4.reasoning.engine import ReasoningEngine
    from safedrive_v4.scene_graph.builder import SceneGraphBuilder, video_steps
    life, flick, seg, per_min = defaultdict(list), Counter(), Counter(), Counter()
    contradictions, steps, minutes = 0, 0, 0.0
    cov = Counter()
    dirn = defaultdict(Counter)
    edge_prec = defaultdict(Counter)
    early = {}
    for v in vids:
        f = feats[v]
        ref = reference(f)
        minutes += float(f.times[-1]) / 60.0
        b, e = SceneGraphBuilder(cfg, f.fps), ReasoningEngine(cfg)
        on, last_off = {}, {}
        last_seen: dict[int, list] = defaultdict(list)
        r = recs[v]
        te = float(r.time_of_event) if r.label == 1 and r.time_of_event is not None else None
        first_app = first_r02 = None
        for s, t, d, M, sc in video_steps(f):
            t0 = time.perf_counter()
            snap = b.update(s, t, d, M, sc)
            timer[name].append(1000 * (time.perf_counter() - t0))
            res = e.evaluate(snap)
            steps += 1
            keys = set()
            pairs = defaultdict(set)
            for ed in snap.edges:
                if ed.relation_type == "LOCATED_IN":
                    continue
                k = (ed.source_node, ed.target_node, ed.relation_type)
                keys.add(k)
                per_min[ed.relation_type] += 1
                pairs[(ed.source_node, ed.target_node)].add(ed.relation_type)
            contradictions += sum(1 for rel in pairs.values() if {"APPROACHING", "MOVING_AWAY"} <= rel)
            for k in keys - set(on):
                if k in last_off and s - last_off[k] <= 3:
                    flick[k[2]] += 1
                on[k] = s
            for k in list(on):
                if k not in keys:
                    life[k[2]].append(s - on.pop(k))
                    seg[k[2]] += 1
                    last_off[k] = s
            app = {ed.source_node for ed in snap.edges if ed.relation_type == "APPROACHING"}
            away = {ed.source_node for ed in snap.edges if ed.relation_type == "MOVING_AWAY"}
            turning = abs(sc.get("flow_dx_median") or 0.0) > TURN
            for n in snap.nodes.values():
                if not n.node_id.startswith("obj:"):
                    continue
                tid = n.object_id
                hist = last_seen[tid]
                hist.append(t)
                del hist[:-12]
                recent = [x for x in hist if x >= t - 1.0 - 1e-9]
                lost = any(b2 - a2 > 0.15 + 1e-9 for a2, b2 in zip(recent, recent[1:]))
                short = (n.track_age_steps or 0) < 10
                gref = ref.get((tid, s))
                groups = ["all"] + (["short_track"] if short else []) + (["lost_track"] if lost else []) + \
                         (["ego_turning"] if turning else []) + \
                         (["lateral_motion"] if gref is not None and abs(gref[1]) >= LAT_CLEAR else [])
                for gname in groups:
                    cov[(gname, "objects")] += 1
                    cov[(gname, "velocity")] += int(n.velocity_estimate is not None)
                    cov[(gname, "scale")] += int(n.scale_growth is not None)
                if gref is None or abs(gref[0]) < G_CLEAR:
                    continue
                truth = 1 if gref[0] > 0 else -1
                for gname in groups:
                    if n.scale_growth is not None:
                        dirn[gname]["n"] += 1
                        dirn[gname]["agree"] += int(np.sign(n.scale_growth) == truth)
                    if n.node_id in app:
                        edge_prec[gname]["app_n"] += 1
                        edge_prec[gname]["app_ok"] += int(truth > 0)
                    if n.node_id in away:
                        edge_prec[gname]["away_n"] += 1
                        edge_prec[gname]["away_ok"] += int(truth < 0)
            if te is not None and te - 5.0 <= t < te:
                corr_app = [ed for ed in snap.edges if ed.relation_type == "APPROACHING"
                            and snap.nodes[ed.source_node].region is not None]
                if first_app is None and corr_app:
                    first_app = t
                if first_r02 is None and any(fd.rule_id == "R02" for fd in res.findings):
                    first_r02 = t
        if te is not None:
            early[v] = {"event_time_s": te, "first_approaching_s": first_app, "first_r02_s": first_r02}
    rel = {}
    for k in sorted(per_min):
        L = np.array(life[k]) if life[k] else np.zeros(1)
        rel[k] = {"per_min": per_min[k] / minutes, "segments": seg[k], "lifetime_median_s": float(np.median(L)) / 10.0,
                  "lifetime_p10_s": float(np.percentile(L, 10)) / 10.0, "flicker_share": flick[k] / max(seg[k], 1)}
    kin_seg = sum(seg[k] for k in KINEMATIC if k in seg)
    coverage = {g: {"object_steps": cov[(g, "objects")], "velocity": cov[(g, "velocity")] / max(cov[(g, "objects")], 1),
                    "scale_growth": cov[(g, "scale")] / max(cov[(g, "objects")], 1)}
                for g in sorted({g for g, _ in cov})}
    direction = {g: {"n_clear_steps_with_estimate": c["n"], "sign_agreement": c["agree"] / max(c["n"], 1),
                     "approaching_edge_precision": edge_prec[g]["app_ok"] / max(edge_prec[g]["app_n"], 1),
                     "approaching_edges_on_clear_steps": edge_prec[g]["app_n"],
                     "moving_away_edge_precision": edge_prec[g]["away_ok"] / max(edge_prec[g]["away_n"], 1),
                     "moving_away_edges_on_clear_steps": edge_prec[g]["away_n"]} for g, c in sorted(dirn.items())}
    return {"steps": steps, "minutes": minutes, "relations": rel, "contradictions_approaching_and_moving_away": contradictions,
            "kinematic_flicker_share": sum(flick[k] for k in KINEMATIC) / max(kin_seg, 1),
            "kinematic_lifetime_median_s": float(np.median(np.concatenate([life[k] for k in KINEMATIC if life[k]]))) / 10.0,
            "coverage": coverage, "direction": direction, "_early": early}


def early_summary(res: dict) -> dict:
    out = {}
    names = list(res)
    base = res["legacy"]["_early"]
    for n in names:
        ev = res[n]["_early"]
        for key in ("first_approaching_s", "first_r02_s"):
            leads = [x["event_time_s"] - x[key] for x in ev.values() if x[key] is not None]
            out.setdefault(n, {})[key.replace("first_", "").replace("_s", "")] = {
                "positives": len(ev), "with_evidence_in_last_5s": len(leads), "share": len(leads) / max(len(ev), 1),
                "lead_median_s": float(np.median(leads)) if leads else None,
                "with_evidence_in_last_2s": sum(1 for x in leads if x <= 2.0 + 1e-9) if leads else 0}
            if n != "legacy":
                d = [ev[v][key] - base[v][key] for v in ev if ev[v][key] is not None and base[v][key] is not None]
                gained = sum(1 for v in ev if ev[v][key] is not None and base[v][key] is None)
                lost = sum(1 for v in ev if ev[v][key] is None and base[v][key] is not None)
                out[n][key.replace("first_", "").replace("_s", "")]["vs_legacy"] = {
                    "paired_videos": len(d), "onset_later_s_median": float(np.median(d)) if d else None,
                    "onset_later_s_p90": float(np.percentile(d, 90)) if d else None,
                    "videos_later": sum(1 for x in d if x > 1e-9), "videos_earlier": sum(1 for x in d if x < -1e-9),
                    "videos_gained_evidence": gained, "videos_lost_evidence": lost}
    return out


def audit_consistency(legacy: dict) -> dict:
    a = json.loads((ROOT / "experiments/v4/core_audit.json").read_text(encoding="utf-8"))["A2_scene_graph_dev"]["relations"]
    rows = {}
    for k, v in a.items():
        if k in legacy["relations"]:
            b = legacy["relations"][k]
            rows[k] = {"flicker_audit": v["flicker_share"], "flicker_now": b["flicker_share"],
                       "lifetime_audit": v["lifetime_median_s"], "lifetime_now": b["lifetime_median_s"],
                       "equal": abs(v["flicker_share"] - b["flicker_share"]) < 1e-12 and abs(v["lifetime_median_s"] - b["lifetime_median_s"]) < 1e-12}
    return {"rows": rows, "all_equal": all(r["equal"] for r in rows.values())}


def run(tag: str) -> dict:
    t0 = time.perf_counter()
    vids, feats, recs = dev_sample()
    cfgs = configs()
    timer = {n: [] for n in cfgs}
    res = {n: evaluate(n, c, vids, feats, recs, timer) for n, c in cfgs.items()}
    lat = {n: {"mean_ms": float(np.mean(x)), "p95_ms": float(np.percentile(x, 95)), "p99_ms": float(np.percentile(x, 99))}
           for n, x in timer.items()}
    early = early_summary(res)
    for r in res.values():
        r.pop("_early")
    from safedrive_v4.config import config_hash
    out = {"tag": tag, "created": datetime.now().isoformat(timespec="seconds"),
           "data": "dev only: the audit A2 sample of 300 dev videos (rng 3)", "n_videos": len(vids),
           "n_positive_events": sum(1 for v in vids if recs[v].label == 1 and recs[v].time_of_event is not None),
           "configs": {n: {"config_hash": config_hash(c), "scene_graph": c["scene_graph"]} for n, c in cfgs.items()},
           "results": res, "latency_builder_update": lat, "early_warning_evidence": early,
           "legacy_reproduces_audit_A2": audit_consistency(res["legacy"]),
           "c2_status": cfgs["c2_full"].get("status"),
           "scope": "evaluation only; the default config (two_point) is unchanged; v3 predictions, thresholds and the warning "
                    "policy are not involved",
           "provenance": {"code_sha256": {p: RB._sha_file(ROOT / p) for p in (
               "safedrive_v4/scene_graph/builder.py", "safedrive_v4/evaluation/scene_graph_c2.py", C2_CONFIG,
               "safedrive_v4/configs/v4_default.json", "safedrive_v4/reasoning/engine.py", "safedrive_v4/reasoning/rules.py")},
               "videos_digest": RB._sha(vids), "python": sys.version.split()[0]},
           "heldout_files_opened": len(RB._heldout_opened)}
    out["seconds"] = round(time.perf_counter() - t0, 1)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    a = ap.parse_args(argv)
    sp = json.loads((ROOT / "data/processed/splits_full.json").read_text(encoding="utf-8"))
    RB._install_heldout_audit(set(sp["test"]) | set(sp.get("test_ext", [])))
    out = ROOT / OUT_DIR / f"{a.tag}.json"
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    res = run(a.tag)
    out.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(json.dumps({"tag": a.tag, "heldout_files_opened": res["heldout_files_opened"],
                      "legacy_reproduces_A2": res["legacy_reproduces_audit_A2"]["all_equal"],
                      **{n: {"kin_flicker": r["kinematic_flicker_share"], "kin_lifetime_median_s": r["kinematic_lifetime_median_s"],
                             "contradictions": r["contradictions_approaching_and_moving_away"],
                             "dir_agree_all": r["direction"]["all"]["sign_agreement"]} for n, r in res["results"].items()},
                      "latency": res["latency_builder_update"], "seconds": res["seconds"], "out": str(out)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
