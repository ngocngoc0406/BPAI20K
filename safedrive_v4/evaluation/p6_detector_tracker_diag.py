"""AI-core audit P6 (diagnostic only): do short track gaps come from the detector or from ByteTrack association?

    python -m safedrive_v4.evaluation.p6_detector_tracker_diag --tag p6_detector_tracker_diag [--per-stratum 12]

Approved scope: a stratified sample of DEV videos only; YOLOv8n is run once at conf 0.10 on the same 10 Hz grid frames as the v3
extractor (same decoder, grid sampler, resize to 640, classes, iou 0.5, imgsz 640); two independent ByteTrack copies
(ultralytics bytetrack.yaml, frame_rate 30, exactly as model.track creates it) are fed
  A = detections with conf >= 0.25 (the current v3 pipeline: must reproduce the cached tracks)
  B = all detections with conf >= 0.10 (ByteTrack's second, low-score association becomes active).
A second YOLO pass at conf 0.25 is timed and used to check that "conf 0.10 filtered at 0.25" equals "conf 0.25" (greedy NMS).
Nothing is trained or tuned; the default detector / tracker, the v3 caches and features are not changed or overwritten; raw
detections, filtered detections and both association results are stored separately under data/processed/v4_diag_p6/.
Held-out videos and caches are never opened (audit hook); annotation rows of held-out videos are dropped after parsing.

Strata (disjoint, priority in this order): Dark, Twilight, Rain, Normal-light high fragmentation (top tertile of a cache-based
index = within-track gaps per track + share of tracks < 1 s), Normal-light low fragmentation (bottom tertile). rng 7.

Gap-source classification for every missing step s of an A track (same definition as M3: the id re-appears later):
  reference box = linear interpolation of the A track's boxes around the gap (diagnostic, non-causal);
  association_failure  a raw detection with conf >= 0.25 has IoU >= 0.5 with the reference box (detection existed, not linked
                       to this track); split: assigned_to_other_track (an A output box with another id has IoU >= 0.9 with it)
                       / unassigned
  low_score_detection  no such detection, but one with 0.10 <= conf < 0.25 has IoU >= 0.5 (filtered out before tracking)
  poorly_localised     best IoU of any raw detection in [0.3, 0.5)
  detector_miss        no raw detection (conf >= 0.10) with IoU >= 0.3
B vs A: B track = the B id that overlaps the A track most (IoU >= 0.5 on common steps); "gap recovered" = at the A gap step that
B id has a box with IoU >= 0.5 to the reference box. Low-score associations in B (output score < 0.25) are classified as
fills an A gap / extends after the A track ended / A has the object at that step / no A counterpart. Without ground truth the
last three are UNVERIFIED (potential false associations), not proven errors.
Confidence intervals: cluster bootstrap over videos (2,000 resamples, 95 %).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from safedrive_v4.evaluation.tracker_audit_m3 import boot_ratio, iou, split_tracks  # noqa: E402

OUT_DIR = "experiments/v4/ai_core_benchmark"
RAW_DIR = "data/processed/v4_diag_p6"
CATS = ("association_failure:assigned_to_other_track", "association_failure:unassigned", "low_score_detection",
        "poorly_localised", "detector_miss")


def select(dev, recs, fdir, per: int) -> dict[str, list[str]]:
    from src.preprocessing.feature_cache import cache_path, load_features
    light = {v: str(recs[v].meta.get("light_conditions")) for v in dev}
    rain = {v: str(recs[v].meta.get("weather")) == "Rain" for v in dev}
    rng = np.random.default_rng(7)
    out, used = {}, set()
    for name, pool in (("dark", [v for v in dev if light[v] == "Dark"]), ("twilight", [v for v in dev if light[v] == "Twilight"]),
                       ("rain", [v for v in dev if rain[v] and light[v] == "Normal"])):
        pool = sorted(set(pool) - used)
        out[name] = sorted(rng.choice(pool, min(per, len(pool)), replace=False).tolist())
        used |= set(out[name])
    normal = sorted(v for v in dev if light[v] == "Normal" and not rain[v] and v not in used)
    idx = {}
    for v in normal:
        T = split_tracks(load_features(cache_path(fdir, v)).tracks)
        if not T:
            continue
        gaps = sum(int(np.sum(np.diff(d["steps"]) > 1)) for d in T.values())
        short = np.mean([len(d["steps"]) < 10 for d in T.values()])
        idx[v] = gaps / len(T) + short
    vs = sorted(idx, key=idx.get)
    k = len(vs) // 3
    for name, pool in (("normal_high_fragmentation", vs[-k:]), ("normal_low_fragmentation", vs[:k])):
        out[name] = sorted(rng.choice(sorted(pool), min(per + per // 2, len(pool)), replace=False).tolist())
    return out


def run_video(model, video_path: str, fps: float, width: int, classes: list[int], iou_thr: float, device) -> dict:
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace, yaml_load
    from ultralytics.utils.checks import check_yaml
    from src.preprocessing.frame_extractor import resize_width
    from src.preprocessing.frame_sampler import sample_on_grid
    from src.preprocessing.video_reader import iter_frames
    cfg = IterableSimpleNamespace(**yaml_load(check_yaml("bytetrack.yaml")))
    trk = {"A": BYTETracker(cfg, frame_rate=30), "B": BYTETracker(cfg, frame_rate=30)}
    raw, out = [], {"A": [], "B": []}
    tm = Counter()
    n_frames = 0
    subset_mismatch = 0
    for step, t, _src, frame in sample_on_grid(iter_frames(video_path), fps, 0.0):
        frame = resize_width(frame, width)
        h, w = frame.shape[:2]
        scale = np.array([w, h, w, h], np.float32)
        res_t = {}
        for cf in ((0.10, 0.25) if step % 2 == 0 else (0.25, 0.10)):     # alternate the order: no systematic cache advantage
            ts = time.perf_counter()
            res_t[cf] = model.predict(frame, conf=cf, iou=iou_thr, classes=classes, device=device, imgsz=width, verbose=False)[0]
            if step >= 5:                                                  # warm-up frames are not timed
                tm[f"yolo_conf{int(round(cf * 100)):03d}_s"] += time.perf_counter() - ts
        r01, r25 = res_t[0.10], res_t[0.25]
        n_frames += 1
        tm["timed_frames"] += step >= 5
        b01 = r01.boxes.cpu().numpy()
        conf = b01.conf
        for i in range(len(conf)):
            raw.append([step, float(b01.cls[i]), float(conf[i]), *(b01.xyxy[i] / scale)])
        keep = conf >= 0.25
        a_xyxy = np.sort(np.round(b01.xyxy[keep], 2), axis=0)
        r_xyxy = np.sort(np.round(r25.boxes.cpu().numpy().xyxy, 2), axis=0)
        if a_xyxy.shape != r_xyxy.shape or not np.allclose(a_xyxy, r_xyxy, atol=0.05):
            subset_mismatch += 1
        for name, mask in (("A", keep), ("B", np.ones(len(conf), bool))):
            det = b01[mask]
            t3 = time.perf_counter()
            if len(det) == 0:                     # ultralytics skips the tracker update on an empty frame
                tm[f"track_{name}_s"] += time.perf_counter() - t3
                continue
            tracks = trk[name].update(det, frame)
            tm[f"track_{name}_s"] += time.perf_counter() - t3
            if len(tracks) == 0:                  # ultralytics keeps the untracked detections (id -1) in that case
                for i in range(len(det)):
                    out[name].append([step, -1, float(det.cls[i]), float(det.conf[i]), *(det.xyxy[i] / scale)])
            else:
                for row in tracks:
                    out[name].append([step, int(row[4]), float(row[6]), float(row[5]), *(np.asarray(row[:4]) / scale)])
    return {"raw": np.array(raw, np.float32).reshape(-1, 7), "A": np.array(out["A"], np.float32).reshape(-1, 8),
            "B": np.array(out["B"], np.float32).reshape(-1, 8), "frames": n_frames, "time": dict(tm),
            "subset_mismatch_frames": subset_mismatch}


def by_step(rows: np.ndarray, col_box: int) -> dict:
    d = defaultdict(list)
    for r in rows:
        d[int(r[0])].append(r)
    return d


def analyse(vid: str, res: dict, cache_tracks: np.ndarray, n_steps: int) -> dict:
    raw, A, B = res["raw"], res["A"], res["B"]
    rs = by_step(raw, 3)
    # --- A reproduces the cache?
    cs, As = by_step(cache_tracks, 4), by_step(A, 4)
    matched = idmap = 0
    pair = Counter()
    for s, rows in cs.items():
        for r in rows:
            best, bid = 0.0, None
            for a in As.get(s, []):
                o = iou(r[4:8], a[4:8])
                if o > best:
                    best, bid = o, int(a[1])
            if best >= 0.9:
                matched += 1
                pair[(int(r[1]), bid)] += 1
    best_for = {}
    for (c, a), n in pair.items():
        if n > best_for.get(c, (None, 0))[1]:
            best_for[c] = (a, n)
    idmap = sum(n for c, (a, n) in best_for.items())
    rep = {"cache_rows": int(len(cache_tracks)), "A_rows": int(len(A)), "cache_rows_matched_iou09": matched,
           "cache_rows_with_consistent_id": idmap}
    # --- gap classification on A
    TA, TB = split_tracks(A), split_tracks(B)
    a_out = by_step(A, 4)
    b_pos = {tid: {int(s): d["box"][i] for i, s in enumerate(d["steps"])} for tid, d in TB.items()}
    b_score = {tid: {int(s): d["conf"][i] for i, s in enumerate(d["steps"])} for tid, d in TB.items()}
    corr = {}                                               # A tid -> B tid (max overlapping steps)
    for ta, d in TA.items():
        cnt = Counter()
        for i, s in enumerate(d["steps"]):
            for tb, pos in b_pos.items():
                bb = pos.get(int(s))
                if bb is not None and iou(d["box"][i], bb) >= 0.5:
                    cnt[tb] += 1
        if cnt:
            corr[ta] = cnt.most_common(1)[0][0]
    cats = Counter()
    gaps = gap_steps = recovered = 0
    gap_any_low = 0
    for ta, d in TA.items():
        st, bx = d["steps"], d["box"]
        for i in range(1, len(st)):
            gl = int(st[i] - st[i - 1] - 1)
            if gl <= 0:
                continue
            gaps += 1
            any_low = False
            for k in range(1, gl + 1):
                s = int(st[i - 1]) + k
                w = k / (gl + 1)
                ref = (1 - w) * bx[i - 1] + w * bx[i]
                gap_steps += 1
                hi = [(iou(ref, r[3:7]), r) for r in rs.get(s, []) if r[2] >= 0.25]
                lo = [(iou(ref, r[3:7]), r) for r in rs.get(s, []) if r[2] < 0.25]
                bh = max(hi, key=lambda x: x[0], default=(0.0, None))
                bl = max(lo, key=lambda x: x[0], default=(0.0, None))
                if bh[0] >= 0.5:
                    other = any(int(a[1]) != ta and int(a[1]) >= 0 and iou(a[4:8], bh[1][3:7]) >= 0.9 for a in a_out.get(s, []))
                    cats["association_failure:" + ("assigned_to_other_track" if other else "unassigned")] += 1
                elif bl[0] >= 0.5:
                    cats["low_score_detection"] += 1
                    any_low = True
                elif max(bh[0], bl[0]) >= 0.3:
                    cats["poorly_localised"] += 1
                else:
                    cats["detector_miss"] += 1
                tb = corr.get(ta)
                if tb is not None and b_pos[tb].get(s) is not None and iou(b_pos[tb][s], ref) >= 0.5:
                    recovered += 1
            gap_any_low += any_low
    # --- low-score associations in B
    a_last = {tid: int(d["steps"][-1]) for tid, d in TA.items()}
    inv = defaultdict(list)
    for ta, tb in corr.items():
        inv[tb].append(ta)
    low = Counter()
    for tb, sc in b_score.items():
        for s, v in sc.items():
            if v >= 0.25:
                continue
            tas = inv.get(tb, [])
            if not tas:
                low["no_A_counterpart"] += 1
                continue
            present = any(s in set(TA[ta]["steps"].tolist()) for ta in tas)
            if present:
                low["A_has_object_at_step"] += 1
            elif any(TA[ta]["steps"][0] < s < a_last[ta] for ta in tas):
                low["fills_A_gap"] += 1
            elif any(s > a_last[ta] for ta in tas):
                low["extends_after_A_end"] += 1
            else:
                low["before_A_start"] += 1
    b_only_tracks = [tb for tb in TB if tb not in inv]

    def stats(T):
        n = len(T)
        g = sum(int(np.sum(np.diff(d["steps"]) > 1)) for d in T.values())
        return {"tracks": n, "gaps": g, "short_lt_1s": sum(len(d["steps"]) < 10 for d in T.values()),
                "track_steps": int(sum(len(d["steps"]) for d in T.values()))}
    conf = raw[:, 2] if len(raw) else np.zeros(0)
    a_by = by_step(A, 4)
    low_raw = [r for r in raw if r[2] < 0.25]
    low_overlap_tracked = sum(any(iou(r[3:7], a[4:8]) >= 0.5 for a in a_by.get(int(r[0]), [])) for r in low_raw)
    return {"vid": vid, "minutes": n_steps / 600.0, "frames": res["frames"], "reproduction": rep,
            "subset_mismatch_frames": res["subset_mismatch_frames"],
            "A": stats(TA), "B": stats(TB), "gaps": gaps, "gap_steps": gap_steps, "gap_cats": dict(cats),
            "gaps_with_low_score_step": gap_any_low, "gap_steps_recovered_by_B": recovered,
            "B_low_score_associations": dict(low), "B_only_tracks": len(b_only_tracks),
            "B_only_track_steps": int(sum(len(TB[t]["steps"]) for t in b_only_tracks)),
            "raw_dets": int(len(raw)), "raw_dets_ge_025": int((conf >= 0.25).sum()), "raw_dets_010_025": int((conf < 0.25).sum()),
            "low_raw_overlapping_A_track": int(low_overlap_tracked), "time": res["time"]}


def aggregate(rows: list[dict], strata: dict) -> dict:
    def block(rr):
        if not rr:
            return {"videos": 0}
        mins = np.array([r["minutes"] for r in rr])
        gs = np.array([r["gap_steps"] for r in rr], float)
        out = {"videos": len(rr), "minutes": float(mins.sum()), "A_gaps": int(sum(r["gaps"] for r in rr)), "A_gap_steps": int(gs.sum())}
        out["gap_step_source_share"] = {c: boot_ratio([r["gap_cats"].get(c, 0) for r in rr], gs) for c in CATS}
        out["association_failure_share"] = boot_ratio([r["gap_cats"].get(CATS[0], 0) + r["gap_cats"].get(CATS[1], 0) for r in rr], gs)
        out["gaps_with_a_low_score_step_share"] = boot_ratio([r["gaps_with_low_score_step"] for r in rr], [r["gaps"] for r in rr])
        out["A_gap_steps_recovered_by_B"] = boot_ratio([r["gap_steps_recovered_by_B"] for r in rr], gs)
        for k in ("A", "B"):
            out[k] = {"tracks_per_min": boot_ratio([r[k]["tracks"] for r in rr], mins),
                      "within_track_gaps_per_track": boot_ratio([r[k]["gaps"] for r in rr], [r[k]["tracks"] for r in rr]),
                      "within_track_gaps_per_min": boot_ratio([r[k]["gaps"] for r in rr], mins),
                      "short_lt_1s_share": boot_ratio([r[k]["short_lt_1s"] for r in rr], [r[k]["tracks"] for r in rr]),
                      "track_steps_per_min": boot_ratio([r[k]["track_steps"] for r in rr], mins)}
        lows = ("fills_A_gap", "extends_after_A_end", "A_has_object_at_step", "no_A_counterpart", "before_A_start")
        tot = np.array([sum(r["B_low_score_associations"].values()) for r in rr], float)
        out["B_low_score_associations_per_min"] = boot_ratio(tot, mins)
        out["B_low_score_association_kind_share"] = {k: boot_ratio([r["B_low_score_associations"].get(k, 0) for r in rr], tot) for k in lows}
        out["B_only_tracks_per_min"] = boot_ratio([r["B_only_tracks"] for r in rr], mins)
        out["raw_low_score_dets_per_frame"] = boot_ratio([r["raw_dets_010_025"] for r in rr], [r["frames"] for r in rr])
        out["raw_ge025_dets_per_frame"] = boot_ratio([r["raw_dets_ge_025"] for r in rr], [r["frames"] for r in rr])
        out["low_score_dets_overlapping_an_A_track_share"] = boot_ratio([r["low_raw_overlapping_A_track"] for r in rr],
                                                                        [r["raw_dets_010_025"] for r in rr])
        return out
    vid_stratum = {v: s for s, vs in strata.items() for v in vs}
    res = {"all": block(rows)}
    for s in strata:
        res[s] = block([r for r in rows if vid_stratum[r["vid"]] == s])
    fr = sum(r["frames"] for r in rows)
    T = Counter()
    for r in rows:
        T.update(r["time"])
    tf = T.pop("timed_frames", fr)
    res["compute_ms_per_frame"] = {k.replace("_s", "_ms"): 1000 * v / (tf if k.startswith("yolo") else fr) for k, v in T.items()}
    res["compute_ms_per_frame"]["timed_yolo_frames"] = int(tf)
    res["compute_ms_per_frame"]["note"] = "same process, same GPU, both YOLO passes on every frame; tracker time on CPU"
    rp = [r["reproduction"] for r in rows]
    res["A_reproduces_cache"] = {"cache_rows": sum(x["cache_rows"] for x in rp), "A_rows": sum(x["A_rows"] for x in rp),
                                 "matched_iou_ge_0.9": boot_ratio([x["cache_rows_matched_iou09"] for x in rp], [x["cache_rows"] for x in rp]),
                                 "matched_with_consistent_id": boot_ratio([x["cache_rows_with_consistent_id"] for x in rp], [x["cache_rows"] for x in rp]),
                                 "row_count_ratio_A_over_cache": sum(x["A_rows"] for x in rp) / max(sum(x["cache_rows"] for x in rp), 1)}
    res["conf010_filtered_equals_conf025_frames_mismatch"] = {"frames": fr, "mismatch": sum(r["subset_mismatch_frames"] for r in rows)}
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--per-stratum", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    from safedrive_v4.evaluation import regression_benchmark as RB
    from src.data.dataset_loader import load_dataset
    from src.detection.detector import load_yolo
    from src.preprocessing.feature_cache import cache_path, load_features
    from src.utils.config import load_config, resolve
    t0 = time.perf_counter()
    sp = json.loads((ROOT / "data/processed/splits_full.json").read_text(encoding="utf-8"))
    held = set(sp["test"]) | set(sp.get("test_ext", []))
    RB._install_heldout_audit(held)
    out = ROOT / OUT_DIR / f"{a.tag}.json"
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    raw_dir = ROOT / RAW_DIR / a.tag
    if raw_dir.exists() and any(raw_dir.iterdir()):
        raise SystemExit(f"{raw_dir} is not empty: never overwritten")
    raw_dir.mkdir(parents=True, exist_ok=True)
    c = load_config()
    fdir = resolve(c["paths"]["features_dir"])
    dev = sorted(v for v in sp["train"] + sp["val"] + sp.get("dev_new", []) if cache_path(fdir, v).exists())
    keep = set(dev)
    recs = {r.video_id: r for r in load_dataset(resolve(c["paths"]["annotations"]), resolve(c["paths"]["raw_dir"]))
            if r.video_id in keep}
    strata = select(dev, recs, fdir, a.per_stratum)
    vids = [v for s in strata.values() for v in s]
    assert not (set(vids) & held)
    if a.limit:
        vids = vids[: a.limit]
        strata = {s: [v for v in vs if v in vids] for s, vs in strata.items()}
    det, pre = c["detection"], c["preprocessing"]
    weights = resolve(det["weights"])
    model = load_yolo(str(weights) if weights.exists() else Path(det["weights"]).name)
    device = 0 if __import__("torch").cuda.is_available() else "cpu"
    rows = []
    for i, v in enumerate(vids):
        rec = recs[v]
        assert rec.path is not None and Path(rec.path).exists(), v
        res = run_video(model, str(rec.path), float(pre["target_fps"]), int(pre["detect_width"]), list(det["classes"]),
                        float(det["iou"]), device)
        f = load_features(cache_path(fdir, v))
        np.savez_compressed(raw_dir / f"{v}.npz", raw_detections_conf010=res["raw"], tracks_A_conf025=res["A"],
                            tracks_B_conf010=res["B"],
                            columns=np.array(["raw: step, cls, conf, x1, y1, x2, y2 (normalised); tracks: step, id, cls, conf, x1, y1, x2, y2"]))
        rows.append(analyse(v, res, f.tracks, len(f.times)))
        print(f"{i + 1}/{len(vids)} {v} {time.perf_counter() - t0:.0f}s", flush=True)
    agg = aggregate(rows, strata)
    import ultralytics
    files = ("safedrive_v4/evaluation/p6_detector_tracker_diag.py", "safedrive_v4/evaluation/tracker_audit_m3.py",
             "src/preprocessing/video_reader.py", "src/preprocessing/frame_sampler.py", "src/preprocessing/frame_extractor.py",
             "src/tracking/tracker.py", "src/features/extractor.py", "configs/default.yaml", "data/processed/splits_full.json")
    resj = {"tag": a.tag, "created": datetime.now().isoformat(timespec="seconds"),
            "scope": "DIAGNOSTIC ONLY on a stratified dev sample; default detector / tracker, v3 caches and features unchanged; "
                     "nothing trained or tuned; not a deployment configuration search",
            "definitions": __doc__, "strata": strata, **agg, "per_video": rows,
            "raw_outputs_dir": str(raw_dir.relative_to(ROOT)).replace("\\", "/"),
            "provenance": {"code_sha256": {p: RB._sha_file(ROOT / p) for p in files}, "videos_digest": RB._sha(vids),
                           "weights_sha256": RB._sha_file(weights) if weights.exists() else None,
                           "ultralytics": ultralytics.__version__, "device": str(device), "python": sys.version.split()[0]},
            "heldout_files_opened": len(RB._heldout_opened)}
    resj["seconds"] = round(time.perf_counter() - t0, 1)
    out.write_text(json.dumps(resj, indent=1, default=float), encoding="utf-8")
    print(json.dumps({"out": str(out), "videos": len(vids), "heldout_files_opened": resj["heldout_files_opened"],
                      "seconds": resj["seconds"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
