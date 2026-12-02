"""E9 resource pilot: 1 evaluation fold x 1 seed x 6 strategies x budgets 100 -> 200 -> 400 (track S).
Measures time (features, uncertainty, selection, decode), peak RSS, CPU, candidate validity, exhaustion and constraint audits.
It computes NO performance metric (no mAP, no positives-found per strategy) and must not be used to judge any method.
Usage: python -m safedrive_v4.n3_07a.pilot [--fold 1] [--decode-videos 25]
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import psutil  # noqa: E402


class Peak:
    def __init__(self):
        self.p = psutil.Process()
        self.peak = 0
        self._stop = False
        self.t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop:
            self.peak = max(self.peak, self.p.memory_info().rss)
            time.sleep(0.2)

    def __enter__(self):
        self.t.start()
        return self

    def __exit__(self, *a):
        self._stop = True
        self.t.join()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--decode-videos", type=int, default=25)
    a = ap.parse_args()
    from safedrive_v4.config import resolve
    from safedrive_v4.n3_07a import features as F
    from safedrive_v4.n3_07a import loop
    from safedrive_v4.n3_07a.data import FrameStudy
    proc = psutil.Process()
    cpu0, wall0 = proc.cpu_times(), time.perf_counter()
    rep = {"note": "resource pilot only; no performance metric computed; not evidence for any method",
           "fold": a.fold, "seed": a.seed, "budgets": [100, 200, 400], "track": "S", "primary_u_placeholder": "U-H (stage 0 not run)"}
    with Peak() as pk:
        t0 = time.perf_counter()
        st = FrameStudy()
        rep["time_study_init_s"] = time.perf_counter() - t0
        # candidate validity (both tracks, label status counts are pool-level descriptive numbers)
        t0 = time.perf_counter()
        allfr = st.frames(st.pool_videos(a.fold))
        stt = st.status_table(allfr)
        rep["candidate_grid"] = {"pool_videos": len(st.pool_videos(a.fold)), "keyframes_2hz": int(len(allfr)),
                                 "status_counts": {k: int(v) for k, v in stt.value_counts().items()},
                                 "eligible_track_S_share": float(stt.isin(["interval_positive", "clip_weak_negative"]).mean()),
                                 "eligible_track_R_share": float((stt != "ineligible_no_window").mean()),
                                 "time_s": time.perf_counter() - t0}
        prep = loop.prepare(st, a.fold, "S", require_blur=False)
        rep["prepare"] = {"candidates": int(len(prep["cand"])), "prev_frames": int(len(prep["Xp"])), "feature_dim": int(prep["Xc"].shape[1]),
                          "timing_s": prep["timing_s"], "blur_in_R": prep["blur_in_R"],
                          "features_rows_per_s": float((len(prep["Xc"]) + len(prep["Xp"])) / prep["timing_s"]["features"])}
        # decoded proxies on a subset of pool videos (timing + extrapolation)
        vids = sorted(set(prep["cand"].video_id))[: a.decode_videos]
        t0 = time.perf_counter()
        n = 0
        for v in vids:
            fr = prep["cand"][prep["cand"].video_id == v]
            n += len(F.decode_proxies(st.recs[v].path, fr.frame_index.tolist()))
        dt = time.perf_counter() - t0
        nv_all = len(set(prep["cand"].video_id))
        rep["decode"] = {"videos": len(vids), "frames": n, "seconds": dt, "s_per_video": dt / len(vids),
                         "extrapolated_pool_minutes": dt / len(vids) * nv_all / 60,
                         "extrapolated_all_dev_minutes": dt / len(vids) * len(st.dev) / 60}
        # eval-window features (timing only; nothing is predicted on them)
        t0 = time.perf_counter()
        ev = st.eval_windows(a.fold)
        from src.features.window_features import build_matrix
        Xe, _ = build_matrix(ev, {v: st.feats(v) for v in {s.video_id for s in ev}}, 1.0, F.V3_GROUPS)
        rep["eval_windows"] = {"n": len(ev), "time_s": time.perf_counter() - t0}
        del Xe
        t0 = time.perf_counter()
        res = loop.run_unit(st, a.fold, a.seed, prep, budgets=(100, 200, 400), evaluate=False)
        rep["unit_time_s"] = time.perf_counter() - t0
    rep["peak_rss_gb"] = pk.peak / 1e9
    cpu1 = proc.cpu_times()
    rep["cpu_seconds"] = (cpu1.user - cpu0.user) + (cpu1.system - cpu0.system)
    rep["wall_seconds"] = time.perf_counter() - wall0
    rep["mean_cpu_cores_busy"] = rep["cpu_seconds"] / rep["wall_seconds"]
    rep["logical_cpus"] = psutil.cpu_count()
    strat = {}
    for s, r in res["strategies"].items():
        strat[s] = {"audit": r["audit"], "final_n": r["final_n"],
                    "rounds": [{k: x[k] for k in ("round", "requested", "selected", "shortfall", "exhausted", "feasible_at_start", "cold_start",
                                                  "max_per_video_in_batch", "videos", "degenerate_model", "bootstrap_redraws",
                                                  "revealed_unknown", "time_train_s", "time_uncertainty_s", "time_select_s")} for x in r["rounds"]],
                    "reveal_rounds": [e["round"] for e in r["reveal_log"]]}
    rep["strategies"] = strat
    rep["seed_set_size"] = len(res["seed_set"])
    rep["same_seed_set_for_all_strategies"] = True
    rep["same_pool_for_all_strategies"] = True
    # extrapolation to the main experiment (linear in rounds; greedy selection ~ linear in batch size)
    per_round = {s: np.mean([x["time_train_s"] + x["time_uncertainty_s"] for x in v["rounds"]]) for s, v in strat.items()}
    sel_per_pick = {s: np.sum([x["time_select_s"] for x in v["rounds"]]) / max(1, sum(x["selected"] for x in v["rounds"])) for s, v in strat.items()}
    picks_main = 3200 - 100
    unit_est = sum(5 * per_round[s] + picks_main * sel_per_pick[s] for s in strat) + sum(prep["timing_s"].values())
    rep["extrapolation"] = {"unit_seconds_6_strategies_to_3200": float(unit_est), "units_main": 40,
                            "main_hours": float(unit_est * 40 / 3600),
                            "note": "prepare() is per fold (4x) but counted per unit here: conservative"}
    out = resolve("experiments/v4/n3_07a_pilot_report.json")
    out.write_text(json.dumps(rep, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("time_study_init_s", "candidate_grid", "prepare", "decode", "eval_windows", "unit_time_s",
                                          "peak_rss_gb", "cpu_seconds", "wall_seconds", "mean_cpu_cores_busy", "extrapolation")}, indent=1, default=float))
    for s, v in strat.items():
        print(s, v["audit"], [(x["selected"], x["exhausted"], x["cold_start"], round(x["time_select_s"], 2)) for x in v["rounds"]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
