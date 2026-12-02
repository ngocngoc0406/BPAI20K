"""Round 2 Appendix A (before the lock): non-degeneracy test of every selection rule on SYNTHETIC data with known answers.

    python -m safedrive_v4.evaluation.round2_appendixA

No real video, cache or label is read. Synthetic tracks are fed to the UNCHANGED builder through the same compute_video and
the same selection functions as the real run. Expected outcomes were written in the pre-registration (Appendix A) before
this script was run.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from safedrive_v4.evaluation import round2_core as R  # noqa: E402
from safedrive_v4.evaluation import round2_select as S  # noqa: E402

OUT = ROOT / "experiments/v4/ai_core_benchmark/round2_appendixA.json"
DUR, NV = 30.0, 40


def feat_of(vid: str, rows: list) -> object:
    from src.features.motion_features import MOTION_FEATURES
    from src.preprocessing.feature_cache import VideoFeatures
    n = int(DUR * 10) + 1
    tr = np.array(rows, np.float32).reshape(-1, 8)
    return VideoFeatures(vid, np.arange(n) / 10.0, np.zeros((n, 0), np.float16), np.zeros((n, len(MOTION_FEATURES)), np.float32),
                         tr, {"target_fps": 10.0, "motion_features": list(MOTION_FEATURES)}, None, None)


def box(cx, y2, s, aspect=0.8):
    return [cx - s / 2, y2 - s * aspect, cx + s / 2, y2]


def scen_B(kind: str, seed: int) -> list:
    rng = np.random.default_rng(seed)
    n = int(DUR * 10) + 1
    rows = []
    ls = np.log(0.10)
    for s in range(n):
        t = s / 10.0
        if kind == "S1":                              # g oscillating slightly around the threshold, noisy boxes
            ph = int(t // 3) % 2
            g = (0.17 + 0.05 * np.sin(2 * np.pi * t / 0.8)) * (1 if ph == 0 else -1)
            noise = 0.024
        else:                                         # S2: fast step changes, (almost) no noise
            ph = int(t // 1) % 4
            g = {0: 0.5, 1: 0.0, 2: -0.5, 3: 0.0}[ph]
            noise = 0.0005
        ls += g * 0.1
        sz = np.exp(ls + rng.normal(0, noise))
        cx = 0.5 + rng.normal(0, 0.008 * sz)
        rows.append([s, 1, 2, 0.9, *box(cx, 0.75, sz)])
        szs = 0.08 * np.exp(rng.normal(0, noise))
        rows.append([s, 2, 2, 0.9, *box(0.78 + rng.normal(0, 0.008 * szs), 0.62, szs)])
    return rows


def scen_A(kind: str, seed: int) -> list:
    """Cut-in vehicles crossing the right adjacent region inward (S3: short gaps, same id returns; S4: permanent losses)."""
    rng = np.random.default_rng(seed)
    rows = []
    tid = 10
    # run 3 (run 1: no injection-eligible run; run 2: lateral speed 0.075 < the 0.08 cut-in threshold, almost no relation):
    # 22-step crossings at -0.10 / s; only half of the vehicles get gaps (S3) / are lost (S4) so that runs >= 15 steps exist;
    # the second vehicle shares the region so that T3 (nearby real object) injections exist too
    for start in np.arange(0, DUR - 3.0, 3.0):
        s0 = int(start * 10)
        steps = list(range(s0, s0 + 22))
        drop = set()
        if kind == "S3" and rng.random() < 0.5:
            g0 = s0 + int(rng.integers(8, 14))
            drop = set(range(g0, g0 + int(rng.integers(1, 3))))
        if kind == "S4" and rng.random() < 0.5:
            cut = s0 + int(rng.integers(10, 16))
            drop = set(range(cut, s0 + 22))
        for k, s in enumerate(steps):
            if s in drop:
                continue
            cx = 0.875 - 0.10 * (k / 10.0) + rng.normal(0, 0.0007)
            rows.append([s, tid, 2, 0.9, *box(cx, 0.62, 0.08 * np.exp(rng.normal(0, 0.012)))])
            rows.append([s, tid + 500, 2, 0.9, *box(cx + 0.07, 0.60, 0.07 * np.exp(rng.normal(0, 0.012)))])
        tid += 1
    return rows


def scen_F(seed: int) -> list:
    """Two corridor vehicles whose bottom edges alternate within < 0.02: frequent lead changes (S5)."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(int(DUR * 10) + 1):
        t = s / 10.0
        rows.append([s, 1, 2, 0.9, *box(0.47 + rng.normal(0, 0.0005), 0.80 + 0.006 * np.sin(2 * np.pi * t / 0.7) + rng.normal(0, 0.003), 0.10)])
        rows.append([s, 2, 2, 0.9, *box(0.55 + rng.normal(0, 0.0005), 0.80 + rng.normal(0, 0.003), 0.10)])
    return rows


def run(kind: str) -> list:
    from safedrive_v4.config import load_config
    cfg = load_config()
    V = []
    for i in range(NV):
        rows = scen_B(kind, i) if kind in ("S1", "S2") else scen_A(kind, i) if kind in ("S3", "S4") else scen_F(i)
        f = feat_of(f"syn{kind}{i}", rows)
        V.append(S.compute_video(f, 0, None, cfg, inject=kind in ("S3", "S4"), bf=kind in ("S1", "S2"), f0=kind == "S5"))
    return V


def main() -> int:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists: never overwritten")
    folds = [i % 4 for i in range(NV)]
    res = {}
    for kind in ("S1", "S2"):
        V = run(kind)
        r = {}
        for rel in ("APPROACHING", "MOVING_AWAY"):
            sel = S.select_b(V, rel)
            bf = S.select_bf(V, rel, sel["selected_metrics"]["fp"]) if sel["config"] else None
            r[rel] = {"selected": sel["config"], "status": sel["status"], "baseline": sel["baseline"],
                      "selected_metrics": sel.get("selected_metrics"), "BF": bf,
                      "latency_shift_of_each_config": {cb["id"]: S.latency_shift(V, cb["id"], rel) for cb in R.b_configs() if cb["m"] != "B0"}}
        res[kind] = r
    for kind in ("S3", "S4"):
        V = run(kind)
        sel = S.select_a(V, "CUTTING_IN_FRONT_OF")
        res[kind] = {"selected": sel["config"], "status": sel["status"], "baseline": {k: v for k, v in sel["baseline"].items() if k != "inj"},
                     "all": {ca["id"]: {k: v for k, v in S.agg_a(V, ca["id"], "CUTTING_IN_FRONT_OF").items() if k != "inj"}
                             for ca in R.a_configs()}}
    V = run("S5")
    sel = S.select_f(V)
    res["S5"] = {"selected": sel["config"], "status": sel["status"], "baseline": sel["baseline"],
                 "all": {cf["id"]: S.agg_f(V, cf["id"]) for cf in R.f_configs()}, "F0_summary": S.f0_summary(V)}
    res["S6"] = {"different_methods": S.stability("B1_a0.5", ["B3_off0.05_d2", "B4_q1.0", "B2_m3", "B1_a0.5"]),
                 "boundary": S.stability("B1_a0.5", ["B1_a0.3", "B1_a0.7", "B4_q4.0", "B1_a0.5"]),
                 "stable": S.stability("B1_a0.5", ["B1_a0.5", "B1_a0.5", "B2_m3", "B1_a0.5"]),
                 "infeasible_folds": S.stability("A2_N2", [None, None, None, "A2_N2"])}
    ex = {
        "S1_selected_not_B0_for_APPROACHING_and_MOVING_AWAY": all(res["S1"][r]["selected"] not in (None, "B0") for r in ("APPROACHING", "MOVING_AWAY")),
        "S1_BF_fp_le_selected_or_flagged": all((res["S1"][r]["BF"] or {}).get("bf") is not None or (res["S1"][r]["BF"] or {}).get("out_of_grid")
                                              for r in ("APPROACHING", "MOVING_AWAY")),
        "S2_selected_is_B3_or_none": all(res["S2"][r]["selected"] is None or res["S2"][r]["selected"].startswith("B3")
                                         for r in ("APPROACHING", "MOVING_AWAY")),
        "S2_delaying_smoothers_excluded": all(
            not (cid.split("_")[0] in ("B1", "B2", "B4", "B5") and res["S2"][r]["selected"] == cid)
            for r in ("APPROACHING", "MOVING_AWAY") for cid in res["S2"][r]["latency_shift_of_each_config"]),
        "S3_A_selected_not_A0": res["S3"]["selected"] not in (None, "A0"),
        "S4_type3_violators_excluded": res["S4"]["selected"] is None or not any(
            res["S4"]["selected"] == cid and res["S4"]["all"][cid]["type3_share"] > 0.01 for cid in res["S4"]["all"]),
        "S5_F1_selected": res["S5"]["selected"] is not None and res["S5"]["selected"].startswith("F1"),
        "S6_rule_flags_unstable": (res["S6"]["different_methods"]["verdict"].startswith("không") and res["S6"]["boundary"]["verdict"].startswith("không")
                                   and res["S6"]["stable"]["verdict"] == "stable" and res["S6"]["infeasible_folds"]["verdict"].startswith("không")),
        "no_selection_equals_baseline": all(x not in ("B0", "A0", "F0") for x in [res["S1"][r]["selected"] for r in ("APPROACHING", "MOVING_AWAY")]
                                            + [res["S2"][r]["selected"] for r in ("APPROACHING", "MOVING_AWAY")]
                                            + [res["S3"]["selected"], res["S4"]["selected"], res["S5"]["selected"]])}
    out = {"expectations": ex, "all_expectations_met": all(ex.values()), "results": res}
    OUT.write_text(json.dumps(out, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)), encoding="utf-8")
    print(json.dumps({"expectations": ex, "selected": {k: (v.get("selected") if isinstance(v, dict) and "selected" in v else
                                                          {r: v[r]["selected"] for r in v} if k in ("S1", "S2") else None)
                                                      for k, v in res.items()}}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
