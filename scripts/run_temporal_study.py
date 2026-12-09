"""SafeDrive V4 next-generation temporal risk study (dev only, 5 video folds identical to the V3 study).

  python -m scripts.run_temporal_study [--only ARM ...]

Arms (each yields OOF per-video score streams, cached under experiments/v4/temporal/streams/):
  v3                      frozen V3 recipe (LightGBM, motion+diff+rel_none, W=1 s) - baseline
  lgbm_ms                 LightGBM, multi-scale windows (1 s + 3 s) + ego-compensated relations + camera motion
  lgbm_ms_mine_unc        + 4000 extra negatives chosen by uncertainty x hardness with a diversity cap (N3-07A idea)
  lgbm_ms_mine_rand       + 4000 random extra negatives (same budget, same cap)
  gru / tcn / tcn_gru     causal sequence models, multi-horizon heads 1/2/3/5 s, BCE
  <best seq>_eal          exp-anticipation loss;  <best seq>_ohem  hard-negative mining;  <best seq>_nogap / _nocomp  ablations
  *_y11m                  V3 and the best new arm on yolo11m features
Held-out is never loaded (split file patched); src/ is not modified. Labels are the Nexar dataset annotations (video label and
time of event), not simulated labels.
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from compare_y11m_v3 import GROUPS as V3_GROUPS, LABELS as V3_LABELS, W as V3_W, make_study  # noqa: E402
from safedrive_v4.temporal import evaluate as E  # noqa: E402
from safedrive_v4.temporal import lgbm_train, seq_train  # noqa: E402
from safedrive_v4.temporal.labels import HORIZONS, audit  # noqa: E402

OUT = ROOT / "experiments/v4/temporal"
SD = OUT / "streams"
FEAT = {"y8n": "data/processed/features", "y11m": "data/processed/features_y11m"}


def load_or(name, fn):
    p = SD / f"{name}.pkl"
    if p.exists():
        return pickle.loads(p.read_bytes())
    t0 = time.perf_counter()
    obj = fn()
    obj["seconds"] = time.perf_counter() - t0
    p.write_bytes(pickle.dumps(obj))
    print(f"[{name}] done in {obj['seconds'] / 60:.1f} min", flush=True)
    return obj


def run_v3(st):
    r = st.run(V3_GROUPS, V3_W, V3_LABELS)
    return {"streams": {2.0: r["streams"]}, "info": {"native_oof_mAP": r["oof_mAP"]}}


def run_lgbm(st, mining=None):
    cfgw = st.cfg_for(V3_LABELS)
    streams, info = {}, []
    for k in range(5):
        tr = [st.recs[v] for v in st.dev if st.fold[v] != k]
        te = [v for v in st.dev if st.fold[v] == k]
        s, i = lgbm_train.fit_predict(tr, te, st.feats, cfgw, k, mining=mining)
        streams.update(s)
        info.append(i)
        print(f"   lgbm fold {k} ({mining}) {i}", flush=True)
    return {"streams": {2.0: streams}, "info": info}


def run_seq(st, **cfg):
    streams = {h: {} for h in HORIZONS}
    info = []
    for k in range(5):
        tr = [v for v in st.dev if st.fold[v] != k]
        te = [v for v in st.dev if st.fold[v] == k]
        s, i = seq_train.fit_predict(tr, te, st.feats, st.recs, {**cfg, "seed": k})
        for h in HORIZONS:
            streams[h].update(s[h])
        info.append(i)
    return {"streams": streams, "info": info}


def summarize(name, obj, st, horizon):
    streams = obj["streams"][horizon]
    tab = E.video_table(streams, st.recs, IDS)
    m = E.at_budgets(tab)
    wins = [s for k in range(5) for s in st.oof_ev[k]]
    row = dict(arm=name, head_s=horizon, S=round(m["S"], 4),
               **{f"recall@{b}": round(m[b]["recall"], 3) for b in E.BUDGETS},
               **{f"edr@{x:g}s@10": round(m[10][f"edr@{x:g}s"], 3) for x in E.LEADS},
               median_lead_s_at10=round(m[10]["median_lead_s"], 2), fa_at10=round(m[10]["fa_per_hour"], 2),
               window_mAP=round(E.window_map(streams, wins, st.cfg["windows"]["eval_horizons_s"]), 4),
               ece_platt=round(E.crossfit_ece(streams, st.oof_ev), 4), train_min=round(obj.get("seconds", 0) / 60, 1))
    return row, tab


def main():
    if sys.platform == "win32":                                   # keep the laptop awake during the long run
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-y11m", action="store_true")
    a = ap.parse_args()
    SD.mkdir(parents=True, exist_ok=True)
    global IDS
    st = make_study(FEAT["y8n"])
    assert not st.test and not st.test_ext
    IDS = list(st.dev)
    fold_of = np.array([st.fold[v] for v in IDS])
    report = {"dev_videos": len(IDS), "label_audit": audit({v: st.recs[v] for v in IDS}, st.feats), "arms": [], "notes": []}
    print("label audit:", {k: v["n"] for k, v in report["label_audit"].items()}, flush=True)

    arms = {"v3": lambda: run_v3(st), "lgbm_ms": lambda: run_lgbm(st)}
    for kind in ("gru", "tcn", "tcn_gru"):
        arms[kind] = (lambda kind=kind: run_seq(st, kind=kind))
    objs = {n: load_or(n, f) for n, f in arms.items()}
    rows, tabs = [], {}
    for n, o in objs.items():
        for h in (sorted(o["streams"]) if len(o["streams"]) > 1 else [2.0]):
            r, t = summarize(n, o, st, h)
            rows.append(r)
            tabs[f"{n}@{h:g}"] = t
            print(json.dumps(r), flush=True)
    # best sequence model by S at the pre-declared head (2 s), then loss / mining / channel ablations on it
    best_seq = max(("gru", "tcn", "tcn_gru"), key=lambda n: next(r["S"] for r in rows if r["arm"] == n and r["head_s"] == 2.0))
    report["notes"].append(f"best sequence model at the pre-declared 2 s head: {best_seq}")
    extra = {f"{best_seq}_eal": dict(kind=best_seq, loss="exp_anticipation"), f"{best_seq}_ohem": dict(kind=best_seq, ohem=True),
             f"{best_seq}_nogap": dict(kind=best_seq, use_gaps=False), f"{best_seq}_nocomp": dict(kind=best_seq, use_comp=False)}
    for n, cfg in extra.items():
        o = load_or(n, lambda cfg=cfg: run_seq(st, **cfg))
        for h in HORIZONS:
            r, t = summarize(n, o, st, h)
            rows.append(r)
            tabs[f"{n}@{h:g}"] = t
            print(json.dumps(r), flush=True)
    for mining in ("uncertain", "random"):
        n = f"lgbm_ms_mine_{mining[:4]}"
        o = load_or(n, lambda mining=mining: run_lgbm(st, mining))
        r, t = summarize(n, o, st, 2.0)
        rows.append(r)
        tabs[f"{n}@2"] = t
        print(json.dumps(r), flush=True)

    base = tabs["v3@2"]
    report["arms"] = rows
    report["paired_vs_v3"] = {k: E.paired(t, base) for k, t in tabs.items() if k != "v3@2"}
    mixed, choice = E.nested_select(tabs, fold_of)
    report["nested_selection"] = {"choices": choice, "metrics": E.at_budgets(mixed), "paired_vs_v3": E.paired(mixed, base)}
    print("nested:", json.dumps(report["nested_selection"], default=float), flush=True)

    if not a.skip_y11m:
        st2 = make_study(FEAT["y11m"])
        assert not st2.test and not st2.test_ext and list(st2.dev) == IDS
        best_new = max((r for r in rows if r["arm"] != "v3"), key=lambda r: r["S"])
        report["notes"].append(f"best new arm on yolov8n (descriptive, all dev): {best_new['arm']} head {best_new['head_s']}")
        o = load_or("v3_y11m", lambda: run_v3(st2))
        r, t = summarize("v3_y11m", o, st2, 2.0)
        rows.append(r), print(json.dumps(r), flush=True)
        tabs["v3_y11m@2"] = t
        arm = best_new["arm"]
        if arm.startswith("lgbm"):
            mining = {"lgbm_ms": None, "lgbm_ms_mine_unce": "uncertain", "lgbm_ms_mine_rand": "random"}[arm]
            o = load_or(arm + "_y11m", lambda: run_lgbm(st2, mining))
        else:
            cfg = {**extra.get(arm, {"kind": arm})}
            o = load_or(arm + "_y11m", lambda: run_seq(st2, **cfg))
        r, t = summarize(arm + "_y11m", o, st2, best_new["head_s"])
        rows.append(r), print(json.dumps(r), flush=True)
        tabs[f"{arm}_y11m@{best_new['head_s']:g}"] = t
        report["paired_vs_v3"]["v3_y11m@2"] = E.paired(tabs["v3_y11m@2"], base)
        report["paired_vs_v3"][f"{arm}_y11m"] = E.paired(t, base)
    (OUT / "results.json").write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")
    print("written", OUT / "results.json")


if __name__ == "__main__":
    main()
