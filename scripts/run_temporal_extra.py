"""Follow-up arms for the temporal study (dev only): corrected early-anticipation loss, longer TCN training, and late fusion of
V3 with the new arms; then nested selection over ALL arms of both runs.

  python -m scripts.run_temporal_extra

Fusion: each model's stream is mapped to its empirical CDF over the pooled OOF negative-video scores, and the CDFs are averaged
(no fitted weights, so nothing is tuned on the scored videos beyond the FA-budget threshold rule shared by all arms)."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_temporal_study as R  # noqa: E402
from safedrive_v4.temporal import evaluate as E  # noqa: E402
from safedrive_v4.temporal.labels import HORIZONS  # noqa: E402


def cdf_streams(streams, recs, ids):
    neg = np.sort(np.concatenate([streams[v]["score"] for v in ids if recs[v].label == 0]))
    return {v: {"times": s["times"], "score": np.searchsorted(neg, s["score"], side="right") / len(neg)} for v, s in streams.items()}


def fuse(a, b, recs, ids):
    A, B = cdf_streams(a, recs, ids), cdf_streams(b, recs, ids)
    return {v: {"times": A[v]["times"], "score": (A[v]["score"] + B[v]["score"]) / 2} for v in ids}


def main():
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    st = R.make_study(R.FEAT["y8n"])
    assert not st.test and not st.test_ext
    R.IDS = ids = list(st.dev)
    fold_of = np.array([st.fold[v] for v in ids])
    objs = {p.stem: pickle.loads(p.read_bytes()) for p in sorted(R.SD.glob("*.pkl")) if not p.stem.endswith("_y11m") and p.stem != "tcn_eal"}
    objs["tcn_early"] = R.load_or("tcn_early", lambda: R.run_seq(st, kind="tcn", loss="early_anticipation"))
    objs["tcn_long"] = R.load_or("tcn_long", lambda: R.run_seq(st, kind="tcn", epochs=40, crops_per_video=4, pos_crops=6))
    objs["fuse_v3_tcn"] = {"streams": {2.0: fuse(objs["v3"]["streams"][2.0], objs["tcn"]["streams"][2.0], st.recs, ids)}}
    objs["fuse_v3_lgbmunc"] = {"streams": {2.0: fuse(objs["v3"]["streams"][2.0], objs["lgbm_ms_mine_unce"]["streams"][2.0], st.recs, ids)}}
    rows, tabs = [], {}
    for n, o in objs.items():
        for h in (sorted(o["streams"]) if len(o["streams"]) > 1 else [2.0]):
            r, t = R.summarize(n, o, st, h)
            rows.append(r)
            tabs[f"{n}@{h:g}"] = t
            print(json.dumps(r), flush=True)
    base = tabs["v3@2"]
    out = {"arms": rows, "paired_vs_v3": {k: E.paired(t, base) for k, t in tabs.items() if k != "v3@2"}}
    mixed, choice = E.nested_select(tabs, fold_of)
    out["nested_selection_all_arms"] = {"n_candidates": len(tabs), "choices": choice, "metrics": E.at_budgets(mixed), "paired_vs_v3": E.paired(mixed, base)}
    print("nested:", json.dumps(out["nested_selection_all_arms"], default=float), flush=True)
    (R.OUT / "results_extra.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print("written")


if __name__ == "__main__":
    main()
