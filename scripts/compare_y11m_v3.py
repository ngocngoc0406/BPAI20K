"""Does a bigger detector (yolo11m) improve the V3 recipe? Dev only, 5-fold OOF, same folds and windows for both arms.

  python -m scripts.compare_y11m_v3

Arm A: features from yolov8n (data/processed/features). Arm B: features from yolo11m (data/processed/features_y11m).
Both arms use the V3 recipe: groups motion+diff+rel_none, W=1 s, L7 dense negatives, k=3, alpha=1, LightGBM, Platt-free OOF scores.
Held-out is never loaded: the split file is patched to empty `test` / `test_ext` lists. The frozen V3 code (src/) is not modified.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_ew_study as ew  # noqa: E402
from src.evaluation.metrics import nexar_map  # noqa: E402
from src.utils.config import load_config  # noqa: E402

GROUPS, W, LABELS, K, ALPHA = ["motion", "diff", "rel_none"], 1.0, "L7 dense negatives (40/video)", 3, 1.0
EXP = ROOT / "data/n3_night/exp_y11m"

_orig_load_json = ew.load_json


def _no_heldout(path, *a, **k):
    d = _orig_load_json(path, *a, **k)
    if isinstance(d, dict) and "test" in d:
        d = {**d, "test": [], "test_ext": []}
    return d


def make_study(features_dir):
    cfg = load_config()
    cfg["paths"]["features_dir"] = features_dir
    ew.load_config = lambda *a, **k: cfg
    ew.load_json = _no_heldout
    return ew.Study("full", False)


def main():
    arms = {}
    for name, fdir in (("A_yolov8n", "data/processed/features"), ("B_yolo11m", "data/processed/features_y11m")):
        st = make_study(fdir)
        assert not st.test and not st.test_ext, "held-out must not be loaded"
        print(name, "dev videos:", len(st.dev), flush=True)
        r = st.run(GROUPS, W, LABELS)
        s = st.score(r, W, K, ALPHA)
        arms[name] = (st, r, s)
        print(name, "oof_mAP", round(r["oof_mAP"], 4), "AUC", round(r["roc_auc"], 4), "recall@5/10/20",
              [round(s[f"recall@{b}"], 3) for b in (5, 10, 20)], "EDR@1/2/3s@10FA", [round(s[f"edr@{x}s@10FA"], 3) for x in (1, 2, 3)], flush=True)
    (sa, ra, scA), (sb, rb, scB) = arms["A_yolov8n"], arms["B_yolo11m"]
    assert sa.dev == sb.dev and np.array_equal(ra["y"], rb["y"]) and np.array_equal(ra["g"], rb["g"]), "arms are not comparable"
    pm = sb.paired_map(rb, ra)                                      # B - A
    ps = sb.paired(rb, ra, W, W, K, K, ALPHA, ALPHA)               # streaming score, B - A
    # night subset (descriptive): windows of videos with light Dark or Twilight
    vids = np.array([s.video_id for k in range(5) for s in sa.oof_ev[k]])
    dark = np.array([sa.recs[v].meta.get("light_conditions") in ("Dark", "Twilight") for v in vids])
    hz = sa.cfg["windows"]["eval_horizons_s"]
    night = {n: round(nexar_map(r["y"][dark], r["p"][dark], r["g"][dark], hz)["mAP"], 4) for n, r in (("A_yolov8n", ra), ("B_yolo11m", rb))} if dark.any() else None
    out = dict(recipe=dict(groups=GROUPS, W=W, labels=LABELS, k=K, alpha=ALPHA), dev_videos=len(sa.dev),
               A=dict(oof_mAP=ra["oof_mAP"], auc=ra["roc_auc"], **{k: scA[k] for k in scA if k != "op"}),
               B=dict(oof_mAP=rb["oof_mAP"], auc=rb["roc_auc"], **{k: scB[k] for k in scB if k != "op"}),
               paired_mAP_B_minus_A=pm, paired_streaming_S_B_minus_A=ps, night_twilight_windows=int(dark.sum()), night_twilight_mAP=night)
    (EXP / "result.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
