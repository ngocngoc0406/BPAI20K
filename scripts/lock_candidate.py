"""Lock a V4 candidate: train on ALL dev with the exact recipe evaluated OOF, save everything needed to reproduce it.

  python -m scripts.lock_candidate --name v3_rel2_early --sources rel2 --fusion early

Saved under experiments/v4/lock/<name>/ :
  members.pkl    the LightGBM members (5 seeds) + per-source PCA objects if any (local, trusted artefact)
  lock.json      recipe, seeds, feature schema (column count per block), dev-OOF thresholds at 5/10/20 FA/h, sha256 of the members,
                 of the code files and of the dev id list, package versions, creation time
The product model (models/safedrive_v3) is never modified. Held-out is never loaded.
"""
import argparse
import hashlib
import json
import pickle
import platform
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_newinfo_study as NI  # noqa: E402
from compare_y11m_v3 import GROUPS as V3G, LABELS, W, make_study  # noqa: E402
from safedrive_v4.temporal import evaluate as E  # noqa: E402
from src.features.window_features import build_matrix  # noqa: E402
from safedrive_v4.temporal.candidate import Candidate  # noqa: E402
from src.prediction.windows import train_samples  # noqa: E402

LOCK = ROOT / "experiments/v4/lock"
SEEDS = [42, 43, 44, 45, 46]
CODE = ["scripts/run_newinfo_study.py", "safedrive_v4/temporal/rel2.py", "scripts/extract_vision_features.py", "scripts/lock_candidate.py",
        "src/features/window_features.py", "src/prediction/windows.py", "src/prediction/light_models.py"]


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def train(st, dev_ids, sources, fusion):
    cfg = st.cfg_for(LABELS)
    ids = dev_ids + NI.EXTRA              # EXTRA: external training-only clips (empty unless --extra-train)
    raw = NI.load_raw(st, ids, sources)
    smp = sum((train_samples([st.recs[v] for v in ids], st.feats, cfg, np.random.default_rng(900)) for _ in range(3)), [])
    Xb, y = build_matrix(smp, st.feats, W, V3G)
    pcas, blocks = {}, []
    for s in sources:
        if s in ("dino", "mb"):
            from sklearn.decomposition import PCA
            bl = [(0, 384), (384, 768), (768, 1152)] if s == "dino" else [(0, 576)]
            fit = np.concatenate([raw[s][v][1][::2] for v in ids])
            pcas[s] = [PCA(16, random_state=0).fit(fit[:, a:b]) for a, b in bl]
    cand = Candidate(sources, fusion, {}, pcas)
    chans = {v: cand.channels(st.feats[v], {s: raw[s][v] for s in sources}) for v in ids}
    Xn = np.concatenate([NI.sample_matrix(smp, st, {v: chans[v][j] for v in ids}) for j in range(len(sources))], 1)
    blocks = {"v3": Xb.shape[1], **{s: chans[ids[0]][j].shape[1] * 8 for j, s in enumerate(sources)}}
    if fusion == "early":
        cand.members = {"early": [NI.lgbm(s).fit(np.c_[Xb, Xn], y) for s in SEEDS]}
    else:
        cand.members = {"v3": [NI.lgbm(s).fit(Xb, y) for s in SEEDS], "new": [NI.lgbm(s).fit(Xn, y) for s in SEEDS]}
    return cand, blocks, len(y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--sources", required=True)
    ap.add_argument("--fusion", default="early")
    ap.add_argument("--extra-train", default="", help="e.g. test-public: add de-duplicated EXT-DEV clips to training")
    ap.add_argument("--oof", required=True, help="experiments/v4/newinfo/streams_<tag>.pkl and arm name, e.g. all_rel2_bag5:rel2:early")
    a = ap.parse_args()
    st = make_study("data/processed/features")
    assert not st.test and not st.test_ext
    ids = sorted(st.dev)
    sources = a.sources.split(",")
    n_extra = NI.add_extra_train(st, a.extra_train) if a.extra_train else 0
    cand, blocks, n_train = train(st, ids, sources, a.fusion)
    tag, arm = a.oof.split(":", 1)
    oof = pickle.loads((ROOT / f"experiments/v4/newinfo/streams_{tag}.pkl").read_bytes())[arm]
    tab = E.video_table(oof, st.recs, ids)
    neg = ~tab["is_pos"]
    fah = tab["fa"][neg].sum(0) / tab["hours"][neg].sum()
    thr = {b: float(tab["grid"][np.where(fah <= b)[0][0]]) for b in E.BUDGETS}
    d = LOCK / a.name
    d.mkdir(parents=True, exist_ok=True)
    blob = pickle.dumps(cand, protocol=4)
    (d / "members.pkl").write_bytes(blob)
    import lightgbm
    import sklearn
    lock = {"name": a.name, "created": datetime.now().isoformat(timespec="seconds"), "recipe": {
        "base": "V3 groups motion+diff+rel_none, W=1 s, labels L7 dense negatives, 3 sample draws (rng 900), LightGBM GBM_PARAMS",
        "sources": sources, "fusion": a.fusion, "seeds": SEEDS, "k_consecutive": 3, "stride_steps": st.stride},
        "extra_train": {"split": a.extra_train or None, "n_clips": n_extra, "ids_sha256": sha(json.dumps(sorted(NI.EXTRA)).encode())},
        "n_train_windows": n_train, "feature_blocks": blocks, "oof_arm": a.oof, "oof_metrics": E.at_budgets(tab),
        "thresholds_dev_oof": thr, "sha256": {"members.pkl": sha(blob), "dev_ids": sha(json.dumps(ids).encode()),
                                              **{c: sha((ROOT / c).read_bytes()) for c in CODE}},
        "env": {"python": platform.python_version(), "lightgbm": lightgbm.__version__, "sklearn": sklearn.__version__,
                "numpy": np.__version__}, "held_out_loaded": False}
    (d / "lock.json").write_text(json.dumps(lock, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: lock[k] for k in ("name", "thresholds_dev_oof", "feature_blocks")}, default=float))


if __name__ == "__main__":
    main()
