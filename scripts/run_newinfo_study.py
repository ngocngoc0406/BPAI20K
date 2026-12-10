"""Does NEW input information improve V3? (dev only; V3 folds, V3 samples, V3 LightGBM, frozen streaming metrics)

  python -m scripts.run_newinfo_study --ids pilot|all [--sources rel2,depth,flow,dino,mb] [--fusion early,late,residual]

New channel sources (10 Hz grid of the V3 cache; 5 Hz sources are forward-filled = causal):
  rel2   enhanced relations from cached tracks + homography (safedrive_v4/temporal/rel2.py)
  depth  Depth Anything V2 Small relative disparity: corridor stats + per-track disparity rate / disparity-TTC (relative, not metres)
  flow   camera-compensated residual optical flow (motion segmentation) statistics
  dino   DINOv2-S CLS / object-region / corridor tokens, PCA-16 each fitted on the training fold's videos only
  mb     MobileNetV3-S global embedding, PCA-16 fitted on the training fold only
Fusion: early = V3 groups + source in one LightGBM; late = separate source-only model, logit average with V3 (equal weights,
pre-declared); residual = LightGBM on source channels boosted from V3's inner-OOF logit (init_score).
Each arm's OOF streams are compared with V3 trained on the SAME video set (paired video bootstrap). Held-out is never loaded.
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

from compare_y11m_v3 import GROUPS as V3G, LABELS, W, make_study  # noqa: E402
from safedrive_v4.temporal import evaluate as E  # noqa: E402
from src.features.window_features import _aggregate, build_matrix, video_window_matrix  # noqa: E402
from src.prediction.light_models import GBM_PARAMS  # noqa: E402
from src.prediction.windows import train_samples, window_indices  # noqa: E402

OUT = ROOT / "experiments/v4/newinfo"
VIS = ROOT / "data/processed/features_vis"
REL2 = ROOT / "data/processed/features_rel2"
CAP = 10.0


def lgbm(seed=42):
    from lightgbm import LGBMClassifier
    return LGBMClassifier(**GBM_PARAMS["lgbm"], random_state=seed, n_jobs=8, verbose=-1)


def ffill(steps, vals, T):
    """Values computed at `steps` -> (T, d) on the 10 Hz grid, holding the last computed value (causal)."""
    out = np.zeros((T, vals.shape[1]), np.float32)
    j = -1
    pos = {int(s): i for i, s in enumerate(steps)}
    for t in range(T):
        if t in pos:
            j = pos[t]
        if j >= 0:
            out[t] = vals[j]
    return out


def depth_channels(f, z):
    """Relative-disparity channels: corridor/global stats + per-track log-disparity rate over the last 1 s (5 points)."""
    T = len(f.times)
    tr = f.tracks
    disp = z["trk_disp"]
    steps = z["steps"]
    hist = {}
    for r, d in zip(tr, disp):
        if r[1] >= 0 and np.isfinite(d) and d > 0:
            hist.setdefault(int(r[1]), {})[int(r[0])] = (float(np.log(d)), r[4:8])
    rows = []
    for s in steps:
        best = dict(lead_disp=0.0, max_disp=0.0, lead_rate=0.0, max_rate=0.0, ttc_min=CAP, n_appr=0.0)
        lead_y2 = -1
        for i, h in hist.items():
            if s not in h:
                continue
            pts = [(j, h[j][0]) for j in range(s - 8, s + 1, 2) if j in h]
            ld, b = h[s]
            dv = float(np.exp(ld))
            best["max_disp"] = max(best["max_disp"], dv)
            rate = 0.0
            if len(pts) >= 3:
                tt = np.array([p[0] for p in pts]) / 10.0
                rate = float(np.polyfit(tt, [p[1] for p in pts], 1)[0])        # d log(disparity)/dt = 1 / TTC (relative)
                best["max_rate"] = max(best["max_rate"], rate)
                if rate > 1 / CAP:
                    best["ttc_min"] = min(best["ttc_min"], 1 / rate)
                best["n_appr"] += rate > 0.2
            cx = (b[0] + b[2]) / 2
            if abs(cx - 0.5) < 0.2 and b[3] > lead_y2:
                lead_y2, best["lead_disp"], best["lead_rate"] = b[3], dv, rate
        rows.append(list(best.values()))
    v = np.c_[z["corr"], z["glob"], np.array(rows, np.float32)]
    return ffill(steps, v, T)


def load_raw(st, ids, sources):
    """Per-video raw (T, d) channel arrays per source; embeddings are kept raw here and PCA'd per fold."""
    raw = {s: {} for s in sources}
    for v in ids:
        f = st.feats[v]
        T = len(f.times)
        if "rel2" in sources:
            a = np.load(REL2 / f"{v}.npy")
            raw["rel2"][v] = a[:T] if len(a) >= T else np.r_[a, np.repeat(a[-1:], T - len(a), 0)]
        if set(sources) & {"depth", "flow", "dino", "mb"}:
            z = np.load(VIS / f"{v}.npz")
            if "depth" in sources:
                raw["depth"][v] = depth_channels(f, z)
            if "flow" in sources:
                raw["flow"][v] = ffill(z["steps"], z["flow"], T)
            if "dino" in sources:
                raw["dino"][v] = (z["steps"], np.c_[z["cls"], z["obj"], z["corrtok"]].astype(np.float32))
            if "mb" in sources:
                raw["mb"][v] = (z["steps"], z["mb"].astype(np.float32))
        if "vmae" in sources:
            z = np.load(ROOT / "data/processed/features_vmae" / f"{v}.npz")
            raw["vmae"][v] = (z["steps"], z["emb"].astype(np.float32))
    return raw


def fold_channels(st, raw, src, train_ids, ids):
    """(T, d) channels for every video; embeddings -> PCA fitted on the training videos' frames only."""
    if src not in ("dino", "mb", "vmae"):
        return {v: raw[src][v] for v in ids}
    from sklearn.decomposition import PCA
    blocks = [(0, 384), (384, 768), (768, 1152)] if src == "dino" else ([(0, 384)] if src == "vmae" else [(0, 576)])
    fit = np.concatenate([raw[src][v][1][::2] for v in train_ids])
    pcas = [PCA(16, random_state=0).fit(fit[:, a:b]) for a, b in blocks]
    out = {}
    for v in ids:
        s, e = raw[src][v]
        z = np.concatenate([p.transform(e[:, a:b]) for p, (a, b) in zip(pcas, blocks)], 1)
        out[v] = ffill(s, z.astype(np.float32), len(st.feats[v].times))
    return out


def agg(f, C, t_ends):
    n = int(round(W * f.fps))
    idx = np.stack([window_indices(f.times, float(t), n) for t in t_ends])
    return _aggregate(C[idx], f.fps).astype(np.float32)


def sample_matrix(samples, st, chans):
    order = {}
    for i, s in enumerate(samples):
        order.setdefault(s.video_id, []).append(i)
    X = None
    for v, ii in order.items():
        m = agg(st.feats[v], chans[v], np.array([samples[i].t_end for i in ii]))
        if X is None:
            X = np.zeros((len(samples), m.shape[1]), np.float32)
        X[ii] = m
    return X


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class Bag:
    """Seed bag: mean probability of LightGBM models that differ only in random_state (light ensemble, realtime-cheap)."""

    def __init__(self, seeds):
        self.seeds = seeds

    def fit(self, X, y):
        self.ms = [lgbm(s).fit(X, y) for s in self.seeds]
        return self

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.ms], 0)


SEEDS = [42]


EXTRA = []        # extra TRAINING-only videos (e.g. EXT-DEV clips); never evaluated, never in a test fold


def add_extra_train(st, split="test-public"):
    """Register external labelled clips (records from scripts/ext_nexar_test.py) as training-only videos."""
    from src.data.dataset_loader import VideoRecord
    from src.preprocessing.feature_cache import load_features
    recs = json.loads((ROOT / "data/processed/ext/records.json").read_text(encoding="utf-8"))
    dedup = ROOT / "data/processed/ext/dedup.json"
    dup = {d["video_id"] for d in json.loads(dedup.read_text())["dups"]} if dedup.exists() else set()
    for r in recs:
        c = ROOT / "data/processed/features_ext/clean" / f"{r['video_id']}.npz"
        if r["split"] != split or r["video_id"] in dup or not c.exists():
            continue
        st.feats[r["video_id"]] = load_features(c)
        st.recs[r["video_id"]] = VideoRecord(r["video_id"], ROOT / r["path"], int(r["label"]), r["time_of_event"], r["time_of_alert"],
                                             {k: r.get(k) for k in ("light_conditions", "weather", "scene")})
        EXTRA.append(r["video_id"])
    return len(EXTRA)


def run(st, ids, fold, sources, fusions, stride):
    cfg = st.cfg_for(LABELS)
    raw = load_raw(st, ids + EXTRA, sources)
    arms = {"v3": {}}
    for s in sources:
        for fu in fusions:
            arms[f"{s}:{fu}"] = {}
    if len(sources) > 1:
        for fu in fusions:
            arms[f"all:{fu}"] = {}
    if "late" in fusions:
        arms["ctrl:late_v3seed"] = {}          # control: V3 + V3 (other seeds) -> the gain of a 2-model average without new information
    times = {v: st.feats[v].times[np.arange(0, len(st.feats[v].times), stride)] for v in ids}
    for k in range(5):
        t0 = time.perf_counter()
        tr_ids = [v for v in ids if fold[v] != k] + EXTRA
        te_ids = [v for v in ids if fold[v] == k]
        r2 = np.random.default_rng(600 + k)
        smp = sum((train_samples([st.recs[v] for v in tr_ids], st.feats, cfg, r2) for _ in range(3)), [])
        Xb, y = build_matrix(smp, st.feats, W, V3G)
        Sb = {v: video_window_matrix(st.feats[v], times[v], W, V3G) for v in te_ids}
        base = Bag(SEEDS).fit(Xb, y)
        pb = {v: base.predict_proba(Sb[v])[:, 1] for v in te_ids}
        for v in te_ids:
            arms["v3"][v] = {"times": times[v], "score": pb[v]}
        if "late" in fusions:
            ctrl = Bag([s + 100 for s in SEEDS]).fit(Xb, y)
            for v in te_ids:
                z = 0.5 * logit(pb[v]) + 0.5 * logit(ctrl.predict_proba(Sb[v])[:, 1])
                arms["ctrl:late_v3seed"][v] = {"times": times[v], "score": 1 / (1 + np.exp(-z))}
        # V3 inner-OOF logits on the training samples (for residual learning), 3 folds by video
        vid = np.array([s.video_id for s in smp])
        inner = {v: i % 3 for i, v in enumerate(np.random.default_rng(50 + k).permutation(tr_ids))}
        ib = np.array([inner[v] for v in vid])
        init = np.zeros(len(y))
        if "residual" in fusions:
            for j in range(3):
                m = lgbm().fit(Xb[ib != j], y[ib != j])
                init[ib == j] = logit(m.predict_proba(Xb[ib == j])[:, 1])
        newX, newS = {}, {}
        for s in sources:
            ch = fold_channels(st, raw, s, tr_ids, ids + EXTRA)
            newX[s] = sample_matrix(smp, st, ch)
            newS[s] = {v: agg(st.feats[v], ch[v], times[v]) for v in te_ids}
        combos = {s: [s] for s in sources}
        if len(sources) > 1:
            combos["all"] = list(sources)
        for name, ss in combos.items():
            Xn = np.concatenate([newX[s] for s in ss], 1)
            Sn = {v: np.concatenate([newS[s][v] for s in ss], 1) for v in te_ids}
            if "early" in fusions:
                m = Bag(SEEDS).fit(np.c_[Xb, Xn], y)
                for v in te_ids:
                    arms[f"{name}:early"][v] = {"times": times[v], "score": m.predict_proba(np.c_[Sb[v], Sn[v]])[:, 1]}
            if "late" in fusions:
                m = lgbm().fit(Xn, y)
                for v in te_ids:
                    z = 0.5 * logit(pb[v]) + 0.5 * logit(m.predict_proba(Sn[v])[:, 1])
                    arms[f"{name}:late"][v] = {"times": times[v], "score": 1 / (1 + np.exp(-z))}
            if "residual" in fusions:
                from lightgbm import LGBMClassifier
                m = LGBMClassifier(**{**GBM_PARAMS["lgbm"], "n_estimators": 150}, random_state=42, n_jobs=8, verbose=-1)
                m.fit(Xn, y, init_score=init)
                for v in te_ids:
                    z = logit(pb[v]) + m.predict_proba(Sn[v], raw_score=True)
                    arms[f"{name}:residual"][v] = {"times": times[v], "score": 1 / (1 + np.exp(-z))}
        print(f"fold {k}: {time.perf_counter() - t0:.0f} s", flush=True)
    return arms


def evaluate(st, ids, arms):
    tabs = {n: E.video_table(s, st.recs, ids) for n, s in arms.items()}
    wins = [w for k in range(5) for w in st.oof_ev[k] if w.video_id in set(ids)]
    res = []
    for n, t in tabs.items():
        m = E.at_budgets(t)
        r = dict(arm=n, S=round(m["S"], 4), recall10=round(m[10]["recall"], 3), edr2s10=round(m[10]["edr@2s"], 3),
                 window_mAP=round(E.window_map(arms[n], wins, st.cfg["windows"]["eval_horizons_s"]), 4))
        if n != "v3":
            r["vs_v3"] = E.paired(t, tabs["v3"], n=1000)
            r["dmAP_vs_v3"] = round(r["window_mAP"] - res[0]["window_mAP"], 4)
        res.append(r)
        print(json.dumps({k: v for k, v in r.items() if k != "vs_v3"}), (r.get("vs_v3") or {}).get("S"), flush=True)
    return res, tabs


def main():
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="pilot")
    ap.add_argument("--sources", default="rel2,depth,flow,dino,mb")
    ap.add_argument("--fusion", default="early,late,residual")
    ap.add_argument("--tag", default="")
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--extra-train", default="", help="test-public: add EXT-DEV clips to every training fold")
    a = ap.parse_args()
    st = make_study("data/processed/features")
    assert not st.test and not st.test_ext, "held-out must not be loaded"
    ids = sorted(json.loads((VIS / "pilot_ids.json").read_text())) if a.ids == "pilot" else sorted(st.dev)
    sources, fusions = a.sources.split(","), a.fusion.split(",")
    SEEDS[:] = [int(x) for x in a.seeds.split(",")]
    if a.extra_train:
        print("extra training clips:", add_extra_train(st, a.extra_train), flush=True)
    arms = run(st, ids, st.fold, sources, fusions, st.stride)
    res, _ = evaluate(st, ids, arms)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = a.tag or f"{a.ids}_{'-'.join(sources)}"
    (OUT / f"result_{tag}.json").write_text(json.dumps({"ids": a.ids, "n_videos": len(ids), "arms": res}, indent=1, default=float), encoding="utf-8")
    (OUT / f"streams_{tag}.pkl").write_bytes(pickle.dumps(arms, protocol=4))


if __name__ == "__main__":
    main()
