"""SafeDrive V4 performance phase (dev only, the 5 video folds of the V3 study, frozen streaming metrics).

  python -m scripts.run_perf_study [--stage prep|optuna|gbm|groups|ens|report|all]

Every choice (hyper-parameters, model family, feature set, ensemble weights) is made NESTED: from the outer-training videos only
(inner 3-fold CV for Optuna; the other outer folds' OOF streams for model / weight / group selection). The headline number of each
arm is its OOF S on the 5 outer folds, paired-bootstrapped against V3. Held-out is never loaded. src/ (V3 core) is not modified.
Pre-declared budget and integration rule: docs/SAFEDRIVE_V4_PERF_PLAN.md.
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
from src.features.window_features import build_matrix, video_window_matrix  # noqa: E402
from src.prediction.light_models import GBM_PARAMS  # noqa: E402
from src.prediction.windows import train_samples  # noqa: E402

OUT = ROOT / "experiments/v4/perf"
SD = OUT / "streams"
TSD = ROOT / "experiments/v4/temporal/streams"
ALL_GROUPS = ["motion", "diff", "rel_none", "rel_h", "ego_h"]
N_TRIALS, N_INNER = 25, 3
THREADS = 10


# ----------------------------------------------------------------------------------------------------------------- data
class Data:
    def __init__(self):
        self.st = st = make_study("data/processed/features")
        assert not st.test and not st.test_ext, "held-out must not be loaded"
        self.ids = list(st.dev)
        self.fold = np.array([st.fold[v] for v in self.ids])
        self.cfg = st.cfg_for(LABELS)
        self.stride = st.stride
        cache = OUT / "prep.pkl"
        if cache.exists():
            d = pickle.loads(cache.read_bytes())
        else:
            t0 = time.perf_counter()
            d = {"streamX": {}, "train": {}}
            for g in ALL_GROUPS:                       # per-group stream matrices (V3 window W = 1 s, V3 stride)
                d["streamX"][g] = {}
                for v in self.ids:
                    f = st.feats[v]
                    idx = np.arange(0, len(f.times), self.stride)
                    d["streamX"][g][v] = video_window_matrix(f, f.times[idx], W, [g])
            for k in range(5):                         # V3-identical training samples per outer fold (rng 600+k, 3 draws)
                tr = [st.recs[v] for v in self.ids if st.fold[v] != k]
                r2 = np.random.default_rng(600 + k)
                smp = sum((train_samples(tr, st.feats, self.cfg, r2) for _ in range(3)), [])
                d["train"][k] = {"vid": np.array([s.video_id for s in smp]), "y": np.array([s.label for s in smp], np.float32),
                                 "X": {g: build_matrix(smp, st.feats, W, [g])[0] for g in ALL_GROUPS}}
            d["times"] = {v: st.feats[v].times[np.arange(0, len(st.feats[v].times), self.stride)] for v in self.ids}
            OUT.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(pickle.dumps(d, protocol=4))
            print(f"prep done in {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
        self.d = d

    def trainX(self, k, groups, rows=None):
        X = np.concatenate([self.d["train"][k]["X"][g] for g in groups], 1)
        y = self.d["train"][k]["y"]
        return (X, y) if rows is None else (X[rows], y[rows])

    def streams(self, model, vids, groups, cols=None):
        Xs = [np.concatenate([self.d["streamX"][g][v] for g in groups], 1) for v in vids]
        n = np.cumsum([0] + [len(x) for x in Xs])
        Z = np.concatenate(Xs)
        p = model.predict_proba(Z if cols is None else Z[:, cols])[:, 1]
        return {v: {"times": self.d["times"][v], "score": p[n[i]:n[i + 1]]} for i, v in enumerate(vids)}

    def S(self, streams, vids):
        return E.at_budgets(E.video_table(streams, self.st.recs, vids))["S"]


# --------------------------------------------------------------------------------------------------------------- models
def make(kind, params=None, seed=42):
    if kind == "lgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(**{**GBM_PARAMS["lgbm"], **(params or {})}, random_state=seed, n_jobs=THREADS, verbose=-1)
    if kind == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(**{**GBM_PARAMS["xgb"], **(params or {})}, random_state=seed, n_jobs=THREADS, eval_metric="logloss", tree_method="hist")
    if kind == "catboost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(**{**GBM_PARAMS["catboost"], **(params or {})}, random_seed=seed, verbose=0, thread_count=THREADS)
    raise ValueError(kind)


def oof(D, kind, params=None, groups=V3G, topk=None):
    """5-fold OOF streams; params may be a dict or {fold: dict}; topk keeps the top-k gain features of a fold-internal model."""
    streams, info = {}, []
    for k in range(5):
        p = params.get(k, params) if isinstance(params, dict) and k in params else params
        X, y = D.trainX(k, groups)
        cols = None
        if topk:
            imp = make("lgbm").fit(X, y).booster_.feature_importance("gain")
            cols = np.sort(np.argsort(-imp)[:max(int(topk * X.shape[1]), 5)])
            X = X[:, cols]
        m = make(kind, p).fit(X, y)
        streams.update(D.streams(m, [v for v, f in zip(D.ids, D.fold) if f == k], groups, cols))
        info.append({"fold": k, "n_train": len(y), "n_feat": X.shape[1]})
    return {"streams": {2.0: streams}, "info": info}


def cached(name, fn):
    p = SD / f"{name}.pkl"
    if p.exists():
        return pickle.loads(p.read_bytes())
    t0 = time.perf_counter()
    obj = fn()
    obj["seconds"] = time.perf_counter() - t0
    SD.mkdir(parents=True, exist_ok=True)
    p.write_bytes(pickle.dumps(obj, protocol=4))
    print(f"[{name}] {obj['seconds'] / 60:.1f} min", flush=True)
    return obj


# --------------------------------------------------------------------------------------------------------------- optuna
def space(trial):
    return dict(num_leaves=trial.suggest_int("num_leaves", 7, 63, log=True),
                learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
                n_estimators=trial.suggest_int("n_estimators", 150, 1000, step=50),
                min_child_samples=trial.suggest_int("min_child_samples", 10, 200, log=True),
                subsample=trial.suggest_float("subsample", 0.5, 1.0),
                colsample_bytree=trial.suggest_float("colsample_bytree", 0.2, 0.9),
                reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
                scale_pos_weight=trial.suggest_float("scale_pos_weight", 0.5, 4.0, log=True))


def optuna_fold(D, k):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    tr_ids = [v for v, f in zip(D.ids, D.fold) if f != k]
    rng = np.random.default_rng(100 + k)                         # inner folds: stratified by label, outer-train videos only
    inner = {}
    for lab in (0, 1):
        vs = [v for v in tr_ids if D.st.recs[v].label == lab]
        rng.shuffle(vs)
        inner.update({v: i % N_INNER for i, v in enumerate(vs)})
    vid = D.d["train"][k]["vid"]
    X, y = D.trainX(k, V3G)
    log = []

    def objective(trial):
        p = space(trial)
        s = []
        for j in range(N_INNER):
            rows = np.array([inner[v] != j for v in vid])
            m = make("lgbm", p).fit(X[rows], y[rows])
            va = [v for v in tr_ids if inner[v] == j]
            s.append(D.S(D.streams(m, va, V3G), va))
        log.append({"trial": trial.number, "S_inner": float(np.mean(s)), "folds": s, **p})
        print(f"   fold {k} trial {trial.number}: S_inner {np.mean(s):.4f}", flush=True)
        return float(np.mean(s))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=k, n_startup_trials=8))
    d = GBM_PARAMS["lgbm"]
    study.enqueue_trial(dict(num_leaves=d["num_leaves"], learning_rate=d["learning_rate"], n_estimators=d["n_estimators"],
                             min_child_samples=d["min_child_samples"], subsample=d["subsample"], colsample_bytree=d["colsample_bytree"],
                             reg_lambda=1e-3, scale_pos_weight=1.0))     # V3 defaults as trial 0 (reference inside the same inner CV)
    study.optimize(objective, n_trials=N_TRIALS)
    return study.best_params, log


def run_optuna(D):
    best, logs = {}, {}
    for k in range(5):
        p = OUT / f"optuna_fold{k}.json"
        if p.exists():
            r = json.loads(p.read_text())
        else:
            bp, lg = optuna_fold(D, k)
            r = {"best": bp, "log": lg}
            p.write_text(json.dumps(r, indent=1))
        best[k], logs[k] = r["best"], r["log"]
    return cached("lgbm_optuna", lambda: {**oof(D, "lgbm", best), "best_params": best})


# --------------------------------------------------------------------------------------------------------------- arms
GBM_TUNED = {"xgb": dict(n_estimators=800, learning_rate=0.03, max_depth=6, min_child_weight=5, colsample_bytree=0.4),
             "catboost": dict(iterations=800, depth=6, learning_rate=0.04, rsm=0.4, l2_leaf_reg=5)}   # one a-priori alternative each
GROUP_SETS = {"g_v3": V3G, "g_+ego": V3G + ["ego_h"], "g_+relh": V3G + ["rel_h"], "g_+ego+relh": V3G + ["rel_h", "ego_h"],
              "g_relh_for_none": ["motion", "diff", "rel_h"], "g_-diff": ["motion", "rel_none"], "g_-motion": ["diff", "rel_none"],
              "g_-rel": ["motion", "diff"]}


def run_gbm(D):
    out = {"lgbm_v3_repro": cached("lgbm_v3_repro", lambda: oof(D, "lgbm"))}
    for kind in ("xgb", "catboost"):
        out[f"{kind}_default"] = cached(f"{kind}_default", lambda kind=kind: oof(D, kind))
        out[f"{kind}_tuned"] = cached(f"{kind}_tuned", lambda kind=kind: oof(D, kind, GBM_TUNED[kind]))
    return out


def run_groups(D):
    out = {n: cached(n, lambda g=g: oof(D, "lgbm", None, g)) for n, g in GROUP_SETS.items() if n != "g_v3"}
    for t in (0.5, 0.25):
        out[f"g_v3_top{int(t * 100)}"] = cached(f"g_v3_top{int(t * 100)}", lambda t=t: oof(D, "lgbm", None, V3G, t))
    return out


# --------------------------------------------------------------------------------------------------------------- ensembles
def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def align(streams, ref):
    out = {}
    for v, r in ref.items():
        s = streams[v]
        i = np.clip(np.searchsorted(s["times"], r["times"] + 1e-4, side="right") - 1, 0, len(s["times"]) - 1)   # causal: last value
        out[v] = logit(np.asarray(s["score"])[i])
    return out


def blend(pool, weights, ref):
    return {v: {"times": ref[v]["times"], "score": 1 / (1 + np.exp(-sum(w * pool[n][v] for n, w in weights.items() if w)))} for v in ref}


def caruana(D, pool, ref, tabs_cache, steps=8):
    """Greedy ensemble selection with replacement; per outer fold, the objective is S on the OTHER folds' videos."""
    choice = {}
    for o in range(5):
        w = (D.fold != o).astype(float)
        bag = []
        best_s = -1
        for _ in range(steps):
            cand = []
            for n in pool:
                key = tuple(sorted(bag + [n]))
                if key not in tabs_cache:
                    wt = {m: key.count(m) / len(key) for m in set(key)}
                    tabs_cache[key] = E.video_table(blend(pool, wt, ref), D.st.recs, D.ids)
                cand.append((E.at_budgets(tabs_cache[key], w)["S"], n))
            s, n = max(cand)
            if s <= best_s + 1e-4:
                break
            bag.append(n)
            best_s = s
        choice[o] = tuple(sorted(bag))
    mixed = E.mix(tabs_cache, [choice[int(f)] for f in D.fold])
    return mixed, {o: {m: c.count(m) / len(c) for m in set(c)} for o, c in choice.items()}


def stack(D, pool, ref, horizon=2.0):
    """Logistic regression on the pool's OOF logits; trained on the other folds' videos (positives: last `horizon` s before the
    event; negatives: negative videos), applied causally per time step to the outer fold."""
    from sklearn.linear_model import LogisticRegression
    names = sorted(pool)
    out = {}
    coefs = {}
    for o in range(5):
        Xs, ys = [], []
        for v, f in zip(D.ids, D.fold):
            if f == o:
                continue
            r, t = D.st.recs[v], ref[v]["times"]
            Z = np.stack([pool[n][v] for n in names], 1)
            if r.label == 1:
                m = (t >= r.time_of_event - horizon) & (t < r.time_of_event)
                Xs.append(Z[m]), ys.append(np.ones(m.sum()))
            else:
                m = t >= 1.0
                Xs.append(Z[m][::5]), ys.append(np.zeros(len(Z[m][::5])))
        lr = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(np.concatenate(Xs), np.concatenate(ys))
        coefs[o] = dict(zip(names, lr.coef_[0].round(3).tolist()))
        for v, f in zip(D.ids, D.fold):
            if f == o:
                Z = np.stack([pool[n][v] for n in names], 1)
                out[v] = {"times": ref[v]["times"], "score": lr.predict_proba(Z)[:, 1]}
    return out, coefs


# --------------------------------------------------------------------------------------------------------------- report
def load_arms():
    arms = {}
    for p in sorted(SD.glob("*.pkl")):
        arms[p.stem] = pickle.loads(p.read_bytes())["streams"][2.0]
    for n in ("v3", "lgbm_ms", "tcn", "v3_y11m", "lgbm_ms_mine_unce"):
        arms[f"T:{n}"] = pickle.loads((TSD / f"{n}.pkl").read_bytes())["streams"][2.0]
    return arms


def row(name, tab, base):
    m = E.at_budgets(tab)
    r = dict(arm=name, S=round(m["S"], 4), **{f"recall@{b}": round(m[b]["recall"], 3) for b in E.BUDGETS},
             **{f"edr@{x:g}s@10": round(m[10][f"edr@{x:g}s"], 3) for x in E.LEADS}, fa_at10=round(m[10]["fa_per_hour"], 2),
             median_lead_s_at10=round(m[10]["median_lead_s"], 2))
    if base is not None:
        r["vs_v3"] = E.paired(tab, base, n=1000)
    return r


def report(D):
    arms = load_arms()
    tabs = {n: E.video_table(s, D.st.recs, D.ids) for n, s in arms.items()}
    base = tabs["T:v3"]
    res = {"arms": [row(n, t, base if n != "T:v3" else None) for n, t in tabs.items()]}
    for r in res["arms"]:
        print(json.dumps({k: v for k, v in r.items() if k != "vs_v3"}), (r.get("vs_v3") or {}).get("S"), flush=True)

    # model families (nested between default and tuned)
    for fam, names in {"xgb": ["xgb_default", "xgb_tuned"], "catboost": ["catboost_default", "catboost_tuned"],
                       "groups": ["T:v3"] + [n for n in tabs if n.startswith("g_")]}.items():
        mixed, ch = E.nested_select({n: tabs[n] for n in names}, D.fold)
        res[f"nested_{fam}"] = {"choices": ch, **row(f"nested_{fam}", mixed, base)}
        print(f"nested_{fam}", ch, res[f"nested_{fam}"]["S"], res[f"nested_{fam}"]["vs_v3"]["S"], flush=True)

    # ensembles over a pre-declared pool (all OOF; dev only)
    pool_names = ["T:v3", "lgbm_optuna", "xgb_default", "catboost_default", "T:lgbm_ms", "T:tcn", "T:v3_y11m"]
    pool_names = [n for n in pool_names if n in arms]
    ref = arms["T:v3"]
    pool = {n: align(arms[n], ref) for n in pool_names}
    cache = {}
    mixed, w = caruana(D, pool, ref, cache)
    res["ensemble_caruana"] = {"weights_per_fold": w, **row("ensemble_caruana", mixed, base)}
    print("caruana", w, res["ensemble_caruana"]["S"], res["ensemble_caruana"]["vs_v3"]["S"], flush=True)
    eq = blend(pool, {n: 1 / len(pool) for n in pool}, ref)
    res["ensemble_equal"] = row("ensemble_equal(pre-declared)", E.video_table(eq, D.st.recs, D.ids), base)
    st_streams, coefs = stack(D, pool, ref)
    res["ensemble_stack"] = {"coefs": coefs, **row("ensemble_stack", E.video_table(st_streams, D.st.recs, D.ids), base)}
    print("equal", res["ensemble_equal"]["S"], "stack", res["ensemble_stack"]["S"], flush=True)
    tabs["ens_caruana"], tabs["ens_stack"] = mixed, E.video_table(st_streams, D.st.recs, D.ids)

    # one final nested selection over EVERYTHING tried (accounts for picking the best of many arms)
    cands = {n: t for n, t in tabs.items()}
    mixed, ch = E.nested_select(cands, D.fold)
    res["nested_all"] = {"n_candidates": len(cands), "choices": ch, **row("nested_all", mixed, base)}
    print("nested_all", ch, res["nested_all"]["S"], res["nested_all"]["vs_v3"], flush=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")


def main():
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all")
    a = ap.parse_args()
    D = Data()
    if a.stage in ("gbm", "all"):
        run_gbm(D)
    if a.stage in ("groups", "all"):
        run_groups(D)
    if a.stage in ("optuna", "all"):
        run_optuna(D)
    if a.stage in ("report", "all"):
        report(D)


if __name__ == "__main__":
    main()
