"""B1: stage 0 - choice of the primary uncertainty metric on FOLD 0 ONLY (protocol lock §5 + amendments).

Procedure: fold-0 videos are split into halves A / B (stratified by clip label, seed 10001). Direction A->B: a 5-member
FrameEnsemble (seed 10003) is trained on 1600 track-S frames of A drawn at random (seed 10002) under the training-draw rules of
amendment A1, and every track-S frame of B is scored; direction B->A likewise (model seed 10004). Errors e_0.5 = 1[(p>=0.5) != y]
and e_tau = 1[(p>=tau) != y] (tau = q99 of p on the training negatives). AUROC (average ranks for ties) and AUPRC per metric,
error and direction, and pooled over both directions; video-bootstrap CIs (2000) for the pooled values.
Decision (locked): score = mean(AUROC_e0.5, AUROC_etau) pooled; tie set = scores within 0.01 of the maximum; winner = first of
U-H, U-SD, U-MI, U-MG, U-MGop, U-TV in the tie set. NOT computable (any NaN) -> status FAILED_NOT_COMPUTABLE, no metric.
Consistency (amendment A2): the winner must also be in the tie set of EACH direction; otherwise status INCONSISTENT, no metric.
In both failure cases no substitute metric is chosen; a human decision is required.
Folds 1-4 are never loaded. The frozen v3 model is never used.
Usage: python -m safedrive_v4.n3_07a.stage0     (refuses to run while amendment A1 is not approved)
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from safedrive_v4.n3_07a import labels as L  # noqa: E402
from safedrive_v4.n3_07a import uncertainty as U  # noqa: E402

SPLIT_SEED, DRAW_SEED, MODEL_SEEDS = 10001, 10002, {"A->B": 10003, "B->A": 10004}
N_TRAIN, TIE, N_BOOT, BOOT_SEED = 1600, 0.01, 2000, 10005
ARTIFACT = "experiments/v4/n3_07a_stage0.json"
AMENDMENTS = "experiments/v4/n3_07a_protocol_amendments.json"


class Stage0Refused(RuntimeError):
    pass


def split_fold0(study, seed: int = SPLIT_SEED) -> tuple[list[str], list[str]]:
    f0 = study.videos_in([0])
    rng = np.random.default_rng(seed)
    A, B = [], []
    for lab in (0, 1):
        vs = [v for v in f0 if study.recs[v].label == lab]
        rng.shuffle(vs)
        h = len(vs) // 2
        A += vs[:h]
        B += vs[h:]
    return sorted(A), sorted(B)


def _track_s(study, videos):
    from safedrive_v4.n3_07a.data import Oracle
    for v in videos:
        if study.fold[v] != 0:
            raise Stage0Refused(f"stage 0 uses fold 0 only; {v} is in fold {study.fold[v]}")
    fr = study.frames(videos)
    stt = study.status_table(fr)
    keep = stt.isin(L.KNOWN).values
    cand = fr[keep].reset_index(drop=True)
    return cand, Oracle(stt.loc[cand.frame_id].to_dict()), stt


def train_rules(option: str):
    from safedrive_v4.n3_07a.sampler import Rules
    if option == "locked_rules":
        return Rules()
    if option == "spacing_only":
        return Rules(total_cap=10 ** 9, batch_cap=10 ** 9)
    raise Stage0Refused(f"unknown training-draw option {option!r}")


def direction(study, train_v, score_v, option: str, model_seed: int, n_train: int = N_TRAIN, n_members: int = 5) -> dict:
    from safedrive_v4.n3_07a.features import frame_matrix
    from safedrive_v4.n3_07a.model import FrameEnsemble
    from safedrive_v4.n3_07a.sampler import FrameSampler, State
    from sklearn.metrics import average_precision_score, roc_auc_score
    ct, ot, _ = _track_s(study, train_v)
    sampler = FrameSampler(ct, train_rules(option), seed=DRAW_SEED)
    tr_ids, info = sampler.select("I1_random", n_train, State(), rnd=-1)
    lab = ot.reveal(tr_ids, 0)
    tr = ct.set_index("frame_id").loc[tr_ids].reset_index()
    y_tr = np.array([lab[f] for f in tr_ids], int)
    ens = FrameEnsemble(n_members, model_seed).fit(frame_matrix(study, tr), y_tr, tr.video_id.values)
    p_tr = ens.predict_samples(frame_matrix(study, tr)).mean(0)
    tau = U.operational_tau(p_tr[y_tr == 0])
    cs, os_, _ = _track_s(study, score_v)
    y = np.array([L.label_of(os_._status[f]) for f in cs.frame_id], int)      # stage-0 evaluation labels (fold 0 only)
    P = ens.predict_samples(frame_matrix(study, cs))
    prev = cs.assign(step=cs.step - 5)
    has_prev = (prev.step.values >= 0) & (cs.t.values - 0.5 >= 1.0 - 1e-6)
    pprev = np.zeros(len(cs))
    if has_prev.any():
        pprev[has_prev] = ens.predict_samples(frame_matrix(study, prev[has_prev])).mean(0)
    M = U.metrics(P, tau, pprev, has_prev)
    pbar = M["p_mean"]
    errs = {"e_0.5": ((pbar >= 0.5).astype(int) != y).astype(int), "e_tau": ((pbar >= tau).astype(int) != y).astype(int)}
    table = {}
    for m in U.METRICS:
        table[m] = {}
        for e, ev in errs.items():
            ok = 0 < ev.sum() < len(ev)
            table[m][e] = {"auroc": float(roc_auc_score(ev, M[m])) if ok else None,
                           "auprc": float(average_precision_score(ev, M[m])) if ok else None, "error_rate": float(ev.mean())}
    return {"train_videos": len(train_v), "score_videos": len(score_v), "train_frames": len(tr_ids), "train_draw_exhausted": info["exhausted"],
            "train_positives": int(y_tr.sum()), "tau": tau, "degenerate_model": ens.degenerate, "bootstrap_redraws": ens.redraws,
            "scored_frames": int(len(cs)), "scored_positives": int(y.sum()),
            "train_ids_sha256": hashlib.sha256(",".join(tr_ids).encode()).hexdigest(), "metrics": table,
            "_arrays": {"video": cs.video_id.values, "errs": errs, "M": {m: M[m] for m in U.METRICS}}}


def _score(table: dict) -> dict:
    out = {}
    for m in U.METRICS:
        a = [table[m][e]["auroc"] for e in ("e_0.5", "e_tau")]
        out[m] = None if any(x is None or not np.isfinite(x) for x in a) else float(np.mean(a))
    return out


def tie_set(scores: dict, tie: float = TIE) -> list[str]:
    top = max(scores.values())
    return [m for m in U.SIMPLICITY_ORDER if scores[m] >= top - tie - 1e-12]


def decide(pooled: dict, per_direction: dict, tie: float = TIE) -> dict:
    """pooled / per_direction[d]: {metric: {error: {"auroc": x}}}. Returns status, primary_u (or None) and the reasoning."""
    sp = _score(pooled)
    missing = [m for m, v in sp.items() if v is None]
    if missing:
        return {"status": "FAILED_NOT_COMPUTABLE", "primary_u": None, "scores": sp, "reason": f"AUROC not computable for {missing}"}
    ties = tie_set(sp, tie)
    winner = ties[0]
    dirs = {}
    for d, t in per_direction.items():
        sd = _score(t)
        if any(v is None for v in sd.values()):
            return {"status": "FAILED_NOT_COMPUTABLE", "primary_u": None, "scores": sp, "reason": f"direction {d} not computable"}
        dirs[d] = {"scores": sd, "tie_set": tie_set(sd, tie)}
    inconsistent = [d for d, x in dirs.items() if winner not in x["tie_set"]]
    if inconsistent:
        return {"status": "INCONSISTENT", "primary_u": None, "scores": sp, "pooled_tie_set": ties, "pooled_winner": winner,
                "directions": dirs, "reason": f"pooled winner {winner} is not in the tie set of {inconsistent}; human decision required"}
    return {"status": "SELECTED", "primary_u": winner, "scores": sp, "pooled_tie_set": ties, "directions": dirs,
            "reason": "max mean AUROC (pooled); ties within 0.01 broken by the registered simplicity order; consistent in both directions"}


def pooled_tables(dirs: dict, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> tuple[dict, dict]:
    from sklearn.metrics import average_precision_score, roc_auc_score
    vid = np.concatenate([d["_arrays"]["video"] for d in dirs.values()])
    E = {e: np.concatenate([d["_arrays"]["errs"][e] for d in dirs.values()]) for e in ("e_0.5", "e_tau")}
    M = {m: np.concatenate([d["_arrays"]["M"][m] for d in dirs.values()]) for m in U.METRICS}
    table, ci = {}, {}
    uv = np.unique(vid)
    rows = {v: np.flatnonzero(vid == v) for v in uv}
    rng = np.random.default_rng(seed)
    samples = [np.concatenate([rows[v] for v in rng.choice(uv, len(uv), replace=True)]) for _ in range(n_boot)]
    for m in U.METRICS:
        table[m], ci[m] = {}, {}
        for e, ev in E.items():
            ok = 0 < ev.sum() < len(ev)
            table[m][e] = {"auroc": float(roc_auc_score(ev, M[m])) if ok else None,
                           "auprc": float(average_precision_score(ev, M[m])) if ok else None, "error_rate": float(ev.mean())}
            bs = [roc_auc_score(ev[s], M[m][s]) for s in samples if 0 < ev[s].sum() < len(s)] if ok else []
            ci[m][e] = [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))] if bs else None
    return table, ci


def run(study, option: str, n_train: int = N_TRAIN, n_members: int = 5, n_boot: int = N_BOOT) -> dict:
    A, B = split_fold0(study)
    dirs = {"A->B": direction(study, A, B, option, MODEL_SEEDS["A->B"], n_train, n_members),
            "B->A": direction(study, B, A, option, MODEL_SEEDS["B->A"], n_train, n_members)}
    loaded = {study.fold[v] for v in study._feats}
    if loaded - {0}:
        raise Stage0Refused(f"stage 0 loaded videos of folds {sorted(loaded - {0})}")
    pooled, ci = pooled_tables(dirs, n_boot)
    decision = decide(pooled, {d: x["metrics"] for d, x in dirs.items()})
    return {"fold": 0, "folds_loaded": sorted(loaded), "split_seed": SPLIT_SEED, "draw_seed": DRAW_SEED, "model_seeds": MODEL_SEEDS,
            "train_draw_option": option, "n_train": n_train, "n_members": n_members, "n_boot": n_boot, "boot_seed": BOOT_SEED, "tie": TIE,
            "halves_sha256": {"A": hashlib.sha256(",".join(A).encode()).hexdigest(), "B": hashlib.sha256(",".join(B).encode()).hexdigest()},
            "directions": {d: {k: v for k, v in x.items() if k != "_arrays"} for d, x in dirs.items()},
            "pooled": pooled, "pooled_ci95": ci, "decision": decision}


def approved_option(path: str = AMENDMENTS) -> str:
    from safedrive_v4.config import resolve
    am = json.loads(resolve(path).read_text(encoding="utf-8"))
    a1 = am["amendments"]["A1"]
    if a1.get("status") != "APPROVED" or not a1.get("approved_option"):
        raise Stage0Refused("amendment A1 (stage-0 training-draw rules) is not approved; stage 0 does not run")
    return a1["approved_option"]


def main() -> int:
    from safedrive_v4.config import resolve
    from safedrive_v4.n3_07a.data import FrameStudy
    from safedrive_v4.n3_07a.manifest import code_hashes, lock_sha
    option = approved_option()
    out = resolve(ARTIFACT)
    if out.exists():
        raise Stage0Refused(f"{out} exists; stage 0 is run once (delete only with an explicit decision)")
    res = run(FrameStudy(), option)
    res["lock_sha256"] = lock_sha()
    res["code_sha256"] = code_hashes()
    res["artifact_sha256"] = hashlib.sha256(json.dumps(res, sort_keys=True, default=float).encode()).hexdigest()
    out.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(json.dumps(res["decision"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
