"""Q5: E9 compatibility check (approved: recompute the needed part in a temporary directory, compare selected frame ids only;
E9 artifacts are READ, never written).

One finished E9 unit (fold k, seed s) is replayed with the NEW pipeline (candidates/dev_pool -> scoring.train(order=reveal order)
-> stage.decide -> scoring.score -> selection.select_batch) and compared with unit_k{k}_s{s}.json, round by round:
  candidates   E9 pool frame ids / order and bit-identical window features (dev_pool)
  seed set     the shared 100-frame seed set
  training     labels and order = E9's label-reveal order; model seed 13000 + s; model identity checked by comparing the new
               model's evaluation-set predictions with the stored E9 predictions (unit_k{k}_s{s}_preds.npz), bit for bit
  stage        new stage COLD_START <-> E9 sampler cold_start flag; tau identical
  selection    selected frame ids AND their order, per round
The replay stops at the first difference and classifies it (data / order / seed / model / stage / sampler); nothing is adjusted to
force a match.

    python -m safedrive_v4.frame_al.e9_compat --fold 1 --seed 0 [--max-budget 3200] [--out <temp dir>]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from safedrive_v4.frame_al import scoring as S  # noqa: E402
from safedrive_v4.frame_al.dev_pool import PoolMismatch, pool_candidates  # noqa: E402
from safedrive_v4.frame_al.selection import select_batch  # noqa: E402
from safedrive_v4.frame_al.stage import Stage, decide  # noqa: E402

E9_DIR = "experiments/v4/e9_main"
STRATEGY_MAP = {"I1_random": "random", "I2_uncertainty": "uh"}


def _sha(x) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def _file_sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _first_diff(a: list, b: list) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def run(study, eval_fold: int = 1, seed: int = 0, strategies=("I1_random", "I2_uncertainty"), max_budget: int | None = None,
        e9_dir: str = E9_DIR) -> dict:
    from safedrive_v4.n3_07a.evaluation import EvalSet
    from safedrive_v4.n3_07a.loop import seeds_for
    from src.utils.config import resolve
    d = resolve(e9_dir)
    up, pp = d / f"unit_k{eval_fold}_s{seed}.json", d / f"unit_k{eval_fold}_s{seed}_preds.npz"
    unit = json.loads(up.read_text(encoding="utf-8"))
    preds = np.load(pp, allow_pickle=False)
    budgets = [b for b in unit["budgets"] if max_budget is None or b <= max_budget]
    sd = seeds_for(eval_fold, seed)
    assert sd == unit["seeds"], "seed keys differ from the E9 unit"
    rep = {"unit": up.name, "inputs": {"unit_json_sha256": _file_sha(up), "preds_npz_sha256": _file_sha(pp),
                                       "run_manifest_sha256": _file_sha(d / "run_manifest.json")},
           "budgets": budgets, "seeds": sd, "strategies": {}, "verdict": None}
    t0 = time.perf_counter()
    try:
        cs, oracle, checks = pool_candidates(study, eval_fold, "S")
    except PoolMismatch as e:
        rep.update(verdict="FAIL", failure={"class": "data", "detail": str(e)})
        return rep
    rep["candidates"] = {**checks, "digest": cs.digest(), "seconds": round(time.perf_counter() - t0, 1)}
    es = EvalSet(study, eval_fold)
    if es.sha != unit["eval_set_sha256"]:
        rep.update(verdict="FAIL", failure={"class": "data", "detail": "evaluation set differs"})
        return rep
    empty = S.TrainingSet([])
    seed_res = select_batch(cs, decide(None, empty), budgets[0], 0, sd["seed_set"], None, None, "uh", frozenset())
    rep["seed_set"] = {"match": seed_res.selected == unit["seed_set"], "n": len(seed_res.selected),
                       "first_diff": _first_diff(seed_res.selected, unit["seed_set"]), "sha256": _sha(seed_res.selected)}
    if not rep["seed_set"]["match"]:
        rep.update(verdict="FAIL", failure={"class": "sampler", "detail": "seed set differs"})
        return rep
    ok_all = True
    for strat in strategies:
        e9 = unit["strategies"][strat]
        arm = STRATEGY_MAP[strat]
        orc = oracle.fork()
        lab = dict(orc.reveal(seed_res.selected, 0))                 # insertion order = reveal order (as E9's `lab`)
        selected = list(seed_res.selected)
        rounds, fail = [], None
        for r, b in enumerate(budgets):
            known = [(f, y) for f, y in lab.items() if y is not None]
            vid = dict(zip(cs.table.frame_id, cs.table.video_id))
            ts = S.TrainingSet([S.TrainingLabel(f, vid[f], y, "accepted", "nexar-interval-v1", "nexar_dev") for f, y in known])
            mv = S.train(ts, cs, seed=sd["model"], order=[f for f, _ in known])
            pe = mv.predict_samples(es.X).mean(0).astype(np.float32)
            ref = preds[f"{strat}|{b}"]
            row = {"budget": b, "n_train": len(known), "train_order_sha256": mv.provenance["training_order_sha256"],
                   "model_version": mv.version, "model_sha256": mv.model_sha256,
                   "eval_predictions_identical": bool(np.array_equal(pe, ref)),
                   "eval_predictions_max_abs_diff": float(np.max(np.abs(pe - ref)))}
            if not row["eval_predictions_identical"]:
                fail = {"class": "model", "round": r, "detail": f"model predictions differ at budget {b}"}
                rounds.append(row)
                break
            if r == len(budgets) - 1:
                rounds.append(row)
                break
            e9r = e9["rounds"][r]
            stg = decide(mv, ts)
            row["stage"] = stg.name
            row["e9_cold_start"] = e9r["cold_start"]
            if stg.name == Stage.FALLBACK:
                fail = {"class": "stage", "round": r, "detail": "new pipeline FALLBACK (single-class model); E9 ranks anyway"}
                rounds.append(row)
                break
            if arm == "uh" and (stg.name == Stage.COLD_START) != bool(e9r["cold_start"]):
                fail = {"class": "stage", "round": r, "detail": f"stage {stg.name} vs E9 cold_start {e9r['cold_start']}"}
                rounds.append(row)
                break
            sc = S.score(mv, cs, stg, ts)
            row["tau"], row["e9_tau"] = sc.tau, e9r["tau"]
            if sc.tau != e9r["tau"]:
                fail = {"class": "model", "round": r, "detail": "tau differs (scores differ)"}
                rounds.append(row)
                break
            res = select_batch(cs, stg, budgets[r + 1] - len(selected), r + 1, sd["selection"], selected, sc, arm,
                               frozenset(), mv)
            ref_ids = e9r["selected_ids"]
            fd = _first_diff(res.selected, ref_ids)
            row.update({"selection_mode": res.selection_mode, "n_selected": len(res.selected), "n_e9": len(ref_ids),
                        "n_match_position": int(sum(a == c for a, c in zip(res.selected, ref_ids))),
                        "same_set": set(res.selected) == set(ref_ids), "first_diff": fd,
                        "selected_sha256": _sha(res.selected), "e9_selected_sha256": _sha(ref_ids)})
            rounds.append(row)
            if fd is not None:
                fail = {"class": "order" if row["same_set"] else "sampler", "round": r,
                        "detail": f"first differing position {fd}"}
                break
            lab.update(orc.reveal(res.selected, r + 1))
            selected += res.selected
        if fail is None and selected != e9["selected"][: len(selected)]:
            fail = {"class": "order", "detail": "cumulative selection order differs"}
        rep["strategies"][strat] = {"arm": arm, "rounds": rounds, "failure": fail,
                                    "n_selected_compared": len(selected) - len(seed_res.selected),
                                    "cumulative_match": fail is None}
        ok_all &= fail is None
    rep["seconds"] = round(time.perf_counter() - t0, 1)
    rep["verdict"] = "PASS" if ok_all else "FAIL"
    return rep


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-budget", type=int, default=None)
    ap.add_argument("--out", default=None, help="output directory (default: a new temporary directory)")
    a = ap.parse_args(argv)
    from safedrive_v4.n3_07a.data import FrameStudy
    rep = run(FrameStudy(), a.fold, a.seed, max_budget=a.max_budget)
    out = Path(a.out or tempfile.mkdtemp(prefix="e9_compat_"))
    if str(out.resolve()).replace("\\", "/").find("experiments/v4/e9_main") >= 0:
        raise SystemExit("refusing to write into the E9 artifact directory")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"q5_k{a.fold}_s{a.seed}.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps({"verdict": rep["verdict"], "seed_set": rep.get("seed_set"), "candidates": rep.get("candidates"),
                      "strategies": {k: {"cumulative_match": v["cumulative_match"], "failure": v["failure"],
                                         "n_selected_compared": v["n_selected_compared"]} for k, v in rep["strategies"].items()},
                      "out": str(out)}, indent=1))


if __name__ == "__main__":
    main()
