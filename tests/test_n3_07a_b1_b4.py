"""E9 B1-B4: stage-0 decision rule and isolation, evaluation (labels, NA, video disjointness), runner (checkpoint, resume,
no duplicates, overwrite guard, manifest / protocol mismatch, leakage stop), analysis (weighted AP = sklearn / nexar_map, Holm,
bootstrap on synthetic data with known answers, reproducibility, NA and exhaustion handling) and protocol-hash consistency."""
from __future__ import annotations

import glob
import json

import numpy as np
import pytest

from src.utils.config import resolve

HAVE = bool(glob.glob(str(resolve("data/processed/features/clean/00063.npz"))))
needs_data = pytest.mark.skipif(not HAVE, reason="no caches")


# ================================================================ pure functions
def test_weighted_ap_equals_sklearn_and_nexar_map():
    from sklearn.metrics import average_precision_score
    from safedrive_v4.n3_07a.evaluation import weighted_ap, weighted_map
    from src.evaluation.metrics import nexar_map
    rng = np.random.default_rng(0)
    for _ in range(30):
        n = 200
        y = (rng.random(n) < 0.3).astype(int)
        s = np.round(rng.random(n), 2)                              # many ties
        w = rng.integers(0, 4, n).astype(float)
        w[y == 1][:1] = 1
        if (w * y).sum() == 0:
            continue
        assert abs(weighted_ap(y, s, w) - average_precision_score(y, s, sample_weight=w)) < 1e-12
        rep = np.repeat(np.arange(n), w.astype(int))
        assert abs(weighted_ap(y, s, w) - average_precision_score(y[rep], s[rep])) < 1e-12
    g = np.array(["h0.5", "h1.0", "h1.5", "neg"] * 60)
    y = (g != "neg").astype(int)
    s = rng.random(len(y)) + 0.3 * y
    assert abs(weighted_map(y, s, g, np.ones(len(y))) - nexar_map(y, s, g, [0.5, 1.0, 1.5])["mAP"]) < 1e-12


def test_holm_and_auc_log2():
    from safedrive_v4.n3_07a.analysis import auc_log2, holm
    assert holm({"a": 0.01, "b": 0.04}) == pytest.approx({"a": 0.02, "b": 0.04})
    assert holm({"a": 0.03, "b": 0.04}) == pytest.approx({"a": 0.06, "b": 0.06})
    assert holm({"a": 0.6, "b": 0.9}) == pytest.approx({"a": 1.0, "b": 1.0})
    b = [100, 200, 400, 800, 1600, 3200]
    assert auc_log2(b, [0.4] * 6) == pytest.approx(0.4)
    assert auc_log2(b, np.log2(b)) == pytest.approx(np.mean([np.log2(100), np.log2(3200)]))
    assert auc_log2(b, [0.4, None, 0.5, 0.5, 0.5, 0.5]) is None


def _tab(scores, err="both"):
    from safedrive_v4.n3_07a.uncertainty import METRICS
    return {m: {"e_0.5": {"auroc": scores.get(m)}, "e_tau": {"auroc": scores.get(m)}} for m in METRICS}


def test_stage0_decision_rule():
    from safedrive_v4.n3_07a.stage0 import decide
    base = {"U-H": 0.70, "U-MI": 0.62, "U-SD": 0.64, "U-MG": 0.70, "U-MGop": 0.66, "U-TV": 0.55}
    d = decide(_tab(base), {"A->B": _tab(base), "B->A": _tab(base)})
    assert d["status"] == "SELECTED" and d["primary_u"] == "U-H"                       # U-H / U-MG tie -> simplicity order
    s2 = {**base, "U-SD": 0.705}
    assert decide(_tab(s2), {"A->B": _tab(s2), "B->A": _tab(s2)})["primary_u"] == "U-H"   # within 0.01 -> tie -> U-H first
    s3 = {**base, "U-SD": 0.75}
    assert decide(_tab(s3), {"A->B": _tab(s3), "B->A": _tab(s3)})["primary_u"] == "U-SD"
    bad_dir = {**base, "U-SD": 0.50, "U-H": 0.80, "U-MG": 0.80}                        # pooled says U-SD, direction B->A disagrees
    d = decide(_tab(s3), {"A->B": _tab(s3), "B->A": _tab(bad_dir)})
    assert d["status"] == "INCONSISTENT" and d["primary_u"] is None
    nan = {**base, "U-TV": None}
    d = decide(_tab(nan), {"A->B": _tab(base), "B->A": _tab(base)})
    assert d["status"] == "FAILED_NOT_COMPUTABLE" and d["primary_u"] is None             # never a substitute


def test_stage0_refuses_without_approval():
    from safedrive_v4.n3_07a.stage0 import Stage0Refused, approved_option
    am = json.loads(resolve("experiments/v4/n3_07a_protocol_amendments.json").read_text(encoding="utf-8"))
    if am["amendments"]["A1"]["status"] != "APPROVED":
        with pytest.raises(Stage0Refused):
            approved_option()


def test_protocol_hash_consistency(tmp_path):
    from safedrive_v4.n3_07a.manifest import ProtocolMismatch, code_hashes, lock_sha
    lock_sha()                                                                          # stored == recomputed
    d = json.loads(resolve("experiments/v4/n3_07a_protocol_lock.json").read_text(encoding="utf-8"))
    d["main"]["seeds"] = 9
    p = tmp_path / "lock.json"
    p.write_text(json.dumps(d, indent=1), encoding="utf-8")
    with pytest.raises(ProtocolMismatch):
        lock_sha(str(p))
    h = code_hashes()
    assert "safedrive_v4/n3_07a/sampler.py" in h and all(len(v) == 64 for v in h.values())


# ================================================================ synthetic run for the analysis
def _fake_run(tmp_path, effect=0.6, seeds=4, folds=(1, 2), na_unit=None, exhaust_unit=None, rng_seed=1, mode="SYNTHETIC"):
    import hashlib
    budgets = [100, 200, 400]
    strategies = ["I1_random", "I2_uncertainty", "I6_unc_div_rar"]
    man = {"mode": mode, "config": {"budgets": budgets, "strategies": strategies}, "primary_u": "U-H"}
    (tmp_path / "run_manifest.json").write_text(json.dumps(man), encoding="utf-8")
    msha = hashlib.sha256((tmp_path / "run_manifest.json").read_bytes()).hexdigest()
    rng = np.random.default_rng(rng_seed)
    for k in folds:
        vids = np.repeat([f"v{k}_{i:03d}" for i in range(60)], 3)
        g = np.array(["h0.5", "h1.0", "h1.5"] * 30 + ["neg"] * 90)
        y = (g != "neg").astype(int)
        for s in range(seeds):
            preds, strat = {}, {}
            for st in strategies:
                evals = []
                for b in budgets:
                    base = rng.normal(size=len(y))
                    if st == "I2_uncertainty":
                        p = base + 0.2 * y + effect * y * (1 + np.log2(b / 100))   # effect 0 = same distribution as random
                    elif st == "I6_unc_div_rar":
                        p = preds[f"I1_random|{b}"].copy()                              # identical to random
                    else:
                        p = base + 0.2 * y
                    preds[f"{st}|{b}"] = p
                    from src.evaluation.metrics import nexar_map
                    m = nexar_map(y, p, g, [0.5, 1.0, 1.5])
                    na = (k, s) == na_unit and b == 200
                    evals.append({"budget": b, "mAP": None if na else m["mAP"], **{f"ap_h{h}": m[f"ap_h{h}"] for h in (0.5, 1.0, 1.5)},
                                  "train_positives": 5, "na_reason": "x" if na else None})
                strat[st] = {"evals": evals, "exhausted_at": 400 if (k, s) == exhaust_unit and st == "I1_random" else None}
            u = {"eval_fold": k, "seed": s, "complete": True, "manifest_sha256": msha, "eval_set_sha256": f"es{k}", "strategies": strat}
            (tmp_path / f"unit_k{k}_s{s}.json").write_text(json.dumps(u), encoding="utf-8")
            np.savez(tmp_path / f"unit_k{k}_s{s}_preds.npz", y=y, g=g, video=vids, **preds)
    return tmp_path


def test_bootstrap_known_answers_and_reproducibility(tmp_path):
    from safedrive_v4.n3_07a.analysis import analyse
    run = _fake_run(tmp_path)
    r1 = analyse(run, n_boot=200)
    q1, q2 = r1["primary"]["Q1"], r1["primary"]["Q2"]
    assert q1["auc"]["estimate"] > 0.1 and q1["auc"]["ci95"][0] > 0 and q1["auc"]["p"] < 0.01        # true effect detected
    assert q2["auc"]["estimate"] == 0 and q2["auc"]["ci95"] == [0.0, 0.0] and q2["auc"]["p"] == 1.0    # identical -> exactly 0
    assert r1["decisions"]["Q1"] == "supported" and r1["decisions"]["Q2"] == "no evidence"
    ps = {"Q1": q1["auc"]["p"], "Q2": q2["auc"]["p"]}
    from safedrive_v4.n3_07a.analysis import holm
    assert q1["auc"]["p_holm"] == pytest.approx(holm(ps)["Q1"])
    assert set(q1["auc"]["per_fold"]) == {1, 2} and set(q1["auc"]["leave_one_fold_out"]) == {1, 2}
    r2 = analyse(run, n_boot=200)
    assert r2["primary"]["Q1"]["auc"]["ci95"] == q1["auc"]["ci95"]                                     # bootstrap reproducible


def test_pilot_decisions_are_labelled(tmp_path):
    from safedrive_v4.n3_07a.analysis import analyse
    r = analyse(_fake_run(tmp_path, mode="PILOT (not evidence)"), n_boot=50)
    assert all(str(v).startswith("PILOT - not evidence") for v in r["decisions"].values())


def test_null_effect_ci_coverage(tmp_path):
    """Under the null (same distribution, independent noise) the 95 % CI should cover 0 in most of 10 independent datasets."""
    from safedrive_v4.n3_07a.analysis import analyse
    cover = 0
    for i in range(10):
        d = tmp_path / f"null{i}"
        d.mkdir()
        r = analyse(_fake_run(d, effect=0.0, rng_seed=100 + i), n_boot=100)["primary"]["Q1"]["auc"]
        cover += r["ci95"][0] <= 0 <= r["ci95"][1]
    assert cover >= 8, cover


def test_na_and_exhaustion_handling(tmp_path):
    from safedrive_v4.n3_07a.analysis import Run, analyse
    run = _fake_run(tmp_path, na_unit=(1, 0), exhaust_unit=(2, 1))
    r = analyse(run, n_boot=50)
    assert "k1s0" in r["primary"]["Q1"]["excluded_units"]["auc"]                       # NA unit excluded and listed
    R = Run(run)
    assert R.common_budgets(R.units[(2, 1)]) == [100, 200]                             # dropped for ALL strategies
    assert R.unit_values(R.units[(2, 1)], "I2_uncertainty")[1] is None                  # final mAP NA after exhaustion
    assert r["exhaustion_units"] == 1


# ================================================================ real data: evaluation, stage 0, runner
@pytest.fixture(scope="module")
def small_study():
    from safedrive_v4.n3_07a.data import FrameStudy
    return FrameStudy(max_videos=80)


@needs_data
def test_eval_set_labels_and_video_disjointness(small_study):
    from safedrive_v4.n3_07a import loop
    from safedrive_v4.n3_07a.evaluation import EvalSet, evaluate
    st = small_study
    es = EvalSet(st, 2)
    for v, t, y, g in zip(es.video, es.t_end, es.y, es.g):
        r = st.recs[v]
        if y == 0:
            assert r.label == 0 and g == "neg"                                        # negatives only from normal clips
        else:
            assert r.label == 1 and abs((r.time_of_event - t) - float(g[1:])) < 1e-6    # positives at event - horizon
    prep = loop.prepare(st, 2, "S", require_blur=False)
    assert not set(prep["cand"].video_id) & set(es.videos)
    assert evaluate(np.zeros(len(es.y)), es, degenerate=True)["mAP"] is None
    with pytest.raises(ValueError):
        EvalSet(st, 0)                                                                 # fold 0 never evaluated in E9


@needs_data
def test_stage0_fold0_only_deterministic_and_complete():
    from safedrive_v4.n3_07a import stage0
    from safedrive_v4.n3_07a.data import FrameStudy
    st = FrameStudy(max_videos=120)
    A, B = stage0.split_fold0(st)
    assert A == stage0.split_fold0(st)[0] and not set(A) & set(B)
    assert all(st.fold[v] == 0 for v in A + B)
    with pytest.raises(stage0.Stage0Refused):
        stage0._track_s(st, [v for v in st.dev if st.fold[v] == 1][:2])
    st2 = FrameStudy(max_videos=120)
    r1 = stage0.run(st2, "spacing_only", n_train=120, n_members=3, n_boot=30)
    assert r1["folds_loaded"] == [0]
    assert set(r1["directions"]) == {"A->B", "B->A"} and all("metrics" in d for d in r1["directions"].values())
    assert r1["decision"]["status"] in ("SELECTED", "INCONSISTENT", "FAILED_NOT_COMPUTABLE")
    r2 = stage0.run(FrameStudy(max_videos=120), "spacing_only", n_train=120, n_members=3, n_boot=30)
    assert json.dumps(r1, sort_keys=True, default=float) == json.dumps(r2, sort_keys=True, default=float)


@needs_data
def test_runner_checkpoint_resume_no_duplicates_and_guards(tmp_path, small_study):
    from safedrive_v4.n3_07a import runner
    from safedrive_v4.n3_07a.manifest import ProtocolMismatch
    kw = dict(folds=[2], seeds=[0, 1], budgets=[20, 40], strategies=["I1_random", "I2_uncertainty"], n_members=3,
              primary_u="U-H", stage0_sha=None, pilot=True, study=small_study, require_blur=False, log=lambda *a: None)
    r = runner.run(tmp_path, **kw)
    assert sorted(r["ran"]) == ["unit_k2_s0", "unit_k2_s1"]
    first = json.loads((tmp_path / "unit_k2_s1.json").read_text())
    r = runner.run(tmp_path, **kw)
    assert r["ran"] == [] and sorted(r["skipped_finished"]) == ["unit_k2_s0", "unit_k2_s1"]             # no duplicate run
    (tmp_path / "unit_k2_s1.json").unlink()
    r = runner.run(tmp_path, **kw)
    assert r["ran"] == ["unit_k2_s1"]                                                                    # resume only the missing one
    again = json.loads((tmp_path / "unit_k2_s1.json").read_text())
    for s in first["strategies"]:
        assert again["strategies"][s]["selected"] == first["strategies"][s]["selected"]
        assert [e["mAP"] for e in again["strategies"][s]["evals"]] == [e["mAP"] for e in first["strategies"][s]["evals"]]
    with pytest.raises(ProtocolMismatch):
        runner.run(tmp_path, **{**kw, "budgets": [20, 60]})                                             # manifest mismatch
    with pytest.raises(ProtocolMismatch):
        runner.run(tmp_path, **{**kw, "overwrite": "unit_k2_s0"})                                       # overwrite without confirm
    with pytest.raises(ProtocolMismatch):
        runner.run(tmp_path / "main", **{**kw, "pilot": False})                                         # main needs stage 0 + registered config
    with pytest.raises(runner.LeakageError):
        runner.run(tmp_path / "f0", **{**kw, "folds": [0]})
    assert not set(small_study._feats) & small_study.held_out
    from safedrive_v4.n3_07a.analysis import analyse
    a = analyse(tmp_path, n_boot=20)
    assert a["units"] == 2 and "Q1" in a["primary"]


@needs_data
def test_runner_stops_on_leakage(small_study):
    from safedrive_v4.n3_07a import loop, runner
    from safedrive_v4.n3_07a.evaluation import EvalSet
    prep = loop.prepare(small_study, 2, "S", require_blur=False)
    es = EvalSet(small_study, 2)
    res = loop.run_unit(small_study, 2, 0, prep, ("I1_random", "I2_uncertainty"), (20, 40), "U-H", 3, True, es)
    runner.validate_unit(res, prep, es, small_study)
    bad = json.loads(json.dumps(res, default=lambda o: None))
    bad["strategies"]["I2_uncertainty"]["selected"][0] = "zzz@00010"
    with pytest.raises(runner.LeakageError):
        runner.validate_unit(bad, prep, es, small_study)
