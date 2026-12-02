"""E10 analysis code on SYNTHETIC fixtures with known answers (no E10 run; no real data needed except the held-out id list)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from safedrive_v4.frame_al import e10_analysis as A
from safedrive_v4.frame_al import r_runner as R
from src.evaluation.metrics import nexar_map

BUD = (10, 20, 40)
SMALL = {"min_per_fold": 1, "min_total": 1}      # small fixtures (3 seeds / fold); the registered 8 / 32 rule is tested on 40 units
HOR = (0.5, 1.0, 1.5)


def _eval_set(k, n_event=30, n_normal=30, dup=1):
    y, g, v = [], [], []
    for j in range(n_event):
        for h in HOR:
            for _ in range(dup):
                y.append(1), g.append(f"h{h}"), v.append(f"v{k}e{j}")
    for j in range(n_normal):
        for _ in range(3 * dup):
            y.append(0), g.append("neg"), v.append(f"v{k}n{j}")
    return np.array(y, np.int8), np.array(g), np.array(v)


def _unit(k, s, keys, signal, sel, rng_seed, dup=1, exhausted_round=None, na=None, n_event=30, na_common=(), na_reason=None):
    """signal[arm][budget] = separation of the scores; sel[arm] = cumulative selected ids (len BUD[-1])."""
    y, g, v = _eval_set(k, n_event=n_event, n_normal=n_event, dup=dup)
    rng = np.random.default_rng(rng_seed)
    base_noise = rng.normal(0, 1, len(y) // dup)
    noise = np.repeat(base_noise, dup) if dup > 1 else base_noise
    preds = {"y": y, "g": g, "video": v}
    arms = {}
    for arm in A.ARMS:
        evals = []
        for b in BUD:
            p = (noise + y * signal[arm][b]).astype(np.float32)
            preds[f"{arm}|{b}"] = p
            m = nexar_map(y, p.astype(float), g, list(HOR))
            e = {"budget": b, "mAP": m["mAP"], **{f"ap_h{h}": m[f"ap_h{h}"] for h in HOR}, "train_positives": b // 5,
                 "videos_covered": b, "na_reason": None}
            if na and (arm, b) in (na if isinstance(na, list) else [na]):
                e["mAP"], e["na_reason"] = None, na_reason or "degenerate model: single-class training set"
            if b in na_common:                                   # common seed set without dangerous frame (all arms)
                e["mAP"], e["train_positives"] = None, 0
                e["na_reason"] = na_reason or "degenerate model: single-class training set"
            evals.append(e)
        rounds = []
        for r in range(1, len(BUD)):
            ids = sel[arm][BUD[r - 1]:BUD[r]]
            rounds.append({"round": r, "stage": "U_H", "selection_mode": "X", "selected_ids": ids,
                           "exhausted": exhausted_round == r, "shortfall": 0, "dangerous_selected": 1, "unknown_selected": 0})
        arms[arm] = {"rounds": rounds, "evals": evals, "selected": sel[arm]}
    return {"label": "SYNTHETIC", "mode": "SYNTHETIC", "eval_fold": k, "seed": s, "seed_keys": keys, "budgets": list(BUD),
            "arms": list(A.ARMS), "label_definition": "nexar-interval-v1", "candidate_digest": f"pool{k}",
            "eval_set_sha256": f"eval{k}", "arms_results": arms, "_eval_predictions": preds}


def _selections(k, s, overlap: str):
    common = [f"c{k}_{s}_{i}@00010" for i in range(BUD[0])]
    if overlap == "identical":
        tp = uh = common + [f"x{k}_{s}_{i}@00010" for i in range(BUD[-1] - BUD[0])]
    elif overlap == "high":          # 38 / 40 shared at 40 -> J = 38/42 = 0.905
        rest = [f"x{k}_{s}_{i}@00010" for i in range(BUD[-1] - BUD[0] - 2)]
        tp, uh = common + rest + ["t1@1", "t2@1"], common + rest + ["u1@1", "u2@1"]
    else:                            # disjoint after the seed set -> J = 10 / 70
        tp = common + [f"t{k}_{s}_{i}@00010" for i in range(BUD[-1] - BUD[0])]
        uh = common + [f"u{k}_{s}_{i}@00010" for i in range(BUD[-1] - BUD[0])]
    rnd = common + [f"r{k}_{s}_{i}@00010" for i in range(BUD[-1] - BUD[0])]
    return {"random": rnd, "top_p": tp, "uh": uh}


def build(tmp, seeds=(0, 1, 2), signal=None, overlap="disjoint", dup=1, tweak=None, n_event=30):
    signal = signal or {"random": {10: 0.5, 20: 1.0, 40: 1.5}, "top_p": {10: 0.5, 20: 1.2, 40: 1.8},
                        "uh": {10: 0.5, 20: 2.0, 40: 3.0}}
    units = {}
    for k in (1, 2, 3, 4):
        for s in seeds:
            key = f"k{k}_s{s}"
            units[key] = {"seed_set": 1000 + 10 * k + s, "selection": 2000 + 10 * k + s, "model": 3000 + s}
            u = _unit(k, s, units[key], signal, _selections(k, s, overlap if isinstance(overlap, str) else overlap(k, s)),
                      100 * k + s, dup, n_event=n_event, **(tweak(k, s) if tweak else {}))
            R.write_unit(u, tmp)
    return {"units": units}


def load(tmp, manifest, **kw):
    return A.load_run(tmp, manifest, expect_mode="SYNTHETIC", heldout_ids=frozenset(), budgets=BUD, **kw)


# ------------------------------------------------------------------ metrics
def test_auc_final_and_weighted_map_parity(tmp_path):
    man = build(tmp_path)
    run = load(tmp_path, man)
    u = run.units[(1, 0)]
    for arm in A.ARMS:
        ev = [e["mAP"] for e in u["json"]["arms_results"][arm]["evals"]]
        x = np.log2(BUD)
        assert run.unit_values(u, arm) == pytest.approx((np.trapezoid(ev, x) / (x[-1] - x[0]), ev[-1]))
        w = np.ones(len(u["preds"]["y"]))
        assert run.unit_values(u, arm, w) == pytest.approx(run.unit_values(u, arm), abs=1e-12)    # weighted == stored nexar_map


def test_paired_differences_and_estimand(tmp_path):
    man = build(tmp_path)
    run = load(tmp_path, man)
    d = run.diffs(run.all_values(), "uh", "random")
    manual = np.mean([np.mean([d[(k, s)][0] for s in (0, 1, 2)]) for k in (1, 2, 3, 4)])   # mean over folds of seed means
    assert run.estimate(d)["auc"] == pytest.approx(manual)


# ------------------------------------------------------------------ bootstrap
def test_bootstrap_completes_exactly_10000_replicates(tmp_path):
    man = build(tmp_path, seeds=(0, 1))
    res = A.analyse(load(tmp_path, man), label="SYNTHETIC", **SMALL)
    assert res["bootstrap"]["n_boot"] == 10_000 and res["bootstrap"]["seed"] == 20261201
    for fam in ("primary", "secondary"):
        for r in res[fam].values():
            assert r["n_boot_completed"] == 10_000 and r["seed_only"]["n_boot_completed"] == 10_000
            assert all(f["n_boot_completed"] == 10_000 for f in r["per_fold"].values())
            assert r["unit_values_lost_in_replicates"] == 0


def test_bootstrap_is_reproducible_by_seed(tmp_path):
    man = build(tmp_path)
    run = load(tmp_path, man)
    a, b = A.analyse(run, n_boot=300, label="S", **SMALL), A.analyse(run, n_boot=300, label="S", **SMALL)
    assert json.dumps(a, default=float) == json.dumps(b, default=float)
    c = A.analyse(run, n_boot=300, seed=1, label="S", **SMALL)
    assert c["primary"]["P2"]["ci95"] != a["primary"]["P2"]["ci95"]


def test_lost_unit_values_inside_replicates_are_a_protocol_gap(tmp_path):
    man = build(tmp_path, n_event=3)                 # tiny evaluation set: some resamples contain no event video
    with pytest.raises(A.E10ProtocolGap, match="not computable inside bootstrap"):
        A.analyse(load(tmp_path, man), n_boot=300, label="S", **SMALL)


def test_known_answers_and_holm(tmp_path):
    same = {"random": {10: 0.5, 20: 1.0, 40: 1.5}, "top_p": {10: 0.5, 20: 2.0, 40: 3.0}, "uh": {10: 0.5, 20: 2.0, 40: 3.0}}
    man = build(tmp_path, signal=same)
    res = A.analyse(load(tmp_path, man), n_boot=500, label="S", **SMALL)
    p1, p2 = res["primary"]["P1"], res["primary"]["P2"]
    assert p1["estimate"] == 0 and p1["ci95"] == [0.0, 0.0] and p1["p"] == 1.0 and p1["decision"] == "no evidence"
    assert p2["estimate"] > 0 and p2["ci95"][0] > 0 and p2["decision"] == "supported"
    from safedrive_v4.n3_07a.analysis import holm
    assert {q: r["p_holm"] for q, r in res["primary"].items()} == holm({q: r["p"] for q, r in res["primary"].items()})
    assert set(res["primary"]) == {"P1", "P2"} and set(res["secondary"]) == {"S1", "F1", "F2", "F3"}   # Holm only within P1/P2
    assert holm({"a": 0.01, "b": 0.04}) == {"a": 0.02, "b": 0.04}


# ------------------------------------------------------------------ overlap rule
def test_overlap_rule_marks_p1_not_identifiable_even_with_a_large_effect(tmp_path):
    man = build(tmp_path, overlap="high")                 # uh effect >> top_p in the scores, but selections overlap 90.5 %
    run = load(tmp_path, man)
    ov = run.overlap()
    assert ov["J"] == pytest.approx(38 / 42) and ov["above_threshold"] and ov["P1_status"] == "NOT_IDENTIFIABLE"
    res = A.analyse(run, n_boot=300, label="S", **SMALL)
    p1 = res["primary"]["P1"]
    assert res["overlap_evaluated_before_effects"] and p1["decision"] == "NOT_IDENTIFIABLE"
    assert p1["decision_statistical_descriptive_only"] == "supported" and "no equivalence" in p1["note"]
    assert res["primary"]["P2"]["decision"] == "supported"                          # P2 unaffected by the rule


def test_overlap_median_and_threshold_is_strict(tmp_path):
    man = build(tmp_path, overlap=lambda k, s: "identical" if k <= 2 else "disjoint")
    ov = load(tmp_path, man).overlap()
    Js = sorted(v["J"] for v in ov["J_per_unit"].values())
    assert ov["J"] == pytest.approx(np.median(Js)) and ov["J_per_fold_mean"]["1"] == 1.0
    assert ov["J_cumulative_per_budget"]["10"] == 1.0                               # shared seed set
    man2 = build(tmp_path / "b", overlap="disjoint")
    ov2 = load(tmp_path / "b", man2).overlap()
    assert ov2["J"] == pytest.approx(10 / 70) and ov2["P1_status"] == "DECIDABLE"


# ------------------------------------------------------------------ shortfall / missing / NA
def test_shortfall_drops_the_point_and_later_for_all_arms(tmp_path):
    man = build(tmp_path, tweak=lambda k, s: {"exhausted_round": 2} if (k, s) == (2, 1) else {})
    run = load(tmp_path, man)
    u = run.units[(2, 1)]
    assert run.common_budgets(u) == [10, 20] and run.exhausted_at(u)["uh"] == 40
    for arm in A.ARMS:
        auc, final = run.unit_values(u, arm)
        assert final is None and auc is not None
    res = A.analyse(run, n_boot=200, label="S", **SMALL)
    assert res["secondary"]["F2"]["excluded_units"] == ["k2_s1"] and res["primary"]["P2"]["excluded_units"] == []
    assert "k2_s1" in res["exhaustion"] and res["overlap"]["J_per_unit"]["k2_s1"]["budget"] == 20


def test_missing_or_extra_units_are_never_silently_ignored(tmp_path):
    man = build(tmp_path)
    (tmp_path / "r_unit_k3_s2.json").unlink()
    with pytest.raises(A.E10InputError, match="missing"):
        load(tmp_path, man)
    man2 = build(tmp_path / "b")
    man2["units"].pop("k1_s0")
    with pytest.raises(A.E10InputError, match="unexpected"):
        load(tmp_path / "b", man2)


def test_g1_all_units_valid(tmp_path):
    man = build(tmp_path)
    res = A.analyse(load(tmp_path, man), n_boot=100, label="S", **SMALL)
    assert res["units_registered"] == res["units_valid"] == 12 and res["units_na_common_seed"] == 0 and res["na_common_seed"] == []


def test_g1_one_common_seed_na_unit_is_excluded_synchronously(tmp_path):
    man = build(tmp_path, tweak=lambda k, s: {"na_common": (10,)} if (k, s) == (4, 0) else {})
    run = load(tmp_path, man)
    res = A.analyse(run, n_boot=100, label="S", **SMALL)
    assert res["units_registered"] == 12 and res["units_valid"] == 11 and res["units_na_common_seed"] == 1
    na = res["na_common_seed"][0]
    assert (na["unit"], na["fold"], na["seed"], na["status"], na["na_budgets"]) == ("k4_s0", 4, 0, "NA_COMMON_SEED", [10])
    assert "dangerous" in na["reason"] and res["valid_units_per_fold"] == {"1": 3, "2": 3, "3": 3, "4": 2}
    for fam in ("primary", "secondary"):
        for r in res[fam].values():
            assert r["n_units"] == 11 and "k4_s0" not in r["excluded_units"]           # excluded for every arm / pair at once
    assert len(res["overlap"]["J_per_unit"]) == 12                                       # overlap keeps every registered unit
    assert res["descriptive"]["uh"]["per_budget"]["10"]["mAP"]["n"] == 11                # denominator reported
    assert res["descriptive"]["uh"]["per_budget"]["10"]["n_units_at_budget"] == 12
    assert res["descriptive"]["uh"]["per_budget"]["10"]["train_positives"]["n"] == 12    # still defined -> kept


def test_g1_bootstrap_uses_only_valid_units_and_never_replaces_seeds(tmp_path):
    """Excluding the NA unit gives exactly the analysis of a run in which that unit's seed simply does not exist."""
    m1 = build(tmp_path / "a", tweak=lambda k, s: {"na_common": (10,)} if (k, s) == (2, 1) else {})
    r1 = A.analyse(load(tmp_path / "a", m1), n_boot=300, label="S", **SMALL)
    m2 = build(tmp_path / "b")
    (tmp_path / "b" / "r_unit_k2_s1.json").unlink()
    (tmp_path / "b" / "r_unit_k2_s1_preds.npz").unlink()
    m2["units"].pop("k2_s1")
    r2 = A.analyse(load(tmp_path / "b", m2), n_boot=300, label="S", **SMALL)
    for fam in ("primary", "secondary"):
        for q in r1[fam]:
            assert r1[fam][q]["estimate"] == r2[fam][q]["estimate"] and r1[fam][q]["ci95"] == r2[fam][q]["ci95"]
    assert m1["units"]["k2_s1"] == {"seed_set": 1021, "selection": 2021, "model": 3001}         # seed keys untouched


def test_g1_several_common_na_units(tmp_path):
    bad = {(1, 0), (3, 2), (4, 1)}
    man = build(tmp_path, tweak=lambda k, s: {"na_common": (10, 20)} if (k, s) in bad else {})
    res = A.analyse(load(tmp_path, man), n_boot=100, label="S", **SMALL)
    assert res["units_valid"] == 9 and sorted(x["unit"] for x in res["na_common_seed"]) == ["k1_s0", "k3_s2", "k4_s1"]
    assert all(x["na_budgets"] == [10, 20] for x in res["na_common_seed"])


def test_g1_na_in_one_arm_only_is_a_protocol_error(tmp_path):
    man = build(tmp_path, tweak=lambda k, s: {"na": ("uh", 10)} if (k, s) == (4, 0) else {})
    with pytest.raises(A.E10ProtocolGap, match="not covered by the G1 rule"):
        A.analyse(load(tmp_path, man), n_boot=50, label="S", **SMALL)


def test_g1_non_identical_na_across_arms_is_a_protocol_error(tmp_path):
    man = build(tmp_path, tweak=lambda k, s: {"na_common": (10,), "na": [("uh", 20)]} if (k, s) == (4, 0) else {})
    with pytest.raises(A.E10ProtocolGap, match="not covered by the G1 rule"):
        A.analyse(load(tmp_path, man), n_boot=50, label="S", **SMALL)


def test_g1_na_not_starting_at_the_seed_budget_or_other_reason_is_an_error(tmp_path):
    man = build(tmp_path, tweak=lambda k, s: {"na_common": (20,)} if (k, s) == (4, 0) else {})
    with pytest.raises(A.E10ProtocolGap):
        A.analyse(load(tmp_path, man), n_boot=50, label="S", **SMALL)
    man2 = build(tmp_path / "b", tweak=lambda k, s: {"na_common": (10,), "na_reason": "horizon(s) [0.5] without both classes"}
                 if (k, s) == (4, 0) else {})
    with pytest.raises(A.E10ProtocolGap):
        A.analyse(load(tmp_path / "b", man2), n_boot=50, label="S", **SMALL)


def test_g1_a_fold_without_valid_units_stops_the_analysis(tmp_path):
    man = build(tmp_path, tweak=lambda k, s: {"na_common": (10,)} if k == 3 else {})
    with pytest.raises(A.E10InsufficientValidUnits, match="INSUFFICIENT_VALID_UNITS"):
        A.analyse(load(tmp_path, man), n_boot=50, label="S", **SMALL)
    with pytest.raises(A.E10ProtocolGap, match="no valid unit"):
        A.Run(load(tmp_path, man).units, BUD, frozenset((3, s) for s in (0, 1, 2)))     # backstop inside Run


def test_g2_prediction_keys_must_match_arm_and_budget(tmp_path):
    import hashlib
    man = build(tmp_path)
    p = tmp_path / "r_unit_k1_s0_preds.npz"
    z = dict(np.load(p))
    z["uh|9999"] = z.pop("uh|40")
    np.savez_compressed(p, **z)
    body = json.loads((tmp_path / "r_unit_k1_s0.json").read_text())
    body["eval_predictions_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    (tmp_path / "r_unit_k1_s0.json").write_text(json.dumps(body))
    with pytest.raises(A.E10InputError, match="keys"):
        load(tmp_path, man)


# ------------------------------------------------------------------ statistical unit
def test_videos_not_frames_are_the_resampling_unit(tmp_path):
    """Duplicating every evaluation window inside its video leaves AP and the video-level bootstrap unchanged; a frame-level
    bootstrap would change the CI."""
    m1, m2 = build(tmp_path / "a"), build(tmp_path / "b", dup=2)
    r1 = A.analyse(load(tmp_path / "a", m1), n_boot=300, label="S", **SMALL)
    r2 = A.analyse(load(tmp_path / "b", m2), n_boot=300, label="S", **SMALL)
    for q in ("P1", "P2"):
        assert r1["primary"][q]["estimate"] == pytest.approx(r2["primary"][q]["estimate"], abs=1e-12)
        assert r1["primary"][q]["ci95"] == pytest.approx(r2["primary"][q]["ci95"], abs=1e-12)


# ------------------------------------------------------------------ integrity
def test_held_out_and_inconsistent_inputs_are_refused(tmp_path):
    man = build(tmp_path)
    with pytest.raises(A.E10InputError, match="held-out"):
        A.load_run(tmp_path, man, expect_mode="SYNTHETIC", heldout_ids=frozenset({"v1e0"}), budgets=BUD)
    with pytest.raises(A.E10InputError, match="requires the registered provenance"):
        A.load_run(tmp_path, man, expect_mode="OFFICIAL", heldout_ids=frozenset(), budgets=BUD)
    first = tmp_path / "r_unit_k2_s0.json"
    original = first.read_text()
    first.write_text(json.dumps({**json.loads(original), "mode": "READINESS"}))
    with pytest.raises(A.E10InputError, match="mode"):
        load(tmp_path, man)
    first.write_text(original)
    bad = json.loads(json.dumps(man))
    bad["units"]["k1_s0"]["model"] = 9
    with pytest.raises(A.E10InputError, match="seed keys"):
        load(tmp_path, bad)
    p = tmp_path / "r_unit_k1_s0_preds.npz"
    p.write_bytes(p.read_bytes() + b"x")
    with pytest.raises(A.E10InputError, match="sha256"):
        load(tmp_path, man)


def test_never_writes_into_protected_directories(tmp_path):
    from src.utils.config import resolve
    for d in ("experiments/v4/e9_main/x", "experiments/v4/pre_e10_diagnostic/x", "experiments/v4/e10_preregistration/x"):
        with pytest.raises(SystemExit):
            A.write_analysis({}, resolve(d))
    assert A.write_analysis({"label": "S"}, tmp_path / "out").exists()


# ------------------------------------------------------------------ amendment 2: minimum valid units (8 / fold, 32 total)
SEEDS10 = tuple(range(10))


@pytest.mark.parametrize("valid,ok", [((10, 10, 10, 10), True), ((8, 8, 8, 8), True), ((8, 8, 8, 7), False),
                                      ((7, 9, 8, 8), False), ((8, 10, 10, 10), True), ((10, 10, 10, 2), False)])
def test_min_valid_rule_table(valid, ok):
    r = A.check_min_valid(dict(zip((1, 2, 3, 4), valid)), {k: 10 for k in (1, 2, 3, 4)})
    assert r["ok"] is ok and r["valid_total"] == sum(valid) and (r["min_per_fold"], r["min_total"]) == (8, 32)
    assert set(r["folds_failing"]) == {str(k) for k, v in zip((1, 2, 3, 4), valid) if v < 8}


def _na_units(spec):
    """spec: {fold: number of NA_COMMON_SEED units (seeds 0..n-1)}"""
    return lambda k, s: {"na_common": (10,)} if s < spec.get(k, 0) else {}


@pytest.mark.parametrize("spec,valid", [({}, 40), ({1: 2, 2: 2, 3: 2, 4: 2}, 32), ({2: 2}, 38)])
def test_min_valid_passes_with_the_registered_thresholds(tmp_path, spec, valid):
    man = build(tmp_path, seeds=SEEDS10, tweak=_na_units(spec))
    res = A.analyse(load(tmp_path, man), n_boot=20, label="S")                         # registered defaults 8 / 32
    assert res["units_registered"] == 40 and res["units_valid"] == valid and res["min_valid_check"]["ok"]
    assert sorted(x["unit"] for x in res["na_common_seed"]) == sorted(f"k{k}_s{s}" for k, n in spec.items() for s in range(n))


@pytest.mark.parametrize("spec,valid,failing", [({1: 2, 2: 2, 3: 2, 4: 3}, 31, {"4"}), ({1: 3, 2: 1, 3: 2, 4: 2}, 32, {"1"})])
def test_insufficient_valid_units_stops_before_bootstrap(tmp_path, monkeypatch, spec, valid, failing):
    man = build(tmp_path, seeds=SEEDS10, tweak=_na_units(spec))
    run = load(tmp_path, man)
    monkeypatch.setattr(A.Run, "bootstrap", lambda *a, **k: (_ for _ in ()).throw(AssertionError("bootstrap must not run")))
    with pytest.raises(A.E10InsufficientValidUnits) as ei:
        A.analyse(run, n_boot=20, label="S")
    rep = ei.value.report
    assert ei.value.code == "INSUFFICIENT_VALID_UNITS" and rep["status"] == "INSUFFICIENT_VALID_UNITS"
    assert rep["units_valid"] == valid and rep["units_registered"] == 40 and set(rep["min_valid_check"]["folds_failing"]) == failing
    for f in failing:
        assert rep["min_valid_check"]["folds_failing"][f]["na"] == spec[int(f)]
    assert "NOT evidence" in rep["note"] and "primary" not in rep and "secondary" not in rep        # no hypothesis test
    assert rep["descriptive"]["uh"]["per_budget"]["10"]["mAP"]["n"] == valid                      # denominators kept
    assert len(rep["overlap"]["J_per_unit"]) == 40
    assert sorted(x["unit"] for x in rep["na_common_seed"]) == sorted(f"k{k}_s{s}" for k, n in spec.items() for s in range(n))
    assert man["units"] == {f"k{k}_s{s}": {"seed_set": 1000 + 10 * k + s, "selection": 2000 + 10 * k + s, "model": 3000 + s}
                            for k in (1, 2, 3, 4) for s in SEEDS10}                                  # no seed replaced
    out = A.write_insufficient_report(ei.value, tmp_path / "out")
    assert json.loads(out.read_text())["status"] == "INSUFFICIENT_VALID_UNITS"
