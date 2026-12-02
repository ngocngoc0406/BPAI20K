"""PRE-E10 diagnostic module (safedrive_v4/frame_al/pre_e10_diagnostic.py). The stored diagnostic results are only read."""
from __future__ import annotations

import hashlib
import json
import shutil

import numpy as np
import pandas as pd
import pytest

from safedrive_v4.frame_al import candidates as C
from safedrive_v4.frame_al import pre_e10_diagnostic as D
from safedrive_v4.frame_al import scoring as S
from safedrive_v4.frame_al.selection import select_batch
from safedrive_v4.frame_al.stage import Stage, decide
from safedrive_v4.n3_07a.labels import label_of

DIAG = "experiments/v4/pre_e10_diagnostic"


def _r(p):
    from src.utils.config import resolve
    return resolve(p)


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def e9_hashes():
    files = [_r(f"experiments/v4/e9_main/{n}") for n in ("run_manifest.json", "unit_k1_s0.json", "analysis.json")]
    before = [_sha(p) for p in files]
    yield files, before
    assert [_sha(p) for p in files] == before                     # E9 artifacts never modified by these tests


@pytest.fixture(scope="module")
def setup(e9_hashes):
    from safedrive_v4.n3_07a.data import FrameStudy
    study = FrameStudy()
    ev = [v for v in sorted(study.dev) if study.recs[v].label == 1][:25]
    nm = [v for v in sorted(study.dev) if study.recs[v].label == 0][:25]
    cand = C.from_dev_cache(study, ev + nm)
    st = study.status_table(cand.table)
    known = [(f, v, label_of(st[f])) for f, v in zip(cand.table.frame_id, cand.table.video_id) if label_of(st[f]) is not None]
    ts = S.TrainingSet([S.TrainingLabel(f, v, 1, "accepted", "nexar-interval-v1", "nexar_dev") for f, v, y in known if y == 1][:14]
                       + [S.TrainingLabel(f, v, 0, "accepted", "nexar-interval-v1", "nexar_dev") for f, v, y in known if y == 0][:150])
    mv = S.train(ts, cand)
    stg = decide(mv, ts)
    assert stg.name == Stage.U_H
    return cand, mv, stg, S.score(mv, cand, stg, ts), [x.frame_id for x in ts.labels]


def test_overlap_counts():
    o = D._overlap(["a", "b", "c"], ["b", "c", "d", "e"])
    assert (o["intersection"], o["only_a"], o["only_b"]) == (2, 1, 2) and o["jaccard"] == pytest.approx(2 / 5)
    assert D._overlap([], [])["jaccard"] is None and D._overlap(["x"], ["x"])["identical_set"]


def test_paired_round_bins_ranks_and_batches(setup):
    cand, mv, stg, sc, labelled = setup
    actual = select_batch(cand, stg, 120, 1, 9, labelled, sc, "uh", frozenset(), mv).selected
    r = D.paired_round(cand, sc, labelled, 1, 9, 120, stg, mv, actual)
    assert sum(b["n_feasible"] for b in r["bins"]) == r["n_feasible"]                 # bins partition the feasible pool
    assert sum(b["top_p_selected"] for b in r["bins"]) == r["batch_constrained"]["n_a"] == 120
    assert sum(b["uh_selected"] for b in r["bins"]) == r["batch_constrained"]["n_b"] == 120
    bc = r["batch_constrained"]
    assert bc["intersection"] + bc["only_a"] == 120 and len(r["only_top_p_frames"]) == min(bc["only_a"], 50)
    assert -1 <= r["kendall_rank"] <= r["spearman_rank"] + 1e-9 <= 1 + 1e-9
    assert r["n_feasible_p_above_0_5"] > 0 and not bc["identical_set"]                   # this state has p > 0.5 frames
    hi = [b for b in r["bins"] if b["bin"][0] >= 0.7][0]
    assert hi["top_p_selected"] >= hi["uh_selected"]                                     # Top-p takes the p ~ 1 frames
    with pytest.raises(AssertionError):
        D.paired_round(cand, sc, labelled, 1, 9, 120, stg, mv, actual[::-1])             # replay must reproduce the batch


def test_math_check_monotone_below_half_and_clipping():
    from safedrive_v4.n3_07a.uncertainty import metrics
    p = np.array([1e-9, 5e-7, 1e-4, 0.01, 0.2, 0.49, 0.51, 0.9, 0.999])
    t = pd.DataFrame({"p_mean": p, "U-H": metrics(np.tile(p, (5, 1)))["U-H"]})
    m = D.math_check([t])["per_table"][0]
    assert m["monotone_violations_below_0_5"] == 0
    assert m["n_p_below_eps_clipped"] == 2 and m["pairs_equal_uh_distinct_p_below_0_5"] == 1    # 1e-9 and 5e-7 tie
    assert m["n_below_0_5"] == 6


def test_the_runner_path_of_the_diagnostic_can_no_longer_execute(monkeypatch, e9_hashes, e10_boundary):
    """The stored PRE-E10 results are frozen. Its re-run path calls the runner in READINESS mode, which is now checks-only."""
    from safedrive_v4.n3_07a.data import FrameStudy
    monkeypatch.setattr(D, "READINESS_CFG", {**D.READINESS_CFG, "max_videos": 60})
    with pytest.raises(D.R.E10NotRegistered):
        D.trace_readiness(FrameStudy)
    assert e10_boundary == []


def test_trace_marks_labelled_candidates(monkeypatch, e9_hashes):
    """Marking logic only: the trajectory is a fixture (known positives first), not produced by the runner."""
    from safedrive_v4.frame_al.heldout_guard import heldout_ids
    from safedrive_v4.n3_07a.data import FrameStudy
    monkeypatch.setattr(D, "READINESS_CFG", {**D.READINESS_CFG, "max_videos": 260, "budgets": (50, 150, 300), "trace_after": 300})

    def fixture_trajectory(study, fold, seed, keys, budgets, arms, prepared):
        cs, oracle, _ = prepared
        lab = oracle.fork().reveal(list(cs.table.frame_id), 0)
        pos = [f for f in cs.table.frame_id if lab[f] == 1][:40]
        neg = [f for f in cs.table.frame_id if lab[f] == 0][::7][: 300 - len(pos)]
        return {"arms_results": {"uh": {"selected": pos + neg}}}

    monkeypatch.setattr(D.R, "run_unit", fixture_trajectory)
    tr = D.trace_readiness(FrameStudy)
    assert tr["n_in_training_set"] + tr["n_unlabelled"] == tr["n_p_above_0_5"] == len(tr["rows"])
    assert all(isinstance(r["in_training_set"], bool) and r["oracle_status"] for r in tr["rows"])
    assert not {r["video_id"] for r in tr["rows"]} & heldout_ids()


def test_summary_is_reproducible_from_the_stored_units(tmp_path):
    src = _r(DIAG)
    stored = src / "summary.json"
    before = {p.name: _sha(p) for p in src.rglob("*.json")}
    shutil.copytree(src / "units", tmp_path / "units")
    s = D.summarise(str(tmp_path))
    assert json.loads(json.dumps(s, default=float)) == json.loads(stored.read_text())    # identical to the stored summary
    assert (tmp_path / "summary.json").read_bytes() == stored.read_bytes()                # byte-identical file
    assert {p.name: _sha(p) for p in src.rglob("*.json")} == before                      # stored results untouched


def test_stored_results_contain_no_held_out_video():
    from safedrive_v4.frame_al.heldout_guard import heldout_ids
    ho = heldout_ids()
    vids = set()
    for p in (_r(DIAG) / "units").glob("*.json"):
        u = json.loads(p.read_text())
        for traj in ("paired_uh_trajectory", "paired_top_p_trajectory"):
            for x in u[traj]:
                vids |= {f.split("@")[0] for f in x.get("only_top_p_frames", []) + x.get("only_uh_frames", [])}
    tr = json.loads((_r(DIAG) / "trace_p_above_0_5.json").read_text())
    vids |= {r["video_id"] for r in tr["rows"]}
    assert vids and not vids & ho


def test_diagnostic_is_labelled_exploratory_not_confirmatory():
    assert "exploratory" in D.LABEL and "not E10" in D.LABEL and "not evidence" in D.LABEL
    d = _r(DIAG)
    assert json.loads((d / "config.json").read_text())["label"] == D.LABEL
    assert json.loads((d / "summary.json").read_text())["label"] == D.LABEL
    assert all(json.loads(p.read_text())["label"] == D.LABEL for p in (d / "units").glob("*.json"))
    doc = _r("docs/SAFEDRIVE_V4_PRE_E10_UH_TOPP_DIAGNOSTIC.md").read_text(encoding="utf-8")
    assert "THĂM DÒ" in doc and "không phải** bằng chứng" in doc


def test_never_writes_into_e9(tmp_path):
    with pytest.raises(SystemExit):
        D.main(["--out", str(_r("experiments/v4/e9_main/diag")), "--folds", "1", "--seeds", "0"])
