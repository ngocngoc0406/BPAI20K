"""Synthetic tests for N3-07A steps 3 and 5 (no Nexar data)."""
import csv

import numpy as np
import pandas as pd

from safedrive_v4.n3_ext import k3_validation as K
from safedrive_v4.n3_ext.similar import SimilarFrames


def test_similar_excludes_same_video_and_ranks():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 8))
    X[10] = X[0] + 1e-3                       # near-duplicate in another video
    X[1] = X[0]                               # identical but same video -> excluded
    vids = [f"v{i // 2}" for i in range(50)]  # 0 and 1 share video v0
    sf = SimilarFrames(X, [f"f{i}" for i in range(50)], vids)
    res = sf.query("f0", 3)
    assert res[0][0] == "f10"
    assert all(f != "f1" for f, _ in res)
    assert len(sf.query_many(["f0", "f2"], k=5)) == 5


def _frames(n=60):
    return pd.DataFrame({"frame_id": [f"{i:05d}@00010" for i in range(n)], "video_id": [f"{i:05d}" for i in range(n)],
                         "t": np.ones(n), "frame_index": np.arange(n)})


def test_k3_batch_is_blind_and_balanced(tmp_path):
    fr = _frames()
    hard = np.arange(60) % 2 == 0
    g = pd.DataFrame({"night": hard, "small_far": ~hard})
    info = K.build_batch(fr, g, hard, 40, 1, "salt", tmp_path)
    assert info == {"n": 40, "hard": 20}
    sheet = (tmp_path / "annotator_sheet.csv").read_text(encoding="utf-8")
    assert "hard" not in sheet.splitlines()[0] and "00001" not in sheet     # no stratum, no raw video id
    rows = list(csv.DictReader(open(tmp_path / "annotator_sheet.csv", encoding="utf-8")))
    assert [r["task_id"] for r in rows] == sorted(r["task_id"] for r in rows)


def test_k3_analyse_perfect_agreement(tmp_path):
    fr = _frames()
    hard = np.arange(60) % 2 == 0
    g = pd.DataFrame({"night": hard, "small_far": ~hard})
    K.build_batch(fr, g, hard, 40, 1, "salt", tmp_path)
    import json
    key = json.loads((tmp_path / "coordinator_key.json").read_text(encoding="utf-8"))["tasks"]
    rows = list(csv.DictReader(open(tmp_path / "annotator_sheet.csv", encoding="utf-8")))
    for r in rows:
        hk = key[r["task_id"]]["hard"]
        r.update(difficulty="5" if hk else "1", lighting="low" if hk else "good", small_objects="none" if hk else "some",
                 occlusion="none", motion_blur="none")
    for name in ("a.csv", "b.csv"):
        with open(tmp_path / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, K.SHEET_COLUMNS)
            w.writeheader()
            w.writerows(rows)
    res = K.analyse(tmp_path / "a.csv", tmp_path / "b.csv", tmp_path / "coordinator_key.json")
    assert res["n_tasks"] == 40 and abs(res["kappa_difficulty_quadratic"] - 1) < 1e-9
    assert res["auroc_H_for_human_hard"] == 1.0
    assert res["night_vs_human"]["agreement"] == 1.0 and res["small_far_vs_human"]["agreement"] == 1.0


def test_weighted_kappa_chance():
    assert abs(K.weighted_kappa([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) - 1) < 1e-9
