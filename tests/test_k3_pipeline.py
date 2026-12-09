"""K3 pipeline mechanics on SYNTHETIC sheets written to tmp (pipeline test only; never a K3 result)."""
import csv
import json

import numpy as np

from safedrive_v4.n3_ext.k3_validation import ANSWER_FIELDS, SHEET_COLUMNS
from scripts.k3_pipeline import check_sheet, run


def _key(tmp, n=40):
    rng = np.random.default_rng(0)
    tasks = {f"t{i:03d}": {"frame_id": f"v{i}@1", "video_id": f"v{i}", "hard": bool(i % 2),
                           "k2": {"night": bool(rng.integers(2)), "small_far": bool(i % 2)}} for i in range(n)}
    p = tmp / "key.json"
    p.write_text(json.dumps({"tasks": tasks}))
    return p, tasks


def _sheet(path, tasks, rng, noise=0, skip=0, bad=False):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, SHEET_COLUMNS)
        w.writeheader()
        for j, (t, v) in enumerate(tasks.items()):
            row = {c: "" for c in SHEET_COLUMNS}
            row["task_id"] = t
            if j >= skip:
                d = int(np.clip((4 if v["hard"] else 2) + rng.integers(-noise, noise + 1), 1, 5))
                row.update(difficulty=str(d), lighting="low" if v["k2"]["night"] else "good",
                           small_objects="some" if v["k2"]["small_far"] else "none", occlusion="none", motion_blur="none")
            w.writerow(row)
        if bad:
            w.writerow({**{c: "" for c in SHEET_COLUMNS}, "task_id": "t000", "difficulty": "9"})


def test_blocked_without_both_sheets(tmp_path):
    key, _ = _key(tmp_path)
    r = run(tmp_path / "A.csv", tmp_path / "B.csv", tmp_path, key)
    assert r["status"] == "BLOCKED_BY_HUMAN_LABELS"
    assert (tmp_path / "k3_report.md").exists()


def test_errors_are_reported(tmp_path):
    key, tasks = _key(tmp_path)
    rng = np.random.default_rng(1)
    _sheet(tmp_path / "A.csv", tasks, rng, bad=True)
    c = check_sheet(tmp_path / "A.csv", tasks)
    assert c["duplicate"] == ["t000"] and not c["ok_for_analysis"]
    _sheet(tmp_path / "B.csv", tasks, rng)
    assert run(tmp_path / "A.csv", tmp_path / "B.csv", tmp_path, key)["status"] == "SHEET_ERRORS"


def test_analysis_runs_and_counts_missing(tmp_path):
    key, tasks = _key(tmp_path)
    rng = np.random.default_rng(2)
    _sheet(tmp_path / "A.csv", tasks, rng, noise=0)
    _sheet(tmp_path / "B.csv", tasks, rng, noise=1, skip=5)
    r = run(tmp_path / "A.csv", tmp_path / "B.csv", tmp_path, key)
    assert r["status"] == "ANALYSED"
    assert r["checks"]["B.csv"]["answered"] == 35 and r["analysis"]["n_tasks"] == 35
    lo, hi = r["analysis"]["kappa_difficulty_ci95"]
    assert lo <= r["analysis"]["kappa_difficulty_quadratic"] <= hi
    assert r["analysis"]["auroc_H_for_human_hard"] > 0.8     # synthetic sheets follow H by construction
    assert set(r["analysis"]["exact_agreement"]) == set(ANSWER_FIELDS) - {"difficulty"}
