"""N3-07A step 5: human validation of "hardness" (K3) against the pipeline proxies (K2).

build_batch  -> a BLIND annotator sheet (CSV: task id, clip reference, time; empty answer columns) + a coordinator key (JSON:
                task id -> frame id + K2 groups). 50 % of the frames come from the perception-hard set H, 50 % from the rest, drawn
                at random from dev keyframes (stratified, seeded). Annotators never see K2, scores or the stratum; order = task id.
analyse      -> after two annotators filled their copies: agreement (quadratic-weighted kappa on difficulty, exact agreement on the
                categorical fields) and validity of K2 (AUROC of H membership and of each proxy for "hard" = mean difficulty >= 4;
                agreement of night / small_far with the matching human field).
No labels of the risk task are involved; K3 is never generated automatically.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from safedrive_v4.frame_al.explain import CONTEXT_S

ANSWER_FIELDS = {
    "difficulty": ("1", "2", "3", "4", "5"),                   # 1 = very easy to judge the traffic situation, 5 = very hard
    "lighting": ("good", "low", "very_low", "glare"),
    "small_objects": ("none", "some", "many"),
    "occlusion": ("none", "partial", "heavy"),
    "motion_blur": ("none", "mild", "severe"),
}
SHEET_COLUMNS = ["task_id", "clip_ref", "t", "frame_index", "context_s", *ANSWER_FIELDS, "notes"]


def _h(x: str, salt: str) -> str:
    return hashlib.blake2b(f"{salt}|{x}".encode(), digest_size=8).hexdigest()


def build_batch(frames, groups, hard_mask, n: int, seed: int, salt: str, out_dir: str | Path) -> dict:
    """frames: DataFrame(frame_id, video_id, t, frame_index) of dev keyframes; groups: bool DataFrame (K2) aligned with frames;
    hard_mask: bool array (H). Writes annotator_sheet.csv and coordinator_key.json."""
    rng = np.random.default_rng(seed)
    hard = np.flatnonzero(hard_mask)
    easy = np.flatnonzero(~np.asarray(hard_mask))
    pick = np.r_[rng.choice(hard, n // 2, replace=False), rng.choice(easy, n - n // 2, replace=False)]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows, key = [], {}
    for i in pick:
        f = frames.iloc[i]
        tid = _h(f.frame_id, salt)
        rows.append({"task_id": tid, "clip_ref": _h(f.video_id, salt), "t": round(float(f.t), 2), "frame_index": int(f.frame_index),
                     "context_s": CONTEXT_S, **{k: "" for k in ANSWER_FIELDS}, "notes": ""})
        key[tid] = {"frame_id": f.frame_id, "video_id": f.video_id, "hard": bool(hard_mask[i]),
                    "k2": {g: bool(groups.iloc[i][g]) for g in groups.columns}}
    rows.sort(key=lambda r: r["task_id"])
    with open(out / "annotator_sheet.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, SHEET_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    (out / "coordinator_key.json").write_text(json.dumps({"salt_sha256": hashlib.sha256(salt.encode()).hexdigest(), "seed": seed,
                                                          "tasks": key}, indent=1), encoding="utf-8")
    return {"n": len(rows), "hard": int(sum(k["hard"] for k in key.values()))}


def read_sheet(path) -> dict:
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    out = {}
    seen = set()
    for r in rows:
        task = r["task_id"]
        if not task or task in seen:
            raise ValueError(f"empty or duplicate task: {task}")
        seen.add(task)
        if not any(r[k] for k in ANSWER_FIELDS):
            continue
        for k, allowed in ANSWER_FIELDS.items():
            if r[k] not in allowed:
                raise ValueError(f"task {r['task_id']}: {k}={r[k]!r} not in {allowed}")
        out[r["task_id"]] = r
    return out


def weighted_kappa(a, b, k: int = 5) -> float:
    a, b = np.asarray(a, int) - 1, np.asarray(b, int) - 1
    O = np.zeros((k, k))
    for x, y in zip(a, b):
        O[x, y] += 1
    W = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / (k - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return float(1 - (W * O).sum() / (W * E).sum()) if (W * E).sum() else float("nan")


def analyse(sheet_a, sheet_b, key_path) -> dict:
    from sklearn.metrics import roc_auc_score
    A, B = read_sheet(sheet_a), read_sheet(sheet_b)
    key = json.loads(Path(key_path).read_text(encoding="utf-8"))["tasks"]
    if (set(A) | set(B)) - set(key):
        raise ValueError("annotation contains unknown task IDs")
    common = sorted(set(A) & set(B) & set(key))
    if len(common) < 20:
        raise ValueError(f"only {len(common)} tasks answered by both annotators")
    da = [int(A[t]["difficulty"]) for t in common]
    db = [int(B[t]["difficulty"]) for t in common]
    res = {"n_tasks": len(common), "kappa_difficulty_quadratic": weighted_kappa(da, db),
           "exact_agreement": {f: float(np.mean([A[t][f] == B[t][f] for t in common])) for f in ANSWER_FIELDS if f != "difficulty"}}
    mean_d = (np.array(da) + np.array(db)) / 2
    hard_h = mean_d >= 4
    res["share_hard_by_humans"] = float(hard_h.mean())
    if 0 < hard_h.sum() < len(hard_h):
        res["auroc_H_for_human_hard"] = float(roc_auc_score(hard_h, [key[t]["hard"] for t in common]))
        res["auroc_by_proxy"] = {g: float(roc_auc_score(hard_h, [key[t]["k2"][g] for t in common]))
                                 for g in next(iter(key.values()))["k2"]
                                 if len({key[t]["k2"][g] for t in common}) == 2}
    low = np.array([A[t]["lighting"] in ("low", "very_low") or B[t]["lighting"] in ("low", "very_low") for t in common])
    small = np.array([A[t]["small_objects"] != "none" and B[t]["small_objects"] != "none" for t in common])
    for name, human in (("night", low), ("small_far", small)):
        k2 = np.array([key[t]["k2"][name] for t in common])
        res[f"{name}_vs_human"] = {"agreement": float((k2 == human).mean()),
                                   "precision": float(human[k2].mean()) if k2.any() else None,
                                   "recall": float(k2[human].mean()) if human.any() else None}
    return res
