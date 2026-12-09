"""N3-07A step 5 (K3): one command from returned annotator sheets to the report.

  python -m scripts.k3_pipeline            # = status + check + analyse when possible
  python -m scripts.k3_pipeline --a PATH --b PATH

Inputs: data/n3_k3/returned/phieu_K3_A.csv and phieu_K3_B.csv (what the HTML tool downloads; the coordinator copies them there).
Outputs: data/n3_k3/coordinator/k3_report.json and k3_report.md.
Status is BLOCKED_BY_HUMAN_LABELS until both sheets exist; K3 results are never generated or simulated here.
"""
import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from safedrive_v4.n3_ext.k3_validation import ANSWER_FIELDS, analyse, weighted_kappa  # noqa: E402

K3 = ROOT / "data/n3_k3"
KEY = K3 / "coordinator/coordinator_key.json"


def check_sheet(path, key_tasks):
    """Validation report for one returned sheet (does not raise): unknown / duplicate / invalid / missing tasks."""
    rep = {"file": str(path), "unknown": [], "duplicate": [], "invalid": [], "answered": 0, "partial": [], "missing": []}
    seen = set()
    with open(path, encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        t = (r.get("task_id") or "").strip()
        if t not in key_tasks:
            rep["unknown"].append(t)
            continue
        if t in seen:
            rep["duplicate"].append(t)
            continue
        seen.add(t)
        filled = [k for k in ANSWER_FIELDS if (r.get(k) or "").strip()]
        bad = [k for k in filled if r[k].strip() not in ANSWER_FIELDS[k]]
        if bad:
            rep["invalid"].append({"task_id": t, "fields": bad})
        if filled and len(filled) < len(ANSWER_FIELDS):
            rep["partial"].append(t)
        if len(filled) == len(ANSWER_FIELDS) and not bad:
            rep["answered"] += 1
    rep["missing"] = sorted(set(key_tasks) - seen)
    rep["ok_for_analysis"] = not rep["unknown"] and not rep["duplicate"] and not rep["invalid"]
    return rep


def clean_copy(path, out):
    """Drop partial rows (the strict reader rejects them) so a partially finished sheet can still be analysed."""
    with open(path, encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
        cols = list(rows[0].keys()) if rows else []
    keep = [r for r in rows if all((r.get(k) or "").strip() for k in ANSWER_FIELDS) or not any((r.get(k) or "").strip() for k in ANSWER_FIELDS)]
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        w.writerows({k: (v.strip() if isinstance(v, str) else v) for k, v in r.items()} for r in keep)
    return out


def kappa_ci(a_path, b_path, n=2000, seed=0):
    from safedrive_v4.n3_ext.k3_validation import read_sheet
    A, B = read_sheet(a_path), read_sheet(b_path)
    common = sorted(set(A) & set(B))
    da = np.array([int(A[t]["difficulty"]) for t in common])
    db = np.array([int(B[t]["difficulty"]) for t in common])
    rng = np.random.default_rng(seed)
    ks = [weighted_kappa(da[i], db[i]) for i in (rng.integers(0, len(common), len(common)) for _ in range(n))]
    ks = np.array([k for k in ks if np.isfinite(k)])
    return [float(np.quantile(ks, .025)), float(np.quantile(ks, .975))]


def run(a=None, b=None, out_dir=None, key=KEY):
    out_dir = Path(out_dir or K3 / "coordinator")
    a = Path(a or K3 / "returned/phieu_K3_A.csv")
    b = Path(b or K3 / "returned/phieu_K3_B.csv")
    key_tasks = json.loads(Path(key).read_text(encoding="utf-8"))["tasks"]
    res = {"generated": datetime.now().isoformat(timespec="seconds"), "n_tasks": len(key_tasks)}
    present = [p for p in (a, b) if p.exists()]
    res["checks"] = {p.name: check_sheet(p, key_tasks) for p in present}
    if len(present) < 2:
        res["status"] = "BLOCKED_BY_HUMAN_LABELS"
        res["reason"] = f"need both returned sheets; found {[p.name for p in present]}"
    elif not all(c["ok_for_analysis"] for c in res["checks"].values()):
        res["status"] = "SHEET_ERRORS"
        res["reason"] = "fix unknown / duplicate / invalid rows listed under checks"
    else:
        ca, cb = clean_copy(a, out_dir / "_A_clean.csv"), clean_copy(b, out_dir / "_B_clean.csv")
        try:
            res["analysis"] = analyse(ca, cb, key)
            res["analysis"]["kappa_difficulty_ci95"] = kappa_ci(ca, cb)
            k = res["analysis"]["kappa_difficulty_quadratic"]
            au = res["analysis"].get("auroc_H_for_human_hard")
            res["status"] = "ANALYSED"
            res["reading"] = {"human_agreement": "đủ tốt (κ ≥ 0,6)" if k >= 0.6 else "chưa đủ (κ < 0,6)",
                              "k2_validity": None if au is None else ("K2 dùng được (AUROC ≥ 0,7)" if au >= 0.7 else "phải xem lại nhóm khó (AUROC < 0,7)")}
        except ValueError as e:
            res["status"] = "INSUFFICIENT_OVERLAP"
            res["reason"] = str(e)
        finally:
            for p in (out_dir / "_A_clean.csv", out_dir / "_B_clean.csv"):
                p.unlink(missing_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "k3_report.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    md = [f"# K3 — trạng thái: **{res['status']}**", "", f"Tạo lúc {res['generated']}. {res.get('reason', '')}", ""]
    for name, c in res["checks"].items():
        md.append(f"- `{name}`: {c['answered']}/{len(key_tasks)} nhiệm vụ đủ câu trả lời; thiếu {len(c['missing'])}; dở dang {len(c['partial'])}; "
                  f"lỗi giá trị {len(c['invalid'])}; mã lạ {len(c['unknown'])}; trùng {len(c['duplicate'])}")
    if "analysis" in res:
        r = res["analysis"]
        md += ["", f"- Số nhiệm vụ cả hai cùng làm: {r['n_tasks']}",
               f"- Kappa (độ khó, trọng số bậc hai): {r['kappa_difficulty_quadratic']:.3f}, 95 % CI {r['kappa_difficulty_ci95']}",
               f"- Tỉ lệ trùng các cột khác: {json.dumps(r['exact_agreement'], ensure_ascii=False)}",
               f"- Tỉ lệ khung 'khó theo người' (trung bình ≥ 4): {r['share_hard_by_humans']:.2f}",
               f"- AUROC của nhóm H: {r.get('auroc_H_for_human_hard')}", f"- Đọc: {json.dumps(res['reading'], ensure_ascii=False)}"]
    (out_dir / "k3_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--a")
    ap.add_argument("--b")
    x = ap.parse_args()
    r = run(x.a, x.b)
    print(r["status"], r.get("reason", ""))
