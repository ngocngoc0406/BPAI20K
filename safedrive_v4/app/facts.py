"""Read-only access to the result files shown on the showcase pages (overview, system, N3-07A).

Every number on those pages comes from these files; nothing is typed in by hand. Missing files return None and the pages
show a short note instead of a number.
"""
from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]

E9 = "experiments/v4/e9_main/analysis.json"
E10 = "experiments/v4/e10_main/analysis.json"
ABLATION = "experiments/v4/latest_ablation.json"
DEV_VALID = "experiments/v4/video/final_dev_validation.json"
LOCK = "experiments/v4/n3_07a_protocol_lock.json"

E9_NAMES = {"I1_random": "Ngẫu nhiên", "I2_uncertainty": "Bất định (U-H)", "I3_diversity": "Đa dạng (k-center)",
            "I4_class_balanced": "Cân bằng lớp", "I5_unc_div": "Bất định + đa dạng", "I6_unc_div_rar": "Bất định + đa dạng + hiếm"}
E10_NAMES = {"random": "Ngẫu nhiên", "top_p": "Top-p̄ (điểm rủi ro cao nhất)", "uh": "Bất định (U-H)"}
DECISION_VI = {"supported": "Được ủng hộ", "no evidence": "Không có bằng chứng", "no_evidence": "Không có bằng chứng",
               "harmful": "Có hại", "not supported": "Không được ủng hộ"}


@st.cache_data(show_spinner=False)
def _load(rel: str, mtime: int) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def load(rel: str) -> dict | None:
    p = ROOT / rel
    return _load(rel, p.stat().st_mtime_ns) if p.exists() else None


def e9() -> dict | None:
    return load(E9)


def e10() -> dict | None:
    return load(E10)


def heldout_v3() -> dict | None:
    """V3 (frozen product model) on the 224 Nexar held-out videos, from the V4 ablation run."""
    a = load(ABLATION)
    if not a:
        return None
    return next((h for k, h in a.get("heldout", {}).items() if k.startswith("A0")), None)


def dev_validation() -> dict | None:
    return load(DEV_VALID)


def lock_sha() -> str | None:
    d = load(LOCK)
    if not d:
        return None
    return d.get("lock_sha256") or d.get("sha256")


def e9_curves() -> dict[str, dict[int, float]]:
    d = e9() or {}
    return {E9_NAMES.get(s, s): {int(b): v["mean"] for b, v in c["mAP"].items()} for s, c in d.get("curves", {}).items()}


def e10_curves() -> dict[str, dict[int, float]]:
    d = e10() or {}
    return {E10_NAMES.get(a, a): {int(b): v["mAP"]["mean"] for b, v in c["per_budget"].items() if "mAP" in v}
            for a, c in d.get("descriptive", {}).items()}


def fmt_ci(est: float, ci: list[float], nd: int = 3) -> str:
    s = lambda x: f"{x:+.{nd}f}".replace(".", ",")  # noqa: E731
    return f"{s(est)} [{s(ci[0])}; {s(ci[1])}]"


def num(x: float, nd: int = 3) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def pval(p: float | None) -> str:
    if p is None:
        return "—"
    return "< 0,001" if p < 0.001 else f"{p:.3f}".replace(".", ",")
