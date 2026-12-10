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


# ------------------------------------------------------------------ E10: which frames each strategy picked (hard cases by uncertainty)
E10_DIR = "experiments/v4/e10_main"


def e10_units() -> list[str]:
    """Run units of E10 ('k1_s0' = evaluation fold 1, seed 0) that have a stored result file."""
    d = ROOT / E10_DIR
    return sorted((p.stem.replace("r_unit_", "") for p in d.glob("r_unit_k*_s*.json")),
                  key=lambda u: tuple(int(x[1:]) for x in u.split("_")))


@st.cache_data(show_spinner=False)
def e10_unit(unit: str) -> dict | None:
    """Per arm: list of rounds (picks in pick order, n, dangerous count, ranking basis). selected = seed set + rounds in order."""
    p = ROOT / E10_DIR / f"r_unit_{unit}.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    out = {}
    for arm, a in d["arms_results"].items():
        sel, pos, rounds = a["selected"], 0, []
        seed_n = len(sel) - sum(r["n_selected"] for r in a["rounds"])
        pos = seed_n
        for r in a["rounds"]:
            rounds.append({"round": r["round"], "basis": r["ranking_basis"], "n": r["n_selected"], "dangerous": r["dangerous_selected"],
                           "ids": sel[pos:pos + r["n_selected"]]})
            pos += r["n_selected"]
        out[arm] = {"seed": sel[:seed_n], "rounds": rounds}
    return {"eval_fold": d["eval_fold"], "seed": d["seed"], "arms": out}


@st.cache_data(show_spinner="Đang nạp nhãn video dev…")
def dev_label_info() -> dict[str, dict]:
    """Dev videos only (held-out never included): path + the Nexar human interval used by the E10 oracle (nexar-interval-v1)."""
    from safedrive_v4.app.core import dev_catalog
    from src.data.dataset_loader import load_dataset
    from src.utils.config import load_config, resolve
    dev = {d["id"]: d["path"] for d in dev_catalog()}
    c = load_config()
    return {r.video_id: {"path": dev[r.video_id], "label": r.label, "alert": r.time_of_alert, "event": r.time_of_event}
            for r in load_dataset(resolve(c["paths"]["annotations"]), resolve(c["paths"]["raw_dir"])) if r.video_id in dev}


def frame_status(fid: str) -> tuple[str, float, str | None]:
    """(video_id, t, status) of an E10 frame id 'video@step' (10 Hz grid); status from the same rule as the oracle."""
    from safedrive_v4.n3_07a import labels as L
    v, s = fid.split("@")
    t = int(s) / 10.0
    r = dev_label_info().get(v)
    return v, t, None if r is None else L.status(r["label"], r["alert"], r["event"], t)


@st.cache_data(show_spinner="Đang tổng hợp 40 lần chạy E10…")
def e10_round_shares() -> dict[str, list[tuple[int, float]]]:
    """Mean share of dangerous frames among the frames picked in each round, per arm, over all E10 units (cumulative budget, share)."""
    import numpy as np
    acc: dict = {}
    for u in e10_units():
        d = e10_unit(u)
        for arm, a in d["arms"].items():
            cum = len(a["seed"])
            for i, r in enumerate(a["rounds"]):
                cum += r["n"]
                acc.setdefault(arm, {}).setdefault(i, ([], cum))[0].append(r["dangerous"] / max(r["n"], 1))
    return {arm: [(cum, float(np.mean(v))) for i, (v, cum) in sorted(x.items())] for arm, x in acc.items()}
