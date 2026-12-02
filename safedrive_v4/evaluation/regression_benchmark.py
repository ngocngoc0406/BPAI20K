"""AI-core regression benchmark (Milestone 1, Phase B): early-warning behaviour of the FROZEN v3 risk model on DEV only, plus a
replay of the V4 decision layer (WarningPolicy) on the same streams. Nothing here changes a model, a threshold, a label or v3.

    python -m safedrive_v4.evaluation.regression_benchmark --tag baseline_pre_c1

Data: the 1,276 dev videos only. scripts/run_ew_study.Study (v3 harness) would also load the held-out caches and labels, so a
dev-only subclass rebuilds exactly its dev state (same split file, same fold rule rng 13, same OOF evaluation windows seed 5000+k,
same training draws rng 600+k, model seed 42) WITHOUT reading any held-out cache; held-out annotation rows are dropped right after
parsing (as FrameStudy). Equivalence is proven by reproducing A0 exactly (dev OOF mAP 0.6170491281919167) and the audit's A3 /
A7 numbers (experiments/v4/core_audit.json). A file-access audit hook counts any opened held-out cache / video (must be 0).

Risk streams: v3 protocol OOF per-video streams (5 folds, inference stride 2 = 5 Hz), Platt-calibrated on the OOF windows (as the
audit). Thresholds at 5 / 10 / 20 false alarms per hour are the v3 operating points on these dev streams (selection rule of
src.evaluation.streaming.operating_points, unchanged). Definitions and denominators are written into the output.

Decision layer: safedrive_v4.warning.policy.WarningPolicy as constructed by V4Pipeline (MODERATE = threshold @20 FA/h, HIGH =
@10 FA/h, k = config warning.consecutive_steps, reliability_min = config warning.reliability_min, no OOD, no MI gate, no evidence
gate), fed per stream step with: p = calibrated v3 score; SL perception reliability = precomputed kgu_reliability_expectation of
the same 10 Hz step (cache verified against the current code on a sample); DEGRADED from replay_quality exactly as
V4Pipeline.process_video. The policy code that is imported is the one measured (before / after a fix: same script).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

OUT_DIR = "experiments/v4/ai_core_benchmark"
A0_OOF_MAP = 0.6170491281919167
BUDGETS = (5, 10, 20)
EVENT_WINDOW_S = 5.0            # audit A3: a warning counts as timely if its onset is in [t_event - 5 s, t_event)
SL_SAMPLE_CHECK = 20            # dev videos on which the precomputed SL channel is recomputed with the current code
SEEDS = {"fold_assignment": 13, "oof_eval_windows": "5000 + fold", "oof_training_draws": "600 + fold", "model": 42,
         "sl_cache_check_sample": 2026}

_heldout_opened: list[str] = []


def _install_heldout_audit(held: set) -> None:
    def hook(event, args):
        if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
            name = os.fsdecode(os.fspath(args[0])).replace("\\", "/").rsplit("/", 1)[-1]
            if name.split(".")[0] in held and name.endswith((".npz", ".mp4")):
                _heldout_opened.append(name)
    sys.addaudithook(hook)


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _sha(x) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()


# ------------------------------------------------------------------ dev-only study (no held-out cache is ever opened)
def dev_only_study():
    from run_ew_study import load_json  # noqa: F401  (v3 harness helpers, read-only)
    from safedrive_v4.config import load_config as v4_config
    from safedrive_v4.evaluation.ablation import V4Study
    from src.data.dataset_loader import load_dataset
    from src.preprocessing.feature_cache import cache_path, load_features
    from src.prediction.windows import eval_samples
    from src.utils.config import load_config, resolve

    class DevOnlyStudy(V4Study):
        def __init__(self):                                        # mirrors run_ew_study.Study.__init__("full"), dev part only
            self.cfg = load_config()
            self.quick = False
            sp = json.loads(resolve("data/processed/splits_full.json").read_text(encoding="utf-8"))
            fdir = resolve(self.cfg["paths"]["features_dir"])
            have = lambda ids: sorted(v for v in ids if cache_path(fdir, v).exists())  # noqa: E731
            self.dev = have(sp["train"] + sp["val"] + sp.get("dev_new", []))
            self.held_out = frozenset(sp["test"]) | frozenset(sp.get("test_ext", []))
            assert not set(self.dev) & self.held_out
            dev_set = set(self.dev)
            self.recs = {r.video_id: r for r in load_dataset(resolve(self.cfg["paths"]["annotations"]),
                                                              resolve(self.cfg["paths"]["raw_dir"])) if r.video_id in dev_set}
            self.test, self.test_ext = [], []
            self.feats = {v: load_features(cache_path(fdir, v)) for v in self.dev}
            assert not [v for v, f in self.feats.items() if f.ego is None or f.diff is None]
            rng = np.random.default_rng(13)
            self.fold = {}
            for lab in (0, 1):
                vs = [v for v in self.dev if self.recs[v].label == lab]
                rng.shuffle(vs)
                self.fold.update({v: i % 5 for i, v in enumerate(vs)})
            self.oof_ev = {k: eval_samples([self.recs[v] for v in self.dev if self.fold[v] == k], self.feats, self.cfg,
                                           seed=5000 + k) for k in range(5)}
            self.stride = self.cfg["windows"]["inference_stride_steps"]
            self.cache = {}
            self.v4cfg = v4_config()
            self.ch = {}                                           # v3 groups only: no V4 graph channels are needed

    return DevOnlyStudy()


# ------------------------------------------------------------------ event classification (audit A3 definition)
def classify(t: np.ndarray, onsets: list, te: float) -> tuple[str, float | None]:
    pre = [o for o in onsets if te - EVENT_WINDOW_S <= o < te]
    if pre:
        return "timely", float(te - pre[0])
    if any(o >= te for o in onsets):
        return "late_only", None
    if any(o < te - EVENT_WINDOW_S for o in onsets):
        return "miss_early_only", None
    return "miss_no_onset", None


def _dist(x: list) -> dict | None:
    if not x:
        return None
    a = np.asarray(x, float)
    return {"n": len(a), "mean": float(a.mean()), **{f"p{q}": float(np.percentile(a, q)) for q in (10, 25, 50, 75, 90)},
            "min": float(a.min()), "max": float(a.max()),
            "histogram_s": {f"[{lo},{lo + 0.5})": int(((a >= lo) & (a < lo + 0.5)).sum()) for lo in np.arange(0, 5, 0.5)}}


def event_metrics(streams: dict, recs: dict, onsets_of) -> dict:
    """onsets_of(video_id, t, score) -> onset times. Positives: label 1 with an event time. Negatives: label 0."""
    out = defaultdict(int)
    leads, per_video, neg_seconds, fa, fa_per_video = [], {}, 0.0, 0, []
    for v, s in streams.items():
        t = np.asarray(s["times"])
        ons = onsets_of(v, t, s)
        r = recs[v]
        if r.label == 1 and r.time_of_event is not None:
            c, lead = classify(t, ons, float(r.time_of_event))
            out[c] += 1
            if lead is not None:
                leads.append(lead)
            per_video[v] = {"label": 1, "outcome": c, "lead_s": lead, "n_onsets": len(ons)}
        elif r.label == 1:
            out["positive_without_event_time"] += 1
        elif r.label == 0:
            neg_seconds += float(t[-1] - t[0])
            fa += len(ons)
            fa_per_video.append(len(ons))
            per_video[v] = {"label": 0, "n_onsets": len(ons)}
    n_pos = out["timely"] + out["late_only"] + out["miss_early_only"] + out["miss_no_onset"]
    hours = neg_seconds / 3600.0
    fpv = np.asarray(fa_per_video)
    return {"n_positive_events": n_pos, "timely": out["timely"], "late_only": out["late_only"],
            "missed": out["miss_early_only"] + out["miss_no_onset"], "missed_breakdown": {
                "no_onset_at_all": out["miss_no_onset"], "onsets_only_earlier_than_5s_before_event": out["miss_early_only"]},
            "recall_timely": out["timely"] / max(n_pos, 1), "late_rate": out["late_only"] / max(n_pos, 1),
            "miss_rate": (out["miss_early_only"] + out["miss_no_onset"]) / max(n_pos, 1),
            "lead_time_s": _dist(leads), "positives_without_event_time_excluded": out["positive_without_event_time"],
            "negatives": {"n_videos": len(fpv), "hours": hours, "episodes": int(fa), "episodes_per_hour": fa / hours if hours else None,
                          "videos_with_at_least_one_episode": int((fpv > 0).sum()),
                          "episodes_per_video_p50_p90_max": [float(np.percentile(fpv, 50)), float(np.percentile(fpv, 90)),
                                                              float(fpv.max())] if len(fpv) else None},
            "_per_video": per_video}


def by_condition(per_video: dict, recs: dict, streams: dict) -> dict:
    """Nexar clip metadata (light_conditions / weather / scene) of dev videos; groups with < 20 positives are flagged."""
    out = {}
    for key in ("light_conditions", "weather", "scene"):
        groups = defaultdict(lambda: {"n_pos": 0, "timely": 0, "late_only": 0, "missed": 0, "n_neg": 0, "neg_hours": 0.0,
                                      "neg_episodes": 0})
        for v, pv in per_video.items():
            val = (recs[v].meta or {}).get(key)
            val = "missing" if val is None or (isinstance(val, float) and np.isnan(val)) else str(val)
            g = groups[val]
            if pv["label"] == 1:
                g["n_pos"] += 1
                g["timely" if pv["outcome"] == "timely" else "late_only" if pv["outcome"] == "late_only" else "missed"] += 1
            else:
                t = np.asarray(streams[v]["times"])
                g["n_neg"] += 1
                g["neg_hours"] += float(t[-1] - t[0]) / 3600.0
                g["neg_episodes"] += pv["n_onsets"]
        for g in groups.values():
            g["recall_timely"] = g["timely"] / g["n_pos"] if g["n_pos"] else None
            g["episodes_per_hour"] = g["neg_episodes"] / g["neg_hours"] if g["neg_hours"] else None
            g["small_group"] = g["n_pos"] < 20
        out[key] = dict(sorted(groups.items()))
    return out


# ------------------------------------------------------------------ V4 decision layer replay
def _sl_reliability(vid: str) -> np.ndarray:
    from safedrive_v4.evaluation.precompute_u import load_u
    from safedrive_v4.reasoning.uncertain_engine import KGU_FEATURES
    return load_u(vid, "clean")["kgu"][:, KGU_FEATURES.index("kgu_reliability_expectation")].astype(float)


def check_sl_cache(st, n: int = SL_SAMPLE_CHECK) -> dict:
    from safedrive_v4.evaluation.precompute_u import kgu_channels
    from safedrive_v4.reasoning.uncertain_engine import KGU_FEATURES
    rng = np.random.default_rng(SEEDS["sl_cache_check_sample"])
    sample = sorted(rng.choice(st.dev, n, replace=False).tolist())
    worst = 0.0
    for v in sample:
        _, _, kgu = kgu_channels(st.feats[v], st.v4cfg)
        worst = max(worst, float(np.abs(kgu[:, KGU_FEATURES.index("kgu_reliability_expectation")] - _sl_reliability(v)).max()))
    return {"videos_recomputed": n, "max_abs_difference": worst, "cache_matches_current_code": worst < 1e-6}


def _degraded_flags(feat) -> np.ndarray:
    """Exactly as V4Pipeline.process_video (replay mode), for every 10 Hz step."""
    from safedrive_v4.uncertainty.input_quality import replay_quality
    from src.features.motion_features import MOTION_FEATURES
    bi, frozen, out = MOTION_FEATURES.index("brightness"), 0, []
    for s in range(len(feat.times)):
        dm = float(np.abs(feat.diff[s]).mean()) if feat.diff is not None else None
        frozen = frozen + 1 if (dm is not None and s > 0 and dm < 1e-6) else 0
        out.append(replay_quality(float(feat.motion[s, bi]), dm, frozen).degraded)
    return np.array(out, bool)


def decision_replay(st, streams: dict, thr_mod: float, thr_high: float) -> dict:
    from safedrive_v4.warning.policy import WarningPolicy
    wc = st.v4cfg["warning"]
    levels, cautious, blocked_info = {}, {}, {}
    for v, s in streams.items():
        f = st.feats[v]
        idx = np.arange(0, len(f.times), st.stride)
        rel = _sl_reliability(v)[idx]
        deg = _degraded_flags(f)[idx]
        pol = WarningPolicy(thr_mod, thr_high, wc["consecutive_steps"], wc["reliability_min"])
        lv, ca, sl_block = [], [], []
        for p, r, d in zip(s["score"], rel, deg):
            dec = pol.decide(float(p), 0.0, float(r), None, bool(d), ["input degraded"] if d else None)
            lv.append(dec.level)
            ca.append(bool(dec.cautious))
            sl_block.append(any(x.startswith("perception reliability") or x.startswith("cautious: perception reliability")
                                for x in dec.reasons))
        levels[v], cautious[v], blocked_info[v] = np.array(lv), np.array(ca), np.array(sl_block)
    return {"levels": levels, "cautious": cautious, "sl_reason": blocked_info,
            "policy": {"moderate_threshold": thr_mod, "high_threshold": thr_high, "consecutive_steps": wc["consecutive_steps"],
                       "reliability_min": wc["reliability_min"], "ood": None, "mi_gate": None, "evidence_gate": None,
                       "step_rate_hz": 10.0 / st.stride}}


def _onsets_from_levels(t: np.ndarray, lv: np.ndarray, alert: set) -> list:
    on = np.isin(lv, list(alert))
    return [float(t[i]) for i in range(len(on)) if on[i] and (i == 0 or not on[i - 1])]


def decision_metrics(st, streams: dict, rep: dict) -> dict:
    out = {}
    lv_all = np.concatenate(list(rep["levels"].values()))
    out["step_level_counts"] = {k: int((lv_all == k).sum()) for k in ("LOW", "MODERATE", "HIGH", "INSUFFICIENT_EVIDENCE",
                                                                    "DEGRADED_INPUT")}
    out["n_steps"] = int(len(lv_all))
    out["high_cautious_steps"] = int(sum(int((rep["levels"][v] == "HIGH")[rep["cautious"][v]].sum()) for v in rep["levels"]))
    out["high_cautious_due_to_sl_steps"] = int(sum(int(((rep["levels"][v] == "HIGH") & rep["cautious"][v] & rep["sl_reason"][v]).sum())
                                                   for v in rep["levels"]))
    out["insufficient_due_to_sl_steps"] = int(sum(int(((rep["levels"][v] == "INSUFFICIENT_EVIDENCE") & rep["sl_reason"][v]).sum())
                                                  for v in rep["levels"]))
    for name, alert in (("moderate_or_high", {"MODERATE", "HIGH"}), ("high", {"HIGH"}),
                        ("insufficient_evidence", {"INSUFFICIENT_EVIDENCE"})):
        m = event_metrics(streams, st.recs, lambda v, t, s, a=alert: _onsets_from_levels(t, rep["levels"][v], a))
        m.pop("_per_video")
        out[f"alert_{name}"] = m
    return out


# ------------------------------------------------------------------ provenance
def provenance(st) -> dict:
    from importlib.metadata import version
    from safedrive_v4.evaluation.precompute_u import base_dir
    from src.preprocessing.feature_cache import cache_path
    from src.utils.config import resolve
    fdir = resolve(st.cfg["paths"]["features_dir"])
    caches = {v: _sha_file(cache_path(fdir, v)) for v in st.dev}
    sl = {v: _sha_file(base_dir() / "clean" / f"{v}.npz") for v in st.dev}
    code = ["safedrive_v4/evaluation/regression_benchmark.py", "safedrive_v4/evaluation/ablation.py", "scripts/run_ew_study.py",
            "safedrive_v4/warning/policy.py", "safedrive_v4/uncertainty/input_quality.py", "safedrive_v4/pipeline.py",
            "src/evaluation/streaming.py", "src/evaluation/early_warning.py", "src/prediction/light_models.py",
            "src/features/window_features.py", "src/prediction/windows.py", "configs/default.yaml",
            "safedrive_v4/configs/v4_default.json", "configs/frozen_v3_hashes.json"]
    return {"code_sha256": {c: _sha_file(ROOT / c) for c in code},
            "splits_full_sha256": _sha_file(resolve("data/processed/splits_full.json")),
            "annotations_csv_sha256_raw_bytes": _sha_file(resolve(st.cfg["paths"]["annotations"])),
            "dev_feature_caches": {"n": len(caches), "digest": _sha(caches)},
            "dev_sl_channel_caches": {"n": len(sl), "digest": _sha(sl)},
            "dev_ids_digest": _sha(st.dev), "n_dev": len(st.dev),
            "libraries": {d: version(d) for d in ("numpy", "scipy", "scikit-learn", "lightgbm", "pandas")},
            "python": sys.version.split()[0], "seeds": SEEDS}


def compare_with_audit(res: dict) -> dict:
    p = ROOT / "experiments/v4/core_audit.json"
    a = json.loads(p.read_text(encoding="utf-8"))["A3_A7_risk_and_decision_dev_oof"]
    m10 = res["stream_event_classification_audit_definition"]["@10FA"]
    neg20 = res["stream_event_classification_audit_definition"]["@20FA"]["negatives"]
    rows = {
        "threshold_@10FA": (a["thresholds_dev"]["@10FA"], res["operating_points_v3_protocol"]["@10FA"]["threshold"]),
        "threshold_@20FA": (a["thresholds_dev"]["@20FA"], res["operating_points_v3_protocol"]["@20FA"]["threshold"]),
        "positives": (a["positives"], m10["n_positive_events"]),
        "timely_@10FA": (a["hit_before_event"], m10["timely"]), "late_only_@10FA": (a["late_only_after_event"], m10["late_only"]),
        "missed_@10FA": (a["missed"], m10["missed"]),
        "lead_median_@10FA": (a["lead_time_median_s"], m10["lead_time_s"]["p50"]),
        "lead_p25_@10FA": (a["lead_time_quartiles_s"][0], m10["lead_time_s"]["p25"]),
        "lead_p75_@10FA": (a["lead_time_quartiles_s"][1], m10["lead_time_s"]["p75"]),
        "episodes_per_hour_@20FA": (a["normal_driving"]["moderate_or_high_episodes_per_hour"], neg20["episodes_per_hour"]),
        "oof_ece_platt": (a["calibration_dev_oof"]["oof_ece_platt"], res["window_level"]["ece_platt"]),
        "oof_brier_platt": (a["calibration_dev_oof"]["oof_brier_platt"], res["window_level"]["brier_platt"])}
    out = {k: {"audit": x, "benchmark": y, "equal": (x == y) if isinstance(x, int) else abs(x - y) < 1e-9} for k, (x, y) in rows.items()}
    return {"audit_file_sha256": _sha_file(p), "rows": out, "all_equal": all(r["equal"] for r in out.values())}


# ------------------------------------------------------------------ main
def run(tag: str) -> dict:
    from safedrive_v4.evaluation.ablation import LABELS, V3_GROUPS
    from src.evaluation.early_warning import alarm_onsets
    from src.evaluation.streaming import MAX_LEAD, operating_points
    from src.prediction.light_models import Calibrator
    from src.uncertainty.calibration import brier, ece
    t0 = time.perf_counter()
    st = dev_only_study()
    r = st.run(V3_GROUPS, 1.0, LABELS, "lgbm")
    a0_ok = abs(r["oof_mAP"] - A0_OOF_MAP) < 1e-12
    if not a0_ok:
        raise SystemExit(f"A0 does not reproduce: dev OOF mAP {r['oof_mAP']!r} != {A0_OOF_MAP!r}")
    cal = Calibrator("platt").fit(r["p"], r["y"])
    streams = {v: {"times": s["times"], "score": cal(s["score"])} for v, s in r["streams"].items()}
    op = operating_points(streams, st.recs, BUDGETS, 3, 1.0, 1.0)
    res = {"tag": tag, "created": datetime.now().isoformat(timespec="seconds"), "data": "dev only (1,276 videos)",
           "a0_reproduced": {"dev_oof_mAP": r["oof_mAP"], "expected": A0_OOF_MAP, "exact": a0_ok,
                             "oof_roc_auc": r["roc_auc"], "n_oof_windows": int(len(r["y"]))},
           "window_level": {"ece_raw": ece(r["p"], r["y"]), "brier_raw": brier(r["p"], r["y"]),
                            "ece_platt": ece(cal(r["p"]), r["y"]), "brier_platt": brier(cal(r["p"]), r["y"]),
                            "note": "Platt fitted and evaluated on the same OOF windows (as the audit): in-sample calibration"},
           "operating_points_v3_protocol": {k: v for k, v in op.items() if k != "curve"},
           "definitions": {
               "positive_event": "dev video with label 1 and a time_of_event; label-1 videos without an event time are excluded "
                                 "and counted",
               "negative": "dev video with label 0 (normal driving); its stream duration t[-1] - t[0] is the FA exposure",
               "stream": "v3 OOF per-video stream, inference stride 2 (5 Hz), Platt-calibrated v3 score",
               "onset": "src.evaluation.early_warning.alarm_onsets(times, score, threshold, k=3): score >= threshold for 3 "
                        "consecutive stream steps",
               "operating_points_v3_protocol": "src.evaluation.streaming.operating_points (unchanged): warmup 1 s, EMA alpha 1, "
                                               "positives truncated at the event, onsets >= t_event - MAX_LEAD; threshold = "
                                               "lowest grid value with FA/h <= budget on the dev negatives",
               "max_lead_s_v3_protocol": MAX_LEAD,
               "audit_definition": "whole stream, no warmup: timely = first onset in [t_event - 5 s, t_event); late_only = no "
                                   "timely onset but an onset >= t_event; missed = otherwise (no onset, or onsets only earlier "
                                   "than 5 s before the event); rates over n_positive_events",
               "lead_time": "t_event - first timely onset (timely positives only)",
               "episodes_per_hour": "onsets on negative videos / negative hours (= false-alarm episodes per hour)"}}
    cls = {}
    per_video_10 = None
    for b in BUDGETS:
        thr = op[f"@{b}FA"]["threshold"]
        m = event_metrics(streams, st.recs, lambda v, t, s, th=thr: alarm_onsets(t, np.asarray(s["score"]), th, 3))
        pv = m.pop("_per_video")
        m["threshold"] = thr
        cls[f"@{b}FA"] = m
        if b == 10:
            per_video_10 = pv
    res["stream_event_classification_audit_definition"] = cls
    res["by_condition_@10FA"] = by_condition(per_video_10, st.recs, streams)
    res["per_video_@10FA"] = {v: {**pv, "fold": st.fold[v], **{k: (st.recs[v].meta or {}).get(k) for k in
                                                              ("light_conditions", "weather", "scene")}}
                              for v, pv in sorted(per_video_10.items())}
    res["sl_cache_check"] = check_sl_cache(st)
    rep = decision_replay(st, streams, op["@20FA"]["threshold"], op["@10FA"]["threshold"])
    res["decision_layer"] = {"policy": rep["policy"], **decision_metrics(st, streams, rep)}
    res["decision_layer_per_video_levels"] = {v: {"levels_rle": _rle(rep["levels"][v]),
                                                  "sl_reason_steps": int(rep["sl_reason"][v].sum())}
                                              for v in sorted(rep["levels"])}
    res["consistency_with_audit"] = compare_with_audit(res)
    res["provenance"] = provenance(st)
    res["heldout_files_opened"] = len(_heldout_opened)
    res["seconds"] = round(time.perf_counter() - t0, 1)
    return res


def _rle(a: np.ndarray) -> list:
    out, i = [], 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and a[j + 1] == a[i]:
            j += 1
        out.append([str(a[i]), int(j - i + 1)])
        i = j + 1
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    a = ap.parse_args(argv)
    sp = json.loads((ROOT / "data/processed/splits_full.json").read_text(encoding="utf-8"))
    _install_heldout_audit(set(sp["test"]) | set(sp.get("test_ext", [])))
    out = ROOT / OUT_DIR / f"{a.tag}.json"
    if out.exists():
        raise SystemExit(f"{out} exists: benchmark results are never overwritten")
    res = run(a.tag)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    c = res["stream_event_classification_audit_definition"]
    print(json.dumps({"tag": a.tag, "a0_exact": res["a0_reproduced"]["exact"],
                      "consistent_with_audit": res["consistency_with_audit"]["all_equal"],
                      "heldout_files_opened": res["heldout_files_opened"], "sl_cache_ok": res["sl_cache_check"]["cache_matches_current_code"],
                      "recall_v3_protocol": {b: res["operating_points_v3_protocol"][f"@{b}FA"]["recall"] for b in BUDGETS},
                      "timely_late_missed_@10FA": [c["@10FA"]["timely"], c["@10FA"]["late_only"], c["@10FA"]["missed"]],
                      "decision_alert_moderate_or_high": {k: res["decision_layer"]["alert_moderate_or_high"][k]
                                                          for k in ("timely", "late_only", "missed")},
                      "seconds": res["seconds"], "out": str(out)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
