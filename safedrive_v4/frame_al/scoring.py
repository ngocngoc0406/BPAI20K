"""Frame scoring for frame-level active learning (design §2.3; milestone 2).

Model: the LOCKED research ensemble n3_07a.model.FrameEnsemble (5 LightGBM members, v3 parameters, video bootstrap, single-class
redraw <= 50), trained exactly as in E9 (`FrameEnsemble(n, seed).fit(X, y, groups=video_id)`, seed 13000 by default as E9's model
seed key 13000 + s with s = 0). Metrics: the LOCKED n3_07a.uncertainty.metrics called exactly as in E9's run_unit (tau from the
labelled negatives, p_prev of the keyframe 0.5 s earlier, has_prev rule of loop.prepare). Nothing in n3_07a is modified.

Training data integrity (a TrainingSet refuses, it never silently filters):
  * only labels with review_status == "accepted" and label in {0, 1} (pending / in_progress / completed / rejected / uncertain /
    not_assessable are refused; unknown is never turned into 0);
  * one label definition per training set (no mixing of label semantics);
  * no held-out video (id check);
  * every training frame must exist in the candidate set used for its features.

Model versions are immutable: data/processed/frame_al/models/<version>/ holds provenance.json + the members as LightGBM model
strings. A version directory is never overwritten (a second save must be byte-identical, otherwise ModelVersionConflict).
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from safedrive_v4.n3_07a import uncertainty as U
from safedrive_v4.n3_07a.loop import MODEL_CONFIG
from safedrive_v4.n3_07a.model import FrameEnsemble

N_MEMBERS = 5
DEFAULT_SEED = 13000
ACCEPTED = "accepted"
LABEL_DEFINITIONS = ("frame-anticipation-v1", "nexar-interval-v1")
LABEL_SOURCES = ("human_frame", "nexar_dev", "synthetic")
MODEL_ROOT = "data/processed/frame_al/models"
N_FEATURES = 528


class UnreviewedLabel(ValueError):
    pass


class MixedLabelSemantics(ValueError):
    pass


class HeldOutTraining(PermissionError):
    pass


class ModelNotEligible(RuntimeError):
    """The model cannot score (no model, or it learned a single class)."""


class SchemaMismatch(RuntimeError):
    pass


class ModelVersionConflict(RuntimeError):
    pass


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def _resolve(p) -> Path:
    from src.utils.config import resolve
    return resolve(str(p))


# ------------------------------------------------------------------ schema / code provenance
def feature_schema() -> dict:
    """The model input schema: v3 bundle feature names / groups / window (read-only) + the locked frame_matrix code hash."""
    from safedrive_v4.n3_07a.features import V3_GROUPS, W, bundle_spec
    b = bundle_spec()
    names = list(b["feature_names"])
    if len(names) != N_FEATURES or list(b["groups"]) != V3_GROUPS or float(b["window_s"]) != W:
        raise SchemaMismatch("v3 bundle schema differs from the E9 frame_matrix schema")
    return {"n_features": len(names), "feature_names_sha256": _sha(names), "groups": V3_GROUPS, "window_s": W}


def locked_code_hashes() -> dict:
    from safedrive_v4.n3_07a.manifest import code_hashes
    h = code_hashes()
    return {k: h[k] for k in ("safedrive_v4/n3_07a/model.py", "safedrive_v4/n3_07a/uncertainty.py",
                              "safedrive_v4/n3_07a/features.py", "safedrive_v4/n3_07a/sampler.py")}


# ------------------------------------------------------------------ training data
@dataclass(frozen=True)
class TrainingLabel:
    frame_id: str
    video_id: str
    label: int | None
    review_status: str
    label_definition: str
    label_source: str


@dataclass
class TrainingSet:
    labels: list
    heldout_ids: frozenset = field(default_factory=frozenset)

    def __post_init__(self):
        bad = [x for x in self.labels if x.review_status != ACCEPTED]
        if bad:
            raise UnreviewedLabel(f"{len(bad)} label(s) not reviewed/accepted (e.g. {bad[0].frame_id}: {bad[0].review_status})")
        unk = [x for x in self.labels if x.label not in (0, 1)]
        if unk:
            raise UnreviewedLabel(f"{len(unk)} label(s) are not risk/normal (unknown is never a negative)")
        defs = {x.label_definition for x in self.labels}
        if len(defs) > 1:
            raise MixedLabelSemantics(f"label definitions mixed: {sorted(defs)}")
        if defs - set(LABEL_DEFINITIONS):
            raise MixedLabelSemantics(f"unknown label definition {defs}")
        if {x.label_source for x in self.labels} - set(LABEL_SOURCES):
            raise ValueError("unknown label source")
        ho = sorted({x.video_id for x in self.labels} & set(self.heldout_ids))
        if ho:
            raise HeldOutTraining(f"held-out video(s) in the training set: {ho[:3]}")
        ids = [x.frame_id for x in self.labels]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate frame in the training set")

    @property
    def n_pos(self) -> int:
        return sum(1 for x in self.labels if x.label == 1)

    @property
    def n_neg(self) -> int:
        return sum(1 for x in self.labels if x.label == 0)

    @property
    def label_definition(self) -> str | None:
        return self.labels[0].label_definition if self.labels else None

    def digest(self) -> str:
        return _sha(sorted((x.frame_id, x.label, x.label_definition, x.label_source) for x in self.labels))

    def provenance(self) -> dict:
        from collections import Counter
        return {"digest": self.digest(), "n": len(self.labels), "n_pos": self.n_pos, "n_neg": self.n_neg,
                "n_videos": len({x.video_id for x in self.labels}), "label_definition": self.label_definition,
                "label_sources": dict(Counter(x.label_source for x in self.labels)),
                "frame_ids_sha256": _sha(sorted(x.frame_id for x in self.labels))}


# ------------------------------------------------------------------ model version
class _BoosterMember:
    """A LightGBM member restored from its model string; same predict_proba contract as LGBMClassifier."""

    def __init__(self, model_str: str):
        import lightgbm as lgb
        self.booster = lgb.Booster(model_str=model_str)

    def predict_proba(self, X):
        p = self.booster.predict(X)
        return np.column_stack([1 - p, p])


@dataclass
class ModelVersion:
    version: str
    model_sha256: str | None              # sha256 of the members' model strings (None if degenerate)
    degenerate: bool
    n_members: int
    seed: int
    provenance: dict
    ensemble: FrameEnsemble
    member_strings: list = field(default_factory=list, repr=False)

    def predict_samples(self, X: np.ndarray) -> np.ndarray:
        return self.ensemble.predict_samples(X)


def _member_strings(ens: FrameEnsemble) -> list[str]:
    return [m.booster_.model_to_string() for m in ens.members]


def train(training: TrainingSet, cand, seed: int = DEFAULT_SEED, n_members: int = N_MEMBERS, order: list | None = None) -> ModelVersion:
    """Train the locked FrameEnsemble on the accepted labels; features come from the candidate set (same v3 window features).
    Row order matters for the video bootstrap: `order` (a permutation of the training frame ids, e.g. the label-reveal order as in
    E9's run_unit) or, by default, candidate-table order. The order hash is part of the provenance."""
    schema = feature_schema()
    if cand.X.shape[1] != schema["n_features"]:
        raise SchemaMismatch(f"candidate features have {cand.X.shape[1]} columns, schema {schema['n_features']}")
    pos = {f: i for i, f in enumerate(cand.table.frame_id)}
    missing = [x.frame_id for x in training.labels if x.frame_id not in pos]
    if missing:
        raise ValueError(f"{len(missing)} training frame(s) not in the candidate set (e.g. {missing[0]})")
    by_id = {x.frame_id: x for x in training.labels}
    if order is None:
        labels = sorted(training.labels, key=lambda x: pos[x.frame_id])
    else:
        if sorted(order) != sorted(by_id):
            raise ValueError("order must be a permutation of the training frame ids")
        labels = [by_id[f] for f in order]
    ii = np.array([pos[x.frame_id] for x in labels], int)
    y = np.array([x.label for x in labels], int)
    groups = cand.table.video_id.values[ii]
    t0 = time.perf_counter()
    ens = FrameEnsemble(n_members, seed).fit(cand.X[ii], y, groups)
    t_train = time.perf_counter() - t0
    strings = [] if ens.degenerate else _member_strings(ens)
    msha = None if ens.degenerate else hashlib.sha256("\n".join(strings).encode()).hexdigest()
    prov = {"schema": "frame_al-model-v1", "model_config": MODEL_CONFIG, "n_members": n_members, "seed": seed,
            "training_set": training.provenance(), "training_order_sha256": _sha([x.frame_id for x in labels]),
            "feature_schema": schema,
            "feature_config_sha256": cand.feature_config_sha256 or _current_feature_config(),
            "candidate_set_kind": cand.kind, "locked_code_sha256": locked_code_hashes(), "libraries": library_versions(),
            "degenerate": ens.degenerate, "bootstrap_redraws": ens.redraws, "prevalence": ens.prevalence,
            "model_sha256": msha, "train_seconds": round(t_train, 3)}
    version = "fm-" + _sha({k: v for k, v in prov.items() if k not in ("train_seconds",)})[:16]
    prov["version"] = version
    return ModelVersion(version, msha, ens.degenerate, n_members, seed, prov, ens, strings)


def library_versions() -> dict:
    """Bit-reproducibility of the members holds for the same library versions (recorded; differences are reported, not hidden)."""
    import sys

    import lightgbm
    import sklearn
    return {"python": sys.version.split()[0], "numpy": np.__version__, "lightgbm": lightgbm.__version__, "sklearn": sklearn.__version__}


def _current_feature_config() -> str:
    from safedrive_v4.frame_al.candidates import frozen_feature_config_ok
    return frozen_feature_config_ok()


def save(mv: ModelVersion, root: str | Path = MODEL_ROOT) -> Path:
    """Immutable store: never overwrites; an existing version must be byte-identical."""
    d = _resolve(root) / mv.version
    files = {"provenance.json": json.dumps(mv.provenance, indent=1, sort_keys=True)}
    for i, s in enumerate(mv.member_strings):
        files[f"member_{i}.txt"] = s
    if d.exists():
        for name, content in files.items():
            p = d / name
            if not p.exists() or p.read_text(encoding="utf-8") != content:
                raise ModelVersionConflict(f"{mv.version}: existing version differs ({name}); versions are never overwritten")
        return d
    tmp = d.with_name(d.name + ".tmp")
    tmp.mkdir(parents=True, exist_ok=False)
    for name, content in files.items():
        (tmp / name).write_text(content, encoding="utf-8")
    (tmp / "saved_at.txt").write_text(datetime.now().isoformat(timespec="seconds"), encoding="utf-8")
    tmp.rename(d)
    return d


def load(version: str, root: str | Path = MODEL_ROOT) -> ModelVersion:
    d = _resolve(root) / version
    prov = json.loads((d / "provenance.json").read_text(encoding="utf-8"))
    ens = FrameEnsemble(prov["n_members"], prov["seed"])
    ens.degenerate, ens.prevalence, ens.redraws = prov["degenerate"], prov["prevalence"], prov["bootstrap_redraws"]
    strings = []
    if not prov["degenerate"]:
        strings = [(d / f"member_{i}.txt").read_text(encoding="utf-8") for i in range(prov["n_members"])]
        if hashlib.sha256("\n".join(strings).encode()).hexdigest() != prov["model_sha256"]:
            raise ModelVersionConflict(f"{version}: member files do not match model_sha256")
        ens.members = [_BoosterMember(s) for s in strings]
    if prov["locked_code_sha256"] != locked_code_hashes():
        raise SchemaMismatch(f"{version}: locked n3_07a code changed since the model was trained")
    return ModelVersion(version, prov["model_sha256"], prov["degenerate"], prov["n_members"], prov["seed"], prov, ens, strings)


# ------------------------------------------------------------------ scoring
def check_compatibility(mv: ModelVersion, cand) -> None:
    schema = feature_schema()
    if mv.provenance["feature_schema"] != schema:
        raise SchemaMismatch("model feature schema differs from the current v3 bundle schema")
    if cand.X.shape[1] != schema["n_features"] or cand.X.dtype != np.float32:
        raise SchemaMismatch(f"candidate features {cand.X.shape} {cand.X.dtype} do not match the schema")
    if not np.isfinite(cand.X).all():
        raise SchemaMismatch("non-finite candidate features")
    fc = cand.feature_config_sha256 or _current_feature_config()
    if fc != mv.provenance["feature_config_sha256"]:
        raise SchemaMismatch("feature configuration of the candidates differs from the model's")
    if mv.provenance["locked_code_sha256"] != locked_code_hashes():
        raise SchemaMismatch("locked n3_07a code changed since the model was trained")


def previous_keyframes(table: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Exactly loop.prepare: the keyframe 0.5 s (5 steps) earlier; has_prev when step-5 >= 0 and t - 0.5 >= 1.0 s."""
    prev = table.assign(step=table.step - 5)
    has_prev = (prev.step.values >= 0) & (table.t.values - 0.5 >= 1.0 - 1e-6)
    return prev[has_prev], has_prev


@dataclass
class Scores:
    model_version: str
    stage: str
    ranking_basis: str                    # "p_mean" (COLD_START) | "U-H" (U_H)
    table: pd.DataFrame                   # frame_id, p_m0..p_m4, p_mean, U-H, U-MI, U-SD, U-MG, U-MGop, U-TV, ranking_score
    tau: float
    seconds: float


def score(mv: ModelVersion, cand, stage, training: TrainingSet) -> Scores:
    """Scores every candidate. Refuses unless the stage is COLD_START or U_H (stage.py decides; never SEED / FALLBACK)."""
    from safedrive_v4.frame_al.stage import Stage
    if stage.name not in (Stage.COLD_START, Stage.U_H):
        raise ModelNotEligible(f"stage {stage.name}: the model is not eligible for scoring ({stage.reason})")
    if mv.degenerate:
        raise ModelNotEligible("degenerate (single-class) model")
    if stage.model_version != mv.version:
        raise ModelNotEligible("stage was decided for another model version")
    check_compatibility(mv, cand)
    t0 = time.perf_counter()
    from safedrive_v4.n3_07a.features import frame_matrix
    P = mv.predict_samples(cand.X)                                       # (M, N)
    prev, hp = previous_keyframes(cand.table)
    pprev = np.zeros(len(cand.table))
    if len(prev):
        pprev[hp] = mv.predict_samples(frame_matrix(cand.source, prev)).mean(0)
    pos = {f: i for i, f in enumerate(cand.table.frame_id)}
    neg_ii = np.array([pos[x.frame_id] for x in training.labels if x.label == 0 and x.frame_id in pos], int)
    tau = U.operational_tau(P.mean(0)[neg_ii] if len(neg_ii) else [])
    M = U.metrics(P, tau, pprev, hp)
    df = pd.DataFrame({"frame_id": cand.table.frame_id.values})
    for m in range(P.shape[0]):
        df[f"p_m{m}"] = P[m]
    df["p_mean"] = M["p_mean"]
    for k in U.METRICS:
        df[k] = M[k]
    basis = "p_mean" if stage.name == Stage.COLD_START else "U-H"
    df["ranking_score"] = df[basis]
    return Scores(mv.version, stage.name, basis, df, float(tau), time.perf_counter() - t0)
