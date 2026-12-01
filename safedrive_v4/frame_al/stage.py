"""Stage management SEED -> FALLBACK -> COLD_START -> U_H (design §4; approved decisions 3 and Q1).

Decided BEFORE every round from the model actually in use and the labels accepted so far:
  SEED        no model yet                                          -> constrained random seed set
  FALLBACK    the model learned a single class (degenerate)         -> random; no model score exists
  COLD_START  two classes, n_pos < 10                               -> rank by p_mean (risk probability), NOT uncertainty
  U_H         two classes, n_pos >= 10                              -> rank by U-H
n_pos = accepted risk labels IN THE TRAINING SET OF THE CURRENT MODEL (threshold = n3_07a.sampler.COLD_START_MIN_POSITIVES, the E9
value). Labels that are pending / in progress / completed-but-unreviewed / rejected never count (TrainingSet refuses them).
If labels were accepted after the model was trained (training-set digest differs), selection is BLOCKED (ModelStale): retrain
first. The stage may move backwards (e.g. a rejected risk label drops n_pos below 10)."""
from __future__ import annotations

from dataclasses import dataclass

from safedrive_v4.n3_07a.sampler import COLD_START_MIN_POSITIVES


class Stage:
    SEED = "SEED"
    FALLBACK = "FALLBACK"
    COLD_START = "COLD_START"
    U_H = "U_H"
    RANKING = {SEED: "random (seed set)", FALLBACK: "random (single-class model, no score)",
               COLD_START: "p_mean (risk probability; cold start)", U_H: "U-H (model uncertainty)"}


class ModelStale(RuntimeError):
    """Accepted labels exist that the current model was not trained on."""


@dataclass(frozen=True)
class StageDecision:
    name: str
    reason: str
    model_version: str | None
    n_pos: int
    n_neg: int
    threshold: int = COLD_START_MIN_POSITIVES

    @property
    def ranking(self) -> str:
        return Stage.RANKING[self.name]

    def as_dict(self) -> dict:
        return {"stage": self.name, "ranking": self.ranking, "reason": self.reason, "model_version": self.model_version,
                "n_pos": self.n_pos, "n_neg": self.n_neg, "threshold": self.threshold}


def decide(model, accepted) -> StageDecision:
    """model: ModelVersion or None; accepted: the TrainingSet of ALL labels accepted so far."""
    if model is None:
        return StageDecision(Stage.SEED, "no model yet", None, accepted.n_pos, accepted.n_neg)
    tp = model.provenance["training_set"]
    if tp["digest"] != accepted.digest():
        raise ModelStale(f"model {model.version} was trained on {tp['n']} labels; {len(accepted.labels)} accepted now - retrain first")
    n_pos, n_neg = tp["n_pos"], tp["n_neg"]
    if model.degenerate:
        return StageDecision(Stage.FALLBACK, f"training set has a single class (pos {n_pos}, neg {n_neg})", model.version, n_pos, n_neg)
    if n_pos < COLD_START_MIN_POSITIVES:
        return StageDecision(Stage.COLD_START, f"{n_pos} < {COLD_START_MIN_POSITIVES} accepted risk labels in the training set",
                             model.version, n_pos, n_neg)
    return StageDecision(Stage.U_H, f"{n_pos} >= {COLD_START_MIN_POSITIVES} accepted risk labels in the training set",
                         model.version, n_pos, n_neg)
