"""Research ensemble for E9: M LightGBM members with the v3 parameters (src.prediction.light_models.make_model('lgbm')),
each trained on a bootstrap of labelled VIDEOS. A bootstrap lacking a class is redrawn (deterministically, up to 50 times);
if the labelled set itself has a single class the ensemble is 'degenerate' and predicts the labelled prevalence (recorded).
This is a research model only; it is never the frozen v3 model and is never deployed."""
from __future__ import annotations

import numpy as np


class FrameEnsemble:
    def __init__(self, n_members: int = 5, seed: int = 0):
        self.n_members, self.seed = n_members, seed
        self.members: list = []
        self.redraws = 0
        self.degenerate = False
        self.prevalence = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> "FrameEnsemble":
        from src.prediction.light_models import make_model
        y = np.asarray(y).astype(int)
        self.prevalence = float(y.mean()) if len(y) else 0.0
        self.members = []
        if len(np.unique(y)) < 2:
            self.degenerate = True
            return self
        rng = np.random.default_rng(self.seed)
        ug = np.unique(groups)
        rows = {g: np.where(groups == g)[0] for g in ug}
        for i in range(self.n_members):
            for _ in range(50):
                ii = np.concatenate([rows[g] for g in rng.choice(ug, size=len(ug), replace=True)])
                if len(np.unique(y[ii])) == 2:
                    break
                self.redraws += 1
            else:
                ii = np.arange(len(y))
            m = make_model("lgbm", self.seed + i)
            m.fit(X[ii], y[ii])
            self.members.append(m)
        return self

    def predict_samples(self, X: np.ndarray) -> np.ndarray:
        if self.degenerate:
            return np.full((self.n_members, len(X)), self.prevalence)
        return np.stack([m.predict_proba(X)[:, 1] for m in self.members])
