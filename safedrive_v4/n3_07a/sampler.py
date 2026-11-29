"""Constrained keyframe sampler with the six registered strategies (protocol lock §2-§3).

The sampler only sees a LABEL-FREE candidate table (frame_id, video_id, step, t, frame_index) and per-frame score arrays
aligned with it. It never receives the oracle. Constraints (identical for every strategy):
  spacing     two selected keyframes of the same video are >= 1.0 s apart (against everything already labelled and the batch)
  batch cap   at most 4 keyframes per video per batch
  total cap   at most 8 keyframes per video over the whole run (cumulative)
Tie-breaking: a stable key blake2b(seed, round, frame_id) in [0, 1) (independent of the row order of the table); the random
strategy uses the same key as its priority. Ranks: rk(x) = (average rank - 1) / (n - 1) among the currently FEASIBLE candidates.
Exhaustion: when no feasible candidate remains the batch stops short; `info["shortfall"]` > 0 and `info["exhausted"]` = True.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from safedrive_v4.n3_07a.data import FORBIDDEN_COLUMNS

STRATEGIES = ("I1_random", "I2_uncertainty", "I3_diversity", "I4_class_balanced", "I5_unc_div", "I6_unc_div_rar")
WEIGHTS = {"I5_unc_div": {"U": 2 / 3, "D": 1 / 3, "R": 0.0}, "I6_unc_div_rar": {"U": 1 / 2, "D": 1 / 4, "R": 1 / 4}}
COLD_START_MIN_POSITIVES = 10
CLASS_BALANCE_TOP_QUANTILE = 0.90


@dataclass
class Rules:
    spacing_s: float = 1.0
    batch_cap: int = 4
    total_cap: int = 8


@dataclass
class State:
    """Cumulative selection state of one run (labelled set, incl. the seed set)."""
    selected: list = field(default_factory=list)           # frame ids in selection order
    times: dict = field(default_factory=dict)              # video -> list of selected t
    rounds: list = field(default_factory=list)

    def add(self, fid: str, video: str, t: float) -> None:
        self.selected.append(fid)
        self.times.setdefault(video, []).append(float(t))


def tiebreak(seed: int, rnd: int, ids) -> np.ndarray:
    out = np.empty(len(ids))
    for i, fid in enumerate(ids):
        h = hashlib.blake2b(f"{seed}|{rnd}|{fid}".encode(), digest_size=8).digest()
        out[i] = int.from_bytes(h, "big") / 2 ** 64
    return out


def rk(x: np.ndarray) -> np.ndarray:
    n = len(x)
    if n <= 1:
        return np.ones(n)
    return (rankdata(x, method="average") - 1) / (n - 1)


class FrameSampler:
    def __init__(self, candidates: pd.DataFrame, rules: Rules | None = None, seed: int = 0):
        bad = FORBIDDEN_COLUMNS & set(candidates.columns)
        if bad:
            raise ValueError(f"candidate table must not carry label information: {sorted(bad)}")
        assert candidates.frame_id.is_unique
        self.c = candidates.reset_index(drop=True)
        self.rules = rules or Rules()
        self.seed = seed
        self.vid = self.c.video_id.values
        self.t = self.c.t.values.astype(float)
        self.ids = self.c.frame_id.values
        self.pos = {f: i for i, f in enumerate(self.ids)}
        self.by_video = self.c.groupby("video_id", sort=False).indices

    # ------------------------------------------------------------------ feasibility
    def feasible(self, state: State, batch_count: dict | None = None) -> np.ndarray:
        """Candidates that may be added now: not selected, cumulative cap, batch cap, spacing."""
        ok = np.ones(len(self.c), bool)
        sel = set(state.selected)
        ok[[self.pos[f] for f in sel if f in self.pos]] = False
        batch_count = batch_count or {}
        for v, ts in state.times.items():
            if v not in self.by_video:
                continue
            idx = self.by_video[v]
            if len(ts) >= self.rules.total_cap or batch_count.get(v, 0) >= self.rules.batch_cap:
                ok[idx] = False
                continue
            tv = self.t[idx]
            near = np.any(np.abs(tv[:, None] - np.asarray(ts)[None, :]) < self.rules.spacing_s - 1e-9, axis=1)
            ok[idx[near]] = False
        return ok

    def _block_after_pick(self, ok: np.ndarray, i: int, state: State, batch_count: dict) -> None:
        v = self.vid[i]
        idx = self.by_video[v]
        ok[i] = False
        if len(state.times.get(v, [])) >= self.rules.total_cap or batch_count[v] >= self.rules.batch_cap:
            ok[idx] = False
        else:
            ok[idx[np.abs(self.t[idx] - self.t[i]) < self.rules.spacing_s - 1e-9]] = False

    # ------------------------------------------------------------------ selection
    def select(self, strategy: str, B: int, state: State, rnd: int, scores: dict | None = None,
               n_revealed_positive: int = 0, z_labelled: np.ndarray | None = None) -> tuple[list[str], dict]:
        """scores: per-candidate arrays aligned with the table: 'U' (primary uncertainty), 'q' (predicted probability),
        'R' (rarity), 'z' (embedding, (N, d)). Returns (selected ids in pick order, info)."""
        if strategy not in STRATEGIES:
            raise ValueError(strategy)
        scores = scores or {}
        for k, a in scores.items():
            if len(a) != len(self.c):
                raise ValueError(f"score {k} has {len(a)} rows for {len(self.c)} candidates (per-frame scores required)")
        tb = tiebreak(self.seed, rnd, self.ids)
        batch_count: dict = {}
        ok = self.feasible(state)
        n_feasible_start = int(ok.sum())
        cold = n_revealed_positive < COLD_START_MIN_POSITIVES
        U = scores.get("U")
        if strategy in ("I2_uncertainty", "I5_unc_div", "I6_unc_div_rar") and cold:
            U = scores["q"]                     # cold start: propensity instead of uncertainty (registered; ablation B7)
        picks: list[int] = []

        def take(i: int) -> None:
            picks.append(i)
            v = self.vid[i]
            batch_count[v] = batch_count.get(v, 0) + 1
            state.add(self.ids[i], v, self.t[i])
            self._block_after_pick(ok, i, state, batch_count)

        if strategy in ("I1_random", "I2_uncertainty"):
            key = tb if strategy == "I1_random" else None
            order = np.argsort(key) if key is not None else np.lexsort((tb, -np.asarray(U, float)))
            for i in order:
                if len(picks) >= B:
                    break
                if ok[i]:
                    take(i)
        elif strategy == "I4_class_balanced":
            q = np.asarray(scores["q"], float)
            thr = np.quantile(q[ok], CLASS_BALANCE_TOP_QUANTILE) if ok.any() else np.inf
            top = q >= thr
            want = {True: (B + 1) // 2, False: B // 2}
            for stratum in (True, False):
                for i in np.argsort(tb):
                    if want[stratum] <= 0:
                        break
                    if ok[i] and top[i] == stratum:
                        take(i)
                        want[stratum] -= 1
            for i in np.argsort(tb):                  # one stratum short -> fill from the other (registered rule)
                if len(picks) >= B:
                    break
                if ok[i]:
                    take(i)
        else:   # I3, I5, I6: greedy with k-center distance
            Z = np.asarray(scores["z"], float)
            mind = np.full(len(self.c), np.inf)
            if z_labelled is not None and len(z_labelled):
                for zz in np.asarray(z_labelled, float):
                    mind = np.minimum(mind, np.linalg.norm(Z - zz, axis=1))
            w = WEIGHTS.get(strategy, {"U": 0.0, "D": 1.0, "R": 0.0})
            while len(picks) < B and ok.any():
                f = np.flatnonzero(ok)
                if strategy == "I3_diversity":
                    s = mind[f]
                else:
                    s = w["U"] * rk(np.asarray(U, float)[f]) + w["D"] * rk(mind[f])
                    if w["R"]:
                        s = s + w["R"] * rk(np.asarray(scores["R"], float)[f])
                j = f[np.lexsort((tb[f], -s))[0]]
                take(j)
                mind = np.minimum(mind, np.linalg.norm(Z - Z[j], axis=1))
        sel = [self.ids[i] for i in picks]
        info = {"strategy": strategy, "round": rnd, "requested": B, "selected": len(sel), "shortfall": B - len(sel),
                "exhausted": len(sel) < B, "feasible_at_start": n_feasible_start, "cold_start": bool(cold),
                "videos": len(set(self.vid[i] for i in picks)), "max_per_video_in_batch": max(batch_count.values(), default=0)}
        state.rounds.append(info)
        return sel, info

    def seed_set(self, n: int, seed_key: int, state: State) -> list[str]:
        """Random initial labelled set (same for every strategy of a (fold, seed) unit), with the same constraints."""
        sub = FrameSampler(self.c, self.rules, seed=seed_key)
        sel, _ = sub.select("I1_random", n, state, rnd=-1)
        return sel

    def init_state(self, ids: list[str]) -> State:
        """A fresh run state starting from a given labelled set (the shared seed set)."""
        st = State()
        for f in ids:
            i = self.pos[f]
            st.add(f, self.vid[i], self.t[i])
        return st

    def audit(self, state: State) -> dict:
        """Re-check every constraint on a finished state (used by tests and the pilot)."""
        viol = {"spacing": 0, "total_cap": 0, "duplicates": len(state.selected) - len(set(state.selected))}
        for v, ts in state.times.items():
            ts = sorted(ts)
            viol["spacing"] += int(np.sum(np.diff(ts) < self.rules.spacing_s - 1e-9))
            viol["total_cap"] += int(len(ts) > self.rules.total_cap)
        return viol
