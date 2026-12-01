"""Selection explanations (coordinator only) and the blind annotator payload (design §3; milestone 3).

An explanation is DERIVED, never invented: the batch is replayed with the locked sampler's own primitives (tiebreak, feasible,
_block_after_pick, the same sort keys) and the replay must reproduce the recorded picks exactly, otherwise ExplanationMismatch.
From the replay each pick gets:
  rank_at_round_start        1-based position in the ranking among the candidates feasible at the start of the batch
  skipped_higher_ranked      higher-ranked candidates passed over because an earlier pick of this batch blocked them
  blocked_neighbours         same-video candidates that this pick made infeasible (spacing / per-batch cap / per-run cap)
Score fields are filled only when the stage actually ranked by them: p_mean for COLD_START / U_H / top_p; u_h only when the
ranking basis is U-H. SEED and FALLBACK carry no model score (null with a reason); no U-H wording is ever produced for them or
for COLD_START.

Blind annotation: `annotator_payload` is a separate whitelist (task id, keyed clip reference, time, frame index, context). The raw
video id is replaced by a keyed hash (a Nexar id could be looked up). It carries no score,
rank, strategy, stage, round or reason, and its order is a keyed hash of the frame id (not the pick order, which would leak rank).
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass

import numpy as np

from safedrive_v4.n3_07a.sampler import FrameSampler, tiebreak

ANNOTATOR_FIELDS = ("task_id", "clip_ref", "t", "frame_index", "context_s")
CONTEXT_S = 3.0


class ExplanationMismatch(RuntimeError):
    pass


@dataclass
class Explanation:
    frame_id: str
    video_id: str
    t: float
    step: int
    frame_index: int
    strategy: str
    stage: str
    selection_mode: str
    ranking_basis: str
    round_id: int
    seed: int
    pick_order: int
    rank_at_round_start: int
    n_feasible_at_round_start: int
    skipped_higher_ranked: int
    blocked_neighbours: list
    model_version: str | None
    model_sha256: str | None
    p_mean: float | None
    u_h: float | None
    priority_value: float | None
    score_note: str | None
    reason: str

    def as_dict(self) -> dict:
        return asdict(self)


def _reason(basis: str, strategy: str, rank: int, n: int, p: float | None, u: float | None) -> str:
    if basis == "random_seed":
        return f"Tập khởi đầu ngẫu nhiên (giai đoạn SEED, chưa có mô hình); thứ tự ngẫu nhiên có ràng buộc, vị trí {rank}/{n}."
    if basis == "random":
        if strategy == "random":
            return f"Đối chứng ngẫu nhiên (Random); vị trí {rank}/{n}. Không dùng điểm mô hình."
        return f"Ngẫu nhiên (FALLBACK: mô hình chỉ học được một lớp, không có điểm); vị trí {rank}/{n}."
    if basis == "p_mean":
        if strategy == "top_p":
            return (f"TOP_P (nhánh đối chứng nghiên cứu R, không thuộc E9): xếp theo xác suất nguy hiểm p̄ = {p:.4f}, "
                    f"hạng {rank}/{n}. Không dùng điểm độ bất định.")
        return (f"Khởi đầu lạnh (COLD_START: < 10 nhãn nguy hiểm đã duyệt trong tập huấn luyện): ưu tiên xác suất nguy hiểm "
                f"p̄ = {p:.4f}, hạng {rank}/{n}. Đây không phải điểm độ bất định.")
    return f"Giai đoạn U-H: độ bất định U-H = {u:.4f} (p̄ = {p:.4f}), hạng {rank}/{n}."


def explain(result, cand, scores=None, rules=None) -> list[Explanation]:
    table = cand.table
    sampler = FrameSampler(table, rules, seed=result.seed)
    ids = sampler.ids
    rnd = -1 if result.ranking_basis == "random_seed" else result.round_id
    tb = tiebreak(result.seed, rnd, ids)
    if result.ranking_basis in ("random_seed", "random"):
        order = np.argsort(tb)
        pri = None
    else:
        if scores is None or list(scores.table.frame_id) != list(table.frame_id):
            raise ExplanationMismatch("explaining a model-ranked batch needs the aligned scores used for it")
        col = "U-H" if result.ranking_basis == "U-H" else "p_mean"
        pri = scores.table[col].values.astype(float)
        order = np.lexsort((tb, -pri))
    state = sampler.init_state(result.state_before)
    ok = sampler.feasible(state)
    n_feasible = int(ok.sum())
    rank_of = np.full(len(ids), -1)
    rank_of[order[ok[order]]] = np.arange(1, n_feasible + 1)
    batch_count: dict = {}
    picks, out_rows, skipped = [], [], 0
    for i in order:
        if len(picks) >= result.budget:
            break
        if not ok[i]:
            if rank_of[i] > 0:
                skipped += 1                       # feasible at start, blocked by an earlier pick of this batch
            continue
        v = sampler.vid[i]
        idx = sampler.by_video[v]
        before = ok[idx].copy()
        batch_count[v] = batch_count.get(v, 0) + 1
        state.add(ids[i], v, sampler.t[i])
        sampler._block_after_pick(ok, i, state, batch_count)
        blocked = [ids[j] for j, b0, b1 in zip(idx, before, ok[idx]) if b0 and not b1 and j != i]
        picks.append(ids[i])
        out_rows.append((i, int(rank_of[i]), skipped, blocked))
    if picks != list(result.selected):
        raise ExplanationMismatch("replaying the locked sampler does not reproduce the recorded selection")
    sc = scores.table.set_index("frame_id") if scores is not None else None
    exps = []
    for k, (i, rank, skip, blocked) in enumerate(out_rows, start=1):
        r = table.iloc[i]
        p = u = None
        note = None
        if result.ranking_basis in ("p_mean", "U-H"):
            p = float(sc.at[r.frame_id, "p_mean"])
            if result.ranking_basis == "U-H":
                u = float(sc.at[r.frame_id, "U-H"])
        else:
            note = "no model score: random selection" + (" (no model yet)" if result.ranking_basis == "random_seed" else
                                                           " (single-class model)" if result.stage == "FALLBACK" else "")
        exps.append(Explanation(r.frame_id, r.video_id, float(r.t), int(r.step), int(r.frame_index), result.strategy, result.stage,
                                result.selection_mode, result.ranking_basis, result.round_id, result.seed, k, rank, n_feasible, skip, blocked,
                                result.model_version, result.model_sha256, p, u,
                                None if pri is None else float(pri[i]), note,
                                _reason(result.ranking_basis, result.strategy, rank, n_feasible, p, u)))
    return exps


def task_id(frame_id: str, salt: str) -> str:
    return hashlib.blake2b(f"{salt}|{frame_id}".encode(), digest_size=8).hexdigest()


def clip_ref(video_id: str, salt: str) -> str:
    return hashlib.blake2b(f"{salt}|clip|{video_id}".encode(), digest_size=8).hexdigest()


def resolve_tasks(selected: list, salt: str) -> dict:
    """Coordinator side: task_id -> frame_id (the annotator never receives this mapping)."""
    return {task_id(f, salt): f for f in selected}


def annotator_payload(explanations_or_result, cand, salt: str) -> list[dict]:
    """The ONLY data sent to the annotator UI. Whitelisted fields; order by keyed hash, not by pick order / rank.
    `salt` is a per-campaign secret kept with the coordinator."""
    sel = explanations_or_result.selected if hasattr(explanations_or_result, "selected") else \
        [e.frame_id for e in explanations_or_result]
    t = cand.table.set_index("frame_id")
    tasks = [{"task_id": task_id(f, salt), "clip_ref": clip_ref(str(t.at[f, "video_id"]), salt), "t": float(t.at[f, "t"]),
              "frame_index": int(t.at[f, "frame_index"]), "context_s": CONTEXT_S} for f in sel]
    tasks.sort(key=lambda d: d["task_id"])
    for d in tasks:
        assert tuple(d) == ANNOTATOR_FIELDS
    return tasks
