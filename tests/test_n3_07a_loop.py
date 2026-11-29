"""E9 unit loop on a small real subset: same pool / seed set / budgets for all strategies, reveal order, constraints,
blur requirement, and evaluation still locked (no performance number can be produced before READY TO RUN)."""
from __future__ import annotations

import glob

import pytest

from src.utils.config import resolve

pytestmark = pytest.mark.skipif(not glob.glob(str(resolve("data/processed/features/clean/00063.npz"))), reason="no caches")


@pytest.fixture(scope="module")
def small():
    from safedrive_v4.n3_07a import loop
    from safedrive_v4.n3_07a.data import FrameStudy
    st = FrameStudy(max_videos=80)
    prep = loop.prepare(st, 2, "S", require_blur=False)
    return st, prep


def test_unit_same_pool_seed_set_and_reveal_order(small):
    from safedrive_v4.n3_07a import loop
    from safedrive_v4.n3_07a.sampler import STRATEGIES
    st, prep = small
    res = loop.run_unit(st, 2, 0, prep, budgets=(20, 40, 80), n_members=3)
    assert set(res["strategies"]) == set(STRATEGIES)
    for s, r in res["strategies"].items():
        assert r["selected"][:20] == res["seed_set"]                     # identical seed set for every strategy
        assert set(r["selected"]) <= set(prep["cand"].frame_id)          # identical candidate pool
        assert r["audit"] == {"spacing": 0, "total_cap": 0, "duplicates": 0}
        assert [e["round"] for e in r["reveal_log"]] == [0, 1, 2]       # reveal strictly after each selection round
        assert all(x["max_per_video_in_batch"] <= 4 for x in r["rounds"])
        assert r["final_n"] == 80 or any(x["exhausted"] for x in r["rounds"])
    again = loop.run_unit(st, 2, 0, prep, budgets=(20, 40, 80), n_members=3)
    assert all(again["strategies"][s]["selected"] == res["strategies"][s]["selected"] for s in STRATEGIES)   # reproducible


def test_eval_fold_videos_never_in_pool(small):
    st, prep = small
    assert not set(prep["cand"].video_id) & set(st.videos_in([2]))


def test_blur_is_required_for_the_main_protocol(small):
    from safedrive_v4.n3_07a import loop
    st, _ = small
    with pytest.raises(RuntimeError):
        loop.prepare(st, 2, "S", decoded={"x": (0.5, 10.0, 0.0)}, require_blur=True)


def test_evaluation_is_locked(small):
    from safedrive_v4.n3_07a import loop
    st, prep = small
    with pytest.raises(NotImplementedError):
        loop.run_unit(st, 2, 0, prep, strategies=("I1_random",), budgets=(20, 40), n_members=3, evaluate=True)
