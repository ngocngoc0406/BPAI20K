"""Compute the enhanced relational channels (safedrive_v4.temporal.rel2) for every dev video from the feature cache.

  python -m scripts.build_rel2        -> data/processed/features_rel2/<id>.npy  (git-ignored; held-out never read)
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "data/processed/features_rel2"
CACHE = ROOT / "data/processed/features/clean"


def work(v):
    from safedrive_v4.temporal.rel2 import derive_rel2
    p = OUT / f"{v}.npy"
    if not p.exists():
        f = np.load(CACHE / f"{v}.npz")
        np.save(p, derive_rel2(f["times"], f["tracks"], f["ego"]))
    return v


def main():
    from compare_y11m_v3 import make_study
    st = make_study("data/processed/features")
    assert not st.test and not st.test_ext
    OUT.mkdir(parents=True, exist_ok=True)
    ids = sorted(st.dev)
    del st
    with Pool(5) as pool:
        for i, _ in enumerate(pool.imap_unordered(work, ids, chunksize=8)):
            if i % 200 == 0:
                print(i, flush=True)
    print("DONE", len(ids), flush=True)


if __name__ == "__main__":
    main()
