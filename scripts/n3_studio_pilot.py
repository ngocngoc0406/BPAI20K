"""Bounded Nexar development pilot: python -m scripts.n3_studio_pilot."""
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from safedrive_v4.frame_al.dev_pool import pool_candidates
from safedrive_v4.n3_07a.data import FrameStudy
from safedrive_v4.n3_07a.evaluation import EvalSet, evaluate
from safedrive_v4.n3_07a.model import FrameEnsemble
from safedrive_v4.n3_07a.uncertainty import metrics
from safedrive_v4.n3_ext.hard_groups import raw_proxies
from safedrive_v4.n3_ext.studio import STRATEGIES, describe, select

OUT = Path("experiments/v4/n3_studio")


def run(config: dict, destination: Path, strategies=STRATEGIES):
    seed, fold = config["seed"], config["fold"]
    rounds, budget = config["rounds"], config["round_budget"]
    study = FrameStudy(max_videos=config["max_videos"])
    cs, oracle, checks = pool_candidates(study, fold)
    es = EvalSet(study, fold)
    tab = cs.table
    assert not set(tab.video_id) & set(es.video)
    raw = raw_proxies(study, tab.video_id, tab.step)
    pool = describe(tab, raw, 0., 0.)
    start = select(pool, "random", config["initial_budget"], seed).frame_id.tolist()
    pos = pd.Series(np.arange(len(tab)), index=tab.frame_id)
    destination.mkdir(exist_ok=True, parents=True)
    # Cache only complete arm checkpoints; replay a partial arm from its immutable seed.
    sources = [Path(__file__), Path("safedrive_v4/n3_ext/studio.py"), Path("configs/n3_studio_pilot.json"),
               Path("docs/N3_07A_EXPERIMENT_PROTOCOL.md")]
    digest = hashlib.sha256()
    for file in sources:
        digest.update(file.read_bytes())
    digest.update(json.dumps(config,sort_keys=True).encode())
    digest.update(cs.digest().encode())
    digest.update(es.sha.encode())
    digest.update(cs.X.tobytes())
    digest.update(es.X.tobytes())
    digest.update(raw.to_csv(index=False).encode())
    run_key = digest.hexdigest()
    rows = []
    for method in strategies:
        checkpoint = destination / f"{method}.checkpoint.json"
        if checkpoint.exists():
            state = json.loads(checkpoint.read_text())
            if state["run_key"] == run_key and all((destination/name).exists() and
                    hashlib.sha256((destination/name).read_bytes()).hexdigest() == value for name,value in state["files"].items()):
                rows.extend(state["rows"])
                continue
        begin = len(rows)
        o = oracle.fork()
        labels = o.reveal(start, 0)
        for rnd in range(rounds+1):
            ii = pos.loc[list(labels)].values
            model = FrameEnsemble(config["ensemble_members"], seed).fit(cs.X[ii], list(labels.values()), tab.video_id.values[ii])
            result = evaluate(model.predict_samples(es.X).mean(0), es, model.degenerate)
            rows.append(dict(strategy=method, round=rnd, labeled=len(ii), **result))
            if rnd == rounds:
                continue
            m = metrics(model.predict_samples(cs.X))
            pool = describe(tab, raw, m["p_mean"], m["U-MI"])
            if rnd == 0 and method == "random":
                pool.to_csv(destination / "pool.csv", index=False)
            tic = perf_counter()
            picks = select(pool, method, budget, seed+1+rnd, labels)
            rows[-1].update(selected=len(picks), shortfall=budget-len(picks), seconds=perf_counter()-tic,
                            videos=picks.video_id.nunique(), contexts=picks.context.nunique(),
                            proxy_cost=float(picks.cost.sum()))
            picks.to_csv(destination / f"{method}_{rnd+1}.csv", index=False)
            labels.update(o.reveal(picks.frame_id.tolist(), rnd+1))
        files = [f"{method}_{r}.csv" for r in range(1,rounds+1)]
        if method == "random":
            files.append("pool.csv")
        state = dict(run_key=run_key, rows=rows[begin:], files={
            name:hashlib.sha256((destination/name).read_bytes()).hexdigest() for name in files})
        tmp = checkpoint.with_suffix(".tmp")
        tmp.write_text(json.dumps(state))
        tmp.replace(checkpoint)
    pd.DataFrame(rows).to_csv(destination / "results.csv", index=False)
    (destination / "manifest.json").write_text(json.dumps(dict(checks=checks, digest=cs.digest(), seed=seed, config=config,
        eval_digest=es.sha, initial=start, protocol_sha256=hashlib.sha256(
        Path("docs/N3_07A_EXPERIMENT_PROTOCOL.md").read_bytes()).hexdigest()), indent=2))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--development-replication", action="store_true")
    args = parser.parse_args()
    config = json.loads(Path("configs/n3_studio_pilot.json").read_text())
    if args.development_replication:
        # No held-out or tuning: same 100 dev videos, all four permitted evaluation folds.
        all_results = []
        for fold in (1,2,3,4):
            destination = OUT / "replication" / f"fold_{fold}"
            run(dict(config,fold=fold), destination, ("random","risk","mi","proxy","fusion","fusion_context"))
            all_results.append(pd.read_csv(destination/"results.csv").assign(fold=fold))
        pd.concat(all_results).to_csv(OUT/"replication"/"results.csv", index=False)
    else:
        run(config, OUT)
