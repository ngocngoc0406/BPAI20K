"""Exploratory same-state visual/KG ablation and failure evidence (dev only)."""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans

from safedrive_v4.config import load_config
from safedrive_v4.evaluation.precompute import load_channels
from safedrive_v4.features.graph_features import KG_FEATURES
from safedrive_v4.n3_07a.data import FrameStudy
from safedrive_v4.n3_ext.studio import select
from scripts.n3_studio_pilot import OUT
from safedrive_v4.frame_al.dev_pool import pool_candidates
from safedrive_v4.n3_07a.model import FrameEnsemble
from safedrive_v4.n3_07a.evaluation import EvalSet, evaluate, weighted_map


def main():
    pool = pd.read_csv(OUT / "pool.csv", dtype={"video_id": str})
    initial = json.loads((OUT / "manifest.json").read_text())["initial"]
    study = FrameStudy(max_videos=100)
    embeddings, signatures = [], []
    for vid, group in pool.groupby("video_id", sort=False):
        study.check_dev(vid)
        if study.fold[vid] == 1:
            raise ValueError("evaluation video in pool")
        f = study.feats(vid)
        channels = load_channels(vid, load_config())
        if not np.allclose(channels["times"], f.times):
            raise ValueError("unaligned graph cache")
        steps = group.step.to_numpy()
        if f.visual.shape[1] > 0:
            embeddings.append(pd.DataFrame(f.visual[steps], index=group.index))
        for row, idx in zip(channels["kg"][steps], group.index):
            rules = [name for name, value in zip(KG_FEATURES, row) if name.startswith("kg_rule_") and value > 0]
            signatures.append((idx, "+".join(rules) or "none"))
    x = pd.concat(embeddings).sort_index().to_numpy(dtype="float32")
    valid = np.isfinite(x).all(axis=1)
    valid_ids = pd.concat(embeddings).sort_index().index[valid]
    print("valid comparable visual embeddings:", len(valid_ids), "/", len(pool))
    pool["visual"] = "missing"
    pool.loc[valid_ids, "visual"] = MiniBatchKMeans(n_clusters=12, random_state=71, n_init=1).fit_predict(x[valid]).astype(str)
    pool["graph"] = pd.Series(dict(signatures))
    pool["both"] = pool.visual + "|" + pool.graph
    eligible = pool[~pool.frame_id.isin(initial)]
    groups = {"all": eligible, **dict(tuple(eligible.groupby("context")))}
    for interval, sample in eligible.groupby(pd.qcut(eligible.risk, 5, duplicates="drop"), observed=True):
        groups[f"risk_bin_{interval}"] = sample
    stats = []
    for group, sample in groups.items():
        if len(sample) < 3:
            continue
        k = min(48, max(1,len(sample)//10))
        a, b = [set(sample.nlargest(k,col).frame_id) for col in ("risk","mi")]
        stats.append(dict(group=group,n=len(sample),pearson=sample.risk.corr(sample.mi),
                          spearman=sample.risk.corr(sample.mi,method="spearman"),k=k,
                          overlap=len(a&b)/k,jaccard=len(a&b)/len(a|b),unique_each=len(a-b)/k))
    pd.DataFrame(stats).to_csv(OUT/"association.csv",index=False)
    cs, oracle, _ = pool_candidates(study, 1)
    es = EvalSet(study, 1)
    positions = pd.Series(np.arange(len(cs.table)), index=cs.table.frame_id)
    vectors = pd.DataFrame(x[valid], index=valid_ids)
    predictions = {}
    rows=[]
    for mode in ("visual","graph","both"):
        work=pool[pool.visual != "missing"].copy()
        work["context"] = work[mode]
        picked=select(work,"fusion_context",48,72,set(initial) & set(work.frame_id))
        # The same initial model is used for acquisition; keep every initial frame in retraining.
        o = oracle.fork()
        labs = o.reveal(initial, 0)
        labs.update(o.reveal(picked.frame_id.tolist(), 1))
        ii = positions.loc[list(labs)].values
        model = FrameEnsemble(3,71).fit(cs.X[ii], list(labs.values()), cs.table.video_id.values[ii])
        predictions[mode] = model.predict_samples(es.X).mean(0)
        perf = evaluate(predictions[mode],es,model.degenerate)
        indices = pool.reset_index().set_index("frame_id").loc[picked.frame_id,"index"]
        vec = vectors.loc[indices].to_numpy()
        vec /= np.maximum(np.linalg.norm(vec,axis=1,keepdims=True),1e-12)
        similarity = vec @ vec.T
        near_fraction = float(np.triu(similarity >= .995,1).sum()/(len(vec)*(len(vec)-1)/2))
        rows.append(dict(map_after_one_batch=perf["mAP"],near_pair_fraction=near_fraction,mode=mode,selected=len(picked),visual=picked.visual.nunique(),graph=picked.graph.nunique(),
                         joint=picked.both.nunique(),videos=picked.video_id.nunique(),mean_proxy=picked.proxy.mean()))
    pd.DataFrame(rows).to_csv(OUT/"graph_ablation.csv",index=False)
    vids, inv = np.unique(es.video, return_inverse=True)
    rng = np.random.default_rng(71)
    diffs = []
    for _ in range(1000):
        weights = np.bincount(rng.integers(len(vids), size=len(vids)), minlength=len(vids))[inv]
        keep = weights > 0
        delta = [weighted_map(es.y[keep], predictions[m][keep], es.g[keep], weights[keep])
                 for m in ("graph", "visual")]
        if np.isfinite(delta).all():
            diffs.append(delta[0]-delta[1])
    (OUT/"graph_uncertainty.json").write_text(json.dumps(dict(contrast="graph minus visual, fixed trained models",
        video_clusters=len(vids),valid=len(diffs),attempted=1000,ci95=np.quantile(diffs,[.025,.975]).tolist()),indent=2))
    examples = [("high-risk-low-proxy",eligible.sort_values(["risk","proxy"],ascending=[False,True]).iloc[0]),
                ("high-proxy-low-risk",eligible.sort_values(["proxy","risk"],ascending=[False,True]).iloc[0])]
    for name,row in examples:
        cap=cv2.VideoCapture(str(study.recs[row.video_id].path))
        cap.set(cv2.CAP_PROP_POS_MSEC,row.t*1000)
        ok,frame=cap.read()
        cap.release()
        if ok:
            cv2.imwrite(str(OUT/f"{name}.jpg"),frame)
        print(name,row.frame_id,row.risk,row.proxy,ok)


if __name__ == "__main__":
    main()

