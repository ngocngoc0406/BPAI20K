"""Post-pilot ablation; no fitting to eval videos and no claims about detector AP."""
import json

import numpy as np
import pandas as pd

from scripts.n3_studio_pilot import OUT
from safedrive_v4.frame_al.dev_pool import pool_candidates
from safedrive_v4.n3_07a.data import FrameStudy
from safedrive_v4.n3_07a.model import FrameEnsemble
from safedrive_v4.n3_07a.evaluation import EvalSet, evaluate
from safedrive_v4.n3_ext.studio import select
from safedrive_v4.n3_ext.temporal_proxies import temporal_proxies


def main():
    pool=pd.read_csv(OUT/"pool.csv",dtype={"video_id":str})
    initial=json.loads((OUT/"manifest.json").read_text())["initial"]
    study=FrameStudy(max_videos=100)
    parts=[]
    for vid,group in pool.groupby("video_id"):
        props=temporal_proxies(study.feats(vid)).iloc[group.step].copy()
        props.index=group.index
        parts.append(props)
    features=pd.concat(parts).sort_index()
    features.insert(0,"frame_id",pool.frame_id)
    features.to_csv(OUT/"temporal_features.csv",index=False)
    temporal=["box_jitter","class_instability","conf_instability","disappearance","reappearing"]
    static=["small_share","classes","objects"]
    # Average ranks by family, so adding a correlated temporal feature does not overweight the family.
    dynamic=features[temporal].rank(pct=True).mean(axis=1)
    scene=features[static].rank(pct=True).mean(axis=1)
    features[temporal+static].corr(method="spearman").to_csv(OUT/"proxy_correlations.csv")
    cs,oracle,_=pool_candidates(study,1)
    es=EvalSet(study,1)
    positions=pd.Series(np.arange(len(cs.table)),index=cs.table.frame_id)
    rows=[]
    for name,score in {"static":scene,"temporal":dynamic,"balanced":(scene+dynamic)/2}.items():
        picks=select(pool.assign(proxy=score),"fusion",48,72,initial)
        o=oracle.fork()
        labels=o.reveal(initial,0)
        labels.update(o.reveal(picks.frame_id.tolist(),1))
        idx=positions.loc[list(labels)].values
        model=FrameEnsemble(3,71).fit(cs.X[idx],list(labels.values()),cs.table.video_id.values[idx])
        metric=evaluate(model.predict_samples(es.X).mean(0),es,model.degenerate)
        rows.append(dict(proxy_family=name,mAP=metric["mAP"],videos=picks.video_id.nunique(),contexts=picks.context.nunique()))
    pd.DataFrame(rows).to_csv(OUT/"temporal_ablation.csv",index=False)


if __name__=="__main__":
    main()
