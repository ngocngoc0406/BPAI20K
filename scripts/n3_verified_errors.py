"""Evaluate frozen task-level scores against independent adjudicated labels; no fitting."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def evaluate(scores: pd.DataFrame, labels: pd.DataFrame, k: int, seed: int = 71) -> dict:
    """Scores require task_id, video_id, risk, mi, proxy. Labels: task_id, verified_error (0/1)."""
    if k < 1 or labels.empty or labels.task_id.duplicated().any() or scores.task_id.duplicated().any():
        raise ValueError("Empty labels, duplicate tasks or invalid K")
    if not labels.verified_error.isin([0,1]).all() or not set(labels.task_id)<=set(scores.task_id):
        raise ValueError("Invalid endpoint or unknown task")
    joined = scores.merge(labels[["task_id","verified_error"]],on="task_id",validate="one_to_one")
    cols = ["risk","mi","proxy"]
    if not np.isfinite(joined[cols]).all().all() or joined.video_id.isna().any() or joined.verified_error.nunique()!=2 or k>len(joined):
        raise ValueError("Both classes, valid video IDs, finite scores and sufficient reviewed samples required")
    y=joined.verified_error.to_numpy()
    result={}
    for col in cols:
        top=joined.sort_values([col,"task_id"],ascending=[False,True]).head(k).verified_error
        result[col]=dict(auroc=roc_auc_score(y,joined[col]),auprc=average_precision_score(y,joined[col]),
                         precision_at_k=top.mean(),recall_at_k=top.sum()/y.sum(),enrichment=top.mean()/y.mean())
    groups=list(joined.groupby("video_id").indices.values())
    rng=np.random.default_rng(seed)
    diffs=[]
    for _ in range(1000):
        ii=np.concatenate([groups[j] for j in rng.integers(len(groups),size=len(groups))])
        if len(np.unique(y[ii]))==2:
            diffs.append(average_precision_score(y[ii],joined.proxy.iloc[ii])-average_precision_score(y[ii],joined.mi.iloc[ii]))
    return dict(endpoint="adjudicated detection error, reviewed subset only",n=len(y),videos=len(groups),k=k,
                estimates=result,delta_ap_proxy_mi=result["proxy"]["auprc"]-result["mi"]["auprc"],
                paired_video_bootstrap_ci=np.quantile(diffs,[.025,.975]).tolist() if len(groups)>1 and diffs else None,
                valid_bootstrap=len(diffs))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores",type=Path)
    parser.add_argument("verified_labels",type=Path)
    parser.add_argument("--k",type=int,required=True)
    args=parser.parse_args()
    print(json.dumps(evaluate(pd.read_csv(args.scores,dtype={"task_id":str,"video_id":str}),
                              pd.read_csv(args.verified_labels,dtype={"task_id":str}),args.k),indent=2))
