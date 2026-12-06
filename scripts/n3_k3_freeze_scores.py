"""Freeze K3 ranking before any human labels. Excludes every benchmark video from training."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from safedrive_v4.n3_07a.data import FrameStudy
from safedrive_v4.n3_07a.features import frame_matrix
from safedrive_v4.n3_07a.model import FrameEnsemble
from safedrive_v4.n3_07a.uncertainty import metrics
from safedrive_v4.n3_ext.hard_groups import raw_proxies
from safedrive_v4.n3_ext.studio import describe
from scripts.n3_studio_pilot import OUT


def main():
    path=Path("data/n3_k3/coordinator/coordinator_key.json")
    key=json.loads(path.read_text())["tasks"]
    study=FrameStudy()
    table=pd.DataFrame([dict(task_id=t,video_id=r["video_id"],frame_id=r["frame_id"],
                             step=int(r["frame_id"].split("@")[1])) for t,r in sorted(key.items())])
    table["t"]=table.step/10
    excluded=set(table.video_id)
    train_vids=sorted(set(study.dev)-excluded,key=lambda v:hashlib.sha256(v.encode()).digest())[:64]
    assert not set(train_vids) & (excluded | study.held_out)
    frames=study.frames(train_vids,min_step=10)
    status=study.status_table(frames)
    from safedrive_v4.n3_07a.labels import KNOWN,label_of
    train=frames[status.isin(KNOWN).values].sample(n=512,random_state=71)
    y=np.array([label_of(status[f]) for f in train.frame_id])
    model=FrameEnsemble(3,71).fit(frame_matrix(study,train),y,train.video_id.to_numpy())
    if model.degenerate:
        raise ValueError("Single-class reference model")
    scores=metrics(model.predict_samples(frame_matrix(study,table)))
    raw=raw_proxies(study,table.video_id,table.step)
    result=describe(table,raw,scores["p_mean"],scores["U-MI"])
    result["task_id"]=table.task_id
    target=Path("data/n3_k3/box_review/coordinator/frozen_scores.csv")
    target.parent.mkdir(parents=True,exist_ok=True)
    payload=result.to_csv(index=False).encode()
    if target.exists() and target.read_bytes()!=payload:
        raise ValueError("Existing frozen benchmark scores differ; refusing replacement")
    target.write_bytes(payload)
    (OUT/"k3_score_manifest.json").write_text(json.dumps(dict(benchmark_videos=len(excluded),train_videos=train_vids,
        train_frame_ids=train.frame_id.tolist(),benchmark_frames=len(table),model_seed=71,
        score_sha256=hashlib.sha256(payload).hexdigest(),key_sha256=hashlib.sha256(path.read_bytes()).hexdigest()),indent=2))
    print(len(table),"scored (no human labels)",len(excluded),"benchmark videos")


if __name__=="__main__":
    main()
