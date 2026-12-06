"""Offline paired single-batch cost frontier, common initial model and pool."""
import json
from pathlib import Path

import pandas as pd

from safedrive_v4.n3_ext.studio import STRATEGIES, select

out = Path("experiments/v4/n3_studio")


def main():
    pool=pd.read_csv(out/"pool.csv",dtype={"video_id":str})
    initial=json.loads((out/"manifest.json").read_text())["initial"]
    rows=[]
    for method in STRATEGIES:
        batch=select(pool,method,48,72,initial,cost_limit=120)
        rows.append(dict(method=method,frame_cap=48,cost_cap=120,frames=len(batch),shortfall=48-len(batch),
                         cost=batch.cost.sum(),videos=batch.video_id.nunique(),contexts=batch.context.nunique(),
                         mean_proxy=batch.proxy.mean()))
    pd.DataFrame(rows).to_csv(out/"fixed_cost.csv",index=False)


if __name__=="__main__":
    main()
