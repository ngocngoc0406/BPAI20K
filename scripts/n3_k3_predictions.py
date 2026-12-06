"""Build paired blind target images and coordinator-only cached predictions for K3."""
import hashlib
import json
from pathlib import Path

import cv2
import pandas as pd

from safedrive_v4.n3_07a.data import FrameStudy
from safedrive_v4.scene_graph.schema import COCO_TO_TYPE


def main():
    base=Path("data/n3_k3")
    key=json.loads((base/"coordinator/coordinator_key.json").read_text())["tasks"]
    sheet=pd.read_csv(base/"annotator_sheet.csv",dtype={"task_id":str})
    if len(sheet)!=200 or not sheet.task_id.is_unique or set(sheet.task_id)!=set(key):
        raise ValueError("K3 inventory mismatch")
    study=FrameStudy()
    out=base/"box_review"
    images=out/"blind_images"
    private=out/"coordinator"
    images.mkdir(parents=True,exist_ok=True)
    private.mkdir(exist_ok=True)
    records,anns,classes=[],[],{}
    for idx,task in enumerate(sheet.itertuples(),1):
        item=key[task.task_id]
        vid=item["video_id"]
        study.check_dev(vid)
        step=int(item["frame_id"].split("@")[1])
        path=images/f"{task.task_id}.jpg"
        cap=cv2.VideoCapture(str(study.recs[vid].path))
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES,task.frame_index)
            success,frame=cap.read()
        finally:
            cap.release()
        if not success:
            raise ValueError(f"Missing source frame {task.task_id}")
        good,buf=cv2.imencode(".jpg",frame)
        if not good:
            raise ValueError("Cannot encode target frame")
        if path.exists() and hashlib.sha256(path.read_bytes()).digest()!=hashlib.sha256(buf).digest():
            raise ValueError("Existing image differs; refusing to overwrite")
        if not path.exists():
            path.write_bytes(buf.tobytes())
        h,w=frame.shape[:2]
        records.append(dict(id=idx,file_name=path.name,width=w,height=h))
        f=study.feats(vid)
        for _,tid,cls,conf,x1,y1,x2,y2 in f.tracks[f.tracks[:,0]==step]:
            cid=int(cls)
            classes[cid]=str(COCO_TO_TYPE.get(cid,f"class_{cid}"))
            x=max(0.,float(x1)*w)
            y=max(0.,float(y1)*h)
            bw=min(float(w),float(x2)*w)-x
            bh=min(float(h),float(y2)*h)-y
            if min(bw,bh)<=0:
                raise ValueError("Invalid cached detection")
            anns.append(dict(id=len(anns)+1,image_id=idx,category_id=cid,bbox=[x,y,bw,bh],
                             score=float(conf),track_id=int(tid),iscrowd=0,area=bw*bh))
    from safedrive_v4.n3_ext.box_qc import boxes_by_image
    pred=dict(images=records,annotations=anns,categories=[dict(id=c,name=n) for c,n in sorted(classes.items())])
    boxes_by_image(pred)
    (private/"predictions.json").write_text(json.dumps(pred,indent=1))
    print(len(records),"images;",len(anns),"predicted boxes; no verified labels")


if __name__=="__main__":
    main()
