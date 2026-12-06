"""Adjudicated COCO boxes vs frozen predictions. Missing review is not a negative."""
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment


def boxes_by_image(doc: dict) -> tuple[dict, dict]:
    images = {row["id"]: row for row in doc["images"]}
    classes = {row["id"]: row["name"] for row in doc["categories"]}
    if len(images) != len(doc["images"]) or len(classes) != len(doc["categories"]):
        raise ValueError("Duplicate image/category ID")
    if len({im["file_name"] for im in images.values()}) != len(images):
        raise ValueError("Duplicate file name")
    rows = defaultdict(list)
    ids = set()
    for ann in doc["annotations"]:
        if ann["id"] in ids or ann.get("iscrowd") or ann.get("ignore"):
            raise ValueError("Duplicate or unsupported crowd/ignore annotation")
        ids.add(ann["id"])
        im = images[ann["image_id"]]
        x,y,w,h = ann["bbox"]
        if not np.isfinite([x,y,w,h]).all() or min(w,h)<=0 or min(x,y)<0 or x+w>im["width"] or y+h>im["height"]:
            raise ValueError("Invalid bounding box")
        rows[im["file_name"]].append((classes[ann["category_id"]], [x,y,x+w,y+h]))
    return {im["file_name"]:(im["width"],im["height"]) for im in images.values()}, rows


def compare_boxes(reference: dict, comparison: dict, reviewed: set[str], iou_min: float = .5) -> list[dict]:
    """One-to-one box matching prioritizes number above threshold, then IoU. Classes are compared after matching."""
    dims, truth = boxes_by_image(reference)
    other_dims, pred = boxes_by_image(comparison)
    if not reviewed or not reviewed <= dims.keys() or not reviewed <= other_dims.keys():
        raise ValueError("Both files must explicitly inventory every reviewed image")
    out=[]
    for name in sorted(reviewed):
        if dims[name] != other_dims[name]:
            raise ValueError("Image dimensions differ")
        a,b = truth[name],pred[name]
        ious = np.zeros((len(a),len(b)))
        for i,(_,u) in enumerate(a):
            for j,(_,v) in enumerate(b):
                inter = max(0,min(u[2],v[2])-max(u[0],v[0]))*max(0,min(u[3],v[3])-max(u[1],v[1]))
                union = (u[2]-u[0])*(u[3]-u[1])+(v[2]-v[0])*(v[3]-v[1])-inter
                ious[i,j]=inter/union
        valid=ious>=iou_min
        r,c=linear_sum_assignment(valid*(1+min(len(a),len(b)))+ious, maximize=True)
        matches=[(i,j) for i,j in zip(r,c) if valid[i,j]]
        out.append(dict(image=name, unmatched_reference=len(a)-len(matches), unmatched_comparison=len(b)-len(matches),
                        wrong_class=sum(a[i][0]!=b[j][0] for i,j in matches), matched=len(matches),
                        mean_matched_iou=float(np.mean([ious[i,j] for i,j in matches])) if matches else None))
    return out
