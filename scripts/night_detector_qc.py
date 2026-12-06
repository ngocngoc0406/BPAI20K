"""Pairwise QC for real CVAT night returns; never infer consent or completed reviews."""
import argparse
import csv
import itertools
import json
from pathlib import Path

from safedrive_v4.frame_al.heldout_guard import heldout_ids
from safedrive_v4.n3_ext.box_qc import boxes_by_image, compare_boxes

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "data/n3_night"
CLASSES = {"Pedestrian", "Bicycle", "Car", "Motorcycle", "Bus", "Truck"}


def inventory():
    forbidden = heldout_ids()
    with (PACKAGE/"coordinator/key.csv").open(encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    names = {r["task_id"]+".jpg":r["video_id"] for r in rows}
    if len(names) != len(rows) or len(rows) != 50:
        raise ValueError("Invalid night package inventory")
    if forbidden.intersection(names.values()):
        raise ValueError("Forbidden video in package")
    return names


def pair_report(left, right, reviewed):
    if not reviewed:
        return {"reviewed_images":0, "status":"no_common_reviewed_images"}
    rows = compare_boxes(left,right,reviewed,iou_min=.5)
    matched = sum(r["matched"] for r in rows)
    wrong = sum(r["wrong_class"] for r in rows)
    return dict(reviewed_images=len(rows), matched=matched,
                only_left=sum(r["unmatched_reference"] for r in rows),
                only_right=sum(r["unmatched_comparison"] for r in rows),
                wrong_class=wrong, wrong_class_rate=wrong/matched if matched else None,
                mean_iou=sum((r["mean_matched_iou"] or 0)*r["matched"] for r in rows)/matched if matched else None,
                per_image=rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--returns",type=Path,help="JSON array: id, coco, reviewed (one image filename per line)")
    args=parser.parse_args()
    names=inventory()
    if args.returns is None:
        print(f"{len(names)} frames; {len(set(names.values()))} dev videos; held-out overlap: 0")
        return
    entries=json.loads(args.returns.read_text(encoding="utf-8-sig"))
    if len(entries)!=4 or len({e["id"] for e in entries})!=4:
        raise ValueError("Expected four independent rater IDs")
    raters={}
    sources=set()
    for entry in entries:
        coco=(args.returns.parent/entry["coco"]).resolve()
        if coco in sources:
            raise ValueError("Repeated annotation file")
        sources.add(coco)
        doc=json.loads(coco.read_text(encoding="utf-8-sig"))
        dims,_=boxes_by_image(doc)
        reviewed=set((args.returns.parent/entry["reviewed"]).read_text(encoding="utf-8-sig").splitlines())
        if not dims.keys()<=names.keys() or not reviewed<=dims.keys():
            raise ValueError("Unknown task or missing reviewed image")
        if {c["name"] for c in doc["categories"]}!=CLASSES:
            raise ValueError("Unexpected CVAT categories")
        raters[entry["id"]]=(doc,reviewed)
    result={}
    for a,b in itertools.combinations(raters,2):
        left,ra=raters[a]
        right,rb=raters[b]
        result[f"{a}:{b}"]=pair_report(left,right,ra & rb)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
