"""Write the provisional consensus labels of the 4 night annotators as a COCO 1.0 file (originals are never modified).

  python -m scripts.night_consensus_export

Rule (same as scripts/night_detector_eval.py): boxes matched across annotators (IoU >= .5); a group supported by >= 3 of 4 annotators
with mean area >= 1000 px^2 is kept; the box is the mean of the members, the class is the majority vote. Groups with a class tie are
listed in `contested.csv` for a human decision instead of being guessed. Groups with 1-2 supporters are listed as `uncertain`.
Output: data/n3_night/dong_thuan/{instances_consensus.json, contested.csv, uncertain.csv, summary.json}.
"""
import collections
import csv
import json
from pathlib import Path

from scripts.night_detector_eval import MIN_AREA, consensus
from scripts.night_pairwise_report import CLASSES, SOURCES, load_coco, load_xml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/n3_night/dong_thuan"


def main():
    data = {w: (load_coco(p) if k == "coco" else load_xml(p)) for w, (k, p) in SOURCES.items()}
    names = sorted(set.intersection(*(set(d) for d in data.values())))
    OUT.mkdir(parents=True, exist_ok=True)
    cid = {c: i + 1 for i, c in enumerate(CLASSES)}
    images, anns, contested, uncertain = [], [], [], []
    stats = collections.Counter()
    for k, n in enumerate(names, 1):
        images.append(dict(id=k, file_name=n, width=1280, height=720))
        # re-run the grouping to keep each member's class vote
        groups = []
        for who, d in data.items():
            for cls, box in d[n]:
                best, bi = .5, None
                for gi, g in enumerate(groups):
                    if who in g["who"]:
                        continue
                    from scripts.night_pairwise_report import iou
                    v = iou(box, g["mean"])
                    if v >= best:
                        best, bi = v, gi
                if bi is None:
                    groups.append(dict(who=[who], boxes=[box], cls=[cls], mean=box))
                else:
                    g = groups[bi]
                    g["who"].append(who)
                    g["boxes"].append(box)
                    g["cls"].append(cls)
                    g["mean"] = tuple(sum(b[j] for b in g["boxes"]) / len(g["boxes"]) for j in range(4))
        for g in groups:
            x, y, w, h = g["mean"]
            row = dict(image=n, x=round(x, 1), y=round(y, 1), w=round(w, 1), h=round(h, 1), area=round(w * h),
                       support=len(g["who"]), votes=dict(collections.Counter(g["cls"])), who="+".join(sorted(g["who"])))
            if len(g["who"]) < 3 or w * h < MIN_AREA:
                uncertain.append(row)
                stats["uncertain_or_small"] += 1
                continue
            top = collections.Counter(g["cls"]).most_common()
            if len(top) > 1 and top[0][1] == top[1][1]:
                contested.append(row)
                stats["class_tie"] += 1
                continue
            anns.append(dict(id=len(anns) + 1, image_id=k, category_id=cid[top[0][0]], bbox=[round(x, 2), round(y, 2), round(w, 2), round(h, 2)],
                             area=round(w * h, 2), iscrowd=0, attributes=dict(support=len(g["who"]), votes=row["votes"])))
            stats["kept"] += 1
    (OUT / "instances_consensus.json").write_text(json.dumps(dict(
        info=dict(description="Provisional consensus of 4 night annotators (>=3/4, area>=1000 px2). Not human-adjudicated."),
        images=images, categories=[dict(id=i, name=c) for c, i in cid.items()], annotations=anns), ensure_ascii=False), encoding="utf-8")
    for fn, rows in (("contested.csv", contested), ("uncertain.csv", uncertain)):
        with (OUT / fn).open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=["image", "x", "y", "w", "h", "area", "support", "votes", "who"])
            w.writeheader()
            w.writerows(rows)
    summary = dict(images=len(images), boxes=len(anns), by_class=dict(collections.Counter(CLASSES[a["category_id"] - 1] for a in anns)),
                   empty_images=sum(1 for i in images if not any(a["image_id"] == i["id"] for a in anns)), **stats)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
