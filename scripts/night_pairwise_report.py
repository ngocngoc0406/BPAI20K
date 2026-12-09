"""Pairwise agreement of the four night annotators (dev only, descriptive). Reads COCO (A1, A4, A3) and CVAT-XML (A2).

  python -m scripts.night_pairwise_report

Reviewed-image lists are NOT inferred: every image present in a file is treated as reviewed (printed in the header), so the
numbers are provisional until each annotator confirms their list.
"""
import collections
import itertools
import json
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
N3 = ROOT / "data/n3_night"
CLASSES = ["Pedestrian", "Bicycle", "Car", "Motorcycle", "Bus", "Truck"]
SOURCES = {
    "A1": ("coco", N3 / "label_A1/annotations/instances_default.json"),
    "A2": ("xml", N3 / "label_A2/annotations.xml"),
    "A3": ("coco", N3 / "label_A3/annotations/instances_default.json"),
    "A4": ("coco", N3 / "label_A4/annotations/instances_default.json"),
}


def load_coco(path):
    d = json.loads(path.read_text(encoding="utf-8-sig"))
    cat = {c["id"]: c["name"] for c in d["categories"]}
    names = {i["id"]: i["file_name"] for i in d["images"]}
    out = {n: [] for n in names.values()}
    for a in d["annotations"]:
        if a.get("iscrowd"):
            raise ValueError("iscrowd box present")
        out[names[a["image_id"]]].append((cat[a["category_id"]], tuple(a["bbox"])))
    return out


def load_xml(path):
    out = {}
    for im in ET.parse(path).getroot().iter("image"):
        out[im.get("name")] = [(b.get("label"), (float(b.get("xtl")), float(b.get("ytl")),
                                                  float(b.get("xbr")) - float(b.get("xtl")),
                                                  float(b.get("ybr")) - float(b.get("ytl"))))
                               for b in im.findall("box")]
    return out


def iou(a, b):
    w = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    h = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    i = w * h
    return i / (a[2] * a[3] + b[2] * b[3] - i)


def compare(L, R, names):
    ious, conf, onlyL, onlyR = [], collections.Counter(), 0, 0
    for n in names:
        l, r = L.get(n, []), R.get(n, [])
        pairs = sorted(((iou(lb, rb), i, j) for i, (_, lb) in enumerate(l) for j, (_, rb) in enumerate(r)), reverse=True)
        ui, uj = set(), set()
        for v, i, j in pairs:
            if v < .5:
                break
            if i in ui or j in uj:
                continue
            ui.add(i)
            uj.add(j)
            ious.append(v)
            if l[i][0] != r[j][0]:
                conf[(l[i][0], r[j][0])] += 1
        onlyL += len(l) - len(ui)
        onlyR += len(r) - len(uj)
    m = len(ious)
    return dict(matched=m, only_left=onlyL, only_right=onlyR, wrong_class=sum(conf.values()),
                wrong_class_rate=round(sum(conf.values()) / m, 3) if m else None,
                mean_iou=round(sum(ious) / m, 3) if m else None,
                f1=round(2 * m / (2 * m + onlyL + onlyR), 3) if m else None,
                confusions={f"{a}->{b}": v for (a, b), v in conf.items()})


def main():
    data = {w: (load_coco(p) if k == "coco" else load_xml(p)) for w, (k, p) in SOURCES.items()}
    names = sorted(set.intersection(*(set(d) for d in data.values())))
    print("images in all four files:", len(names))
    for w, d in data.items():
        boxes = [c for n in names for c, _ in d[n]]
        print(f"{w}: {len(boxes)} boxes {dict(collections.Counter(boxes))}; empty images: "
              f"{[n[:-4] for n in names if not d[n]]}")
    rows = {}
    for a, b in itertools.combinations(data, 2):
        rows[f"{a}:{b}"] = compare(data[a], data[b], names)
        r = rows[f"{a}:{b}"]
        print(f"{a:>5}:{b:<5} matched={r['matched']:3d} only_{a}={r['only_left']:3d} only_{b}={r['only_right']:3d} "
              f"F1={r['f1']} meanIoU={r['mean_iou']} wrong_class={r['wrong_class']} ({r['wrong_class_rate']})")
    # per-image consensus: how many of the 4 annotators gave the same box count
    spread = []
    for n in names:
        c = [len(data[w][n]) for w in data]
        spread.append((max(c) - min(c), n[:-4], c))
    print("images with the largest box-count spread (spread, image, counts A1/A2/A3/A4):")
    for s in sorted(spread, reverse=True)[:10]:
        print("  ", s)
    (N3 / "coordinator/pairwise_report.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
