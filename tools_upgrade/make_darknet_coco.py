#!/usr/bin/env python3
"""Build darknet-format COCO 2017 lists/labels from the official instances_*.json.

usage: make_darknet_coco.py --coco-dir DIR [--out DIR] [--backup DIR] [split ...]   (splits: val, train; default both)

  --coco-dir  official COCO 2017 layout: annotations/instances_{split}2017.json and the images in
              {split}2017/ or images/{split}2017/
  --out       output data directory (default: $DN_WORK_ROOT/data, else <repo>/data; the same default
              as coco_eval.py)
  --backup    backup= directory written into the .data files (default: <out>/../backup)

Layout produced (darknet finds labels by replacing /images/ -> /labels/, .jpg -> .txt):
  <out>/coco/images/{split}2017 -> symlink to the COCO image dir
  <out>/coco/labels/{split}2017/<id>.txt   "cls cx cy w h" (normalised, iscrowd excluded)
  <out>/coco/{split}2017.txt                absolute image paths (sorted)
  <out>/coco/coco.names, coco_{split}.data
  <out>/annotations/instances_{split}2017.json -> symlink to the COCO annotation file (for coco_eval.py)
"""
import argparse
import json
import os
import sys
from pathlib import Path


def find_images(coco_dir, split):
    for d in (coco_dir / f"{split}2017", coco_dir / "images" / f"{split}2017"):
        if d.is_dir():
            return d
    sys.exit(f"no {split}2017 image directory in {coco_dir} (expected {split}2017/ or images/{split}2017/)")


def convert(split, coco_dir, root):
    ann_path = coco_dir / "annotations" / f"instances_{split}2017.json"
    src_img = str(find_images(coco_dir, split))
    ann = json.load(open(ann_path))
    cats = sorted(c["id"] for c in ann["categories"])
    cat2idx = {c: i for i, c in enumerate(cats)}
    names = {c["id"]: c["name"] for c in ann["categories"]}
    os.makedirs(f"{root}/coco/images", exist_ok=True)
    link = f"{root}/coco/images/{split}2017"
    if not os.path.islink(link):
        os.symlink(src_img, link)
    ann_link = Path(root) / "annotations" / ann_path.name
    if not ann_link.exists():
        ann_link.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(ann_path, ann_link)
    lab_dir = f"{root}/coco/labels/{split}2017"
    os.makedirs(lab_dir, exist_ok=True)

    imgs = {im["id"]: im for im in ann["images"]}
    rows = {i: [] for i in imgs}
    n_crowd = n_bad = 0
    for a in ann["annotations"]:
        if a.get("iscrowd", 0):
            n_crowd += 1
            continue
        im = imgs[a["image_id"]]
        W, H = im["width"], im["height"]
        x, y, w, h = a["bbox"]
        x1, y1 = max(0.0, x), max(0.0, y)
        x2, y2 = min(W, x + w), min(H, y + h)
        if x2 - x1 <= 0 or y2 - y1 <= 0:
            n_bad += 1
            continue
        rows[a["image_id"]].append(
            f"{cat2idx[a['category_id']]} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
            f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")

    missing = 0
    paths = []
    for iid, im in sorted(imgs.items(), key=lambda kv: kv[1]["file_name"]):
        if not os.path.exists(os.path.join(src_img, im["file_name"])):
            missing += 1
            continue
        stem = os.path.splitext(im["file_name"])[0]
        with open(f"{lab_dir}/{stem}.txt", "w") as f:
            f.write("\n".join(rows[iid]) + ("\n" if rows[iid] else ""))
        paths.append(f"{link}/{im['file_name']}")
    with open(f"{root}/coco/{split}2017.txt", "w") as f:
        f.write("\n".join(paths) + "\n")
    with open(f"{root}/coco/coco.names", "w") as f:
        f.write("\n".join(names[c] for c in cats) + "\n")
    print(f"{split}: images={len(paths)} missing={missing} boxes={sum(map(len, rows.values()))} "
          f"crowd_skipped={n_crowd} degenerate_skipped={n_bad}")


if __name__ == "__main__":
    default_out = Path(os.environ.get("DN_WORK_ROOT", Path(__file__).resolve().parent.parent)) / "data"
    ap = argparse.ArgumentParser(description="Build darknet-format COCO 2017 lists/labels")
    ap.add_argument("--coco-dir", required=True, help="official COCO 2017 directory (annotations/, {split}2017/)")
    ap.add_argument("--out", default=str(default_out), help=f"output data directory (default: {default_out})")
    ap.add_argument("--backup", help="backup= directory for the .data files (default: <out>/../backup)")
    ap.add_argument("splits", nargs="*", choices=["val", "train"], help="default: val train")
    a = ap.parse_args()
    coco_dir = Path(a.coco_dir).resolve()
    root = str(Path(a.out).resolve())
    for s in a.splits or ["val", "train"]:
        convert(s, coco_dir, root)
    d = f"{root}/coco"
    backup = Path(a.backup).resolve() if a.backup else Path(root).parent / "backup"
    for tag, train in (("val", "val2017"), ("train", "train2017")):
        with open(f"{d}/coco_{tag}.data", "w") as f:
            f.write(f"classes=80\ntrain={d}/{train}.txt\nvalid={d}/val2017.txt\n"
                    f"names={d}/coco.names\nbackup={backup}\neval=coco\n")
