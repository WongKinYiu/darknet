#!/usr/bin/env python3
"""Darknet image lists for official YOLOv7 training / validation, selected by the official loader itself.

    yolov7_make_lists.py <repo> <coco dir (official layout: images/, labels/, train2017.txt, val2017.txt)>

Runs the official utils.datasets.LoadImagesAndLabels (cache_labels: corrupt images, out-of-range or duplicate labels
are dropped exactly as in train.py) and writes <coco>/train2017_darknet.txt and val2017_darknet.txt with absolute
paths under <coco>/images (darknet maps .../images/<split>/x.jpg -> .../labels/<split>/x.txt = the polygon labels).
"""
import os
import sys

if len(sys.argv) != 3 or sys.argv[1] in ("-h", "--help"):
    print(__doc__.strip())
    sys.exit(0 if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help") else 2)
repo, coco = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
sys.path.insert(0, repo)
os.chdir(repo)
from utils.datasets import LoadImagesAndLabels  # noqa: E402

for split in ("train2017", "val2017"):
    ds = LoadImagesAndLabels(os.path.join(coco, split + ".txt"), 640, 16, augment=False, hyp=None, rect=False)
    out = os.path.join(coco, split + "_darknet.txt")
    files = [os.path.join(coco, "images", split, os.path.basename(f)) for f in ds.img_files]
    with open(out, "w") as fo:
        fo.write("\n".join(files) + "\n")
    nlab = sum(len(x) for x in ds.labels)
    print(f"{split}: {len(files)} images ({sum(1 for x in ds.labels if len(x))} with labels, {nlab} objects) -> {out}")
