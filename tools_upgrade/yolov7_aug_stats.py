#!/usr/bin/env python3
"""Official YOLOv7 training samples (utils.datasets.LoadImagesAndLabels, augment=True) in the v7aug_dump format.

    yolov7_aug_stats.py <repo> <list.txt> <hyp.yaml> <n> <size> <out dir> [--force-paste-in K] [--closed]
<repo>: the official YOLOv7 or YOLOv9 repository (utils/datasets.py or utils/dataloaders.py). --closed: mosaic off
(close_mosaic).
    yolov7_aug_stats.py --compare <dir A> <dir B>
V7AUG_RAW=1: also <out>/images.u8 (n x 3 x size x size uint8 RGB, no boxes drawn), like tests/v7aug/v7aug_dump.c.
"""
import os
import sys

import numpy as np


def load(d):
    L = np.loadtxt(os.path.join(d, "labels.txt"), ndmin=2)
    P = np.loadtxt(os.path.join(d, "pixels.txt"), ndmin=2)
    return L, P


def compare(a, b):
    La, Pa = load(a)
    Lb, Pb = load(b)
    na, nb = len(Pa), len(Pb)
    rows = []

    def q(x):
        return np.percentile(x, [5, 25, 50, 75, 95])

    def add(name, xa, xb):
        rows.append((name, q(xa), q(xb)))
    ca = np.bincount(La[:, 0].astype(int), minlength=na)[:na]
    cb = np.bincount(Lb[:, 0].astype(int), minlength=nb)[:nb]
    print(f"{'':22s} {'A ' + os.path.basename(a):>40s}   {'B ' + os.path.basename(b):>40s}")
    print(f"{'samples':22s} {na:40d}   {nb:40d}")
    print(f"{'boxes / image (mean)':22s} {len(La) / na:40.2f}   {len(Lb) / nb:40.2f}")
    add("boxes / image", ca, cb)
    add("box w", La[:, 4], Lb[:, 4])
    add("box h", La[:, 5], Lb[:, 5])
    add("sqrt(area)", np.sqrt(La[:, 4] * La[:, 5]), np.sqrt(Lb[:, 4] * Lb[:, 5]))
    add("aspect w/h", La[:, 4] / La[:, 5], Lb[:, 4] / Lb[:, 5])
    add("center x", La[:, 2], Lb[:, 2])
    add("center y", La[:, 3], Lb[:, 3])
    add("mean R", Pa[:, 1], Pb[:, 1])
    add("mean G", Pa[:, 2], Pb[:, 2])
    add("mean B", Pa[:, 3], Pb[:, 3])
    print(f"{'(percentiles 5/25/50/75/95)':22s}")
    for n, x, y in rows:
        print(f"{n:22s} {' '.join(f'{v:7.3f}' for v in x):>40s}   {' '.join(f'{v:7.3f}' for v in y):>40s}")
    sa = np.bincount(La[:, 1].astype(int), minlength=80) / len(La)
    sb = np.bincount(Lb[:, 1].astype(int), minlength=80) / len(Lb)
    print(f"class distribution: total variation distance {0.5 * np.abs(sa - sb).sum():.3f} (person {sa[0]:.3f} vs {sb[0]:.3f})")


if sys.argv[1] == "--compare":
    compare(sys.argv[2], sys.argv[3])
    sys.exit(0)

repo, lst, hypf, n, size, out = sys.argv[1], os.path.abspath(sys.argv[2]), os.path.abspath(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), os.path.abspath(sys.argv[6])
force = int(sys.argv[sys.argv.index("--force-paste-in") + 1]) if "--force-paste-in" in sys.argv else 0
sys.path.insert(0, os.path.abspath(repo))
os.chdir(repo)
import cv2  # noqa: E402
import random  # noqa: E402
import yaml  # noqa: E402
if os.path.exists(os.path.join(repo, "utils", "datasets.py")):
    from utils.datasets import LoadImagesAndLabels  # noqa: E402  YOLOv7
else:
    from utils.dataloaders import LoadImagesAndLabels  # noqa: E402  YOLOv9 (YOLOv5 lineage)

hyp = yaml.safe_load(open(hypf))
os.makedirs(out, exist_ok=True)
ds = LoadImagesAndLabels(lst, size, 16, augment=True, hyp=hyp, rect=False)
if "--closed" in sys.argv:   # close_mosaic: train.py sets dataset.mosaic = False
    ds.mosaic = False
fl, fp = open(os.path.join(out, "labels.txt"), "w"), open(os.path.join(out, "pixels.txt"), "w")
raw = int(os.environ.get("V7AUG_RAW", "0"))
fr = open(os.path.join(out, "images.u8"), "wb") if raw else None
for k in range(n):
    if force and k < force:
        ds.hyp = dict(hyp, paste_in=1.0)
    else:
        ds.hyp = hyp
    img, lab, _, _ = ds[random.randint(0, len(ds) - 1)]
    x = img.numpy().astype(np.float32) / 255.0          # RGB CHW
    fp.write(f"{k} {x[0].mean():.5f} {x[1].mean():.5f} {x[2].mean():.5f}\n")
    for r in lab.numpy():
        fl.write(f"{k} {int(r[1])} {r[2]:.6f} {r[3]:.6f} {r[4]:.6f} {r[5]:.6f}\n")
    if fr:
        fr.write(np.ascontiguousarray(img.numpy()).astype(np.uint8).tobytes())
    if k < 12 and not fr:
        im = np.ascontiguousarray(img.numpy().transpose(1, 2, 0)[:, :, ::-1])
        for r in lab.numpy():
            cx, cy, w, h = r[2:] * size
            cv2.rectangle(im, (int(cx - w / 2), int(cy - h / 2)), (int(cx + w / 2), int(cy + h / 2)), (0, 0, 255), 2)
        cv2.imwrite(os.path.join(out, f"sample_{k:02d}.jpg"), im)
fl.close()
fp.close()
if fr:
    fr.close()
print(f"{n} official samples -> {out}")
