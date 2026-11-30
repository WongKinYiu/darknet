#!/usr/bin/env python3
"""Deterministic checks of darknet's YOLOv9 augmentation pieces (src/yolov7_data.cpp, aug_style=yolov9) against the
official YOLOv9 functions (utils/augmentations.py) and albumentations, on real COCO images with polygon labels.

    yolov9_aug_check.py <yolov9 repo> <libdarknet.so (OpenCV build)> <image list> [--n 200]

  copy_paste(p=1.0): with p = 1 every valid mirrored object is pasted, independent of the random order, so the image and
  the label set must be identical (darknet hook v7aug_test_copy_paste). Images are 2x2 mosaics of 4 list images (load
  as the official load_mosaic up to copy_paste, without the random centre: xc = yc = s).
  albumentations: Blur / MedianBlur (k 3, 5, 7), ToGray, CLAHE (clip 1, 2.5, 4): the OpenCV calls darknet makes on the
  BGR image vs albumentations' transforms with fixed parameters.
Exit 0 if all identical.
"""
import argparse
import ctypes
import os
import random
import sys

if __name__ == "__main__" and len(sys.argv) > 2:   # darknet's OpenCV (libtiff / libjpeg) before python cv2's
    _lib = ctypes.CDLL(os.path.abspath(sys.argv[2]))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("repo")
ap.add_argument("lib")
ap.add_argument("list")
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--size", type=int, default=640)
a = ap.parse_args()
sys.path.insert(0, os.path.abspath(a.repo))
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
from utils.augmentations import copy_paste  # noqa: E402

lib = _lib
f = lib.v7aug_test_copy_paste
f.restype = ctypes.c_int
P = ctypes.POINTER
f.argtypes = [P(ctypes.c_ubyte), ctypes.c_int, ctypes.c_int, P(ctypes.c_float), ctypes.c_int, P(ctypes.c_int),
              P(ctypes.c_float), ctypes.c_float, ctypes.c_int, P(ctypes.c_float), ctypes.c_int]
paths = [os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(a.list)), p.strip())) for p in open(a.list) if p.strip()]
rng = random.Random(0)
S = a.size


def labels_of(path, w, h, padw, padh):
    lf = path.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
    rows = [list(map(float, ln.split())) for ln in open(lf).read().split("\n") if len(ln.split()) >= 5] if os.path.exists(lf) else []
    if not any(len(r) > 8 for r in rows):
        return [], []
    L, Sg = [], []
    for r in rows:
        p = np.array(r[1:], np.float32).reshape(-1, 2)
        p = p * [w, h] + [padw, padh]
        L.append([r[0], p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()])
        Sg.append(p.astype(np.float32))
    return L, Sg


def mosaic(idx):
    img4 = np.full((2 * S, 2 * S, 3), 114, np.uint8)
    L4, S4 = [], []
    xc = yc = S
    for i, k in enumerate(idx):
        im = cv2.imread(paths[k])
        h0, w0 = im.shape[:2]
        r = S / max(h0, w0)
        if r != 1:
            im = cv2.resize(im, (int(w0 * r), int(h0 * r)), interpolation=cv2.INTER_LINEAR)
        h, w = im.shape[:2]
        if i == 0:
            x1a, y1a, x2a, y2a = max(xc - w, 0), max(yc - h, 0), xc, yc
            x1b, y1b, x2b, y2b = w - (x2a - x1a), h - (y2a - y1a), w, h
        elif i == 1:
            x1a, y1a, x2a, y2a = xc, max(yc - h, 0), min(xc + w, S * 2), yc
            x1b, y1b, x2b, y2b = 0, h - (y2a - y1a), min(w, x2a - x1a), h
        elif i == 2:
            x1a, y1a, x2a, y2a = max(xc - w, 0), yc, xc, min(S * 2, yc + h)
            x1b, y1b, x2b, y2b = w - (x2a - x1a), 0, w, min(y2a - y1a, h)
        else:
            x1a, y1a, x2a, y2a = xc, yc, min(xc + w, S * 2), min(S * 2, yc + h)
            x1b, y1b, x2b, y2b = 0, 0, min(w, x2a - x1a), min(y2a - y1a, h)
        img4[y1a:y2a, x1a:x2a] = im[y1b:y2b, x1b:x2b]
        L, Sg = labels_of(paths[k], w, h, x1a - x1b, y1a - y1b)
        L4 += L
        S4 += Sg
    L4 = np.array(L4, np.float32).reshape(-1, 5)
    np.clip(L4[:, 1:], 0, 2 * S, out=L4[:, 1:])
    S4 = [np.clip(s, 0, 2 * S) for s in S4]
    return img4, L4, S4


ok = True
ncp, nobj, nadd = 0, 0, 0
for t in range(a.n):
    img, L, Sg = mosaic([rng.randrange(len(paths)) for _ in range(4)])
    if not len(L):
        continue
    ref_img, ref_L, _ = copy_paste(img.copy(), L.copy(), [s.copy() for s in Sg], p=1.0)
    dn = np.ascontiguousarray(img.copy())
    segn = np.array([len(s) for s in Sg], np.int32)
    segxy = np.ascontiguousarray(np.concatenate(Sg).reshape(-1), np.float32)
    lab = np.ascontiguousarray(L, np.float32)
    out = np.zeros((4 * len(L) + 8, 5), np.float32)
    k = f(dn.ctypes.data_as(P(ctypes.c_ubyte)), dn.shape[0], dn.shape[1], lab.ctypes.data_as(P(ctypes.c_float)), len(L),
          segn.ctypes.data_as(P(ctypes.c_int)), segxy.ctypes.data_as(P(ctypes.c_float)), 1.0, 1,
          out.ctypes.data_as(P(ctypes.c_float)), len(out))
    dl = out[:k]
    a_sorted = ref_L[np.lexsort(ref_L.T[::-1])]
    b_sorted = dl[np.lexsort(dl.T[::-1])]
    lab_ok = a_sorted.shape == b_sorted.shape and np.abs(a_sorted - b_sorted).max(initial=0) <= 1e-3
    pix = int((ref_img != dn).sum())
    ncp += 1
    nobj += len(L)
    nadd += len(ref_L) - len(L)
    if not lab_ok or pix:
        ok = False
        print(f"FAIL mosaic {t}: labels {len(ref_L)} vs {k} ok={lab_ok}, differing pixel values {pix}")
print(f"{'ok  ' if ok else 'FAIL'} copy_paste(p=1): {ncp} mosaics, {nobj} objects, {nadd} pasted - image and labels identical"
      if ok else "FAIL copy_paste")

import albumentations as A  # noqa: E402
aok = True
for pth in paths[:20]:
    im = cv2.imread(pth)
    tests = []
    for k in (3, 5, 7):
        tests.append((f"Blur {k}", A.Blur(blur_limit=(k, k), p=1)(image=im)["image"], cv2.blur(im, (k, k))))
        tests.append((f"MedianBlur {k}", A.MedianBlur(blur_limit=(k, k), p=1)(image=im)["image"], cv2.medianBlur(im, k)))
    tests.append(("ToGray", A.ToGray(p=1)(image=im)["image"], cv2.cvtColor(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2BGR)))
    for c in (1.0, 2.5, 4.0):
        lab = cv2.cvtColor(im, cv2.COLOR_RGB2Lab)
        ch = list(cv2.split(lab))
        ch[0] = cv2.createCLAHE(c, (8, 8)).apply(ch[0])
        tests.append((f"CLAHE {c}", A.CLAHE(clip_limit=(c, c), p=1)(image=im)["image"], cv2.cvtColor(cv2.merge(ch), cv2.COLOR_Lab2RGB)))
    for name, x, y in tests:
        if x.shape != y.shape or np.any(x != y):
            aok = False
            print(f"FAIL albumentations {name} on {pth}")
print(f"{'ok  ' if aok else 'FAIL'} albumentations Blur / MedianBlur / ToGray / CLAHE: 20 images identical (albumentations {A.__version__})")
sys.exit(0 if ok and aok else 1)
