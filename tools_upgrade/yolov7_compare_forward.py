#!/usr/bin/env python3
"""Compare the detection-head outputs of an official YOLOv7 checkpoint (PyTorch) and its darknet conversion
on the same input tensor (letterboxed image, CHW float32 RGB / 255).

    yolov7_compare_forward.py <repo> <model.pt> <darknet harness> <cfg> <weights> <image> [--size 640] [--gpu]
Prints max abs / relative error per output level; exit 0 if all levels are within 1e-3.
"""
import argparse
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

ap = argparse.ArgumentParser()
for k in ("repo", "pt", "harness", "cfg", "weights", "image"):
    ap.add_argument(k)
ap.add_argument("--size", type=int, default=640)
ap.add_argument("--gpu", action="store_true")
ap.add_argument("--tol", type=float, default=1e-3)
a = ap.parse_args()
sys.path.insert(0, os.path.abspath(a.repo))
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import cv2  # noqa: E402
import torch  # noqa: E402
from utils.datasets import letterbox  # noqa: E402

img0 = cv2.imread(a.image)
img = letterbox(img0, a.size, auto=False)[0][:, :, ::-1].transpose(2, 0, 1)        # RGB CHW, square
x = np.ascontiguousarray(img, dtype=np.float32) / 255.0

ck = torch.load(a.pt, map_location="cpu", weights_only=False)
model = (ck.get("ema") or ck["model"]).float().eval()
det = model.model[-1]
det.train()          # head only: returns the raw per-level maps (IAuxDetect: lead then aux); BN stays in eval mode
outs = []


def hook(mod, inp, out):
    outs.append([t.detach() for t in out])


det.register_forward_hook(hook)
with torch.no_grad():
    model(torch.from_numpy(x)[None])
ref = []
for t in outs[0]:
    y = torch.sigmoid(t).permute(0, 1, 4, 2, 3).clone()          # (b, a, k, y, x)
    y[:, :, 0:2] = y[:, :, 0:2] * 2.0 - 0.5                       # darknet [yolo] stores x,y after scale_x_y (2)
    ref.append(y.reshape(-1).numpy())

with tempfile.TemporaryDirectory() as td:
    inp, dump = os.path.join(td, "in.f32"), os.path.join(td, "out.bin")
    x.tofile(inp)
    cmd = [a.harness, a.cfg, dump, "--batch", "1", "--weights", a.weights, "--input", inp] + (["--gpu"] if a.gpu else [])
    r = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, DARKNET_TF32="0"))
    if "DUMP_COMPLETE" not in r.stderr + r.stdout:
        sys.exit("harness failed:\n" + (r.stderr + r.stdout)[-2000:])
    d = open(dump, "rb").read()
    o, recs = 0, []
    while o < len(d):
        (n,) = struct.unpack_from("<I", d, o)
        name = d[o + 4:o + 4 + n].decode()
        (c,) = struct.unpack_from("<Q", d, o + 4 + n)
        if name.endswith(".yolo.output"):
            recs.append((name, np.frombuffer(d, np.float32, c, o + 4 + n + 8)))
        o += 4 + n + 8 + 4 * c
ok = True
for (name, got), want in zip(recs, ref):
    err = np.abs(got.astype(np.float64) - want)
    good = err.max() <= a.tol
    ok &= good
    print(f"{'ok  ' if good else 'FAIL'} {name:28s} n={got.size:8d} max_abs={err.max():.2e} mean_abs={err.mean():.2e}")
if len(recs) != len(ref):
    print(f"FAIL: darknet has {len(recs)} yolo outputs, PyTorch {len(ref)}")
    ok = False
sys.exit(0 if ok else 1)
