#!/usr/bin/env python3
"""Compare the detection-head outputs of an official YOLOv9 model (PyTorch) and its darknet conversion
(tools_upgrade/yolov9_pt2darknet.py) on the same input tensor (official letterbox, CHW float32 RGB / 255).

    yolov9_compare_forward.py <yolov9 repo> <model.pt> <darknet harness> <cfg> <weights> <image> [--size 640] [--gpu] [--form train|deploy]
The [yolo_af] inputs (box DFL logits + class logits per level) are compared with DDetect / DualDDetect's raw per-level
maps (train mode of the head; DualDDetect: main set (cv4/cv5) first, then the auxiliary set, as the converter emits them).
Exit 0 if every level is within --tol (max abs).
"""
import argparse
import os
import struct
import subprocess
import sys
import tempfile

import cv2
import numpy as np

ap = argparse.ArgumentParser()
for k in ("repo", "pt", "harness", "cfg", "weights", "image"):
    ap.add_argument(k)
ap.add_argument("--size", type=int, default=640)
ap.add_argument("--gpu", action="store_true")
ap.add_argument("--form", default="train", choices=("train", "deploy"))
ap.add_argument("--tol", type=float, default=1e-3)
a = ap.parse_args()
sys.path.insert(0, os.path.abspath(a.repo))
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import torch  # noqa: E402
from utils.augmentations import letterbox  # noqa: E402
from models.yolo import DualDDetect  # noqa: E402

img0 = cv2.imread(a.image)
img = letterbox(img0, a.size, auto=False)[0][:, :, ::-1].transpose(2, 0, 1)
x = np.ascontiguousarray(img, dtype=np.float32) / 255.0

ck = torch.load(a.pt, map_location="cpu", weights_only=False)
model = (ck.get("ema") or ck["model"]).float().eval()
det = model.model[-1]
det.train()          # head only: raw per-level maps
for _m in det.modules():   # DDetect has Conv+BN inside: keep their running statistics (eval)
    if isinstance(_m, torch.nn.BatchNorm2d):
        _m.eval()
outs = []
det.register_forward_hook(lambda mod, inp, out: outs.append(out))
with torch.no_grad():
    model(torch.from_numpy(x)[None])
o = outs[0]
mods = {}
if os.environ.get("CT_MODULES"):   # per-module outputs too (first divergence): <cfg>.modules.json from the converter
    import json
    mm = json.load(open(a.cfg + ".modules.json"))
    mouts = {}
    hk = [model.model[int(k)].register_forward_hook(lambda mod, inp, out, k=k: mouts.__setitem__(k, out)) for k in mm]
    with torch.no_grad():
        model(torch.from_numpy(x)[None])
    for h in hk:
        h.remove()
    for k, v in mm.items():
        outv = mouts[k]
        if isinstance(v, list):
            for j, li in enumerate(v):
                mods[li] = (k, outv[j].detach().reshape(-1).numpy().astype(np.float64))
        else:
            mods[v] = (k, outv.detach().reshape(-1).numpy().astype(np.float64))
if isinstance(det, DualDDetect):
    ref = list(o[1]) + ([] if a.form == "deploy" else list(o[0]))   # main set, then auxiliary set
else:
    ref = list(o)
ref = [t.detach().reshape(-1).numpy().astype(np.float64) for t in ref]

with tempfile.TemporaryDirectory() as td:
    inp, dump = os.path.join(td, "in.f32"), os.path.join(td, "out.bin")
    x.tofile(inp)
    cmd = [a.harness, a.cfg, dump, "--batch", "1", "--weights", a.weights, "--input", inp] + (["--gpu"] if a.gpu else [])
    r = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, DARKNET_TF32="0"))
    if "DUMP_COMPLETE" not in r.stderr + r.stdout:
        sys.exit("harness failed:\n" + (r.stderr + r.stdout)[-2000:])
    d = open(dump, "rb").read()
    p, recs = 0, []
    while p < len(d):
        (n,) = struct.unpack_from("<I", d, p)
        name = d[p + 4:p + 4 + n].decode()
        (c,) = struct.unpack_from("<Q", d, p + 4 + n)
        if name.endswith(".yolo_af.output"):
            recs.append((name, np.frombuffer(d, np.float32, c, p + 4 + n + 8).astype(np.float64)))
        if mods and name.startswith("fwd.L") and name.endswith(".output"):
            li = int(name[5:name.index(".", 5)])
            if li in mods:
                k, want = mods[li]
                got = np.frombuffer(d, np.float32, c, p + 4 + n + 8).astype(np.float64)
                e = np.abs(got - want).max() if got.size == want.size else float("nan")
                print(f"  module {k:>3s} -> darknet L{li:03d} {name.split('.')[2]:14s} max_abs {e:.2e}  (size {got.size} / {want.size})")
        p += 4 + n + 8 + 4 * c
ok = len(recs) == len(ref)
for (name, got), want in zip(recs, ref):
    if got.size != want.size:
        print(f"FAIL {name}: size {got.size} vs {want.size}")
        ok = False
        continue
    err = np.abs(got - want)
    good = err.max() <= a.tol
    ok &= good
    print(f"{'ok  ' if good else 'FAIL'} {name:30s} n={got.size:8d} max_abs={err.max():.2e} mean_abs={err.mean():.2e} "
          f"(|ref| max {np.abs(want).max():.2f})")
if len(recs) != len(ref):
    print(f"FAIL: darknet has {len(recs)} [yolo_af] outputs, PyTorch {len(ref)}")
sys.exit(0 if ok else 1)
