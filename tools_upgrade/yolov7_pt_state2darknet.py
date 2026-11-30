#!/usr/bin/env python3
"""Hand an official YOLOv7 train.py checkpoint (epoch_XXX.pt / last.pt: model, ema, optimizer, updates) to darknet, so
`detector train` continues the same run: <out>.weights (raw model, seen = minibatches done x batch) and <out>.weights.v7state
(momentum buffers + EMA of every parameter / BN statistic, counters) in src/yolov7_optim.c's registration order.

    yolov7_pt_state2darknet.py <repo> <checkpoint.pt> <training cfg> <out.weights> --batch 64 --nb 1849
Needs PyTorch and the official repository's requirements. The darknet cfg must be the training cfg converted from the same yaml (its
<cfg>.map.json from yolov7_pt2darknet.py lists the PyTorch tensors of every darknet layer).
"""
import argparse
import json
import os
import re
import struct
import subprocess
import sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("repo"); ap.add_argument("pt"); ap.add_argument("cfg"); ap.add_argument("out")
ap.add_argument("--map", help="<cfg>.map.json (default: next to the cfg)")
ap.add_argument("--batch", type=int, required=True, help="total batch size of the run (minibatch images)")
ap.add_argument("--nb", type=int, required=True, help="minibatches per epoch")
ap.add_argument("--loss-scale", type=float, default=65536.0)
a = ap.parse_args()
sys.path.insert(0, os.path.abspath(a.repo))
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

ck = torch.load(a.pt, map_location="cpu", weights_only=False)
model, ema = ck["model"].float(), ck["ema"].float()
ni = (ck["epoch"] + 1) * a.nb             # minibatches done (train.py saves at the end of epoch ck["epoch"])
updates = int(ck["updates"])
# train.py parameter groups (same loop): pg0 BN weights + implicit, pg1 weights with decay, pg2 biases
pg0, pg1, pg2 = [], [], []
for k, v in model.named_modules():
    if hasattr(v, "bias") and isinstance(v.bias, nn.Parameter):
        pg2.append(v.bias)
    if isinstance(v, nn.BatchNorm2d):
        pg0.append(v.weight)
    elif hasattr(v, "weight") and isinstance(v.weight, nn.Parameter):
        pg1.append(v.weight)
    for attr in ("im", "imc", "imb", "imo", "ia"):
        if hasattr(v, attr):
            x = getattr(v, attr)
            pg0.extend([iv.implicit for iv in x] if isinstance(x, nn.ModuleList) else [x.implicit])
order = pg0 + pg1 + pg2
osd = ck["optimizer"]
assert [len(g["params"]) for g in osd["param_groups"]] == [len(pg0), len(pg1), len(pg2)], "parameter groups differ"
name_of = {id(p): n for n, p in model.named_parameters()}
mom = {}
for idx, p in enumerate(order):
    st = osd["state"].get(idx)
    mom[name_of[id(p)]] = st["momentum_buffer"].float() if st is not None else torch.zeros_like(p)
esd = {k: v.float() for k, v in ema.state_dict().items()}

# darknet weights of the raw model: yolov7_pt2darknet.py on a checkpoint holding only "model"
tmp = a.out + ".model.pt"
torch.save({"model": model}, tmp)
here = os.path.dirname(os.path.abspath(__file__))
r = subprocess.run([sys.executable, os.path.join(here, "yolov7_pt2darknet.py"), a.repo, tmp, a.out + ".cfg", a.out],
                   capture_output=True, text=True, cwd=a.repo)
os.remove(tmp)
if r.returncode:
    sys.exit(r.stdout + r.stderr)
pmap = sorted(json.load(open(a.map or a.cfg + ".map.json")), key=lambda e: e["layer"])
with open(a.out, "r+b") as f:     # seen = minibatches done x batch (darknet's iteration counter)
    f.seek(12); f.write(struct.pack("<Q", ni * a.batch))

# layer types of the training cfg (darknet layer index -> section name)
secs = [s.strip("[]") for s in re.findall(r"(?m)^\[(\w+)\]", open(a.cfg).read()) if s.strip("[]") not in ("net", "network")]
bn = {}
txt = re.split(r"(?m)^(?=\[)", open(a.cfg).read())
txt = [t for t in txt if t.startswith("[") and not t.startswith("[net]")]
for i, t in enumerate(txt):
    bn[i] = bool(re.search(r"(?m)^batch_normalize=1", t))
tensors = []   # (group, momentum or None, ema) in register_layer order
for e in pmap:
    li, s = e["layer"], secs[e["layer"]]
    if s == "convolutional":
        tensors.append((1, mom[e["weights"]], esd[e["weights"]]))
        tensors.append((2, mom[e["biases"]], esd[e["biases"]]))
        if bn[li]:
            tensors.append((0, mom[e["scales"]], esd[e["scales"]]))
            tensors.append((-1, None, esd[e["rolling_mean"]]))
            tensors.append((-1, None, esd[e["rolling_variance"]]))
    elif s == "batchnorm":
        tensors.append((0, mom[e["scales"]], esd[e["scales"]]))
        tensors.append((2, mom[e["biases"]], esd[e["biases"]]))
        tensors.append((-1, None, esd[e["rolling_mean"]]))
        tensors.append((-1, None, esd[e["rolling_variance"]]))
    elif s == "implicit":
        tensors.append((0, mom[e["weights"]], esd[e["weights"]]))
    else:
        raise SystemExit(f"layer {li} [{s}] in the map: not handled")
with open(a.out + ".v7state", "wb") as f:
    f.write(struct.pack("<i", len(tensors)))
    f.write(struct.pack("<q", ni)); f.write(struct.pack("<q", ni)); f.write(struct.pack("<d", float(updates)))
    f.write(struct.pack("<3f", a.loss_scale, 0.0, 0.0))
    for g, m, e in tensors:
        if g >= 0:
            f.write(m.numpy().astype(np.float32).reshape(-1).tobytes())
        f.write(e.numpy().astype(np.float32).reshape(-1).tobytes())
print(f"{a.pt}: epoch {ck['epoch']} -> minibatch {ni}, {updates} EMA updates, {len(tensors)} optimizer tensors -> {a.out}(.v7state)")
