#!/usr/bin/env python3
"""Check darknet's [yolo_af] loss=tal (src/yolo_tal.c) against the official YOLOv9 loss (utils/loss_tal.py for DDetect,
utils/loss_tal_dual.py for DualDDetect).

    yolov9_compare_loss.py <yolov9 repo> <model.pt|model.yaml> <harness> <cfg> <weights> --images I1 I2 ... [--size 640] [--gpu]

darknet runs one training forward (dn_harness --train) on letterboxed images (official letterbox) with their labels
(polygons -> extents, as the official loader) as exact ground truth. The head logits darknet produced (the inputs of the
[yolo_af] layers) are fed to the official ComputeLoss with autograd: the loss and -dLoss/dlogits must match darknet's
cost and [yolo_af] deltas. CT_LOSS_CUDA=1: the official loss on CUDA (torch.topk tie order of the official training).
"""
import argparse
import os
import re
import struct
import subprocess
import sys
import tempfile

import cv2
import numpy as np

ap = argparse.ArgumentParser()
for k in ("repo", "pt", "harness", "cfg", "weights"):
    ap.add_argument(k)
ap.add_argument("--images", nargs="+", required=True)
ap.add_argument("--size", type=int, default=640)
ap.add_argument("--gpu", action="store_true")
ap.add_argument("--hyp", default=None)
ap.add_argument("--rtol", type=float, default=1e-4)
ap.add_argument("--atol", type=float, default=1e-4, help="delta error relative to the level's max |delta|")
a = ap.parse_args()
sys.path.insert(0, os.path.abspath(a.repo))
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import numpy  # noqa: E402
if not hasattr(numpy, "trapz"):
    numpy.trapz = numpy.trapezoid
import torch  # noqa: E402
import yaml  # noqa: E402
from utils.augmentations import letterbox  # noqa: E402
from models.yolo import DualDDetect, Model  # noqa: E402

S = a.size
if a.pt.endswith((".yaml", ".yml")):
    model = Model(os.path.abspath(a.pt), ch=3, nc=80)
else:
    ck = torch.load(a.pt, map_location="cpu", weights_only=False)
    model = (ck.get("ema") or ck["model"])
model = model.float()
det = model.model[-1]
dual = isinstance(det, DualDDetect)
hp = a.hyp or os.path.join(a.repo, "data", "hyps", "hyp.scratch-high.yaml")
model.hyp = yaml.safe_load(open(hp))
if dual:
    from utils.loss_tal_dual import ComputeLoss  # noqa: E402
else:
    from utils.loss_tal import ComputeLoss  # noqa: E402

xs, targets = [], []
for bi, path in enumerate(a.images):
    img0 = cv2.imread(path)
    h0, w0 = img0.shape[:2]
    img, ratio, (dw, dh) = letterbox(img0, S, auto=False)
    xs.append(np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32) / 255.0)
    lf = path.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
    rows = [list(map(float, ln.split())) for ln in open(lf).read().split("\n") if len(ln.split()) >= 5]
    poly = any(len(r) > 8 for r in rows)
    for r in rows:
        c = int(r[0])
        if poly:    # segments2boxes
            p = np.array(r[1:], np.float64).reshape(-1, 2)
            x1, y1, x2, y2 = p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()
            x, y, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
        else:
            x, y, w, h = r[1:5]
        targets.append([bi, c, (x * w0 * ratio[0] + dw) / S, (y * h0 * ratio[1] + dh) / S, w * w0 * ratio[0] / S,
                        h * h0 * ratio[1] / S])
x = np.stack(xs)
T = np.array(targets, np.float32).reshape(-1, 6)
bs = len(xs)
print(f"{type(det).__name__}: {bs} images, {len(T)} targets, hyp {os.path.basename(hp)}")


def read_dump(fn):
    d, o, out = open(fn, "rb").read(), 0, {}
    while o < len(d):
        (n,) = struct.unpack_from("<I", d, o)
        name = d[o + 4:o + 4 + n].decode()
        (c,) = struct.unpack_from("<Q", d, o + 4 + n)
        out[name] = np.frombuffer(d, np.float32, c, o + 4 + n + 8)
        o += 4 + n + 8 + 4 * c
    return out


with tempfile.TemporaryDirectory() as td:
    cfg = os.path.join(td, "net.cfg")
    s = open(a.cfg).read()
    s = re.sub(r"(?m)^batch=\d+", f"batch={bs}", s, count=1)
    s = re.sub(r"(?m)^subdivisions=\d+", "subdivisions=1", s, count=1)
    s = re.sub(r"(?m)^width=\d+", f"width={S}", s, count=1)
    s = re.sub(r"(?m)^height=\d+", f"height={S}", s, count=1)
    open(cfg, "w").write(s)
    inp, dump, tru = (os.path.join(td, f) for f in ("in.f32", "out.bin", "truth.f32"))
    x.tofile(inp)
    base = [a.harness, cfg, dump, "--train", "--weights", a.weights, "--input", inp] + (["--gpu"] if a.gpu else [])
    env = dict(os.environ, DARKNET_TF32="0")
    r = subprocess.run(base, capture_output=True, text=True, env=env)
    if "DUMP_COMPLETE" not in r.stderr + r.stdout:
        sys.exit("harness failed:\n" + (r.stderr + r.stdout)[-3000:])
    per = read_dump(dump)["truth"].size // bs
    tr = np.zeros((bs, per), np.float32)
    cnt = [0] * bs
    for b, c, cx, cy, w, h in T:
        b = int(b)
        tr[b, cnt[b] * 6:cnt[b] * 6 + 5] = [cx, cy, w, h, c]
        cnt[b] += 1
    tr.tofile(tru)
    r = subprocess.run(base + ["--truth", tru], capture_output=True, text=True, env=env)
    if "DUMP_COMPLETE" not in r.stderr + r.stdout:
        sys.exit("harness failed:\n" + (r.stderr + r.stdout)[-3000:])
    print("darknet:", [ln for ln in (r.stderr + r.stdout).splitlines() if ln.startswith("TAL")][-1:])
    D = read_dump(dump)

yl = sorted({int(m.group(1)) for k in D for m in [re.match(r"train\.L(\d+)\.yolo_af\.output", k)] if m})
outs = {li: D[f"train.L{li:03d}.yolo_af.output"] for li in yl}
deltas = {li: D[sorted(k for k in D if re.match(rf"train\w*\.L{li:03d}\.yolo_af\.delta$", k))[-1]] for li in yl}
cost_dn = float(D["cost"][0])
no = det.no
dev = torch.device("cuda:0" if os.environ.get("CT_LOSS_CUDA") else "cpu")
model.to(dev)
crit = ComputeLoss(model)
DT = torch.float64 if os.environ.get("CT_DOUBLE") else torch.float32   # CT_DOUBLE=1: the official loss in float64
if os.environ.get("CT_DOUBLE"):
    crit.BCEcls.pos_weight = crit.BCEcls.pos_weight.double()
    crit.proj = crit.proj.double()
nl = det.nl
# darknet [yolo_af] order: main set levels, then (DualDDetect) the auxiliary set
shapes = [(S // s, S // s) for s in det.stride.int().tolist()]
p = []
for k, li in enumerate(yl):
    h, w = shapes[k % nl]
    t = torch.tensor(outs[li].reshape(bs, no, h, w).copy(), dtype=DT, device=dev, requires_grad=True)
    p.append(t)
pin = [p[nl:], p[:nl]] if dual else p     # official dual: [d1 = auxiliary, d2 = main]
loss, items = crit(pin, torch.from_numpy(T).to(dev).to(DT))
loss.backward()
lp = float(loss)
ok = abs(lp - cost_dn) <= a.rtol * max(1.0, abs(lp))
print(f"{'ok  ' if ok else 'FAIL'} loss  official {lp:.6f}  darknet {cost_dn:.6f}  (box/cls/dfl {[round(float(v), 6) for v in items]})")
for k, li in enumerate(yl):
    g = -p[k].grad.reshape(-1).double().cpu().numpy()
    d = deltas[li].astype(np.float64)
    scale = max(np.abs(g).max(), 1e-12)
    e = np.abs(d - g) / scale
    good = e.max() <= a.atol
    ok &= good
    tag = "aux " if dual and k >= nl else "main"
    print(f"{'ok  ' if good else 'FAIL'} L{li:03d} {tag} delta  max|ref| {scale:.3e}  max rel err {e.max():.2e}  "
          f"nonzero {int((np.abs(g) > 1e-9 * scale).sum())}")
    if not good and os.environ.get("CT_DIFF"):
        h, w = shapes[k % nl]
        for flat in np.argsort(-e)[:int(os.environ["CT_DIFF"])]:
            b_, r_ = divmod(int(flat), no * h * w)
            c_, r_ = divmod(r_, h * w)
            y_, x_ = divmod(r_, w)
            print(f"      b={b_} ch={c_} y={y_} x={x_}  official {g[flat]:+.6e}  darknet {d[flat]:+.6e}  rel {e[flat]:.2e}")
sys.exit(0 if ok else 1)
