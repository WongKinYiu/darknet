#!/usr/bin/env python3
"""Check darknet's YOLOv9 training step ([net] v7_optimizer=1 v7_lr_schedule=linear v7_accumulate=since v7_clip_grad=10,
[yolo_af] loss=tal) against the official train.py / train_dual.py loop.

    yolov9_compare_train.py <yolov9 repo> <model.yaml | model.pt> <harness> --images I1 I2 ... [--size 320] [--bs 2]
                            [--steps 12] [--train-images 8] [--epochs 3] [--nbs 8] [--warmup-epochs 1] [--warmup-min 6] [--gpu]

Both start from the official random initialisation of the yaml (torch seed 0, tools_upgrade/yolov9_pt2darknet.py) or
from a checkpoint, and train the same minibatches (official letterbox, labels as exact targets, no augmentation):
darknet through dn_harness --steps, PyTorch with the official loop: smart_optimizer('SGD') groups (biases, weights
with decay, BN weights), LambdaLR linear lf with scheduler.last_epoch = start_epoch - 1, warmup interpolation of lr /
momentum / accumulate (bias group from warmup_bias_lr), step when ni - last_opt_step >= accumulate,
clip_grad_norm_(10), ModelEMA, ComputeLoss of utils/loss_tal.py (DDetect) or utils/loss_tal_dual.py (DualDDetect),
FP32. nbs / warmup minimum are reduced (same in both) so that a few minibatches cover warmup, accumulation, steps
after warmup and epoch boundaries. --world N / --sync-bn: data-parallel training as in yolov7_compare_train.py.
"""
import argparse
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("repo"); ap.add_argument("model"); ap.add_argument("harness")
ap.add_argument("--images", nargs="+", required=True)
ap.add_argument("--size", type=int, default=320)
ap.add_argument("--bs", type=int, default=2)
ap.add_argument("--steps", type=int, default=12)
ap.add_argument("--train-images", type=int, default=8)
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--nbs", type=int, default=8)
ap.add_argument("--warmup-epochs", type=float, default=1.0)
ap.add_argument("--warmup-min", type=int, default=6)
ap.add_argument("--clip", type=float, default=10.0)
ap.add_argument("--hyp", default=None)
ap.add_argument("--gpu", action="store_true")
ap.add_argument("--pt-gpu", action="store_true", help="official loop on cuda:0 (TF32 off)")
ap.add_argument("--world", type=int, default=1)
ap.add_argument("--sync-bn", action="store_true")
ap.add_argument("--ema-decay", type=float, default=0.9999)
ap.add_argument("--ema-tau", type=float, default=2000)
ap.add_argument("--tol", type=float, default=2e-3)
a = ap.parse_args()
repo = os.path.abspath(a.repo)
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, repo)
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import numpy  # noqa: E402
if not hasattr(numpy, "trapz"):
    numpy.trapz = numpy.trapezoid
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import yaml  # noqa: E402
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
from utils.augmentations import letterbox  # noqa: E402
from utils.torch_utils import ModelEMA, smart_optimizer  # noqa: E402
from models.yolo import DualDDetect, Model  # noqa: E402

S, bs, K, W = a.size, a.bs, a.steps, a.world
TB = bs * W
IS_PT = a.model.endswith(".pt")
hp = a.hyp or os.path.join(repo, "data", "hyps", "hyp.scratch-high.yaml")
hyp = yaml.safe_load(open(hp))

# ---- minibatches (sample g of the run = image g % U)
imgs, tgts = [], []
paths = a.images
U = len(paths)
for i, path in enumerate(paths):
    img0 = cv2.imread(path)
    h0, w0 = img0.shape[:2]
    img, ratio, (dw, dh) = letterbox(img0, S, auto=False)
    imgs.append(np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32) / 255.0)
    lf_ = path.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
    rows = [list(map(float, ln.split())) for ln in open(lf_).read().split("\n") if len(ln.split()) >= 5]
    poly = any(len(r) > 8 for r in rows)
    for r in rows:
        if poly:
            p = np.array(r[1:], np.float64).reshape(-1, 2)
            x1, y1, x2, y2 = p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()
            x, y, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
        else:
            x, y, w, h = r[1:5]
        tgts.append([i, int(r[0]), (x * w0 * ratio[0] + dw) / S, (y * h0 * ratio[1] + dh) / S, w * w0 * ratio[0] / S,
                     h * h0 * ratio[1] / S])
XU = np.stack(imgs)
TU = np.array(tgts, np.float32).reshape(-1, 6)
TU_of = [TU[TU[:, 0] == u] for u in range(U)]


def samples(lo, n):
    idx = np.arange(lo, lo + n) % U
    t = [np.concatenate([np.full((len(TU_of[u]), 1), j, np.float32), TU_of[u][:, 1:]], 1) for j, u in enumerate(idx)]
    return XU[idx], (np.concatenate(t, 0) if t else np.zeros((0, 6), np.float32))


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
    cfg, wts = os.path.join(td, "m.cfg"), os.path.join(td, "m.weights")
    r = subprocess.run([sys.executable, os.path.join(here, "yolov9_pt2darknet.py"), repo, os.path.abspath(a.model), cfg, wts,
                        "--size", str(S)], capture_output=True, text=True, cwd=repo)
    if r.returncode:
        sys.exit(r.stdout + r.stderr)
    pmap = json.load(open(cfg + ".map.json"))
    s = open(cfg).read()
    s = re.sub(r"(?m)^batch=\d+", f"batch={bs}", s, count=1)
    s = re.sub(r"(?m)^subdivisions=\d+", "subdivisions=1", s, count=1)
    for k, v in (("learning_rate", hyp["lr0"]), ("momentum", hyp["momentum"]), ("decay", hyp["weight_decay"])):
        s = re.sub(rf"(?m)^{k}=.*$", f"{k}={v}", s, count=1)
    s = s.replace("[net]\n", "[net]\n" + "".join(f"{k}={v}\n" for k, v in dict(
        v7_optimizer=1, v7_lr_schedule="linear", v7_accumulate="since", v7_clip_grad=a.clip, sync_bn=int(a.sync_bn),
        ema_decay=a.ema_decay, ema_tau=a.ema_tau, epochs=a.epochs, nbs=a.nbs, lrf=hyp["lrf"], warmup_epochs=a.warmup_epochs,
        warmup_momentum=hyp["warmup_momentum"], warmup_bias_lr=hyp["warmup_bias_lr"], v7_warmup_min=a.warmup_min,
        v7_test=0).items()), 1)
    open(cfg, "w").write(s)
    xin, tin, dump = (os.path.join(td, f) for f in ("x.f32", "t.f32", "out.bin"))
    with open(xin, "wb") as fx:
        for k in range(K):
            XU[np.arange(k * TB, (k + 1) * TB) % U].tofile(fx)
    max_boxes = int(re.search(r"(?m)^max=(\d+)", s).group(1))
    with open(tin, "wb") as ft:
        for k in range(K):
            tr = np.zeros((TB, max_boxes * 6), np.float32)
            cnt = [0] * TB
            for b, c, cx, cy, w, h in samples(k * TB, TB)[1]:
                b = int(b)
                tr[b, cnt[b] * 6:cnt[b] * 6 + 5] = [cx, cy, w, h, c]
                cnt[b] += 1
            tr.tofile(ft)
    cmd = [os.path.abspath(a.harness), cfg, dump, "--train", "--weights", wts, "--input", xin, "--truth", tin,
           "--steps", str(K), "--train-images", str(a.train_images)] + (["--gpu"] if a.gpu or W > 1 else []) + \
        (["--gpus", str(W)] if W > 1 else [])
    r = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, DARKNET_TF32="0"))
    if "DUMP_COMPLETE" not in r.stderr + r.stdout:
        sys.exit("harness failed:\n" + (r.stderr + r.stdout)[-3000:])
    print([ln for ln in (r.stdout + r.stderr).splitlines() if "v7_optimizer:" in ln][:1])
    D = read_dump(dump)

# ---- official loop
if IS_PT:
    ck = torch.load(a.model, map_location="cpu", weights_only=False)
    model = (ck.get("ema") or ck["model"]).float()
    for q in model.parameters():
        q.requires_grad_(True)
else:
    torch.manual_seed(0)
    model = Model(os.path.abspath(a.model), ch=3, nc=80).float()
for nm, q in model.named_parameters():   # DFL projection: fixed (requires_grad False in the official module)
    if ".dfl" in nm:
        q.requires_grad_(False)
dev = torch.device("cuda:0") if a.pt_gpu else torch.device("cpu")
model.to(dev)
det = model.model[-1]
dual = isinstance(det, DualDDetect)
model.hyp = hyp
if dual:
    from utils.loss_tal_dual import ComputeLoss  # noqa: E402
else:
    from utils.loss_tal import ComputeLoss  # noqa: E402
compute_loss = ComputeLoss(model)
sd0 = {k: v.detach().double().cpu().clone() for k, v in model.state_dict().items()}
nbs = a.nbs
accumulate = max(round(nbs / TB), 1)
wd = hyp["weight_decay"] * TB * accumulate / nbs
optimizer = smart_optimizer(model, "SGD", hyp["lr0"], hyp["momentum"], wd)
lf = lambda x: (1 - x / a.epochs) * (1.0 - hyp["lrf"]) + hyp["lrf"]   # noqa: E731 (train.py default: linear)
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lf)
ema = ModelEMA(model)
ema.decay = lambda x: a.ema_decay * (1 - math.exp(-x / a.ema_tau))
nb = math.ceil(a.train_images / TB)
nw = max(round(a.warmup_epochs * nb), a.warmup_min)
last_opt_step = -1
scheduler.last_epoch = -1           # train.py: scheduler.last_epoch = start_epoch - 1
model.train()
optimizer.zero_grad()
losses = []
for ni in range(K):
    epoch = ni // nb
    if ni <= nw:
        xi = [0, nw]
        accumulate = max(1, np.interp(ni, xi, [1, nbs / TB]).round())
        for j, x in enumerate(optimizer.param_groups):
            x["lr"] = np.interp(ni, xi, [hyp["warmup_bias_lr"] if j == 0 else 0.0, x["initial_lr"] * lf(epoch)])
            if "momentum" in x:
                x["momentum"] = np.interp(ni, xi, [hyp["warmup_momentum"], hyp["momentum"]])

    def chunk(r):
        xs, ts_ = samples(ni * TB + r * bs, bs)
        return torch.from_numpy(xs).to(dev), torch.from_numpy(ts_).to(dev)

    def per_rank(pred, r):
        if dual:
            return [[p_[r * bs:(r + 1) * bs] for p_ in ps] for ps in pred]
        return [p_[r * bs:(r + 1) * bs] for p_ in pred]
    if W == 1 or a.sync_bn:
        pred = model(torch.from_numpy(samples(ni * TB, TB)[0]).to(dev))
        loss = 0
        for r in range(W):
            xr, tr_ = chunk(r)
            loss = loss + compute_loss(per_rank(pred, r), tr_)[0]
        loss.backward()
    else:
        buf0 = {k: v.clone() for k, v in model.state_dict().items() if "running_" in k}
        loss, keep = 0, None
        for r in range(W):
            model.load_state_dict(buf0, strict=False)
            xr, tr_ = chunk(r)
            lr_ = compute_loss(model(xr), tr_)[0]
            lr_.backward()
            loss = loss + float(lr_)
            if r == 0:
                keep = {k: v.clone() for k, v in model.state_dict().items() if "running_" in k}
        model.load_state_dict(keep, strict=False)
    losses.append(float(loss))
    if ni - last_opt_step >= accumulate:
        if a.clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=a.clip)
        optimizer.step()
        optimizer.zero_grad()
        ema.update(model)
        last_opt_step = ni
    if (ni + 1) % nb == 0:
        scheduler.step()

model.cpu(); ema.ema.cpu()
sd, esd = model.state_dict(), ema.ema.state_dict()
dc = [float(D[f"cost.{k}"][0]) for k in range(K)]
print("loss per minibatch  official", " ".join(f"{v:.4f}" for v in losses))
print("                    darknet ", " ".join(f"{v:.4f}" for v in dc))


def want_of(ref, e, key):
    t = ref[e[key]].detach().double()
    if "out_slice" in e and key in ("weights", "biases"):
        t = t[e["out_slice"][0]:e["out_slice"][1]]
    return t.numpy().reshape(-1)


ok = True
for tag, ref in (("upd", sd), ("ema", esd)):
    worst, wname = 0.0, ""
    for e in pmap:
        for key in ("weights", "biases", "scales", "rolling_mean", "rolling_variance"):
            if key not in e:
                continue
            got = D[f"{tag}.L{e['layer']:03d}.{key}"].astype(np.float64)
            want = want_of(ref, e, key)
            err = np.linalg.norm(got - want) / max(np.linalg.norm(want), 1e-12)
            if os.environ.get("CT_VERBOSE") and err > a.tol:
                print(f"     {tag} L{e['layer']} {key} ({e[key]}): {err:.2e}")
            if err > worst:
                worst, wname = err, f"L{e['layer']} {key} ({e[key]})"
    good = worst <= a.tol
    ok &= good
    print(f"{'ok  ' if good else 'FAIL'} {'parameters' if tag == 'upd' else 'EMA       '} after {K} minibatches: "
          f"worst relative L2 error {worst:.2e}  ({wname})")
agg, per = {}, []
for e in pmap:
    for key in ("weights", "biases", "scales"):
        if key not in e:
            continue
        w0 = want_of(sd0, e, key)
        dp = want_of(sd, e, key) - w0
        dd = D[f"upd.L{e['layer']:03d}.{key}"].astype(np.float64) - w0
        g = agg.setdefault(key, [0.0, 0.0, 0.0])
        g[0] += (dd ** 2).sum(); g[1] += (dp ** 2).sum(); g[2] += ((dd - dp) ** 2).sum()
        if os.environ.get("CT_VERBOSE") == "2" and (dp ** 2).sum() > 0:
            per.append((math.sqrt(((dd - dp) ** 2).sum() / (dp ** 2).sum()), e["layer"], key, e[key],
                        math.sqrt((dd ** 2).sum() / (dp ** 2).sum())))
for err_, li, key, name, r_ in sorted(per, reverse=True)[:25]:
    print(f"     upd-size L{li} {key} ({name}): darknet/official {r_:.4f}, relative update error {err_:.2e}")
print("update size darknet/official: " + "  ".join(f"{k} {math.sqrt(v[0] / v[1]):.4f} (err {math.sqrt(v[2] / v[1]):.2e})"
                                                    for k, v in agg.items() if v[1] > 0))
if W > 1:
    worst = 0.0
    for name, v in D.items():
        if name.startswith("upd_last.") and (a.sync_bn or "rolling" not in name):
            worst = max(worst, float(np.abs(v - D["upd." + name[len("upd_last."):]]).max()))
    good = worst == 0.0
    ok &= good
    print(f"{'ok  ' if good else 'FAIL'} rank {W - 1} vs rank 0 parameters{' and BN buffers' if a.sync_bn else ''}: max |diff| {worst:.3e}")
sys.exit(0 if ok else 1)
