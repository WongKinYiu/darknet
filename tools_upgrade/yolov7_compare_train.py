#!/usr/bin/env python3
"""Check darknet's official YOLOv7 optimiser ([net] v7_optimizer=1, src/yolov7_optim.c) against train.py.

    yolov7_compare_train.py <repo> <training.yaml | *_training.pt> <harness> --images I1 I2 ... [--size 320] [--bs 2] [--steps 12]
                            [--train-images 8] [--epochs 3] [--nbs 8] [--warmup-epochs 1] [--warmup-min 6] [--gpu]

Both start from the official initialisation of the yaml (seed 0, tools_upgrade/yolov7_pt2darknet.py) or from a trained
checkpoint (better conditioned: at random initialisation, BN backward amplifies FP32 rounding differences of ~1e-5 into
~1 % gradient differences in the early layers, for darknet vs PyTorch as for any two FP32 implementations), and train the
same minibatches (letterboxed images + COCO labels, no augmentation): darknet through dn_harness --steps, PyTorch
with the train.py loop (parameter groups, SGD nesterov, LambdaLR one_cycle, warmup interpolation of lr / momentum /
accumulate, ni % accumulate steps, ModelEMA, ComputeLossOTA / AuxOTA, FP32). Parameters and EMA parameters are
compared through the converter's <cfg>.map.json. nbs / warmup minimum are reduced (same in both) so that a few
minibatches cover warmup, accumulation, steps after warmup and epoch boundaries.

--world N (darknet: dn_harness --gpus N, GPUs 0..N-1 of CUDA_VISIBLE_DEVICES, src/ddp.c) checks data-parallel training
against official DDP, emulated in one process: every rank trains --bs images of the N*bs minibatch, gradient = sum over
ranks of the per-rank loss gradient (train.py: loss * world_size, DDP averages); without --sync-bn each rank normalises
with its own batch statistics and the BN buffers follow rank 0 (DDP broadcast_buffers, EMA on rank 0); with --sync-bn
the statistics are over all N*bs images (SyncBatchNorm == BatchNorm2d on the concatenated batch).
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

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("repo"); ap.add_argument("yaml"); ap.add_argument("harness")
ap.add_argument("--images", nargs="+", required=True)
ap.add_argument("--size", type=int, default=320)
ap.add_argument("--bs", type=int, default=2)
ap.add_argument("--steps", type=int, default=12)
ap.add_argument("--train-images", type=int, default=8)
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--nbs", type=int, default=8)
ap.add_argument("--warmup-epochs", type=float, default=1.0)
ap.add_argument("--warmup-min", type=int, default=6)
ap.add_argument("--hyp", default=None)
ap.add_argument("--gpu", action="store_true")
ap.add_argument("--world", type=int, default=1)
ap.add_argument("--sync-bn", action="store_true")
ap.add_argument("--ema-decay", type=float, default=0.9999)
ap.add_argument("--repopt", action="store_true", help="RepConv -> RepOpt conv (darknet, yolov7_repopt.py) vs the constant-scale "
                "branch model act(BN(alpha conv3 + beta conv1)) (PyTorch)")
ap.add_argument("--repopt-alpha", type=float, default=1.0)
ap.add_argument("--repopt-beta", type=float, default=1.0)
ap.add_argument("--ema-tau", type=float, default=2000)
ap.add_argument("--mixed-precision", action="store_true", help="darknet FP16 (CUDNN_HALF build) from iteration 0; PyTorch stays FP32")
ap.add_argument("--loss-scale", type=float, default=1024, help="darknet initial dynamic loss scale (with --mixed-precision)")
ap.add_argument("--variant", choices=("qarep", "orepa", "pbconv", "refconv"), help="RepConv replacement "
                "(tools_upgrade/yolov7_repvariants.py): darknet layers from yolov7_pt2darknet.py --variant vs the PyTorch modules")
ap.add_argument("--variant-seed", type=int, default=1234)
ap.add_argument("--calibrate", action="store_true", help="trained-BN statistics for the replacement modules (yolov7_repvariants._calibrate)")
ap.add_argument("--pb-struct", default="1x3@0,0;3x1@0,2;2x2@1,0")
ap.add_argument("--pt-gpu", action="store_true", help="run the PyTorch reference on the GPU (cuda:0, TF32 off) - long runs")
ap.add_argument("--tol", type=float, default=2e-3)
a = ap.parse_args()
repo = os.path.abspath(a.repo)
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, repo)
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import cv2  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import yaml  # noqa: E402
from models.yolo import Model  # noqa: E402
from utils.datasets import letterbox  # noqa: E402
from utils.general import one_cycle  # noqa: E402
import utils.loss as _ul  # noqa: E402
_src = open(_ul.__file__).read()   # ComputeLossAuxOTA on CUDA: the same device fix as yolov7_ref_run.py (train_aux.py)
_old = "from_which_layer.append(torch.ones(size=(len(b),)) * i)"
if _old in _src:
    exec(compile(_src.replace(_old, "from_which_layer.append(torch.ones(size=(len(b),), device=b.device) * i)"), _ul.__file__, "exec"),
         _ul.__dict__)
from utils.loss import ComputeLossOTA, ComputeLossAuxOTA  # noqa: E402
from utils.torch_utils import ModelEMA  # noqa: E402

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
S, bs, K, W = a.size, a.bs, a.steps, a.world
TB = bs * W   # total batch size
IS_PT = a.yaml.endswith(".pt")
hp = a.hyp or os.path.join(repo, "data", "hyp.scratch." + ("tiny" if "tiny" in a.yaml else "p6" if any(
    x in a.yaml for x in ("w6", "e6", "d6")) else "p5") + ".yaml")
hyp = yaml.safe_load(open(hp))

# ---- minibatches
imgs, tgts = [], []
need = K * TB
paths = a.images                       # unique images; sample g of the run is image g % U (the list cycled)
U = len(paths)
for i, path in enumerate(paths):
    img0 = cv2.imread(path)
    h0, w0 = img0.shape[:2]
    img, ratio, (dw, dh) = letterbox(img0, S, auto=False)
    imgs.append(np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32) / 255.0)
    lf_ = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(path))), "labels",
                       os.path.basename(os.path.dirname(path)), os.path.splitext(os.path.basename(path))[0] + ".txt")
    for ln in open(lf_).read().split("\n"):
        v = ln.split()
        if len(v) >= 5:
            c, x, y, w, h = int(v[0]), *map(float, v[1:5])
            tgts.append([i, c, (x * w0 * ratio[0] + dw) / S, (y * h0 * ratio[1] + dh) / S, w * w0 * ratio[0] / S,
                         h * h0 * ratio[1] / S])
XU = np.stack(imgs)
TU = np.array(tgts, np.float32).reshape(-1, 6)
TU_of = [TU[TU[:, 0] == u] for u in range(U)]


def samples(lo, n):    # images and [j, class, x, y, w, h] targets of run samples lo .. lo+n-1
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
    vargs = ["--variant", a.variant, "--variant-seed", str(a.variant_seed)] + (["--calibrate"] if a.calibrate else []) + (["--pb-struct", a.pb_struct] if a.variant == "pbconv" else []) if a.variant else []
    r = subprocess.run([sys.executable, os.path.join(here, "yolov7_pt2darknet.py"), repo, os.path.abspath(a.yaml), cfg, wts,
                        "--size", str(S), "--hyp", hp] + vargs, capture_output=True, text=True, cwd=repo)
    if r.returncode:
        sys.exit(r.stdout + r.stderr)
    if a.repopt:
        cfg2, wts2 = os.path.join(td, "r.cfg"), os.path.join(td, "r.weights")
        r = subprocess.run([sys.executable, os.path.join(here, "yolov7_repopt.py"), cfg, wts, cfg2, wts2, "--map", cfg + ".map.json",
                            "--alpha", str(a.repopt_alpha), "--beta", str(a.repopt_beta)], capture_output=True, text=True)
        if r.returncode:
            sys.exit(r.stdout + r.stderr)
        print(r.stdout.strip().splitlines()[-1])
        cfg, wts = cfg2, wts2
    pmap = json.load(open(cfg + ".map.json"))
    s = open(cfg).read()
    s = re.sub(r"(?m)^batch=\d+", f"batch={bs}", s, count=1)
    s = re.sub(r"(?m)^subdivisions=\d+", "subdivisions=1", s, count=1)
    for k, v in (("learning_rate", hyp["lr0"]), ("momentum", hyp["momentum"]), ("decay", hyp["weight_decay"])):
        s = re.sub(rf"(?m)^{k}=.*$", f"{k}={v}", s, count=1)
    s = s.replace("[net]\n", "[net]\n" + "".join(f"{k}={v}\n" for k, v in dict(
        v7_optimizer=1, sync_bn=int(a.sync_bn), ema_decay=a.ema_decay, ema_tau=a.ema_tau, **(dict(mixed_precision=1, mixed_precision_start=0, loss_scale=a.loss_scale) if a.mixed_precision else {}), epochs=a.epochs, nbs=a.nbs, lrf=hyp["lrf"], warmup_epochs=a.warmup_epochs,
        warmup_momentum=hyp["warmup_momentum"], warmup_bias_lr=hyp["warmup_bias_lr"], v7_warmup_min=a.warmup_min).items()), 1)
    open(cfg, "w").write(s)
    xin, tin, dump = (os.path.join(td, f) for f in ("x.f32", "t.f32", "out.bin"))
    with open(xin, "wb") as fx:       # streamed: K x TB samples
        for k in range(K):
            XU[np.arange(k * TB, (k + 1) * TB) % U].tofile(fx)
    # darknet truth per image: max_boxes x truth_size -> from the [yolo] layer options
    max_boxes = int(re.search(r"(?m)^max=(\d+)", s).group(1)) if re.search(r"(?m)^max=", s) else 200
    ts = 6
    with open(tin, "wb") as ft:
        for k in range(K):
            tr = np.zeros((TB, max_boxes * ts), np.float32)
            cnt = [0] * TB
            for b, c, cx, cy, w, h in samples(k * TB, TB)[1]:
                b = int(b)
                tr[b, cnt[b] * ts:cnt[b] * ts + 5] = [cx, cy, w, h, c]
                cnt[b] += 1
            tr.tofile(ft)
    cmd = [os.path.abspath(a.harness), cfg, dump, "--train", "--weights", wts, "--input", xin, "--truth", tin,
           "--steps", str(K), "--train-images", str(a.train_images)] + (["--gpu"] if a.gpu or W > 1 else []) + (["--gpus", str(W)] if W > 1 else [])
    if os.environ.get("CT_KEEP"):   # keep the harness inputs (cfg, weights, minibatches) for darknet-vs-darknet checks
        import shutil
        kd = os.environ["CT_KEEP"]
        os.makedirs(kd, exist_ok=True)
        for f_ in os.listdir(td):
            shutil.copy(os.path.join(td, f_), kd)
        open(os.path.join(kd, "cmd.txt"), "w").write("\n".join(cmd) + "\n")
    r = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, DARKNET_TF32="0"))
    if "DUMP_COMPLETE" not in r.stderr + r.stdout:
        sys.exit("harness failed:\n" + (r.stderr + r.stdout)[-3000:])
    print([ln for ln in (r.stdout + r.stderr).splitlines() if "v7_optimizer:" in ln][:1])
    D = read_dump(dump)

# ---- PyTorch: train.py
if IS_PT:
    ck = torch.load(a.yaml, map_location="cpu", weights_only=False)
    model = (ck.get("ema") or ck["model"]).float()
    for q in model.parameters():
        q.requires_grad_(True)
else:
    torch.manual_seed(0)
    model = Model(os.path.abspath(a.yaml), ch=3, nc=80).float()
if a.repopt:   # official RepConv -> constant-scale branch model with one BN (the training RepOpt emulates exactly)
    from models.common import RepConv

    class CSLA(nn.Module):
        def __init__(self, m):
            super().__init__()
            assert m.rbr_identity is None, "identity branch: not needed for the YOLOv7 configs"
            self.conv3, self.conv1 = m.rbr_dense[0], m.rbr_1x1[0]
            bn0 = m.rbr_dense[1]
            self.bn = nn.BatchNorm2d(self.conv3.out_channels, eps=bn0.eps, momentum=bn0.momentum)
            self.act = m.act
            self.f, self.i, self.type, self.np = m.f, m.i, "CSLA", m.np

        def forward(self, x):
            return self.act(self.bn(a.repopt_alpha * self.conv3(x) + a.repopt_beta * self.conv1(x)))
    for k_, m_ in enumerate(model.model):
        if isinstance(m_, RepConv):
            model.model[k_] = CSLA(m_)
if a.variant:
    sys.path.insert(0, here)
    from yolov7_repvariants import apply_variant, parse_struct  # noqa: E402
    apply_variant(model, a.variant, a.variant_seed, parse_struct(a.pb_struct) if a.variant == "pbconv" else None, a.calibrate)
dev = torch.device("cuda:0") if a.pt_gpu else torch.device("cpu")   # --pt-gpu: PyTorch on the GPU (TF32 off)
model.to(dev)
det = model.model[-1]
nl = det.nl
h2 = dict(hyp)
h2["box"] *= 3. / nl
h2["cls"] *= det.nc / 80. * 3. / nl
h2["obj"] *= (S / 640) ** 2 * 3. / nl
model.hyp, model.gr, model.nc = h2, 1.0, det.nc
compute_loss = ComputeLossAuxOTA(model) if type(det).__name__ == "IAuxDetect" else ComputeLossOTA(model)
sd0 = {k: v.detach().double().cpu().clone() for k, v in model.state_dict().items()}   # for the update-size report
nbs = a.nbs
accumulate = max(round(nbs / TB), 1)
wd = hyp["weight_decay"] * TB * accumulate / nbs
pg0, pg1, pg2 = [], [], []
for k, v in model.named_modules():
    if hasattr(v, "bias") and isinstance(v.bias, nn.Parameter):
        pg2.append(v.bias)
    if isinstance(v, nn.BatchNorm2d):
        pg0.append(v.weight)
    elif hasattr(v, "weight") and isinstance(v.weight, nn.Parameter):
        pg1.append(v.weight)
    if hasattr(v, "im"):
        pg0.extend([iv.implicit for iv in v.im] if isinstance(v.im, nn.ModuleList) else [v.im.implicit])
    if hasattr(v, "ia"):
        pg0.extend([iv.implicit for iv in v.ia] if isinstance(v.ia, nn.ModuleList) else [v.ia.implicit])
    if hasattr(v, "rbr_dense"):   # train.py: the OREPA_3x3_RepConv parameters are in pg0
        for n_ in ("weight_rbr_origin", "weight_rbr_avg_conv", "weight_rbr_pfir_conv", "weight_rbr_1x1_kxk_idconv1",
                   "weight_rbr_1x1_kxk_conv2", "weight_rbr_gconv_dw", "weight_rbr_gconv_pw", "vector"):
            if hasattr(v.rbr_dense, n_):
                pg0.append(getattr(v.rbr_dense, n_))
_ids = {id(q) for q in pg0 + pg1 + pg2}
_lost = [n_ for n_, q in model.named_parameters() if id(q) not in _ids]
assert not _lost, f"parameters in no optimizer group: {_lost[:5]}"
optimizer = torch.optim.SGD(pg0, lr=hyp["lr0"], momentum=hyp["momentum"], nesterov=True)
optimizer.add_param_group({"params": pg1, "weight_decay": wd})
optimizer.add_param_group({"params": pg2})
lf = one_cycle(1, hyp["lrf"], a.epochs)
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lf)
ema = ModelEMA(model)
ema.decay = lambda x: a.ema_decay * (1 - math.exp(-x / a.ema_tau))   # official: 0.9999, 2000
nb = math.ceil(a.train_images / TB)
nw = max(round(a.warmup_epochs * nb), a.warmup_min)
model.train()
optimizer.zero_grad()
losses = []
for ni in range(K):
    epoch = ni // nb
    if ni <= nw:
        xi = [0, nw]
        accumulate = max(1, np.interp(ni, xi, [1, nbs / TB]).round())
        for j, x in enumerate(optimizer.param_groups):
            x["lr"] = np.interp(ni, xi, [hyp["warmup_bias_lr"] if j == 2 else 0.0, x["initial_lr"] * lf(epoch)])
            if "momentum" in x:
                x["momentum"] = np.interp(ni, xi, [hyp["warmup_momentum"], hyp["momentum"]])
    def chunk(r):   # rank r's images and targets of minibatch ni
        xs, ts_ = samples(ni * TB + r * bs, bs)
        return torch.from_numpy(xs).to(dev), torch.from_numpy(ts_).to(dev)
    if W == 1 or a.sync_bn:   # one forward over the whole minibatch (SyncBN statistics), per-rank losses summed
        pred = model(torch.from_numpy(samples(ni * TB, TB)[0]).to(dev))
        loss = 0
        for r in range(W):
            xr, tr_ = chunk(r)
            loss = loss + compute_loss([p_[r * bs:(r + 1) * bs] for p_ in pred], tr_, xr)[0]
        loss.backward()
    else:                     # per-rank BN statistics; the buffers after the step are rank 0's
        buf0 = {k: v.clone() for k, v in model.state_dict().items() if "running_" in k}
        loss, keep = 0, None
        for r in range(W):
            model.load_state_dict(buf0, strict=False)
            xr, tr_ = chunk(r)
            lr_ = compute_loss(model(xr), tr_, xr)[0]
            lr_.backward()
            loss = loss + float(lr_)
            if r == 0:
                keep = {k: v.clone() for k, v in model.state_dict().items() if "running_" in k}
        model.load_state_dict(keep, strict=False)
    losses.append(float(loss))
    if ni % accumulate == 0:
        optimizer.step()
        optimizer.zero_grad()
        ema.update(model)
    if (ni + 1) % nb == 0:
        scheduler.step()

model.cpu(); ema.ema.cpu()
sd, esd = model.state_dict(), ema.ema.state_dict()
if os.environ.get("CT_SAVE_PT"):    # the trained PyTorch model (diagnostics)
    torch.save(model, os.environ["CT_SAVE_PT"])
dc = [float(D[f"cost.{k}"][0]) for k in range(K)]
print("loss per minibatch  pytorch", " ".join(f"{v:.4f}" for v in losses))
print("                    darknet", " ".join(f"{v:.4f}" for v in dc))
ok = True
for tag, ref in (("upd", sd), ("ema", esd)):
    worst, wname = 0.0, ""
    for e in pmap:
        if "kernel_of" in e:   # the generated kernel itself (darknet regenerates it when pulling the parameters)
            mod = (model if tag == "upd" else ema.ema).get_submodule(e["kernel_of"])
            with torch.no_grad():
                want = (mod.weight_gen() if hasattr(mod, "weight_gen") else mod.kernel()).double().numpy().reshape(-1)
            got = D[f"{tag}.L{e['layer']:03d}.weights"].astype(np.float64)
            err = np.linalg.norm(got - want) / max(np.linalg.norm(want), 1e-12)
            print(f"     {tag} L{e['layer']} generated kernel ({e['kernel_of']}): relative L2 error {err:.2e}")
            if err > worst:
                worst, wname = err, f"L{e['layer']} generated kernel ({e['kernel_of']})"
        for k_, nm in enumerate(e.get("wgen", [])):   # re-parameterised kernel tensors (src/conv_wgen.c)
            got = D[f"{tag}.L{e['layer']:03d}.wgen{k_}"].astype(np.float64)
            want = ref[nm].detach().double().numpy().reshape(-1)
            err = np.linalg.norm(got - want) / max(np.linalg.norm(want), 1e-12)
            if os.environ.get("CT_VERBOSE"):
                w0_ = sd0[nm].numpy().reshape(-1) if nm in sd0 else 0
                print(f"     {tag} L{e['layer']} wgen{k_} ({nm}): err {err:.2e}  |darknet| {np.linalg.norm(got):.4e} |pytorch| "
                      f"{np.linalg.norm(want):.4e}  update err {np.linalg.norm(got - want) / max(np.linalg.norm(want - w0_), 1e-30):.2e}")
            if err > worst:
                worst, wname = err, f"L{e['layer']} wgen{k_} ({nm})"
        for key in ("weights", "biases", "scales", "rolling_mean", "rolling_variance"):
            if key not in e and not (key == "weights" and "repopt" in e):
                continue
            got = D[f"{tag}.L{e['layer']:03d}.{key}"].astype(np.float64)
            if key == "weights" and "repopt" in e:   # merged kernel W' = alpha W3 + beta pad(W1)
                w3 = ref[e["repopt"][0]].detach().double().clone()
                w3 = e["alpha"] * w3
                w3[:, :, 1:2, 1:2] += e["beta"] * ref[e["repopt"][1]].detach().double()
                want = w3.numpy().reshape(-1)
                e = dict(e, weights="W' of " + e["repopt"][0])
            elif key == "weights" and "kpad" in e:   # PBConv branch: kh x kw kernel stored as a masked 3x3
                kh, kw, h0, w0 = e["kpad"]
                want = torch.nn.functional.pad(ref[e[key]].detach().double(), (w0, 3 - w0 - kw, h0, 3 - h0 - kh)).numpy().reshape(-1)
            else:
                want = ref[e[key]].detach().double().numpy().reshape(-1)
            if key == "biases" and e.get("shift_free"):   # zero analytic gradient: absolute check (noise only)
                err = float(np.abs(got - want).max()) * 100
            else:
                err = np.linalg.norm(got - want) / max(np.linalg.norm(want), 1e-12)
            if os.environ.get("CT_VERBOSE") and err > a.tol:
                print(f"     {tag} L{e['layer']} {key} ({e[key]}): {err:.2e}")
            if err > worst:
                worst, wname = err, f"L{e['layer']} {key} ({e[key]})"
    good = worst <= a.tol
    ok &= good
    print(f"{'ok  ' if good else 'FAIL'} {'parameters' if tag == 'upd' else 'EMA       '} after {K} minibatches: "
          f"worst relative L2 error {worst:.2e}  ({wname})")
# update sizes: ||delta darknet|| / ||delta pytorch|| and ||delta dn - delta pt|| / ||delta pt|| per parameter kind
# (a systematic ratio < 1 would mean damped / underflowing gradients, which final-parameter errors hide for trained weights)
if not a.repopt and not a.variant:
    agg, per = {}, []
    for e in pmap:
        for key in ("weights", "biases", "scales"):
            if key not in e:
                continue
            w0 = sd0[e[key]].numpy().reshape(-1)
            dp = sd[e[key]].detach().double().numpy().reshape(-1) - w0
            dd = D[f"upd.L{e['layer']:03d}.{key}"].astype(np.float64) - w0
            g = agg.setdefault(key, [0.0, 0.0, 0.0])
            g[0] += (dd ** 2).sum(); g[1] += (dp ** 2).sum(); g[2] += ((dd - dp) ** 2).sum()
            if os.environ.get("CT_VERBOSE") == "2" and (dp ** 2).sum() + (dd ** 2).sum() > 0:   # per-tensor update sizes
                per.append((((dd - dp) ** 2).sum(), e["layer"], key, e[key], math.sqrt((dd ** 2).sum() / max((dp ** 2).sum(), 1e-300))))
    for err2, li, key, name, r in sorted(per, reverse=True)[:20]:
        print(f"     upd-size L{li} {key} ({name}): darknet/pytorch {r:.3f}, |dd - dp|^2 {err2:.3e}")
    print("update size darknet/pytorch: " + "  ".join(f"{k} {math.sqrt(v[0] / v[1]):.4f} (err {math.sqrt(v[2] / v[1]):.2e})"
                                                      for k, v in agg.items() if v[1] > 0))
if W > 1:   # every rank must hold the same parameters (and, with SyncBN, the same BN buffers)
    worst = 0.0
    for name, v in D.items():
        if name.startswith("upd_last.") and (a.sync_bn or "rolling" not in name):
            worst = max(worst, float(np.abs(v - D["upd." + name[len("upd_last."):]]).max()))
    good = worst == 0.0
    ok &= good
    print(f"{'ok  ' if good else 'FAIL'} rank {W - 1} vs rank 0 parameters{' and BN buffers' if a.sync_bn else ''}: max |diff| {worst:.3e}")
sys.exit(0 if ok else 1)
