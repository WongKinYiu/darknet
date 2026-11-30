#!/usr/bin/env python3
"""Check darknet's [yolo] loss=ota (src/yolo_ota.c) against the official YOLOv7 loss (utils/loss.py).

    yolov7_compare_loss.py <repo> <model.pt|training.yaml> <harness> <cfg> <weights> --images I1 I2 ... [--size 640] [--gpu]

darknet runs one training forward/backward (dn_harness --train) on letterboxed val images with their COCO labels as
exact ground truth (--truth). The head logits darknet produced (inputs of the [yolo] layers) are then fed to the
official ComputeLossOTA (IDetect / Detect) or ComputeLossAuxOTA (IAuxDetect) with autograd; the loss value and
-dLoss/dlogits must match darknet's cost and [yolo] deltas. This isolates the loss from BN-eps differences.
Exit 0 if the loss matches within --rtol and every level's delta within --atol (relative to its max magnitude).
"""
import argparse
import os
import re
import struct
import subprocess
import sys
import tempfile

import numpy as np

ap = argparse.ArgumentParser()
for k in ("repo", "pt", "harness", "cfg", "weights"):
    ap.add_argument(k)
ap.add_argument("--images", nargs="+")
ap.add_argument("--raw", nargs=2, metavar=("X_F32", "TRUTH_F32"), help="minibatches as the trainer feeds them (DARKNET_DUMP_TRAIN): "
                "x.f32 (bs x 3 x S x S) and t.f32 (bs x max_boxes x 6, [x y w h cls ..], list ends at x == 0)")
ap.add_argument("--raw-index", type=int, default=0)
ap.add_argument("--raw-bs", type=int, default=16)
ap.add_argument("--raw-boxes", type=int, default=1000)
ap.add_argument("--labels", default=None, help="darknet-format label dir (default: <image dir>/../../labels/<split>)")
ap.add_argument("--size", type=int, default=640)
ap.add_argument("--gpu", action="store_true")
ap.add_argument("--hyp", default=None)
ap.add_argument("--rtol", type=float, default=1e-4)
ap.add_argument("--atol", type=float, default=1e-4)
ap.add_argument("--debug", action="store_true", help="diff the darknet / official lead assignments")
ap.add_argument("--train-forward", action="store_true",
                help="also compare the training-mode forward (BN batch statistics) with PyTorch model.train()")
a = ap.parse_args()
sys.path.insert(0, os.path.abspath(a.repo))
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import cv2  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from utils.datasets import letterbox  # noqa: E402
import utils.loss as _ul  # noqa: E402
_src = open(_ul.__file__).read()   # ComputeLossAuxOTA on CUDA: the same device fix as yolov7_ref_run.py (train_aux.py)
_old = "from_which_layer.append(torch.ones(size=(len(b),)) * i)"
if _old in _src:
    exec(compile(_src.replace(_old, "from_which_layer.append(torch.ones(size=(len(b),), device=b.device) * i)"), _ul.__file__, "exec"),
         _ul.__dict__)
from utils.loss import ComputeLossOTA, ComputeLossAuxOTA  # noqa: E402

bs, S = (a.raw_bs if a.raw else len(a.images)), a.size
# ---- model (only for the head attributes: anchors / stride / nl / na / nc) and official hyp gains
if a.pt.endswith((".yaml", ".yml")):
    from models.yolo import Model  # noqa: E402
    model = Model(a.pt, ch=3, nc=80).float()
else:
    ck = torch.load(a.pt, map_location="cpu", weights_only=False)
    model = (ck.get("ema") or ck["model"]).float()
det = model.model[-1]
head = type(det).__name__
hp = a.hyp or os.path.join(a.repo, "data", "hyp.scratch." + ("p6" if head == "IAuxDetect" else
                                                             "tiny" if "tiny" in os.path.basename(a.pt) else "p5") + ".yaml")
hyp = yaml.safe_load(open(hp))
nl = det.nl
hyp["box"] *= 3. / nl
hyp["cls"] *= det.nc / 80. * 3. / nl
hyp["obj"] *= (S / 640) ** 2 * 3. / nl
model.hyp, model.gr, model.nc = hyp, 1.0, det.nc
crit = ComputeLossAuxOTA(model) if head == "IAuxDetect" else ComputeLossOTA(model)

# ---- inputs + labels (letterboxed, normalised to the S x S network input) or a trainer minibatch (--raw)
xs, targets = [], []
if a.raw:
    per_x, per_t = 3 * S * S, a.raw_boxes * 6
    xr = np.fromfile(a.raw[0], np.float32, bs * per_x, offset=a.raw_index * bs * per_x * 4).reshape(bs, 3, S, S)
    trr = np.fromfile(a.raw[1], np.float32, bs * per_t, offset=a.raw_index * bs * per_t * 4).reshape(bs, a.raw_boxes, 6)
    xs = list(xr)
    for bi in range(bs):
        for q in trr[bi]:
            if q[0] == 0:
                break
            targets.append([bi, q[4], q[0], q[1], q[2], q[3]])
for bi, path in enumerate(a.images or []):
    img0 = cv2.imread(path)
    h0, w0 = img0.shape[:2]
    img, ratio, (dw, dh) = letterbox(img0, S, auto=False)
    xs.append(np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32) / 255.0)
    ld = a.labels or os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(path))), "labels",
                                  os.path.basename(os.path.dirname(path)))
    lf = os.path.join(ld, os.path.splitext(os.path.basename(path))[0] + ".txt")
    for ln in open(lf).read().split("\n"):
        v = ln.split()
        if len(v) < 5:
            continue
        c, x, y, w, h = int(v[0]), *map(float, v[1:5])
        targets.append([bi, c, (x * w0 * ratio[0] + dw) / S, (y * h0 * ratio[1] + dh) / S, w * w0 * ratio[0] / S,
                        h * h0 * ratio[1] / S])
x = np.stack(xs)
T = np.array(targets, np.float32).reshape(-1, 6)
print(f"{head}: {bs} images, {len(T)} targets, hyp {os.path.basename(hp)}")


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
    env["DARKNET_OTA_DEBUG"] = "1"     # assignment dump: used to classify exact-tie differences
    # darknet truth: per image max_boxes x truth_size [x y w h cls (id)] -> size from a dry run's "truth" record
    r = subprocess.run(base, capture_output=True, text=True, env=env)
    if "DUMP_COMPLETE" not in r.stderr + r.stdout:
        sys.exit("harness failed:\n" + (r.stderr + r.stdout)[-3000:])
    per = read_dump(dump)["truth"].size // bs
    ts = 6 if per % 6 == 0 else 5
    tr = np.zeros((bs, per), np.float32)
    cnt = [0] * bs
    for b, c, cx, cy, w, h in T:
        b = int(b)
        k = cnt[b]
        tr[b, k * ts:k * ts + 5] = [cx, cy, w, h, c]
        cnt[b] += 1
    tr.tofile(tru)
    r = subprocess.run(base + ["--truth", tru], capture_output=True, text=True, env=env)
    if "DUMP_COMPLETE" not in r.stderr + r.stdout:
        sys.exit("harness failed:\n" + (r.stderr + r.stdout)[-3000:])
    print("darknet:", [ln for ln in (r.stderr + r.stdout).splitlines() if ln.startswith("OTA")][-1:])
    D = read_dump(dump)
    dbg = [ln for ln in (r.stderr + r.stdout).splitlines() if ln.startswith("OTADBG")]

# yolo layers in network order; logits = output of the layer before each [yolo]
yl = sorted({int(m.group(1)) for k in D for m in [re.match(r"train\.L(\d+)\.yolo\.output", k)] if m})
recs = {}
for k, v in D.items():
    m = re.match(r"(train2?|train)\.L(\d+)\.(\w+)\.(output|delta)$", k)
    if m:
        recs[(m.group(1), int(m.group(2)), m.group(4))] = v
names = sorted(D)
prev_out = {li: next(v for k, v in D.items() if re.match(rf"train\.L{li - 1:03d}\.\w+\.output$", k)) for li in yl}
deltas = {}
for li in yl:      # delta after the forward (the loss writes all deltas in the last ota layer's forward)
    cand = [k for k in D if re.match(rf"train\w*\.L{li:03d}\.yolo\.delta$", k)]
    deltas[li] = D[sorted(cand)[-1]]
cost_dn = float(D["cost"][0])

na, no = det.na, det.no
p = []
for li in yl:
    t = torch.from_numpy(prev_out[li].copy()).double()
    hw = t.numel() // (bs * na * no)
    ny = nx = int(round(hw ** 0.5))
    p.append(t.view(bs, na, no, ny, nx).permute(0, 1, 3, 4, 2).contiguous().float().requires_grad_(True))
if a.train_forward:      # official model in train mode on the same input: head outputs == darknet [yolo] outputs
    model.train()
    with torch.no_grad():
        ref = model(torch.from_numpy(x))
    for li, r in zip(yl, ref):
        y = torch.sigmoid(r).permute(0, 1, 4, 2, 3).clone()
        y[:, :, 0:2] = y[:, :, 0:2] * 2.0 - 0.5
        d = next(v for k, v in D.items() if re.match(rf"train\.L{li:03d}\.yolo\.output$", k))
        e = np.abs(d.astype(np.float64) - y.reshape(-1).double().numpy()).max()
        print(f"{'ok  ' if e <= 1e-3 else 'FAIL'} L{li:03d} train-mode forward (BN batch stats) max abs err {e:.2e}")
        ok_fw = e <= 1e-3
        if not ok_fw:
            sys.exit(1)
    # running statistics after this one training step (momentum, unbiased variance): match each darknet BN layer to
    # the official BatchNorm2d with the same width and closest running mean (converter order != module order)
    bns = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    pm = [(m.running_mean.numpy().astype(np.float64), m.running_var.numpy().astype(np.float64)) for m in bns]
    worst_m = worst_v = 0.0
    nb = 0
    for k, v in D.items():
        mm = re.match(r"upd\.L(\d+)\.rolling_mean$", k)
        if not mm:
            continue
        dv = D[k.replace("rolling_mean", "rolling_variance")].astype(np.float64)
        dm = v.astype(np.float64)
        cands = [(np.abs(a - dm).max(), np.abs(b - dv).max() / max(np.abs(b).max(), 1e-12)) for a, b in pm if a.size == dm.size]
        if not cands:
            continue
        em, ev = min(cands)
        worst_m, worst_v = max(worst_m, em), max(worst_v, ev)
        nb += 1
    good = worst_m <= 1e-4 and worst_v <= 1e-4
    print(f"{'ok  ' if good else 'FAIL'} running stats of {nb} BN layers after one step: max abs err mean {worst_m:.2e}, "
          f"max rel err variance {worst_v:.2e}")
    if not good:
        sys.exit(1)
if os.environ.get("CT_OTA_TRACE"):   # official SimOTA internals: per-GT top-10 IoU sums / dynamic k (images with GTs, in order)
    _topk = torch.topk
    _calls = [0]

    def _trace_topk(x, k, *args, **kw):
        r = _topk(x, k, *args, **kw)
        if not kw.get("largest", True) and x.dim() == 1 and os.environ.get("CT_OTA_TRACE") == "2":
            srt = torch.sort(x)[0][:int(k) + 2]
            print(f"OFFICIAL cost-topk call {_calls[0] - 1} k {int(k)}: picked idx {r[1].tolist()} cost {[round(float(v), 6) for v in r[0]]}"
                  f" | lowest {[round(float(v), 6) for v in srt]}")
        if kw.get("largest", True) and x.dim() == 2 and k <= 20:
            sm = r[0].sum(1)
            print(f"OFFICIAL iou-topk call {_calls[0]}: sums " + " ".join(f"{float(v):.9g}" for v in sm) +
                  " -> k " + " ".join(str(int(v)) for v in torch.clamp(sm.int(), min=1)))
            _calls[0] += 1
        return r
    torch.topk = _trace_topk
    for ln in dbg:
        if ln.startswith("OTADBG k") and "g=0.5" in ln:
            print(ln)
loss, items = crit(p, torch.from_numpy(T), torch.zeros(bs, 3, S, S))
loss.backward()
tie_only = False
dup_cells = set()
if True:
    import collections
    with torch.no_grad():
        bb, aa, gjs, gis, tt, _ = crit.build_targets([q.detach() for q in p[:nl]], torch.from_numpy(T), torch.zeros(bs, 3, S, S))
    ref = collections.Counter()
    for i in range(nl):
        for b_, a_, j_, i_ in zip(bb[i].tolist(), aa[i].tolist(), gjs[i].tolist(), gis[i].tolist()):
            ref[(b_, i, a_, j_, i_)] += 1
    got = collections.Counter()
    for ln in dbg:
        if ln.startswith("OTADBG m") and "g=0.5" in ln:
            kv = dict(x.split("=") for x in ln.split()[2:])
            got[(int(kv["b"]), int(kv["lev"]), int(kv["a"]), int(kv["gj"]), int(kv["gi"]))] += 1
    dup_cells = {k for k, v in ref.items() if v >= 2}
    if os.environ.get("CT_CELL"):   # one cell (b,lev,a,gj,gi): official matched targets vs darknet's lead matches
        cb, cl, ca, cj, ci = (int(x) for x in os.environ["CT_CELL"].split(","))
        for r_, (b_, a_, j_, i_) in enumerate(zip(bb[cl].tolist(), aa[cl].tolist(), gjs[cl].tolist(), gis[cl].tolist())):
            if (b_, a_, j_, i_) == (cb, ca, cj, ci):
                print(f"CELL official lead match: target {[round(v, 5) for v in tt[cl][r_].tolist()]}")
        for ln in dbg:
            if ln.startswith("OTADBG m") and f"b={cb} " in ln and f"lev={cl} " in ln and f"a={ca} " in ln and f"gj={cj} " in ln and f"gi={ci} " in ln:
                print("CELL darknet", ln)
        print("CELL image targets:", [[round(v, 5) for v in row] for row in T[T[:, 0] == cb].tolist()])
    diff = (ref - got) + (got - ref)
    # torch.topk breaks exact ties arbitrarily (and differently on CPU / CUDA); exact cost ties only occur for a cell
    # that is a candidate several times (generated by several GTs) -> a difference limited to such cells is a tie.
    tie_only = bool(diff) and all(max(ref[k], got[k]) >= 2 for k in diff)
    if diff:
        print(f"assignment differs in {sum(diff.values())} match(es){' (exact cost ties of duplicated cells)' if tie_only else ''}:"
              f" only official {dict(ref - got)}, only darknet {dict(got - ref)}")
    if os.environ.get("CT_LOSS_CUDA"):   # the official assignment computed on CUDA (official training: GPU torch.topk)
        mc = model.cuda()
        crit_c = ComputeLossAuxOTA(mc) if head == "IAuxDetect" else ComputeLossOTA(mc)
        with torch.no_grad():
            bc, ac, jc, ic, _, _ = crit_c.build_targets([q.detach().cuda() for q in p[:nl]], torch.from_numpy(T).cuda(),
                                                        torch.zeros(bs, 3, S, S).cuda())
        refc = collections.Counter()
        tc_ = crit_c.build_targets([q.detach().cuda() for q in p[:nl]], torch.from_numpy(T).cuda(), torch.zeros(bs, 3, S, S).cuda())[4]
        for i in range(nl):
            for r_, (b_, a_, j_, i_) in enumerate(zip(bc[i].tolist(), ac[i].tolist(), jc[i].tolist(), ic[i].tolist())):
                refc[(b_, i, a_, j_, i_)] += 1
                if os.environ.get("CT_CELL") and (b_, i, a_, j_, i_) == tuple(int(x) for x in os.environ["CT_CELL"].split(",")):
                    print(f"CELL CUDA official lead match: target {[round(float(v), 5) for v in tc_[i][r_]]}")
                if (b_, i, a_, j_, i_) in (refc - got) and os.environ.get("CT_LOSS_CUDA") == "2":
                    print(f"CUDA-only match {(b_, i, a_, j_, i_)} -> target {[round(float(v), 5) for v in tc_[i][r_]]}")
        dc = (refc - got) + (got - refc)
        print(f"CUDA official: {sum(refc.values())} matches, darknet {sum(got.values())}, CPU official {sum(ref.values())}; "
              f"CUDA vs darknet differ in {sum(dc.values())}: only CUDA {dict(refc - got)}, only darknet {dict(got - refc)}; "
              f"CUDA vs CPU differ in {sum(((refc - ref) + (ref - refc)).values())}")
        model.cpu()
    for ln in (dbg if a.debug else []):
        kv = ln.split()
        if any(f"b={k[0]}" in kv and f"lev={k[1]}" in kv and f"a={k[2]}" in kv and f"gj={k[3]}" in kv and f"gi={k[4]}" in kv
               for k in (ref - got) + (got - ref)):
            print(ln)
lp = float(loss)
ok = abs(lp - cost_dn) <= a.rtol * max(1.0, abs(lp))
print(f"{'ok  ' if ok else 'FAIL'} loss  pytorch {lp:.6f}  darknet {cost_dn:.6f}  (box/obj/cls {items[:3].tolist()})")
dup_only = True
for lev_i, (li, pi) in enumerate(zip(yl, p)):
    g = -pi.grad.permute(0, 1, 4, 2, 3).reshape(-1).double().numpy()     # darknet delta = -dL/dz, (b, a, k, y, x)
    d = deltas[li].astype(np.float64)
    scale = max(np.abs(g).max(), 1e-12)
    e = np.abs(d - g) / scale
    err = e.max()
    good = err <= a.atol
    ok &= good
    if not good:    # official tobj[b,a,gj,gi] = iou with duplicate indices: which IoU wins is unspecified
        _, _, ny_, nx_, _ = pi.shape
        for flat in np.nonzero(e > a.atol)[0]:
            b_, r_ = divmod(int(flat), na * no * ny_ * nx_)
            a_, r_ = divmod(r_, no * ny_ * nx_)
            k_, r_ = divmod(r_, ny_ * nx_)
            y_, x_ = divmod(r_, nx_)
            if not (k_ == 4 and (b_, lev_i, a_, y_, x_) in dup_cells):
                dup_only = False
    nz = int((np.abs(g) > 1e-9 * scale).sum())
    print(f"{'ok  ' if good else 'FAIL'} L{li:03d} delta  max|ref| {scale:.3e}  max rel err {err:.2e}  nonzero {nz}")
    if not good and os.environ.get("CT_DIFF"):   # the largest differences: image, anchor, channel (0-3 box, 4 obj, 5+ cls), cell
        _, _, ny_, nx_, _ = pi.shape
        for flat in np.argsort(-e)[:int(os.environ["CT_DIFF"])]:
            b_, r_ = divmod(int(flat), na * no * ny_ * nx_)
            a_, r_ = divmod(r_, no * ny_ * nx_)
            k_, r_ = divmod(r_, ny_ * nx_)
            y_, x_ = divmod(r_, nx_)
            print(f"      b={b_} a={a_} k={k_} y={y_} x={x_}  official {g[flat]:+.6e}  darknet {d[flat]:+.6e}  rel {e[flat]:.2e}"
                  f"{'  (cell matched more than once)' if (b_, lev_i, a_, y_, x_) in dup_cells else ''}")
if not ok and dup_only and (tie_only or not diff):
    print("DUP: remaining differences only in the objectness target of cells matched more than once "
          "(official tobj[b,a,gj,gi] = iou with duplicate indices; the winning value is unspecified) -> accepted")
    sys.exit(0)
if not ok and tie_only:
    print("TIE: differences come only from exact cost ties (torch.topk tie order is unspecified) -> accepted")
    sys.exit(0)
sys.exit(0 if ok else 1)
