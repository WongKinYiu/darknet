#!/usr/bin/env python3
"""Convert an official YOLOv9 model (github.com/WongKinYiu/yolov9) to a darknet cfg + weights.

    yolov9_pt2darknet.py <yolov9 repo> <model.pt | models/detect/*.yaml> <out.cfg> <out.weights> [--size 640] [--form train|deploy]

A yaml gives the official random initialisation (models.yolo.Model, initialize_weights + bias_init) as weights.
Modules: Silence, Conv, RepConvN, RepNBottleneck, RepNCSP, RepNCSPELAN4, ADown, AConv, SPPELAN, SP, CBLinear, CBFuse,
Concat, nn.Upsample, DDetect, DualDDetect. Darknet mapping:
  Silence (layer 0)      [silence]: a copy of the network input (the PGI branch of yolov9-c starts at the image)
  Conv(k, s, g)          [convolutional] batch_normalize=1 activation=swish ([net] bn_eps / bn_momentum = PyTorch eps / momentum)
  RepConvN  train        3x3 conv+BN || 1x1 conv+BN -> [shortcut] activation=swish;  deploy: one 3x3 conv with bias
  RepNCSPELAN4           cv1 -> [route groups=2 group_id=1] -> RepNCSP+Conv -> RepNCSP+Conv -> [route cv1, b1, b2] -> cv4
  ADown                  [local_avgpool size=2 stride=1 padding=0] -> halves: conv 3x3 s2 | [maxpool 3/2 padding=2] conv 1x1 -> concat
  SPPELAN                cv1 -> 3 chained [maxpool size=5 stride=1] -> concat -> cv5
  CBLinear               one 1x1 conv (bias, linear) per output split (the map file records the PyTorch channel slice)
  CBFuse                 [upsample stride=k] per source (nearest, integer factor at the conversion size) -> [shortcut] sum
  DDetect level          box: Conv3, Conv3(g=4), 1x1(4 x 16, g=4) | cls: Conv3, Conv3, 1x1(nc) -> [route] -> [yolo_af]
  DualDDetect            the auxiliary set (cv2 / cv3 on the first inputs) as [yolo_af aux=1], the main set (cv4 / cv5)
--form deploy drops the auxiliary set and every layer that only feeds it (yolov9-c -> the yolov9-c-converted graph) and
fuses RepConvN. The <cfg>.map.json lists, per darknet layer, the PyTorch tensors (with "out_slice" for CBLinear parts).
"""
import argparse
import json
import os
import struct
import sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("repo"); ap.add_argument("pt"); ap.add_argument("cfg"); ap.add_argument("weights")
ap.add_argument("--size", type=int, default=640)
ap.add_argument("--form", choices=("train", "deploy"), default="train")
ap.add_argument("--nc", type=int, default=80, help="classes for a yaml")
ap.add_argument("--seed", type=int, default=0, help="torch seed for a yaml")
a = ap.parse_args()
sys.path.insert(0, os.path.abspath(a.repo))
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from models.common import (ADown, AConv, CBFuse, CBLinear, Concat, Conv, RepConvN, RepNBottleneck, RepNCSP,  # noqa: E402
                           RepNCSPELAN4, Silence, SP, SPPELAN)
from models.yolo import DDetect, DualDDetect, Model  # noqa: E402

if a.pt.endswith((".yaml", ".yml")):
    torch.manual_seed(a.seed)      # official random initialisation (yolov9_compare_train.py builds the same model)
    model = Model(os.path.abspath(a.pt), ch=3, nc=a.nc)
else:
    ck = torch.load(a.pt, map_location="cpu", weights_only=False)
    model = ck.get("ema") or ck["model"]
model = model.float().eval()
HEAD = type(model.model[-1]).__name__
_bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
BN_EPS = _bns[0].eps if _bns else 1e-3
BN_MOM = _bns[0].momentum if _bns else 0.03
NAME = {id(m): n for n, m in model.named_modules()}

# output shape of every module at the conversion size (CBFuse upsampling factors)
SHAPE = {}
def _shapes(out):
    if isinstance(out, torch.Tensor):
        return out.shape
    if isinstance(out, (list, tuple)):
        return [_shapes(t) for t in out]
    return None


hooks = [m.register_forward_hook(lambda mod, inp, out, i=i: SHAPE.__setitem__(i, _shapes(out)))
         for i, m in enumerate(model.model)]
with torch.no_grad():
    model(torch.zeros(1, 3, a.size, a.size))
for h in hooks:
    h.remove()

# deploy form of a DualDDetect model: keep only the layers the main set needs
det = model.model[-1]
needed = set(range(len(model.model)))
if a.form == "deploy" and isinstance(det, DualDDetect):
    nl = det.nl
    needed = set()
    stack = list(det.f[nl:])
    while stack:
        j = stack.pop()
        if j in needed or j < 0:
            continue
        needed.add(j)
        m = model.model[j]
        f = m.f if isinstance(m.f, list) else [m.f]
        stack.extend(j + x if x < 0 else x for x in f)

PMAP, sections, wbuf, out_of = [], [], [], {}


def emit(name, **opts):
    sections.append((name, opts))
    return len(sections) - 1


def np_(t):
    return t.detach().numpy().reshape(-1)


def emit_conv_bn(conv, bn, act):
    k, s = conv.kernel_size[0], conv.stride[0]
    assert conv.kernel_size[0] == conv.kernel_size[1] and conv.padding[0] == k // 2 and conv.dilation[0] == 1
    idx = emit("convolutional", batch_normalize=1, filters=conv.out_channels, size=k, stride=s, pad=1, groups=conv.groups,
               activation=act)
    wbuf.extend([np_(bn.bias), np_(bn.weight), np_(bn.running_mean), np_(bn.running_var), np_(conv.weight)])
    b = NAME[id(bn)]
    PMAP.append(dict(layer=idx, weights=NAME[id(conv)] + ".weight", biases=b + ".bias", scales=b + ".weight",
                     rolling_mean=b + ".running_mean", rolling_variance=b + ".running_var"))
    return idx


def emit_conv_bias(conv, act, w=None, b=None, out_slice=None):
    weight = conv.weight if w is None else w
    bias = conv.bias if b is None else b
    k = conv.kernel_size[0]
    idx = emit("convolutional", batch_normalize=0, filters=weight.shape[0], size=k, stride=conv.stride[0], pad=1,
               groups=conv.groups, activation=act)
    wbuf.extend([np_(bias), np_(weight)])
    e = dict(layer=idx, weights=NAME[id(conv)] + ".weight", biases=NAME[id(conv)] + ".bias")
    if out_slice is not None:
        e["out_slice"] = list(out_slice)
    PMAP.append(e)
    return idx


def act_of(m):
    act = m.act
    if isinstance(act, nn.SiLU):
        return "swish"
    if isinstance(act, nn.Identity):
        return "linear"
    raise ValueError(f"activation {act}")


def emit_Conv(m):
    if not hasattr(m, "bn"):          # fused Conv (forward_fuse): conv with bias
        return emit_conv_bias(m.conv, act_of(m))
    return emit_conv_bn(m.conv, m.bn, act_of(m))


def emit_RepConvN(m):
    if a.form == "deploy" or not hasattr(m, "conv1"):
        if hasattr(m, "conv1"):
            k, b = m.get_equivalent_kernel_bias()
            fused = nn.Conv2d(m.c1, m.c2, 3, m.conv1.conv.stride, 1, groups=m.g, bias=True)
            fused.weight.data, fused.bias.data = k, b
            NAME[id(fused)] = NAME[id(m)] + ".conv"
            return emit_conv_bias(fused, act_of(m))
        return emit_conv_bias(m.conv, act_of(m))
    assert m.bn is None, "RepConvN with identity branch"
    x_in = len(sections) - 1
    b3 = emit_conv_bn(m.conv1.conv, m.conv1.bn, "linear")
    emit("route", layers=str(x_in))
    emit_conv_bn(m.conv2.conv, m.conv2.bn, "linear")
    return emit("shortcut", **{"from": str(b3), "activation": act_of(m)})


def emit_RepNBottleneck(m):
    x_in = len(sections) - 1
    emit_RepConvN(m.cv1)
    y = emit_Conv(m.cv2)
    if m.add:
        y = emit("shortcut", **{"from": str(x_in), "activation": "linear"})
    return y


def emit_RepNCSP(m):
    x_in = len(sections) - 1
    emit_Conv(m.cv1)
    y = len(sections) - 1
    for bm in m.m:
        y = emit_RepNBottleneck(bm)
    emit("route", layers=str(x_in))
    b2 = emit_Conv(m.cv2)
    emit("route", layers=f"{y},{b2}")
    return emit_Conv(m.cv3)


def emit_RepNCSPELAN4(m):
    c1 = emit_Conv(m.cv1)
    emit("route", layers=str(c1), groups=2, group_id=1)
    emit_RepNCSP(m.cv2[0]); y2 = emit_Conv(m.cv2[1])
    emit_RepNCSP(m.cv3[0]); y3 = emit_Conv(m.cv3[1])
    emit("route", layers=f"{c1},{y2},{y3}")
    return emit_Conv(m.cv4)


def emit_ADown(m):
    p = emit("local_avgpool", size=2, stride=1, padding=0)
    emit("route", layers=str(p), groups=2, group_id=0)
    x1 = emit_Conv(m.cv1)
    emit("route", layers=str(p), groups=2, group_id=1)
    emit("maxpool", size=3, stride=2, padding=2)
    x2 = emit_Conv(m.cv2)
    return emit("route", layers=f"{x1},{x2}")


def emit_SPPELAN(m):
    c1 = emit_Conv(m.cv1)
    pools = []
    for sp in (m.cv2, m.cv3, m.cv4):
        assert sp.m.padding == sp.m.kernel_size // 2 and sp.m.stride == 1
        pools.append(emit("maxpool", size=sp.m.kernel_size, stride=1))
    emit("route", layers=",".join(str(x) for x in [c1] + pools))
    return emit_Conv(m.cv5)


def src_of(i, x):
    j = i + x if x < 0 else x
    return j, out_of[j]


for i, m in enumerate(model.model):
    if isinstance(m, (DDetect, DualDDetect)):
        break
    if i not in needed:
        continue
    f = m.f if isinstance(m.f, list) else [m.f]
    if isinstance(m, Silence):
        assert i == 0
        out_of[i] = emit("silence")
        continue
    if not isinstance(m, (Concat, CBFuse)):
        assert len(f) == 1
        j, s = src_of(i, f[0]) if not (i == 0) else (None, None)
        if s is not None and s != len(sections) - 1:
            emit("route", layers=str(s))
    if isinstance(m, Conv):
        out_of[i] = emit_Conv(m)
    elif isinstance(m, RepConvN):
        out_of[i] = emit_RepConvN(m)
    elif isinstance(m, RepNCSPELAN4):
        out_of[i] = emit_RepNCSPELAN4(m)
    elif isinstance(m, ADown):
        out_of[i] = emit_ADown(m)
    elif isinstance(m, AConv):
        emit("local_avgpool", size=2, stride=1, padding=0)
        out_of[i] = emit_Conv(m.cv1)
    elif isinstance(m, SPPELAN):
        out_of[i] = emit_SPPELAN(m)
    elif isinstance(m, SP):
        out_of[i] = emit("maxpool", size=m.m.kernel_size, stride=m.m.stride)
    elif isinstance(m, nn.Upsample):
        assert m.mode == "nearest" and int(m.scale_factor) == 2
        out_of[i] = emit("upsample", stride=2)
    elif isinstance(m, Concat):
        out_of[i] = emit("route", layers=",".join(str(src_of(i, x)[1]) for x in f))
    elif isinstance(m, CBLinear):
        x_in = len(sections) - 1
        parts, o = [], 0
        for k_, c2 in enumerate(m.c2s):
            if k_:
                emit("route", layers=str(x_in))
            w = m.conv.weight[o:o + c2]
            b = m.conv.bias[o:o + c2]
            parts.append(emit_conv_bias(m.conv, "linear", w=w, b=b, out_slice=(o, o + c2)))
            o += c2
        out_of[i] = parts            # one darknet layer per split
    elif isinstance(m, CBFuse):
        tgt_j, tgt = src_of(i, f[-1])
        th = SHAPE[tgt_j][2]
        ups = []
        for k_, x in enumerate(f[:-1]):
            j, parts = src_of(i, x)
            part = parts[m.idx[k_]]
            sh = SHAPE[j][m.idx[k_]][2]
            assert th % sh == 0, (th, sh)
            emit("route", layers=str(part))
            ups.append(emit("upsample", stride=th // sh) if th != sh else part)
            if th == sh:
                sections.pop()           # identity: no route needed, use the part directly
        emit("route", layers=str(tgt))
        out_of[i] = emit("shortcut", **{"from": ",".join(str(u) for u in ups), "activation": "linear"})
    else:
        raise ValueError(f"unsupported module {type(m).__name__} at {i}")

nl = det.nl
sets = []    # (aux, inputs, box branches, cls branches)
if isinstance(det, DualDDetect):
    sets.append((0, det.f[nl:], det.cv4, det.cv5))
    if a.form == "train":
        sets.append((1, det.f[:nl], det.cv2, det.cv3))
else:
    sets.append((0, det.f, det.cv2, det.cv3))
yolo_opts = dict(classes=det.nc, reg_max=det.reg_max, max=1000)
if a.form == "train":
    yolo_opts.update(loss="tal", tal_topk=10, tal_alpha=0.5, tal_beta=6.0, tal_box=7.5, tal_cls=0.5, tal_dfl=1.5,
                     tal_aux_weight=0.25)
for aux, inputs, cvb, cvc in sets:
    for li in range(nl):
        x = out_of[inputs[li]]
        emit("route", layers=str(x))
        emit_Conv(cvb[li][0]); emit_Conv(cvb[li][1])
        bb = emit_conv_bias(cvb[li][2], "linear")
        emit("route", layers=str(x))
        emit_Conv(cvc[li][0]); emit_Conv(cvc[li][1])
        cc = emit_conv_bias(cvc[li][2], "linear")
        emit("route", layers=f"{bb},{cc}")
        emit("yolo_af", **dict(yolo_opts, **({"aux": 1} if aux else {})))

with open(a.cfg, "w") as fo:
    fo.write(f"# converted from {os.path.basename(a.pt)} ({HEAD}, {a.form} form) by tools_upgrade/yolov9_pt2darknet.py\n")
    fo.write(f"[net]\nbatch=1\nsubdivisions=1\nwidth={a.size}\nheight={a.size}\nchannels=3\nletter_box=1\n"
             "momentum=0.937\ndecay=0.0005\nlearning_rate=0.01\nburn_in=1000\nmax_batches=500500\npolicy=steps\n"
             f"steps=400000,450000\nscales=.1,.1\nbn_eps={BN_EPS:g}\nbn_momentum={BN_MOM:g}\n\n")
    for name, opts in sections:
        fo.write(f"[{name}]\n" + "".join(f"{k}={v}\n" for k, v in opts.items()) + "\n")
with open(a.weights, "wb") as fo:
    fo.write(struct.pack("<iii", 0, 2, 5))
    fo.write(struct.pack("<Q", 0))
    for arr in wbuf:
        fo.write(np.ascontiguousarray(arr, dtype=np.float32).reshape(-1).tobytes())
with open(a.cfg + ".map.json", "w") as fo:
    json.dump(PMAP, fo, indent=0)
with open(a.cfg + ".modules.json", "w") as fo:      # PyTorch module index -> darknet layer (CBLinear: one per split)
    json.dump({str(k): v for k, v in out_of.items()}, fo)
print(f"{a.pt}: {len(sections)} darknet layers, {sum(x.size for x in wbuf)} weights ({HEAD}, {a.form}) -> {a.cfg}")
