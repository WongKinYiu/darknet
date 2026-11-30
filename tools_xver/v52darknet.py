#!/usr/bin/env python3
"""Convert a YOLOv5-style anchor-based model (ultralytics/yolov5 v7.0 incl. P6, ultralytics/yolov3 v9.6.0,
WongKinYiu/ScaledYOLOv4 yolov4-large P5 / P6 / P7) to a darknet cfg + weights.

    v52darknet.py <repo> <model.pt> <out.cfg> <out.weights> [--size 640]

Head: Detect level (1x1 conv, na x (5 + nc)) -> [convolutional activation=logistic] -> [yolo new_coords=1
scale_x_y=2.0] (xy = 2 sigma - 0.5 + grid, wh = (2 sigma)^2 x anchor: the YOLOv5 decode). Anchors in pixels.
ScaledYOLOv4 CSP blocks (BN + Mish after the concat): the BN slice of a plain-conv branch is folded into that conv,
the slice of an already activated branch becomes a 1x1 depthwise conv (per-channel affine) with the activation.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xv_emit import Emitter, act_name, f64  # noqa: E402
from xv_paths import REF  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("repo"); ap.add_argument("pt"); ap.add_argument("cfg"); ap.add_argument("weights")
ap.add_argument("--size", type=int, default=640)
a = ap.parse_args()
sys.path.insert(0, os.path.abspath(a.repo))
sys.path.append(f"{REF}/ultralytics")   # yolov5 v7.0 imports the ultralytics package
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "shims"))   # mish_cuda (ScaledYOLOv4)
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

ck = torch.load(a.pt, map_location="cpu", weights_only=False)
model = ((ck.get("ema") or ck["model"]) if isinstance(ck, dict) else ck).float().eval()
NAME = {id(m): n for n, m in model.named_modules()}
E = Emitter()
cn = lambda m: type(m).__name__  # noqa: E731


def act_of(m):
    act = getattr(m, "act", None)
    if isinstance(act, bool):
        act = nn.SiLU() if act else None
    if cn(act) == "Mish" or (act is not None and "mish" in cn(act).lower()):
        return "mish"
    return act_name(act)


def emit_Conv(m):
    return E.conv_bn(m.conv, getattr(m, "bn", None), act_of(m), NAME[id(m)])


def bn_slice(bn, s, e):
    g = f64(bn.weight)[s:e]
    sc = g / np.sqrt(f64(bn.running_var)[s:e] + bn.eps)
    return sc, f64(bn.bias)[s:e] - f64(bn.running_mean)[s:e] * sc


def emit_plain_bn(conv, sc, sh, act):
    """plain nn.Conv2d followed by a BN slice and act"""
    w = f64(conv.weight) * sc[:, None, None, None]
    b = (f64(conv.bias) if conv.bias is not None else 0) * sc + sh
    return E.conv(w, b, conv.stride, conv.padding, conv.groups, conv.dilation, act, NAME[id(conv)])


def emit_affine(sc, sh, act, src=None):
    """per-channel y = act(sc x + sh) on layer src: 1x1 depthwise conv"""
    if src is not None:
        E.at(src)
    c = sc.shape[0]
    return E.conv(sc.reshape(c, 1, 1, 1), sh, 1, 0, c, 1, act)


def cat_bn_act(m, parts):
    """act(bn(cat(parts))): parts = [("conv", nn.Conv2d, src) | ("layer", darknet idx, channels)]"""
    act = act_of(m)
    outs, o = [], 0
    for kind, x, y in parts:
        if kind == "conv":
            c = x.out_channels
            sc, sh = bn_slice(m.bn, o, o + c)
            E.at(y)
            outs.append(emit_plain_bn(x, sc, sh, act))
        else:
            c = y
            sc, sh = bn_slice(m.bn, o, o + c)
            outs.append(emit_affine(sc, sh, act, x))
        o += c
    assert o == m.bn.num_features
    return E.route(*outs)


def emit_seq(mods):
    y = E.last
    for sm in mods:
        y = emit_any(sm)
    return y


def emit_Bottleneck(m):
    x = E.last
    emit_any(m.cv1)
    y = emit_any(m.cv2)
    if getattr(m, "add", False):
        y = E.emit("shortcut", **{"from": str(x), "activation": "linear"})
    return y


def emit_C3(m):
    x = E.last
    emit_any(m.cv1)
    y = emit_seq(m.m)
    E.at(x)
    b2 = emit_any(m.cv2)
    E.route(y, b2)
    return emit_any(m.cv3)


def emit_BottleneckCSP(m):
    """y1 = cv3(m(cv1(x))), y2 = cv2(x); cv4(act(bn(cat(y1, y2)))); cv2 / cv3 plain convs"""
    x = E.last
    emit_any(m.cv1)
    t = emit_seq(m.m)
    E.route(cat_bn_act(m, [("conv", m.cv3, t), ("conv", m.cv2, x)]))
    return emit_any(m.cv4)


def emit_BottleneckCSP2(m):
    """x1 = cv1(x); cv3(act(bn(cat(m(x1), cv2(x1))))); cv2 plain"""
    x1 = emit_any(m.cv1)
    t = emit_seq(m.m)
    cat_bn_act(m, [("layer", t, m.m[-1].cv2.conv.out_channels if len(m.m) else m.cv1.conv.out_channels),
                   ("conv", m.cv2, x1)])
    return emit_any(m.cv3)


def emit_SPPCSP(m):
    x = E.last
    emit_any(m.cv1); emit_any(m.cv3)
    x1 = emit_any(m.cv4)
    pools = []
    for mp in m.m:
        E.at(x1)
        pools.append(E.emit("maxpool", size=mp.kernel_size, stride=1, padding=2 * mp.padding))
    E.route(x1, *pools)
    emit_any(m.cv5)
    y1 = emit_any(m.cv6)
    cat_bn_act(m, [("layer", y1, m.cv6.conv.out_channels), ("conv", m.cv2, x)])
    return emit_any(m.cv7)


def emit_SPPF(m):
    c1 = emit_any(m.cv1)
    k = m.m.kernel_size
    pools = [E.emit("maxpool", size=k, stride=1, padding=2 * (k // 2)) for _ in range(3)]
    E.route(c1, *pools)
    return emit_any(m.cv2)


def emit_SPP(m):
    c1 = emit_any(m.cv1)
    pools = []
    for mp in m.m:
        E.at(c1)
        pools.append(E.emit("maxpool", size=mp.kernel_size, stride=1, padding=2 * mp.padding))
    E.route(c1, *pools)
    return emit_any(m.cv2)


def emit_Focus(m):
    """space-to-depth (x[::2, ::2], x[1::2, ::2], x[::2, 1::2], x[1::2, 1::2]) then conv"""
    raise ValueError("Focus: not used by the released v7.0 / v9.6.0 weights")


BLOCKS = {"Conv": emit_Conv, "DWConv": emit_Conv, "Bottleneck": emit_Bottleneck, "C3": emit_C3,
          "BottleneckCSP": emit_BottleneckCSP, "BottleneckCSP2": emit_BottleneckCSP2, "SPPCSP": emit_SPPCSP,
          "SPPF": emit_SPPF, "SPP": emit_SPP, "Focus": emit_Focus, "Sequential": emit_seq}


def emit_any(m):
    f = BLOCKS.get(cn(m))
    if f is None:
        raise ValueError(f"unsupported module {cn(m)} ({NAME.get(id(m))})")
    return f(m)


out_of = {}
det = None
pending_zero_pad = None
for i, m in enumerate(model.model):
    f = m.f if isinstance(m.f, list) else [m.f]
    if cn(m) == "Detect":
        det = m
        break
    src = [out_of[i + x if x < 0 else x] for x in f] if i else [None]
    if cn(m) == "Concat":
        out_of[i] = E.route(*src)
    else:
        if src[0] is not None:
            E.at(src[0])
        if cn(m) == "Upsample":
            assert m.mode == "nearest" and float(m.scale_factor) == 2.0
            out_of[i] = E.emit("upsample", stride=2)
        elif cn(m) == "ZeroPad2d":
            assert tuple(m.padding) == (0, 1, 0, 1), m.padding
            pending_zero_pad = i
            out_of[i] = E.last      # folded into the next maxpool (zero_pad=1)
        elif cn(m) == "MaxPool2d":
            k, s, p = m.kernel_size, m.stride, m.padding
            if pending_zero_pad == i - 1:      # ZeroPad2d((0, 1, 0, 1)) + MaxPool2d(2, 1, 0): right / bottom zero pad
                assert k == 2 and s == 1 and p == 0
                out_of[i] = E.emit("maxpool", size=2, stride=1, padding=1, xv_zero_pad=1)
            else:
                out_of[i] = E.emit("maxpool", size=k, stride=s, padding=2 * p)
        else:
            out_of[i] = emit_any(m)
    E.tap(out_of[i], f"model.{i}", cn(m))

assert det is not None
na, nc, nl = det.na, det.nc, det.nl
stride = det.stride.double().numpy()
ag = getattr(det, "anchor_grid", None)
if ag is not None and isinstance(ag, torch.Tensor) and ag.numel() == nl * na * 2:
    anchors = ag.double().reshape(nl, na, 2).numpy()          # pixels (ScaledYOLOv4 buffer)
else:
    anchors = (det.anchors.double() * det.stride.double().view(-1, 1, 1)).numpy()   # grid units x stride
anc = ", ".join(f"{w:g},{h:g}" for lv in anchors for w, h in lv)
for li, j in enumerate(det.f):
    E.at(out_of[j])
    c = det.m[li]
    y = E.conv(f64(c.weight), f64(c.bias), c.stride, c.padding, c.groups, c.dilation, "logistic", NAME[id(c)])
    E.tap(y, f"head.{li}", f"level {li}: sigmoid(na x (5 + nc)), stride {stride[li]:g}")
    E.emit("yolo", mask=",".join(str(li * na + k) for k in range(na)), anchors=anc, classes=nc, num=nl * na,
           new_coords=1, scale_x_y=2.0, jitter=0, ignore_thresh=0.7, truth_thresh=1, random=0)

# YOLOv5 / v7 val.py: rect letterbox, int() + INTER_AREA first resize, float pads, one gain (the darknet default)
net = dict(batch=1, subdivisions=1, width=a.size, height=a.size, channels=3)
hdr = (f"converted from {os.path.basename(a.pt)} (Detect, anchor-based, nc {nc}, {nl} levels x {na} anchors) by tools_xver/v52darknet.py\n"
       f"eval (yolov5 val.py --iou 0.65): -nms 0.65 -greedy_nms -max_det 300 -rect 32")
nlr, nw = E.write(a.cfg, a.weights, net, hdr)
print(f"{a.pt}: {nlr} darknet layers, {nw} weights -> {a.cfg}")
