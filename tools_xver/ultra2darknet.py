#!/usr/bin/env python3
"""Convert an ultralytics-style detection model (ultralytics package and its forks: THU-MIG yolov10, yolov12,
yolov13, YOLO-Master) to a darknet cfg + weights.

    ultra2darknet.py <repo> <model.pt> <out.cfg> <out.weights> [--size 640] [--head auto|one2many|one2one] [--topk 300]

<repo> is the clone whose package pickled the checkpoint (its classes must import). The graph is model.model (each
module with .f = source indices). Modules are recognised by class name and attributes, so the forks share one code
path. Conv + BN are folded (the official val runs the fused model); RepConv / RepVGGDW are fused to one kernel.

Head: Detect / v10Detect levels -> box branch, class branch -> [route] -> [yolo_af] (reg_max 16 = DFL, 1 = plain
distances). End-to-end models (YOLOv10, YOLO26) have a one2one branch: --head one2one writes it with topk=K (NMS-free,
the paper / e2e numbers), one2many (default for YOLO26, the ultralytics val default) writes the NMS branch.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xv_emit import Emitter, act_name, f64  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("repo"); ap.add_argument("pt"); ap.add_argument("cfg"); ap.add_argument("weights")
ap.add_argument("--size", type=int, default=640)
ap.add_argument("--head", choices=("auto", "one2many", "one2one"), default="auto")
ap.add_argument("--topk", type=int, default=300)
ap.add_argument("--loader", choices=("ultra", "v5"), default="ultra",
                help="val image loader: ultralytics (ceil + INTER_LINEAR, integer pads) or YOLOv5-style repos (WongKinYiu/yolov9)")
a = ap.parse_args()
sys.path.insert(0, os.path.abspath(a.repo))
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

ck = torch.load(a.pt, map_location="cpu", weights_only=False)
model = (ck.get("ema") or ck["model"]) if isinstance(ck, dict) else ck
model = model.float().eval()
NAME = {id(m): n for n, m in model.named_modules()}
E = Emitter()
cn = lambda m: type(m).__name__  # noqa: E731


# ---------------------------------------------------------------- basic blocks
def conv_act(m):
    """ultralytics Conv / DWConv: conv (+ bn) + act"""
    act = getattr(m, "act", None)
    if isinstance(act, bool):
        act = nn.SiLU() if act else None
    return act_name(act)


def emit_Conv(m):
    return E.conv_bn(m.conv, getattr(m, "bn", None), conv_act(m), NAME[id(m)])


def emit_plain(m):
    """nn.Conv2d (with bias)"""
    return E.conv(f64(m.weight), f64(m.bias) if m.bias is not None else None, m.stride, m.padding, m.groups, m.dilation,
                  "linear", NAME[id(m)])


def rep_fuse(m):
    """ultralytics RepConv (3x3 + 1x1 (+ identity BN)): equivalent 3x3 kernel + bias"""
    k, b = m.get_equivalent_kernel_bias()
    return f64(k), f64(b)


def emit_RepConv(m):
    if hasattr(m, "conv1"):
        k, b = rep_fuse(m)
        c = m.conv1.conv
        return E.conv(k, b, c.stride, c.padding, m.g if hasattr(m, "g") else c.groups, 1, conv_act(m), NAME[id(m)])
    return E.conv_bn(m.conv, getattr(m, "bn", None), conv_act(m), NAME[id(m)])


def emit_seq(mods):
    if not isinstance(mods, (nn.Sequential, nn.ModuleList, list, tuple)):
        return emit_any(mods)       # a single module (ELAN1 cv2 / cv3 are plain Conv)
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


def emit_C2f(m):
    """C2f / C3k2 / C2fCIB / ELAN-like: cv1 -> halves -> chain of blocks on the second half -> concat -> cv2"""
    c1 = emit_any(m.cv1)
    E.emit("route", layers=str(c1), groups=2, group_id=1)
    outs = []
    for bm in m.m:
        outs.append(emit_any(bm))
    E.route(c1, *outs)
    return emit_any(m.cv2)


def emit_C3(m):
    x = E.last
    emit_any(m.cv1)
    y = emit_seq(m.m)
    E.at(x)
    b2 = emit_any(m.cv2)
    E.route(y, b2)
    return emit_any(m.cv3)


def emit_SPPF(m):
    c1 = x0 = None
    x0 = E.last
    c1 = emit_any(m.cv1)
    k = m.m.kernel_size
    pools = []
    for _ in range(getattr(m, "n", 3)):
        pools.append(E.emit("maxpool", size=k, stride=1, padding=2 * (k // 2)))
    E.route(c1, *pools)
    y = emit_any(m.cv2)
    if getattr(m, "add", False):
        y = E.emit("shortcut", **{"from": str(x0), "activation": "linear"})
    return y


def emit_SPP(m):
    c1 = emit_any(m.cv1)
    pools = []
    for mp in m.m:
        E.at(c1)
        pools.append(E.emit("maxpool", size=mp.kernel_size, stride=1, padding=2 * mp.padding))
    E.route(c1, *pools)
    return emit_any(m.cv2)


def emit_RepNCSPELAN4(m):
    c1 = emit_any(m.cv1)
    E.emit("route", layers=str(c1), groups=2, group_id=1)
    y2 = emit_seq(m.cv2)
    y3 = emit_seq(m.cv3)
    E.route(c1, y2, y3)
    return emit_any(m.cv4)


def emit_ADown(m):
    p = E.emit("local_avgpool", size=2, stride=1, padding=0)
    E.emit("route", layers=str(p), groups=2, group_id=0)
    x1 = emit_any(m.cv1)
    E.emit("route", layers=str(p), groups=2, group_id=1)
    E.emit("maxpool", size=3, stride=2, padding=2)
    x2 = emit_any(m.cv2)
    return E.route(x1, x2)


def emit_AConv(m):
    E.emit("local_avgpool", size=2, stride=1, padding=0)
    return emit_any(m.cv1)


def emit_SPPELAN(m):
    c1 = emit_any(m.cv1)
    pools = []
    for sp in (m.cv2, m.cv3, m.cv4):
        mp = sp.m if hasattr(sp, "m") else sp
        pools.append(E.emit("maxpool", size=mp.kernel_size, stride=1, padding=2 * mp.padding))
    E.route(c1, *pools)
    return emit_any(m.cv5)


# ---------------------------------------------------------------- attention blocks
def fused_wb(m):
    """ultralytics Conv (conv + optional bn): folded float64 kernel and bias"""
    c, bn = m.conv, getattr(m, "bn", None)
    w = f64(c.weight)
    b = f64(c.bias) if c.bias is not None else np.zeros(w.shape[0])
    if bn is not None:
        sc = f64(bn.weight) / np.sqrt(f64(bn.running_var) + bn.eps)
        w = w * sc[:, None, None, None]
        b = (b - f64(bn.running_mean)) * sc + f64(bn.bias)
    return w, b


def emit_rows(m, rows, src):
    """the output rows `rows` of Conv m (BN folded) as one conv on layer src"""
    w, b = fused_wb(m)
    E.at(src)
    c = m.conv
    return E.conv(w[rows], b[rows], c.stride, c.padding, c.groups, c.dilation, conv_act(m), f"{NAME[id(m)]}[rows]")


def emit_attention(heads, kd, vd, qk, q_off, q_hs, k_off, k_hs, v, v_hs, scale, area=1):
    return E.emit("attention", heads=heads, head_dim=kd, v_dim=vd, area=area, scale=f"{scale:.9g}", q=qk, q_offset=q_off,
                  q_stride=q_hs, k=qk, k_offset=k_off, k_stride=k_hs, v=v, v_offset=0, v_stride=v_hs)


def emit_Attention(m):
    """PSA-style (YOLOv10 / 11 / 26): qkv per head [q (kd) | k (kd) | v (hd)]; out = proj(attn + pe(v)).
    qkv is written as two convs (qk rows, v rows) so pe reads v directly: the same arithmetic."""
    nh, kd, hd = m.num_heads, m.key_dim, m.head_dim
    hs = 2 * kd + hd
    x = E.last
    qk = emit_rows(m.qkv, np.concatenate([np.arange(h * hs, h * hs + 2 * kd) for h in range(nh)]), x)
    v = emit_rows(m.qkv, np.concatenate([np.arange(h * hs + 2 * kd, (h + 1) * hs) for h in range(nh)]), x)
    att = emit_attention(nh, kd, hd, qk, 0, 2 * kd, kd, 2 * kd, v, hd, m.scale)
    E.at(v)
    emit_any(m.pe)
    E.emit("shortcut", **{"from": str(att), "activation": "linear"})
    return emit_any(m.proj)


def emit_AAttn(m):
    """YOLOv12 area attention. upstream (ultralytics, YOLO-Master): qkv per head [q | k | v] (hd each), pe (7x7 dw) on
    v after attention; turbo (yolov12 repo): qk conv (q all heads | k all heads), v conv, pe (5x5 dw) on v."""
    nh, hd, area = m.num_heads, m.head_dim, getattr(m, "area", 1)
    x = E.last
    if hasattr(m, "qkv"):
        qk = emit_rows(m.qkv, np.concatenate([np.arange(h * 3 * hd, h * 3 * hd + 2 * hd) for h in range(nh)]), x)
        v = emit_rows(m.qkv, np.concatenate([np.arange(h * 3 * hd + 2 * hd, (h + 1) * 3 * hd) for h in range(nh)]), x)
        att = emit_attention(nh, hd, hd, qk, 0, 2 * hd, hd, 2 * hd, v, hd, hd ** -0.5, area)
    else:
        qk = emit_any(m.qk)
        E.at(x)
        v = emit_any(m.v)
        att = emit_attention(nh, hd, hd, qk, 0, hd, nh * hd, hd, v, hd, hd ** -0.5, area)
    E.at(v)
    emit_any(m.pe)
    E.emit("shortcut", **{"from": str(att), "activation": "linear"})
    return emit_any(m.proj)


def emit_res(x, y):
    return E.emit("shortcut", **{"from": str(x), "activation": "linear"})


def emit_PSABlock(m):
    """x = x + attn(x); x = x + ffn(x) (shortcut); ABlock: attn + mlp"""
    x = E.last
    y = emit_any(m.attn)
    if getattr(m, "add", True):
        y = emit_res(x, y)
    ff = getattr(m, "ffn", None) or getattr(m, "mlp", None)
    z = emit_seq(ff)
    if getattr(m, "add", True):
        z = emit_res(y, z)
    return z


def emit_C2PSA(m):
    """cv1 -> (a, b) halves; b through the PSA blocks (C2PSA: m; PSA: attn + ffn); cv2(cat(a, b))"""
    c1 = emit_any(m.cv1)
    a_ = E.emit("route", layers=str(c1), groups=2, group_id=0)
    E.emit("route", layers=str(c1), groups=2, group_id=1)
    if hasattr(m, "m"):
        b = emit_seq(m.m)
    else:                      # PSA (YOLOv10)
        x = E.last
        y = emit_res(x, emit_any(m.attn))
        b = emit_res(y, emit_seq(m.ffn))
    E.route(a_, b)
    return emit_any(m.cv2)


def emit_A2C2f(m):
    x = E.last
    y0 = emit_any(m.cv1)
    outs = [y0]
    for bm in m.m:
        outs.append(emit_seq(bm))
    E.route(*outs)
    y = emit_any(m.cv2)
    g = getattr(m, "gamma", None)
    if g is not None:          # x + gamma * y: per-channel scale (1x1 depthwise conv), then the shortcut
        gv = f64(g).reshape(-1)
        E.conv(gv.reshape(-1, 1, 1, 1), np.zeros_like(gv), 1, 0, gv.size, 1, "linear", NAME[id(m)] + ".gamma")
        y = emit_res(x, None)
    return y


def emit_RepVGGDW(m):
    """SiLU(BN(dw7x7) + BN(dw3x3)) fused to one 7x7 depthwise kernel (or the fused conv)"""
    if not hasattr(m, "conv1"):
        return emit_Conv(m.conv) if hasattr(m.conv, "conv") else emit_plain(m.conv)
    w7, b7 = fused_wb(m.conv)
    w3, b3 = fused_wb(m.conv1)
    w = w7.copy()
    w[:, :, 2:5, 2:5] += w3
    c = m.conv.conv
    return E.conv(w, b7 + b3, c.stride, c.padding, c.groups, c.dilation, act_name(m.act), NAME[id(m)])


def emit_CIB(m):
    x = E.last
    y = emit_seq(m.cv1)
    if getattr(m, "add", False):
        y = emit_res(x, y)
    return y


def emit_SCDown(m):
    emit_any(m.cv1)
    return emit_any(m.cv2)


# ---------------------------------------------------------------- YOLOv13 (iMoonLab): DS blocks, HyperACE, FullPAD
def emit_DSConv(m):
    """depthwise k x k (no BN) -> 1x1 -> BN -> SiLU"""
    E.conv(f64(m.dw.weight), f64(m.dw.bias) if m.dw.bias is not None else None, m.dw.stride, m.dw.padding, m.dw.groups,
           m.dw.dilation, "linear", NAME[id(m.dw)])
    return E.conv_bn(m.pw, m.bn, act_name(m.act), NAME[id(m)])


def linear_conv(lin, act="linear", extra_bias=None):
    """nn.Linear as a 1x1 conv (tokens = positions)"""
    w = f64(lin.weight)[:, :, None, None]
    b = f64(lin.bias) if lin.bias is not None else np.zeros(w.shape[0])
    if extra_bias is not None:
        b = b + extra_bias
    return E.conv(w, b, 1, 0, 1, 1, act, NAME[id(lin)])


def emit_AdaHGComputation(m):
    """hypergraph on the tokens X (D x N): prototypes P = base + Linear(ctx(X)) (E x D), A = softmax_N(P Xp / (heads
    sqrt(hd))), He = GELU(Linear(X A^T)), out = GELU(Linear(He A)) + X ([xv_reduce] / [xv_matmul] / [xv_softmax])"""
    hg = m.hgnn
    g = hg.edge_generator
    X = E.last
    D, Eh, nh = g.prototype_base.shape[1], g.num_hyperedges, g.num_heads
    ctx = []
    if g.context in ("mean", "both"):
        E.at(X); ctx.append(E.emit("xv_reduce", op="mean"))
    if g.context in ("max", "both"):
        E.at(X); ctx.append(E.emit("xv_reduce", op="max"))
    E.route(*ctx)
    Pl = linear_conv(g.context_net, extra_bias=f64(g.prototype_base).reshape(-1))     # (E*D, 1, 1) = base + offsets
    E.at(X)
    Xp = linear_conv(g.pre_head_proj)
    lg = E.emit("xv_matmul", a=Pl, a_rows=Eh, b=Xp, alpha=f"{1.0 / (nh * g.scaling):.9g}", shape_from=X)   # (E x N)
    A = E.emit("xv_softmax", axis="spatial")
    E.emit("xv_matmul", a=X, b=A, trans_b=1)                  # He (D x E)
    assert cn(hg.edge_proj[1]) == "GELU" and cn(hg.node_proj[1]) == "GELU"
    He = linear_conv(hg.edge_proj[0], "gelu_erf")
    E.emit("xv_matmul", a=He, b=A, shape_from=X)              # (D x N)
    linear_conv(hg.node_proj[0], "gelu_erf")
    return E.emit("shortcut", **{"from": str(X), "activation": "linear"})


def emit_C3AH(m):
    x = E.last
    emit_any(m.cv1)
    y = emit_any(m.m)
    E.at(x)
    b2 = emit_any(m.cv2)
    E.route(y, b2)
    return emit_any(m.cv3)


def emit_HyperACE(m, srcs):
    """fuse(P3, P4, P5) -> cv1 -> (y0, y1, y2); out1 = branch1(y1), out2 = branch2(y1), blocks chained from y2;
    cv2(cat(y0, out1, y2, blocks..., out2))"""
    f = m.fuse
    E.at(srcs[0]); a_ = E.emit("local_avgpool", size=2, stride=2, padding=0)
    E.at(srcs[2]); c_ = E.emit("upsample", stride=2)
    E.route(a_, srcs[1], c_)
    x = emit_any(f.conv_out)
    c1 = emit_any(m.cv1)
    y = [E.emit("route", layers=str(c1), groups=3, group_id=k) for k in range(3)]
    E.at(y[1]); o1 = emit_any(m.branch1)
    E.at(y[1]); o2 = emit_any(m.branch2)
    outs, prev = [], y[2]
    for bm in m.m:
        E.at(prev); prev = emit_any(bm); outs.append(prev)
    E.route(y[0], o1, y[2], *outs, o2)
    return emit_any(m.cv2)


def emit_DownsampleConv(m):
    E.emit("local_avgpool", size=2, stride=2, padding=0)
    return emit_any(m.channel_adjust)


def emit_FullPAD(m, srcs):
    """x0 + gate * x1"""
    E.at(srcs[1])
    c = SHAPE_C[srcs[1]]
    gv = np.full(c, float(m.gate.detach()))
    g = E.conv(gv.reshape(c, 1, 1, 1), np.zeros(c), 1, 0, c, 1, "linear", NAME[id(m)] + ".gate")
    E.at(srcs[0])
    return E.emit("shortcut", **{"from": str(g), "activation": "linear"})


# ---------------------------------------------------------------- YOLO-Master (Tencent) mixture of experts
ACT_NAMES = ("SiLU", "ReLU", "GELU", "Sigmoid", "Hardswish", "LeakyReLU", "Identity")


def emit_raw_seq(mods):
    """nn.Conv2d [+ BatchNorm2d] [+ activation] runs of a plain Sequential, each folded into one conv"""
    mods = list(mods)
    y, i = E.last, 0
    while i < len(mods):
        c = mods[i]
        if cn(c) == "Conv2d":
            bn = mods[i + 1] if i + 1 < len(mods) and cn(mods[i + 1]) == "BatchNorm2d" else None
            j = i + 1 + (bn is not None)
            act = mods[j] if j < len(mods) and cn(mods[j]) in ACT_NAMES else None
            y = E.conv_bn(c, bn, act_name(act), NAME[id(c)])
            i = j + (act is not None)
        elif cn(c) == "BatchNorm2d":       # BN (+ act) alone: per-channel affine
            sc = f64(c.weight) / np.sqrt(f64(c.running_var) + c.eps)
            act = mods[i + 1] if i + 1 < len(mods) and cn(mods[i + 1]) in ACT_NAMES else None
            y = E.conv(sc.reshape(-1, 1, 1, 1), f64(c.bias) - f64(c.running_mean) * sc, 1, 0, sc.size, 1, act_name(act), NAME[id(c)])
            i += 1 + (act is not None)
        elif cn(c) == "AdaptiveAvgPool2d":
            assert c.output_size in (1, (1, 1))
            y = E.emit("xv_reduce", op="mean"); i += 1
        else:
            y = emit_any(c); i += 1
    return y


def emit_dwsep(m):
    """DepthwiseSeparableConv: depthwise (no BN) -> pointwise -> BN -> act"""
    E.conv(f64(m.depthwise.weight), None, m.depthwise.stride, m.depthwise.padding, m.depthwise.groups, m.depthwise.dilation,
           "linear", NAME[id(m.depthwise)])
    return E.conv_bn(m.pointwise, m.bn, act_name(m.act), NAME[id(m)])


def emit_expert(e):
    if hasattr(e, "conv") and cn(e.conv) == "DepthwiseSeparableConv":
        return emit_dwsep(e.conv)
    if hasattr(e, "conv") and cn(e.conv) == "Sequential":
        return emit_raw_seq(e.conv)
    raise ValueError(f"MoE expert {cn(e)}")


def emit_ES_MOE(m):
    """YOLO-Master EsMoE: router GAP -> conv -> SiLU -> conv (logits, clamp 30 / softmax / top-k / renormalise),
    sparse inference keeps the first expert and those >= dynamic_threshold; then BN + SiLU"""
    x = E.last
    r = m.routing
    E.at(x)
    lg = emit_raw_seq([r.global_pool] + list(r.routing_network))
    ne = m.num_experts
    k_router = r.top_k if getattr(r, "use_top_k", False) else ne
    sparse = bool(getattr(m, "use_sparse_inference", True)) and m.top_k < ne
    k_moe = m.top_k if sparse else ne
    thr = float(getattr(m, "dynamic_threshold", 0) or 0) if sparse else 0.0
    if thr > 0 and k_router < ne and k_router != k_moe:
        raise ValueError("ES_MOE: router top-k != sparse top-k with a threshold")
    outs = []
    for e in m.experts:
        E.at(x)
        outs.append(emit_expert(e))
    E.emit("xv_moe", router=lg, experts=",".join(map(str, outs)), topk=min(k_router, k_moe), threshold=f"{thr:g}", clamp=30)
    return emit_raw_seq(m.norm)


def emit_OptimizedMOE(m):
    """YOLO-Master v0.1: EfficientSpatialRouter (avg pool s, conv3x3 BN SiLU, conv1x1 BN, spatial mean, softmax, top-k,
    renormalise); out = shared_expert(x) + sum_k w_k expert_k(x) (+ x with add_residual)"""
    x = E.last
    r = m.routing
    E.at(x)
    if r.pool_scale > 1:          # H, W > pool_scale at every input size used (P3..P5 of >= 320 inputs)
        E.emit("local_avgpool", size=r.pool_scale, stride=r.pool_scale, padding=0)
    lg = emit_raw_seq(r.router)
    outs = []
    for e in m.experts:
        E.at(x)
        outs.append(emit_expert(e))
    mo = E.emit("xv_moe", router=lg, experts=",".join(map(str, outs)), topk=m.top_k, threshold=0, clamp=0)
    E.at(x)
    sh = emit_raw_seq(m.shared_expert)
    y = E.emit("shortcut", **{"from": str(mo), "activation": "linear"})
    if getattr(m, "add_residual", False) and m.in_channels == m.out_channels:
        y = E.emit("shortcut", **{"from": str(x), "activation": "linear"})
    return y


BLOCKS = {
    "Conv": emit_Conv, "DWConv": emit_Conv, "Conv2": emit_Conv,
    "RepConv": emit_RepConv, "RepConvN": emit_RepConv,
    "Bottleneck": emit_Bottleneck, "RepBottleneck": emit_Bottleneck,
    "C2f": emit_C2f, "C3k2": emit_C2f, "ELAN1": emit_RepNCSPELAN4,
    "C3": emit_C3, "C3k": emit_C3, "RepCSP": emit_C3, "RepNCSP": emit_C3, "RepNBottleneck": emit_Bottleneck,
    "SPPF": emit_SPPF, "SPP": emit_SPP, "SPPELAN": emit_SPPELAN,
    "RepNCSPELAN4": emit_RepNCSPELAN4, "ADown": emit_ADown, "AConv": emit_AConv,
    "Sequential": lambda m: emit_seq(m), "Identity": lambda m: E.last,
    "Conv2d": emit_plain,
    "Attention": emit_Attention, "AAttn": emit_AAttn, "PSABlock": emit_PSABlock, "ABlock": emit_PSABlock,
    "C2PSA": emit_C2PSA, "PSA": emit_C2PSA, "A2C2f": emit_A2C2f,
    "RepVGGDW": emit_RepVGGDW, "CIB": emit_CIB, "C2fCIB": emit_C2f, "SCDown": emit_SCDown,
    "DSConv": emit_DSConv, "DSBottleneck": emit_Bottleneck, "DSC3k": emit_C3, "DSC3k2": emit_C2f,
    "AdaHGComputation": emit_AdaHGComputation, "C3AH": emit_C3AH, "DownsampleConv": emit_DownsampleConv,
    "ES_MOE": emit_ES_MOE, "OptimizedMOEImproved": emit_OptimizedMOE, "ModularRouterExpertMoE": emit_OptimizedMOE,
}
MULTI = {"HyperACE": emit_HyperACE, "FullPAD_Tunnel": emit_FullPAD}   # modules with a list of inputs


def emit_any(m):
    f = BLOCKS.get(cn(m))
    if f is None:
        raise ValueError(f"unsupported module {cn(m)} ({NAME.get(id(m))})")
    return f(m)


# ---------------------------------------------------------------- graph
HEADS = ("Detect", "v10Detect", "YOLOEDetect", "DualDDetect", "DDetect")
SHAPE = {}      # module output shapes at the conversion size (CBFuse upsampling factors)
def _shp(o):
    if isinstance(o, torch.Tensor):
        return o.shape
    if isinstance(o, (list, tuple)):
        return [_shp(t) for t in o]
    return None


_hk = [m.register_forward_hook(lambda mod, inp, out, i=i: SHAPE.__setitem__(i, _shp(out))) for i, m in enumerate(model.model)]
with torch.no_grad():
    model(torch.zeros(1, 3, a.size, a.size))
for _h in _hk:
    _h.remove()
out_of = {}
SHAPE_C = {}      # darknet layer -> channels (module outputs)
det = None
for i, m in enumerate(model.model):
    f = m.f if isinstance(m.f, list) else [m.f]
    src = [out_of[i + x if x < 0 else x] if (i + x if x < 0 else x) in out_of else None for x in f] if i else [None]
    if cn(m) != "CBFuse" and any(isinstance(s_, list) for s_ in src):
        raise ValueError(f"module {i} ({cn(m)}) reads a CBLinear output directly")
    if cn(m) in HEADS:
        det = m
        break
    if i == 0 and cn(m) in ("Identity", "Silence"):
        out_of[i] = E.emit("silence")    # layer 0: a copy of the network input (a second branch starts at the image)
    elif cn(m) == "Concat":
        assert getattr(m, "d", 1) == 1
        out_of[i] = E.route(*src)
    elif cn(m) in MULTI:
        out_of[i] = MULTI[cn(m)](m, src)
    elif cn(m) == "CBLinear":         # one 1x1 conv (bias, linear) per output split
        x_in, parts, o = src[0], [], 0
        for c2 in m.c2s:
            E.at(x_in)
            parts.append(E.conv(f64(m.conv.weight)[o:o + c2], f64(m.conv.bias)[o:o + c2], m.conv.stride, m.conv.padding,
                                m.conv.groups, m.conv.dilation, "linear", NAME[id(m)] + f"[{o}:{o + c2}]"))
            o += c2
        out_of[i] = parts
        continue
    elif cn(m) == "CBFuse":           # sum of nearest-resized CBLinear splits and the target
        tgt_j = i + f[-1] if f[-1] < 0 else f[-1]
        th = SHAPE[tgt_j][2]
        ups = []
        for k_, x in enumerate(f[:-1]):
            j = i + x if x < 0 else x
            part = out_of[j][m.idx[k_]]
            sh = SHAPE[j][m.idx[k_]][2]
            assert th % sh == 0, (th, sh)
            if th == sh:
                ups.append(part)
            else:
                E.at(part)
                ups.append(E.emit("upsample", stride=th // sh))
        E.at(out_of[tgt_j])
        out_of[i] = E.emit("shortcut", **{"from": ",".join(str(u) for u in ups), "activation": "linear"})
    else:
        assert len(src) == 1, (i, cn(m), f)
        if src[0] is not None:
            E.at(src[0])
        if cn(m) == "Upsample":
            assert m.mode == "nearest" and float(m.scale_factor) == 2.0
            out_of[i] = E.emit("upsample", stride=2)
        elif cn(m) == "ZeroPad2d":         # (0, 1, 0, 1) before MaxPool2d(2, 1): folded into that maxpool
            assert tuple(m.padding) == (0, 1, 0, 1), m.padding
            out_of[i] = E.last
            zero_pad_at = i
        elif cn(m) == "MaxPool2d":
            if globals().get("zero_pad_at") == i - 1:
                assert m.kernel_size == 2 and m.stride == 1 and m.padding == 0
                out_of[i] = E.emit("maxpool", size=2, stride=1, padding=1, xv_zero_pad=1)
            else:
                out_of[i] = E.emit("maxpool", size=m.kernel_size, stride=m.stride, padding=2 * m.padding)
        else:
            out_of[i] = emit_any(m)
    E.tap(out_of[i], f"model.{i}", cn(m))
    if isinstance(SHAPE.get(i), torch.Size):
        SHAPE_C[out_of[i]] = SHAPE[i][1]

assert det is not None, "no detection head"
end2end = getattr(det, "one2one_cv2", None) is not None   # the one2one branch exists (YOLOv10, YOLO26)
head = a.head if a.head != "auto" else ("one2one" if cn(det) == "v10Detect" else "one2many")
if head == "one2one":
    assert end2end, "no one2one branch"
cvb, cvc = (det.one2one_cv2, det.one2one_cv3) if head == "one2one" else (det.cv2, det.cv3)
ins = [out_of[j] for j in det.f]
yopts = dict(classes=det.nc, reg_max=det.reg_max, max=1000)
if head == "one2one":
    yopts["topk"] = a.topk
for li, x in enumerate(ins):
    E.at(x)
    bb = emit_any(cvb[li])
    E.at(x)
    cc = emit_any(cvc[li])
    r = E.route(bb, cc)
    E.tap(r, f"head.{li}", f"{head} level {li}: cat(box {4 * det.reg_max}, cls {det.nc})")
    E.emit("yolo_af", **yopts)

# ultralytics val: rect letterbox, long side min(ceil(), size) with INTER_LINEAR, integer pads
net = dict(batch=1, subdivisions=1, width=a.size, height=a.size, channels=3)
if a.loader == "ultra":
    net.update(xv_first_ceil=1, xv_first_linear=1, xv_int_pad=1)
    aug = os.path.join(os.path.abspath(a.repo), "ultralytics", "data", "augment.py")
    if os.path.exists(aug) and "gain_h * ratio_h" in open(aug).read():
        # newer ultralytics: boxes mapped back with separate x / y gains ((h1 / h0) r, (w1 / w0) r; the first resize rounds
        # each side up), the forks (yolov10 THU, yolov12 / 13, YOLO-Master) with one gain
        net.update(xv_gain_xy=1)
names = getattr(model, "names", None)
hdr = (f"converted from {os.path.basename(a.pt)} ({cn(det)}, {head}, nc {det.nc}, reg_max {det.reg_max}) by tools_xver/ultra2darknet.py\n"
       f"eval (ultralytics val): -rect 16 " + ("(NMS-free, topk)" if head == "one2one" else "-nms 0.7 -greedy_nms -max_det 300"))
nl, nw = E.write(a.cfg, a.weights, net, hdr)
print(f"{a.pt}: {nl} darknet layers, {nw} weights ({cn(det)}, {head}) -> {a.cfg}")
