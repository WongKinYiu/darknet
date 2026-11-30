#!/usr/bin/env python3
"""xv op unit test ([xv_matmul], [xv_softmax], [xv_reduce], [xv_norm], [xv_moe], gelu_erf / hard_swish /
hard_sigmoid activations): small random networks, darknet vs float64 NumPy on the darknet inputs.

    test_ops.py <libdarknet.so> [--gpu 0]      (FP32 build: build_xver/dev32)
"""
import argparse
import ctypes
import math
import os
import struct
import sys
import tempfile

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("lib")
ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--tol", type=float, default=1e-4)
a = ap.parse_args()
lib = ctypes.CDLL(a.lib)
lib.xv_load.restype = ctypes.c_void_p
lib.xv_load.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
lib.xv_forward.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
lib.xv_layer_output.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
lib.xv_layer_info.argtypes = [ctypes.c_void_p, ctypes.c_int] + [ctypes.POINTER(ctypes.c_int)] * 3 + [ctypes.c_char_p, ctypes.c_int]
lib.xv_free.argtypes = [ctypes.c_void_p]
rng = np.random.default_rng(0)


def run(sections, convs, C, H, W, B=2):
    """sections: cfg text after [net]; convs: [(out, in, k)] conv weights in order (random). Returns input, outputs[]"""
    td = tempfile.mkdtemp()
    cfg, wts = os.path.join(td, "t.cfg"), os.path.join(td, "t.weights")
    open(cfg, "w").write(f"[net]\nbatch={B}\nwidth={W}\nheight={H}\nchannels={C}\n\n" + sections)
    with open(wts, "wb") as fo:
        fo.write(struct.pack("<iii", 0, 2, 5)); fo.write(struct.pack("<Q", 0))
        ws = []
        for o, i, k in convs:
            b = rng.normal(0, .2, o).astype(np.float32); w = rng.normal(0, .3, (o, i, k, k)).astype(np.float32)
            fo.write(b.tobytes()); fo.write(w.tobytes()); ws.append((w, b))
    net = lib.xv_load(cfg.encode(), wts.encode(), B, a.gpu)
    x = rng.normal(0, 1, (B, C, H, W)).astype(np.float32)
    lib.xv_forward(net, x.ctypes.data, W, H)
    outs, i = [], 0
    while True:
        w_, h_, c_ = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        n = lib.xv_layer_info(net, i, ctypes.byref(w_), ctypes.byref(h_), ctypes.byref(c_), None, 0)
        if n < 0:
            break
        buf = np.zeros(B * n, np.float32)
        lib.xv_layer_output(net, i, buf.ctypes.data, buf.size)
        outs.append(buf.reshape(B, c_.value, h_.value, w_.value).astype(np.float64)); i += 1
    lib.xv_free(net)
    return x.astype(np.float64), outs, ws


def rel(g, w):
    return np.abs(g - w).max() / max(1.0, np.abs(w).max())


ok = True


def check(name, g, w):
    global ok
    e = rel(g, w); good = e <= a.tol; ok &= good
    print(f"{'ok  ' if good else 'FAIL'} {name:58s} rel max {e:.2e}")


conv = lambda o, act="linear": f"[convolutional]\nfilters={o}\nsize=1\nstride=1\npadding=0\nactivation={act}\n\n"
# 1) HyperACE-like: tokens X (D=16, 8x6), prototypes P (E*D = 4*16 at 1x1 via reduce + conv)
D, E, H, W = 16, 4, 8, 6
sec = (conv(D) +                                          # 0: X
       "[xv_reduce]\nop=mean\n\n" +                       # 1: mean over positions (D,1,1)
       conv(E * D) +                                      # 2: P flat (E*D,1,1)
       f"[xv_matmul]\na=2\na_rows={E}\nb=0\nalpha=0.125\nshape_from=0\n\n" +      # 3: logits (E x N) = P(E x D) @ X(D x N)
       "[xv_softmax]\naxis=spatial\n\n" +                 # 4: A over the nodes
       "[xv_matmul]\na=0\nb=4\ntrans_b=1\n\n" +           # 5: He (D x E) = X(D x N) @ A^T(N x E)
       "[xv_matmul]\na=5\nb=4\nshape_from=0\n\n" +        # 6: (D x N) = He(D x E) @ A(E x N)
       "[xv_reduce]\nfrom=0\nop=max\n\n" +                # 7: max
       "[xv_softmax]\nfrom=2\naxis=channel\nclamp=1\n\n")  # 8: channel softmax with clamp
x, o, ws = run(sec, [(D, D, 1), (E * D, D, 1)], D, H, W)
for b in range(2):
    X = o[0][b].reshape(D, -1)
    check(f"reduce mean (b{b})", o[1][b].reshape(-1), X.mean(1))
    P = o[2][b].reshape(E, D)
    lg = 0.125 * P @ X
    check(f"matmul a_rows (E x D) @ (D x N) (b{b})", o[3][b].reshape(E, -1), lg)
    A = np.exp(lg - lg.max(1, keepdims=True)); A /= A.sum(1, keepdims=True)
    check(f"softmax spatial (b{b})", o[4][b].reshape(E, -1), A)
    A_d = o[4][b].reshape(E, -1)
    He = X @ A_d.T
    check(f"matmul trans_b (D x N) @ (N x E) (b{b})", o[5][b].reshape(D, -1), He)
    check(f"matmul (D x E) @ (E x N), shape_from (b{b})", o[6][b].reshape(D, -1), o[5][b].reshape(D, E) @ A_d)
    check(f"reduce max (b{b})", o[7][b].reshape(-1), X.max(1))
    pc = np.clip(o[2][b].reshape(-1), -1, 1); pc = np.exp(pc - pc.max()); pc /= pc.sum()
    check(f"softmax channel + clamp (b{b})", o[8][b].reshape(-1), pc)
assert o[6].shape[2:] == (H, W), o[6].shape

# 2) norms + activations
C, H, W = 12, 5, 7
sec = (conv(C) + "[xv_norm]\ntype=layer\neps=1e-6\n\n" + "[xv_norm]\nfrom=0\ntype=rms\neps=1e-6\n\n" +
       "[xv_norm]\nfrom=0\ntype=group\ngroups=3\neps=1e-5\n\n" +
       "[route]\nlayers=0\n\n[activation]\nactivation=gelu_erf\n\n[route]\nlayers=0\n\n[activation]\nactivation=hard_swish\n\n"
       "[route]\nlayers=0\n\n[activation]\nactivation=hard_sigmoid\n\n")
x, o, ws = run(sec, [(C, C, 1)], C, H, W)
for b in range(2):
    X = o[0][b]
    m = X.mean(0, keepdims=True); v = ((X - m) ** 2).mean(0, keepdims=True)
    check(f"layer norm over channels (b{b})", o[1][b], (X - m) / np.sqrt(v + 1e-6))
    check(f"rms norm (b{b})", o[2][b], X / np.sqrt((X ** 2).mean(0, keepdims=True) + 1e-6))
    G = X.reshape(3, -1); gm = G.mean(1, keepdims=True); gv = G.var(1, keepdims=True)
    check(f"group norm 3 groups (b{b})", o[3][b], ((G - gm) / np.sqrt(gv + 1e-5)).reshape(X.shape))
    erf = np.vectorize(math.erf)
    check(f"gelu_erf (b{b})", o[5][b], 0.5 * X * (1 + erf(X / math.sqrt(2))))
    check(f"hard_swish (b{b})", o[7][b], X * np.clip(X + 3, 0, 6) / 6)
    check(f"hard_sigmoid (b{b})", o[9][b], np.clip(X + 3, 0, 6) / 6)

# 3) MoE: router logits (4 at 1x1 from a reduce + conv), 4 experts (convs), top-2, threshold 0.4, clamp 30
C, H, W, NE = 8, 6, 6, 4
sec = conv(C) + "[xv_reduce]\nop=mean\n\n" + conv(NE)
for e in range(NE):
    sec += "[route]\nlayers=0\n\n" + conv(C)
experts = [4 + 2 * e for e in range(NE)]
sec += f"[xv_moe]\nrouter=2\nexperts={','.join(map(str, experts))}\ntopk=2\nthreshold=0.4\nclamp=30\n\n"
x, o, ws = run(sec, [(C, C, 1), (NE, C, 1)] + [(C, C, 1)] * NE, C, H, W, B=4)
for b in range(4):
    lg = np.clip(o[2][b].reshape(-1), -30, 30); p = np.exp(lg - lg.max()); p /= p.sum()
    idx = np.argsort(-p, kind="stable")[:2]; w = np.zeros(NE); w[idx] = p[idx] / p[idx].sum()
    keep = [idx[0]] + [i for i in idx[1:] if w[i] >= 0.4]
    w2 = np.zeros(NE); w2[keep] = w[keep] / w[keep].sum()
    want = sum(w2[e] * o[experts[e]][b] for e in range(NE))
    check(f"moe top-2 + threshold 0.4 (b{b}: kept {len(keep)})", o[-1][b], want)


# 4) DETR ops: [xv_const] [xv_pad] [xv_eltwise] [xv_flatcat] [xv_topk] [xv_gather] [xv_msda] (vs torch grid_sample)
def run_const(sections, blobs, C, H, W, B=2):
    """as run(), the weights file = blobs (float32 arrays, in layer order: convs and consts)"""
    td = tempfile.mkdtemp()
    cfg, wts = os.path.join(td, "t.cfg"), os.path.join(td, "t.weights")
    open(cfg, "w").write(f"[net]\nbatch={B}\nwidth={W}\nheight={H}\nchannels={C}\n\n" + sections)
    with open(wts, "wb") as fo:
        fo.write(struct.pack("<iii", 0, 2, 5)); fo.write(struct.pack("<Q", 0))
        for bl in blobs:
            fo.write(np.asarray(bl, np.float32).tobytes())
    net = lib.xv_load(cfg.encode(), wts.encode(), B, a.gpu)
    x = rng.normal(0, 1, (B, C, H, W)).astype(np.float32)
    lib.xv_forward(net, x.ctypes.data, W, H)
    outs, i = [], 0
    while True:
        w_, h_, c_ = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        n = lib.xv_layer_info(net, i, ctypes.byref(w_), ctypes.byref(h_), ctypes.byref(c_), None, 0)
        if n < 0:
            break
        buf = np.zeros(B * n, np.float32)
        lib.xv_layer_output(net, i, buf.ctypes.data, buf.size)
        outs.append(buf.reshape(B, c_.value, h_.value, w_.value).astype(np.float64)); i += 1
    lib.xv_free(net)
    return outs


import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
Cv, heads, Q, pts = 16, 4, 37, [4, 2, 3]
P = sum(pts)
Cin, H0 = 6, 16
def cw(o, i): return [rng.normal(0, .2, o), rng.normal(0, .4, (o, i))]
ref_c = rng.uniform(.05, .95, (4, Q)); ref_c[2:] = rng.uniform(.05, .4, (2, Q))
blobs = cw(Cv, Cin) + [rng.normal(0, 1, (8, Q))] + cw(heads * P * 2, 8) + cw(heads * P, 8) + [ref_c]
sec = (f"[convolutional]\nfilters={Cv}\nsize=1\nstride=1\npadding=0\nactivation=linear\n\n"          # 0 level 0 16x16
       "[maxpool]\nsize=2\nstride=2\n\n[maxpool]\nsize=2\nstride=2\n\n"                              # 1, 2: 8x8, 4x4
       "[xv_flatcat]\nlayers=0,1,2\n\n"                                                            # 3 value
       f"[xv_const]\nc=8\nh=1\nw={Q}\n\n"                                                          # 4 queries
       f"[convolutional]\nfilters={heads * P * 2}\nsize=1\nstride=1\npadding=0\nactivation=linear\n\n"   # 5 offsets
       f"[route]\nlayers=4\n\n[convolutional]\nfilters={heads * P}\nsize=1\nstride=1\npadding=0\nactivation=linear\n\n"  # 6, 7 attn
       f"[xv_const]\nc=4\nh=1\nw={Q}\n\n"                                                          # 8 ref
       f"[xv_msda]\nvalue=3\noffsets=5\nattn=7\nref=8\nlevels=0,1,2\npoints={','.join(map(str, pts))}\nheads={heads}\n\n"   # 9
       f"[xv_msda]\nvalue=3\noffsets=5\nattn=7\nref=8\nlevels=0,1,2\npoints={','.join(map(str, pts))}\nheads={heads}\nmethod=discrete\n\n"  # 10
       "[xv_pad]\nfrom=0\nleft=0\nright=1\ntop=0\nbottom=1\n\n"                                    # 11
       "[xv_eltwise]\na=8\nop=inv_sigmoid\n\n[xv_eltwise]\na=12\nop=sigmoid\n\n"                    # 12, 13
       "[xv_eltwise]\na=5\nb=5\nop=mul\n\n[xv_eltwise]\na=0\nop=clamp\nmin=-0.5\nmax=0.7\n\n"       # 14, 15
       "[xv_topk]\nfrom=7\nk=9\n\n[xv_gather]\nfrom=4\nidx=16\n\n")                                 # 16, 17
o = run_const(sec, blobs, Cin, H0, H0)
shapes = [(16, 16), (8, 8), (4, 4)]
for b in range(2):
    val = torch.from_numpy(o[3][b, :, 0]).double()        # C x L
    off = torch.from_numpy(o[5][b, :, 0]).double()        # heads*P*2 x Q
    att = torch.from_numpy(o[7][b, :, 0]).double()
    rf = torch.from_numpy(o[8][b, :, 0]).double()
    # rtdetrv2 deformable_attention_core_func_v2 (method default): sampling_locations = ref.xy + off / n_points * ref.wh * 0.5
    off_ = off.T.reshape(Q, heads, P, 2)
    att_ = att.T.reshape(Q, heads, P).softmax(-1)
    scale = torch.tensor([1.0 / n for n in pts for _ in range(n)], dtype=torch.float64)
    loc = rf.T[:, None, None, :2] + off_ * scale[None, None, :, None] * rf.T[:, None, None, 2:] * 0.5     # Q, heads, P, 2
    hd = Cv // heads
    outs_l, start, pi = [], 0, 0
    res = torch.zeros(Q, heads, hd, dtype=torch.float64)
    for (Hl, Wl), n in zip(shapes, pts):
        v = val[:, start:start + Hl * Wl].reshape(heads, hd, Hl, Wl)                        # heads, hd, H, W
        g = 2 * loc[:, :, pi:pi + n] - 1                                                      # Q, heads, n, 2
        smp = F.grid_sample(v, g.permute(1, 0, 2, 3), mode="bilinear", padding_mode="zeros", align_corners=False)   # heads, hd, Q, n
        res += (smp.permute(2, 0, 1, 3) * att_[:, :, None, pi:pi + n]).sum(-1)
        start += Hl * Wl; pi += n
    check(f"msda bilinear vs grid_sample (b{b})", o[9][b, :, 0], res.permute(1, 2, 0).reshape(Cv, Q).numpy())
    # discrete: (int)(loc * size + 0.5) clamped
    resd = torch.zeros(Q, heads, hd, dtype=torch.float64); start, pi = 0, 0
    for (Hl, Wl), n in zip(shapes, pts):
        v = val[:, start:start + Hl * Wl].reshape(heads, hd, Hl * Wl)
        ix = (loc[:, :, pi:pi + n, 0] * Wl + 0.5).to(torch.int64).clamp(0, Hl - 1)
        iy = (loc[:, :, pi:pi + n, 1] * Hl + 0.5).to(torch.int64).clamp(0, Hl - 1)
        lin = (iy * Wl + ix)                                                                   # Q, heads, n
        for hh in range(heads):
            smp = v[hh][:, lin[:, hh]]                                                          # hd, Q, n
            resd[:, hh] += (smp.permute(1, 0, 2) * att_[:, hh, None, pi:pi + n]).sum(-1)
        start += Hl * Wl; pi += n
    check(f"msda discrete (b{b})", o[10][b, :, 0], resd.permute(1, 2, 0).reshape(Cv, Q).numpy())
    check(f"flatcat (b{b})", o[3][b, :, 0], np.concatenate([o[k][b].reshape(Cv, -1) for k in (0, 1, 2)], 1))
    check(f"pad right / bottom (b{b})", o[11][b], np.pad(o[0][b], ((0, 0), (0, 1), (0, 1))))
    x = np.clip(o[8][b], 0, 1); want = np.log(np.maximum(x, 1e-5) / np.maximum(1 - x, 1e-5))
    check(f"inv_sigmoid (b{b})", o[12][b], want)
    check(f"sigmoid (b{b})", o[13][b], 1 / (1 + np.exp(-o[12][b])))
    check(f"mul (b{b})", o[14][b], o[5][b] ** 2)
    check(f"clamp (b{b})", o[15][b], np.clip(o[0][b], -0.5, 0.7))
    mx = o[7][b, :, 0].max(0); want_idx = np.argsort(-mx, kind="stable")[:9]
    check(f"topk indices (b{b})", o[16][b, 0, 0], want_idx.astype(np.float64))
    check(f"gather (b{b})", o[17][b, :, 0], o[4][b, :, 0][:, want_idx])
# 5) [xv_resize] (F.interpolate bilinear, align_corners=False) up / down / like=, [xv_eltwise op=sin]
sec = ("[convolutional]\nfilters=3\nsize=1\nstride=1\npadding=0\nactivation=linear\n\n"                      # 0
       "[xv_resize]\nfrom=0\nw=23\nh=17\n\n[xv_resize]\nfrom=0\nw=5\nh=7\n\n"                            # 1, 2
       "[maxpool]\nsize=2\nstride=2\n\n[route]\nlayers=0\n\n[xv_resize]\nfrom=4\nlike=3\n\n"     # 3, 4, 5
       "[xv_eltwise]\na=0\nop=sin\n\n")                                                                  # 6
o = run_const(sec, cw(3, 3), 3, 12, 10)
xin = torch.from_numpy(o[0]).double()
for i, (h, w) in ((1, (17, 23)), (2, (7, 5)), (5, o[3].shape[2:])):
    check(f"resize {xin.shape[2]}x{xin.shape[3]} -> {h}x{w}", o[i], F.interpolate(xin, size=(h, w), mode="bilinear", align_corners=False).numpy())
check("sin", o[6], np.sin(o[0]))
# 6) [xv_slice]: positions [5, 5 + 4*7) of a 12x10 map as 7 x 4
o = run_const("[convolutional]\nfilters=3\nsize=1\nstride=1\npadding=0\nactivation=linear\n\n[xv_slice]\nfrom=0\nstart=5\nw=4\nh=7\n\n", cw(3, 3), 3, 12, 10)
check("slice", o[1], o[0].reshape(2, 3, -1)[:, :, 5:33].reshape(2, 3, 7, 4))
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
