#!/usr/bin/env python3
"""[attention] unit test: a random 1x1 conv producing q / k / v channels, then [attention]; the darknet output is
compared with a float64 NumPy reference computed from the darknet conv output (so only the attention is tested).

    test_attention.py <libdarknet.so> [--gpu 0] [--backend auto|generic|fa2|cudnn] [--quick]
Cases cover head dims 8..128, v_dim != head_dim, area splits, packed / per-head interleaved / separate layouts, batch 2.
"""
import argparse
import ctypes
import os
import struct
import sys
import tempfile

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("lib")
ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--backend", default="auto")
ap.add_argument("--quick", action="store_true")
ap.add_argument("--tol", type=float, default=None, help="default: 1e-4 for generic (FP32), 3e-3 for the FP16 backends")
a = ap.parse_args()
if a.tol is None:
    a.tol = 1e-4 if a.backend == "generic" else 3e-3
if a.backend != "auto":
    os.environ["DARKNET_ATTN_BACKEND"] = a.backend
lib = ctypes.CDLL(a.lib)
lib.xv_load.restype = ctypes.c_void_p
lib.xv_load.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
lib.xv_forward.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
lib.xv_layer_output.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
lib.xv_free.argtypes = [ctypes.c_void_p]

# (heads, head_dim, v_dim, H, W, area, layout, batch)
CASES = [(2, 64, 64, 20, 20, 1, "head", 1), (4, 32, 32, 40, 40, 4, "block", 1), (8, 32, 32, 20, 20, 1, "block", 2),
         (5, 32, 64, 20, 20, 1, "head", 1), (8, 16, 16, 1, 300, 1, "sep", 2), (8, 24, 24, 20, 20, 1, "block", 1),
         (8, 28, 28, 1, 300, 1, "sep", 1), (12, 32, 32, 40, 40, 4, "head", 1), (6, 64, 64, 40, 40, 1, "block", 1),
         (4, 72, 72, 20, 20, 1, "head", 1), (2, 128, 128, 16, 24, 1, "block", 2), (8, 8, 8, 1, 100, 1, "sep", 1),
         (3, 64, 64, 1, 1601, 1, "block", 1), (6, 64, 64, 1, 1940, 1, "block", 1), (4, 48, 48, 17, 23, 1, "head", 1)]
if a.quick:
    CASES = CASES[:5]


def run_case(heads, D, Dv, H, W, area, layout, batch, rng):
    td = tempfile.mkdtemp()
    cfg, wts = os.path.join(td, "t.cfg"), os.path.join(td, "t.weights")
    cin = 16
    if layout == "block":       # [q all heads | k all heads | v all heads], heads contiguous
        cq = heads * (2 * D + Dv); q = dict(q_offset=0, q_stride=D, k_offset=heads * D, k_stride=D, v_offset=2 * heads * D, v_stride=Dv)
    elif layout == "head":      # per head [q | k | v]
        hs = 2 * D + Dv; cq = heads * hs; q = dict(q_offset=0, q_stride=hs, k_offset=D, k_stride=hs, v_offset=2 * D, v_stride=hs)
    else:                       # separate q / k / v layers
        cq = None
    convs = []
    if cq:
        convs.append(cq)
        att = dict(q=-1, k=-1, v=-1, **q)
    else:
        convs += [heads * D, heads * D, heads * Dv]
        att = dict(q=1, k=3, v=5, q_offset=0, q_stride=D, k_offset=0, k_stride=D, v_offset=0, v_stride=Dv)
    with open(cfg, "w") as fo:
        fo.write(f"[net]\nbatch={batch}\nwidth={W}\nheight={H}\nchannels={cin}\n\n")
        fo.write("[convolutional]\nfilters=16\nsize=1\nstride=1\npadding=0\nactivation=linear\n\n")   # layer 0 (identity-ish)
        for i, c in enumerate(convs):
            if i:
                fo.write("[route]\nlayers=0\n\n")
            fo.write(f"[convolutional]\nfilters={c}\nsize=1\nstride=1\npadding=0\nactivation=linear\n\n")
        fo.write("[attention]\n" + f"heads={heads}\nhead_dim={D}\nv_dim={Dv}\narea={area}\n" +
                 "".join(f"{k}={v}\n" for k, v in att.items()) + "\n")
    ws = [np.eye(16, dtype=np.float32).reshape(-1)]
    with open(wts, "wb") as fo:
        fo.write(struct.pack("<iii", 0, 2, 5)); fo.write(struct.pack("<Q", 0))
        fo.write(np.zeros(16, np.float32).tobytes()); fo.write(ws[0].tobytes())
        for c in convs:
            fo.write(rng.normal(0, .1, c).astype(np.float32).tobytes())
            fo.write(rng.normal(0, .5, c * 16).astype(np.float32).tobytes())
    net = lib.xv_load(cfg.encode(), wts.encode(), batch, a.gpu)
    x = rng.normal(0, 1, (batch, cin, H, W)).astype(np.float32)
    lib.xv_forward(net, x.ctypes.data, W, H)
    N = H * W

    def out(i, c):
        buf = np.zeros(batch * c * N, np.float32)
        assert lib.xv_layer_output(net, i, buf.ctypes.data, buf.size) == buf.size
        return buf.reshape(batch, c, N).astype(np.float64)
    if cq:
        src = [out(1, cq)] * 3; idx_att = 2
    else:
        src = [out(1, convs[0]), out(3, convs[1]), out(5, convs[2])]; idx_att = 6
    got = out(idx_att, heads * Dv)
    lib.xv_free(net)
    ref = np.zeros_like(got)
    na = N // area
    for b in range(batch):
        for h in range(heads):
            qh = src[0][b, att["q_offset"] + h * att["q_stride"]: att["q_offset"] + h * att["q_stride"] + D]
            kh = src[1][b, att["k_offset"] + h * att["k_stride"]: att["k_offset"] + h * att["k_stride"] + D]
            vh = src[2][b, att["v_offset"] + h * att["v_stride"]: att["v_offset"] + h * att["v_stride"] + Dv]
            for ar in range(area):
                sl = slice(ar * na, (ar + 1) * na)
                s = (qh[:, sl].T @ kh[:, sl]) / np.sqrt(D)
                p = np.exp(s - s.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
                ref[b, h * Dv:(h + 1) * Dv, sl] = (p @ vh[:, sl].T).T
    e = np.abs(got - ref).max() / max(1.0, np.abs(ref).max())
    return e


rng = np.random.default_rng(0)
ok = True
for c in CASES:
    e = run_case(*c, rng)
    good = e <= a.tol
    ok &= good
    print(f"{'ok  ' if good else 'FAIL'} heads {c[0]:2d} d {c[1]:3d}/{c[2]:3d} tokens {c[3]}x{c[4]} area {c[5]} {c[6]:5s} batch {c[7]}: rel max {e:.2e}")
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
