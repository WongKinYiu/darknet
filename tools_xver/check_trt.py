#!/usr/bin/env python3
"""TensorRT engine vs darknet on the same input: the outputs feeding the detection layers (= the engine outputs).

    check_trt.py <libdarknet.so (TRT build)> <cfg> <weights> <engine> [--size N] [--gpu 0] [--tol 1e-2] [--batch 1]

rel error = max |trt - darknet| / max(1, max |darknet|) per output; PASS when every output is within tol.
"""
import argparse
import ctypes
import os
import re
import sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("lib"); ap.add_argument("cfg"); ap.add_argument("weights"); ap.add_argument("engine")
ap.add_argument("--size", type=int, default=0); ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--height", type=int, default=0, help="input height (a rect shape; width = --size or the cfg width)")
ap.add_argument("--tol", type=float, default=1e-2); ap.add_argument("--batch", type=int, default=1)
ap.add_argument("--same", action="store_true", help="every image of the batch = the first (batch-consistency test)")
ap.add_argument("--extra", default="", help="more layer indices to compare (the engine built with XV_TRT_EXTRA=the same list)")
a = ap.parse_args()
lib = ctypes.CDLL(a.lib)
lib.xv_load.restype = ctypes.c_void_p; lib.xv_load.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
lib.xv_forward.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
lib.xv_layer_output.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
lib.xv_layer_info.argtypes = [ctypes.c_void_p, ctypes.c_int] + [ctypes.POINTER(ctypes.c_int)] * 3 + [ctypes.c_char_p, ctypes.c_int]
lib.xv_attach_trt.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
lib.xv_det_sources.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
S = a.size or int(re.search(r"^width=(\d+)", open(a.cfg).read(), re.M).group(1))
H = int(re.search(r"^height=(\d+)", open(a.cfg).read(), re.M).group(1)) if not a.size else S
if a.height: H = a.height
B = a.batch
x = np.random.default_rng(0).random((B, 3, H, S), dtype=np.float32)
if a.same:
    x[:] = x[0]


def run(trt):
    net = lib.xv_load(a.cfg.encode(), a.weights.encode(), B, a.gpu)
    if trt and lib.xv_attach_trt(net, a.engine.encode()):
        sys.exit("libdarknet without TensorRT")
    lib.xv_forward(net, x.ctypes.data, S, H)
    idx = (ctypes.c_int * 64)(); n = lib.xv_det_sources(net, idx, 64)
    outs = {}
    for i in sorted(set(idx[k] for k in range(n)) | set(int(t) for t in a.extra.split(",") if t)):
        w, h, c = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        m = lib.xv_layer_info(net, i, ctypes.byref(w), ctypes.byref(h), ctypes.byref(c), None, 0)
        buf = np.zeros(m * B, np.float32); lib.xv_layer_output(net, i, buf.ctypes.data, buf.size)
        outs[i] = buf
    return outs


ref, got = run(False), run(True)
if a.same:      # per output: does image b equal image 0, for darknet and for the engine
    for i in ref:
        r_, g_ = ref[i].reshape(B, -1), got[i].reshape(B, -1)
        print(f"same-input L{i:03d}: darknet img1-img0 {np.abs(r_[1:] - r_[:1]).max():.2e}  trt img1-img0 {np.abs(g_[1:] - g_[:1]).max():.2e}")
ok, worst = True, 0.0
# DETR: the two sources of [xv_detr] are (logits, boxes) per query; near-tied encoder scores can swap the query order
# ([xv_topk]), so they are compared after matching every query to the nearest reference box
detr = []
cfg_txt = open(a.cfg).read()
for blk in re.findall(r"\[xv_detr\]([^\[]*)", cfg_txt):
    lg = int(re.search(r"logits=(-?\d+)", blk).group(1)); bx = int(re.search(r"boxes=(-?\d+)", blk).group(1))
    detr.append((lg, bx))
done = set()
for lg, bx in detr:
    if lg not in ref or bx not in ref:
        continue
    Q = ref[bx].size // (4 * B)
    rb, gb = ref[bx].reshape(B, 4, Q), got[bx].reshape(B, 4, Q)
    C = ref[lg].size // (B * Q)
    rl, gl = ref[lg].reshape(B, C, Q), got[lg].reshape(B, C, Q)
    goodq, tot = 0, 0
    eb = el = 0.0
    for b in range(B):
        mt = np.abs(gb[b].T[:, None] - rb[b].T[None]).sum(-1).argmin(1)
        db = np.abs(gb[b] - rb[b][:, mt]).max(0); dl = np.abs(gl[b] - rl[b][:, mt]).max(0) / max(1.0, float(np.abs(rl[b]).max()))
        goodq += int(((db <= a.tol) & (dl <= a.tol)).sum()); tot += Q
        top = np.argsort(-rl[b][:, mt].max(0))[:50]
        eb = max(eb, float(db[top].max())); el = max(el, float(dl[top].max()))
    frac = goodq / tot
    e = max(eb, el)
    good = frac >= 0.98 and e <= a.tol
    worst = max(worst, e); ok &= good
    print(f"{'ok  ' if good else 'FAIL'} DETR L{lg:03d}/L{bx:03d} (query-matched): within tol {100 * frac:.1f}%, top-50 rel_max {e:.2e}")
    done |= {lg, bx}
if os.environ.get("XV_PER_IMAGE"):
    for i in ref:
        r_, g_ = ref[i].reshape(B, -1), got[i].reshape(B, -1)
        q = int(os.environ.get("XV_PER_IMAGE"))     # columns (queries) per image for the order-invariant comparison
        srt = lambda m: m[:, np.lexsort(m[::-1])]  # noqa: E731
        inv = " ".join(f"{np.abs(srt(g_[b].reshape(-1, q)) - srt(r_[b].reshape(-1, q))).max():.2e}" for b in range(B)) if r_.shape[1] % q == 0 else "-"
        print(f"per-image L{i:03d}: " + " ".join(f"{np.abs(g_[b] - r_[b]).max():.2e}" for b in range(B)) + f"   sorted-columns: {inv}")
for i in ref:
    if i in done:
        continue
    nf = int((~np.isfinite(got[i])).sum())
    if nf:
        print(f"NONFINITE L{i:03d}: {nf} / {got[i].size} values (darknet: {int((~np.isfinite(ref[i])).sum())})")
    e = float(np.abs(got[i] - ref[i]).max() / max(1.0, float(np.abs(ref[i]).max())))
    if nf: e = float("inf")
    worst = max(worst, e); ok &= e <= a.tol
    print(f"{'ok  ' if e <= a.tol else 'FAIL'} L{i:03d} rel_max {e:.2e}")
print(f"{'PASS' if ok else 'FAIL'} {os.path.basename(a.engine)}: max rel error {worst:.2e} (batch {B}, {S}x{H})")
sys.exit(0 if ok else 1)
