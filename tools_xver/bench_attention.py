#!/usr/bin/env python3
"""Whole-model forward time of converted models per [attention] backend (DARKNET_ATTN_BACKEND), batch 1.

    bench_attention.py <libdarknet.so (GPU build)> <cfg> [<cfg> ...] [--iters 100] [--size N]

Each backend runs in its own process (the backend is chosen when a layer first runs). Prints ms / image (median of
`iters` timed forwards after 10 warm-up runs) and, for auto, the per-layer choices (DARKNET_ATTN_VERBOSE=1).
"""
import argparse
import ctypes
import os
import re
import subprocess
import sys
import time

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("lib"); ap.add_argument("cfgs", nargs="+")
ap.add_argument("--iters", type=int, default=100)
ap.add_argument("--size", type=int, default=0)
ap.add_argument("--child", default="")
a = ap.parse_args()

if a.child:                                    # one backend, one model
    lib = ctypes.CDLL(a.lib)
    lib.xv_load.restype = ctypes.c_void_p; lib.xv_load.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.xv_forward.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    cf = a.child
    S = a.size or int(re.search(r"^width=(\d+)", open(cf).read(), re.M).group(1))
    net = lib.xv_load(cf.encode(), cf.replace(".cfg", ".weights").encode(), 1, 0)
    x = np.random.default_rng(0).random((1, 3, S, S), dtype=np.float32)
    for _ in range(10):
        lib.xv_forward(net, x.ctypes.data, S, S)
    ts = []
    for _ in range(a.iters):
        t0 = time.perf_counter(); lib.xv_forward(net, x.ctypes.data, S, S); ts.append(time.perf_counter() - t0)
    print(f"RESULT {1000 * float(np.median(ts)):.3f}")
    sys.exit(0)

print(f"| model | size | generic ms | fa2 ms | cudnn ms | auto ms | auto choice |\n|---|---|---|---|---|---|---|")
for cf in a.cfgs:
    row, choice = {}, ""
    S = a.size or int(re.search(r"^width=(\d+)", open(cf).read(), re.M).group(1))
    for be in ("generic", "fa2", "cudnn", "auto"):
        env = dict(os.environ)
        if be != "auto":
            env["DARKNET_ATTN_BACKEND"] = be
        else:
            env.pop("DARKNET_ATTN_BACKEND", None); env["DARKNET_ATTN_VERBOSE"] = "1"
        p = subprocess.run([sys.executable, __file__, a.lib, cf, "--child", cf, "--iters", str(a.iters), "--size", str(S)],
                           env=env, capture_output=True, text=True)
        m = re.search(r"RESULT ([\d.]+)", p.stdout)
        row[be] = m.group(1) if m else "n/a"
        if be == "auto":
            ch = re.findall(r"\[attention\] -> (\w+)", p.stderr)
            choice = ", ".join(f"{k} x{ch.count(k)}" for k in sorted(set(ch)))
    print(f"| {os.path.basename(cf)[:-4]} | {S} | {row['generic']} | {row['fa2']} | {row['cudnn']} | {row['auto']} | {choice} |", flush=True)
