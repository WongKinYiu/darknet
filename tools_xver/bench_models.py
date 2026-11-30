#!/usr/bin/env python3
"""Batch-1 whole-model forward time of converted models across precisions and [attention] backends.

    bench_models.py --lib32 <FP32 build libdarknet.so> --lib16 <FP16 build libdarknet.so> <cfg> [<cfg> ...]
                    [--iters 100] [--out table.md]

Configurations (one process each, so every backend / precision choice starts fresh):
  FP32   FP32 build, DARKNET_TF32=0         TF32   FP32 build, DARKNET_TF32=1 (TF32 tensor-core convolutions / GEMM)
  FP16   FP16 build (CUDNN_HALF)
x attention backend: auto (per-layer timing), fa2, cudnn, generic (models without [attention]: auto only).
Time = median of `iters` timed xv_forward calls (synchronous, including the input upload and the output download of the
last layer) after 20 warm-up calls; the machine load (1-minute load average) is printed with each model.
"""
import argparse
import os
import re
import subprocess
import sys
import time

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("cfgs", nargs="*")
ap.add_argument("--lib32"); ap.add_argument("--lib16")
ap.add_argument("--iters", type=int, default=100)
ap.add_argument("--out", default="")
ap.add_argument("--batch", default="1", help="comma list of batch sizes (time per image = median batch time / batch)")
ap.add_argument("--json", default="", help="results as JSON {model: {backend_prec_bB: ms per image}} (restartable)")
ap.add_argument("--attn-only", action="store_true", help="only cfgs with [attention] layers")
ap.add_argument("--child", nargs=4, metavar=("LIB", "CFG", "SIZE", "BATCH"))
a = ap.parse_args()

if a.child:
    import ctypes
    lib = ctypes.CDLL(a.child[0])
    lib.xv_load.restype = ctypes.c_void_p; lib.xv_load.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.xv_forward.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    cf, S, B = a.child[1], int(a.child[2]), int(a.child[3])
    w = cf[:-4] + ".weights"
    net = lib.xv_load(cf.encode(), w.encode(), B, 0)
    x = np.random.default_rng(0).random((B, 3, S, S), dtype=np.float32)
    for _ in range(20):
        lib.xv_forward(net, x.ctypes.data, S, S)
    ts = []
    for _ in range(a.iters):
        t0 = time.perf_counter(); lib.xv_forward(net, x.ctypes.data, S, S); ts.append(time.perf_counter() - t0)
    print(f"RESULT {1000 * float(np.median(ts)) / B:.4f}")
    sys.exit(0)


def size_of(cf):
    t = open(cf).read()
    return int(re.search(r"^width=(\d+)", t, re.M).group(1))


def run(lib, cf, S, env_extra, B=1):
    env = dict(os.environ); env.pop("DARKNET_ATTN_BACKEND", None); env.pop("DARKNET_TF32", None); env.update(env_extra)
    p = subprocess.run([sys.executable, __file__, "--child", lib, cf, str(S), str(B), "--iters", str(a.iters)], env=env, capture_output=True, text=True)
    m = re.search(r"RESULT ([\d.]+)", p.stdout)
    return float(m.group(1)) if m else None


precs = (("FP32", a.lib32, {"DARKNET_TF32": "0"}), ("TF32", a.lib32, {"DARKNET_TF32": "1"}), ("FP16", a.lib16, {}))
import json as _json
res = _json.load(open(a.json)) if a.json and os.path.exists(a.json) else {}
for cf in a.cfgs:
    has_attn = "[attention]" in open(cf).read()
    if a.attn_only and not has_attn:
        continue
    S = size_of(cf); name = os.path.basename(cf)[:-4]; d = res.setdefault(name, {})
    for be in (("auto", "fa2", "cudnn", "generic") if has_attn else ("auto",)):
        env = {} if be == "auto" else {"DARKNET_ATTN_BACKEND": be}
        for nm, lib, pe in precs:
            for B in [int(x) for x in a.batch.split(",")]:
                k = f"{be}_{nm.lower()}_b{B}"
                if k in d:
                    continue
                d[k] = run(lib, cf, S, dict(env, **pe), B)
                if a.json:
                    with open(a.json + ".tmp", "w") as f:
                        _json.dump(res, f, indent=1)
                    os.replace(a.json + ".tmp", a.json)
    print(f"{time.strftime('%m-%d %H:%M:%S')} {name} " + " ".join(f"{k}={v}" for k, v in d.items() if k.startswith("auto_fp16")), flush=True)
print("BENCH_DONE", flush=True)
