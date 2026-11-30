#!/usr/bin/env python3
"""Full TensorRT sweep: every model x TensorRT 10 / 11 x FP32 / TF32 / FP16 / INT8 (verify.py --stages trt), a queue over GPUs.

    trt_sweep.py --gpus 4,6,8,9 [names ...]
Larger models first (input size, then the darknet weights size); one verify.py process per model and GPU; finished
(version, precision) entries are skipped by verify.py, so the sweep can be restarted.
"""
import argparse
import os
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models as M  # noqa: E402

R = M.ROOT
ap = argparse.ArgumentParser()
ap.add_argument("names", nargs="*")
ap.add_argument("--gpus", default="0")
ap.add_argument("--trt", default="", help="passed to verify.py --trt (e.g. 10:fp32;11:fp32)")
ap.add_argument("--log", default="sweep")
ap.add_argument("--force", action="store_true", help="re-run finished entries too (verify.py --force trt)")
a = ap.parse_args()
# P7 models (1536 inputs) are outside the TensorRT scope (yolov4-p7: no TensorRT 10 / 11 implementation)
TRT_EXCLUDE = {m["name"] for m in M.MODELS if m["size"] >= 1536}
names = [n for n in (a.names or [m["name"] for m in M.MODELS]) if n not in TRT_EXCLUDE]


def weight(n):
    m = M.get(n)
    w = m["url"] if m["family"] == "native" else f"{R}/weights_xver/dn/{n}.weights"
    return (m["size"] or 0, os.path.getsize(w) if os.path.exists(w) else 0)


q = sorted(names, key=weight, reverse=True)
lock = threading.Lock()
LOG = f"{R}/results/xver/trt_sweep"
os.makedirs(LOG, exist_ok=True)


def gpu_busy(g):
    me = os.getpid()
    for d in os.listdir("/proc"):
        if not d.isdigit() or int(d) == me:
            continue
        try:
            c = open(f"/proc/{d}/cmdline", "rb").read().split(b"\0")
        except OSError:
            continue
        if any(x.endswith(b"verify.py") for x in c) and b"--gpu" in c and c[c.index(b"--gpu") + 1] == str(g).encode():
            return True
    return False


def worker(g):
    while True:
        with lock:
            if not q:
                return
            n = q.pop(0)
        while gpu_busy(g):                     # a verify.py job of another sweep still on this GPU
            time.sleep(30)
        t0 = time.time()
        with open(f"{LOG}/{n}.{a.log}.log", "w") as f:
            subprocess.run([sys.executable, f"{os.path.dirname(os.path.abspath(__file__))}/verify.py", n, "--stages", "trt", "--gpu", g] + (["--trt", a.trt] if a.trt else []) + (["--force", "trt"] if a.force else []), stdout=f, stderr=subprocess.STDOUT)
        with lock:
            print(f"{time.strftime('%H:%M:%S')} gpu{g} {n} {time.time() - t0:.0f}s, {len(q)} left", flush=True)


ts = [threading.Thread(target=worker, args=(g,)) for g in a.gpus.split(",")]
for t in ts:
    t.start()
for t in ts:
    t.join()
print("SWEEP_DONE", flush=True)
