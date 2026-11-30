#!/usr/bin/env python3
"""Sequential stage times (pipeline off) of every model x configuration x inference batch 1 / 8 (restartable).

    bench_times.py --bin <binaries dir> --gpus 8,9 [--n 500] [names ...]
The validator with DARKNET_VALID_PIPELINE=0: load -> network -> boxes / NMS / JSON one after the other, so each stage time
is its real cost (with the default pipeline, post-processing overlaps the next batch). pre = network resize + image load /
resize / letterbox, infer = network (upload, forward, download), post = boxes + NMS + JSON + write, total = wall time, all
ms per image over the first n val2017 images. Results: results/xver/times_seq/<model>.json.
"""
import argparse, json, os, re, subprocess, sys, threading, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models as M  # noqa: E402

R = M.ROOT; OUT = f"{R}/results/xver/times_seq"; LD = M.LD_PATH; PYE = M.PY_EVAL
ap = argparse.ArgumentParser(); ap.add_argument("names", nargs="*"); ap.add_argument("--bin", required=True)
ap.add_argument("--gpus", default="0"); ap.add_argument("--n", type=int, default=500)
a = ap.parse_args(); os.makedirs(OUT, exist_ok=True)
NATIVE = {"dn_fp32": ("gpu32", {"DARKNET_TF32": "0"}), "dn_tf32": ("gpu32", {"DARKNET_TF32": "1"}), "dn_fp16": ("gpu16", {})}
TRT = [f"t{v}_{p}" for v in (10, 11) for p in ("fp32", "tf32", "fp16", "int8")]
PAT = re.compile(r"valid time per image \(ms\): resize ([\d.]+), load ([\d.]+), predict ([\d.]+), boxes\+nms\+json ([\d.]+), write ([\d.]+); total ([\d.]+)")


def paths(m):
    return (m["repo"], m["url"]) if m["family"] == "native" else (f"{R}/weights_xver/dn/{m['name']}.cfg", f"{R}/weights_xver/dn/{m['name']}.weights")


def one(m, key, b, g, binary, extra_args, extra_env):
    n = m["name"]; cfg, wts = paths(m); tag = f"seq_{key}_b{b}_{n}"
    menv = [e for e in m.get("env", "").split() if not e.startswith("DARKNET_RECT_INFER_BATCH=")]
    bv = "DARKNET_RECT_INFER_BATCH" if "-rect" in (m["dn"] or "") else "DARKNET_VALID_BATCH"
    env = [f"CUDA_VISIBLE_DEVICES={g}", f"LD_LIBRARY_PATH={LD}", f"{bv}={b}", "DARKNET_VALID_TIME=1", "DARKNET_VALID_PIPELINE=0"] + menv + [f"{k}={v}" for k, v in extra_env.items()]
    cmd = [PYE, f"{M.REPO}/tools_upgrade/coco_eval.py", "--darknet", binary, "--model", n, "--cfg", cfg, "--weights", wts, "--tag", tag,
           "--out-root", f"{OUT}/coco", "--n", str(a.n), "--darknet-args", ((m["dn"] + " ") if m["dn"] else "") + extra_args]
    for e in env:
        cmd += ["--env", e]
    d = f"{OUT}/coco/{tag}/{n}_n{a.n}" if a.n else f"{OUT}/coco/{tag}/{n}"
    for attempt in range(2):
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=dict(os.environ, DN_WORK_ROOT=R))
        lp = f"{d}/darknet.log"
        lg = open(lp, errors="replace").read() if os.path.exists(lp) else ""
        t = PAT.findall(lg)
        if t:
            rs, ld, pr, po, wr, to = map(float, t[-1]); ib = re.findall(r"inference batch (\d+)", lg)
            for f in ("coco_results.json", "valid.txt"):
                if os.path.exists(f"{d}/{f}"):
                    os.remove(f"{d}/{f}")
            return dict(pre_ms=round(rs + ld, 3), infer_ms=pr, post_ms=round(po + wr, 3), total_ms=to, infer_batch=int(ib[-1]) if ib else None)
        if attempt == 0:
            time.sleep(60)
    e = [x for x in lg.splitlines() if re.search("rror", x)]
    return dict(error=(e[-1] if e else "no timing line")[:200])


def run_model(m, g):
    n = m["name"]; rp = f"{OUT}/{n}.json"; res = json.load(open(rp)) if os.path.exists(rp) else {}
    jobs = [(k, f"{a.bin}/{bk}/darknet", "", ee) for k, (bk, ee) in NATIVE.items()]
    if m["size"] < 1536:
        for k in TRT:
            eng = f"{R}/weights_xver/trt/{n}.t{k[1:3]}.{k.split('_')[1]}.engine"
            if os.path.exists(eng):
                jobs.append((k, f"{a.bin}/devT{k[1:3]}/darknet", f"-trt {eng}", {}))
    for k, binary, ex, ee in jobs:
        for b in (1, 8):
            kb = f"{k}_b{b}"
            if kb in res and "error" not in res[kb]:
                continue
            res[kb] = one(m, k, b, g, binary, ex, ee)
            with open(rp + ".tmp", "w") as f:
                json.dump(res, f, indent=1)
            os.replace(rp + ".tmp", rp)


q = [M.get(x) for x in (a.names or [m["name"] for m in M.MODELS])]; lock = threading.Lock(); N = len(q)


def worker(g):
    while True:
        with lock:
            if not q:
                return
            m = q.pop(0)
        t0 = time.time()
        try:
            run_model(m, g); msg = "ok"
        except Exception as ex:
            msg = f"EXC {ex}"
        with lock:
            print(f"{time.strftime('%m-%d %H:%M:%S')} gpu{g} {m['name']} {time.time() - t0:.0f}s {msg}, {len(q)} left of {N}", flush=True)


ts = [threading.Thread(target=worker, args=(g,)) for g in a.gpus.split(",")]
[t.start() for t in ts]; [t.join() for t in ts]
print("TIMES_DONE", flush=True)
