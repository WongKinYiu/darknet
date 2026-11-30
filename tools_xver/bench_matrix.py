#!/usr/bin/env python3
"""COCO val2017 accuracy and speed of every model at inference batch 1 and 8 (one result JSON per model, restartable).

    bench_matrix.py --bin <binaries dir> --gpus 8,9 [names ...]
Configurations: darknet FP32 / TF32 / FP16 (auto attention backend) + TensorRT 10 / 11 x FP32 / TF32 / FP16 / INT8.
<binaries dir> holds gpu32/, gpu16/ and devT10/, devT11/ builds (tools_xver/build.sh). The FP32 / TF32 engines are rebuilt
once with the given TensorRT builds before they are evaluated. predict_ms = network time per image (upload, forward,
download) from the validator; img_s = end to end. P7 models (1536 inputs): darknet only.
"""
import argparse, json, os, re, subprocess, sys, threading, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models as M  # noqa: E402

R = M.ROOT; OUT = f"{R}/results/xver/matrix"; LD = M.LD_PATH; PYE = M.PY_EVAL
ap = argparse.ArgumentParser(); ap.add_argument("names", nargs="*"); ap.add_argument("--bin", required=True); ap.add_argument("--gpus", default="0")
a = ap.parse_args()
os.makedirs(OUT, exist_ok=True)
NATIVE = {"dn_fp32": ("gpu32", {"DARKNET_TF32": "0"}), "dn_tf32": ("gpu32", {"DARKNET_TF32": "1"}), "dn_fp16": ("gpu16", {})}
TRT = [f"t{v}_{p}" for v in (10, 11) for p in ("fp32", "tf32", "fp16", "int8")]


def paths(m):
    if m["family"] == "native":
        return m["repo"], m["url"]
    return f"{R}/weights_xver/dn/{m['name']}.cfg", f"{R}/weights_xver/dn/{m['name']}.weights"


def save(p, d):
    with open(p + ".tmp", "w") as f:
        json.dump(d, f, indent=1)
    os.replace(p + ".tmp", p)


def evaluate(m, key, b, g, binary, extra_args, extra_env):
    n = m["name"]; cfg, wts = paths(m); tag = f"{key}_b{b}_{n}"
    menv = [e for e in m.get("env", "").split() if not e.startswith("DARKNET_RECT_INFER_BATCH=")]
    bv = "DARKNET_RECT_INFER_BATCH" if "-rect" in (m["dn"] or "") else "DARKNET_VALID_BATCH"
    env = [f"CUDA_VISIBLE_DEVICES={g}", f"LD_LIBRARY_PATH={LD}", f"{bv}={b}", "DARKNET_VALID_TIME=1"] + menv + [f"{k}={v}" for k, v in extra_env.items()]
    cmd = [PYE, f"{M.REPO}/tools_upgrade/coco_eval.py", "--darknet", binary, "--model", n, "--cfg", cfg, "--weights", wts, "--tag", tag,
           "--out-root", f"{OUT}/coco", "--darknet-args", ((m["dn"] + " ") if m["dn"] else "") + extra_args]
    for e in env:
        cmd += ["--env", e]
    d = f"{OUT}/coco/{tag}/{n}"
    for attempt in range(2):
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=dict(os.environ, DN_WORK_ROOT=R))
        sp = f"{d}/summary.json"
        if p.returncode == 0 and os.path.exists(sp):
            s = json.load(open(sp)); lg = open(f"{d}/darknet.log", errors="replace").read()
            t = re.search(r"valid time per image \(ms\):.*?load ([\d.]+), predict ([\d.]+), boxes\+nms\+json ([\d.]+)", lg)
            ib = re.findall(r"inference batch (\d+)", lg)
            r = dict(ap=s["AP"], ap50=s["AP50"], ap75=s.get("AP75"), img_s=s.get("img_per_s"), infer_batch=int(ib[-1]) if ib else None)
            if t:
                r.update(load_ms=float(t.group(1)), predict_ms=float(t.group(2)), post_ms=float(t.group(3)))
            for f in ("coco_results.json", "valid.txt"):
                if os.path.exists(f"{d}/{f}"):
                    os.remove(f"{d}/{f}")
            return r
        if attempt == 0:
            time.sleep(60)            # one retry (a transient out-of-memory on a shared GPU)
    lg = open(f"{d}/darknet.log", errors="replace").read() if os.path.exists(f"{d}/darknet.log") else p.stdout
    e = [x for x in lg.splitlines() if re.search("rror", x)]
    return dict(error=(e[-1] if e else lg[-200:])[:200])


def run_model(m, g):
    n = m["name"]; rp = f"{OUT}/{n}.json"; res = json.load(open(rp)) if os.path.exists(rp) else {}
    cfg, wts = paths(m); tr = res.setdefault("rebuilt", {})
    for key, (bk, ee) in NATIVE.items():
        for b in (1, 8):
            k = f"{key}_b{b}"
            if k not in res or "error" in res[k]:
                res[k] = evaluate(m, key, b, g, f"{a.bin}/{bk}/darknet", "", ee); save(rp, res)
    if m["size"] >= 1536:
        return
    for key in TRT:
        v, p = key[1:3], key.split("_")[1]; eng = f"{R}/weights_xver/trt/{n}.t{v}.{p}.engine"; binary = f"{a.bin}/devT{v}/darknet"
        if p in ("fp32", "tf32") and key not in tr:
            mb = "8" if m["size"] >= 1280 else "32"
            b = subprocess.run([binary, "trt", "build", cfg, wts, eng + ".mx", "-precision", p, "-maxbatch", mb], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               env=dict(os.environ, CUDA_VISIBLE_DEVICES=g, LD_LIBRARY_PATH=LD))
            if b.returncode == 0 and os.path.exists(eng + ".mx"):
                os.replace(eng + ".mx", eng); tr[key] = True
            else:
                tr[key] = False
            save(rp, res)
        for b in (1, 8):
            k = f"{key}_b{b}"
            if k in res and "error" not in res[k]:
                continue
            res[k] = evaluate(m, key, b, g, binary, f"-trt {eng}", {}) if os.path.exists(eng) else dict(error="no engine"); save(rp, res)


names = a.names or [m["name"] for m in M.MODELS]
q = [M.get(n) for n in names]; lock = threading.Lock(); N = len(q)


def worker(g):
    while True:
        with lock:
            if not q:
                return
            m = q.pop(0)
        t0 = time.time()
        try:
            run_model(m, g)
            msg = "ok"
        except Exception as ex:
            msg = f"EXC {ex}"
        with lock:
            print(f"{time.strftime('%m-%d %H:%M:%S')} gpu{g} {m['name']} {time.time() - t0:.0f}s {msg}, {len(q)} left of {N}", flush=True)


ts = [threading.Thread(target=worker, args=(g,)) for g in a.gpus.split(",")]
[t.start() for t in ts]; [t.join() for t in ts]
print("MATRIX_DONE", flush=True)
