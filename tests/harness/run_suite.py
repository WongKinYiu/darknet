#!/usr/bin/env python3
"""Run dn_harness over every tests/cfg/t_*.cfg in fwd and train mode.

  run_suite.py --harness EXE --out DIR [--gpu] [--only t_pool,...] [--env K=V ...]

Writes DIR/<cfg>.<mode>.bin plus DIR/status.json  {cfg.mode: {"rc":..,"secs":..,"log":..}}.
--kind selects the expected-status rules of tests/cfg/manifest.json: new_* for this fork,
baseline_* for a build of unmodified upstream darknet.
Cross-platform (subprocess only).
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CFG_DIR = HERE.parent / "cfg"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--harness", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--only")
    ap.add_argument("--modes", default="fwd,train,fwdbin",
                    help="fwd, train, fwdbin (forward after calculate_binary_weights; only cfgs with 'xnor' in the name)")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--kind", required=True,
                    help="baseline_cpu | baseline_gpu | new_cpu | new_gpu (selects manifest rules)")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.setdefault("DARKNET_TF32", "0")   # exact FP32: the references are bit-level comparisons
    for kv in a.env:
        k, v = kv.split("=", 1)
        env[k] = v
    cfgs = sorted(CFG_DIR.glob("t_*.cfg"))
    if a.only:
        keep = set(a.only.split(","))
        cfgs = [c for c in cfgs if c.stem in keep]
    man = json.loads((CFG_DIR / "manifest.json").read_text())
    baseline, gpu = a.kind.startswith("baseline"), a.kind.endswith("gpu")
    xfail = man.get("xfail", {}).get(a.kind, {})
    status = {}
    for c in cfgs:
        if baseline and c.stem in man.get("new_only", []):
            print(f"skip {c.stem:<32s} (new_only)"); continue
        if not gpu and c.stem in man.get("gpu_only", []):
            print(f"skip {c.stem:<32s} (gpu_only)"); continue
        for mode in a.modes.split(","):
            if mode == "fwdbin" and "xnor" not in c.stem:
                continue
            key = f"{c.stem}.{mode}"
            dst = out / f"{key}.bin"
            cmd = [a.harness, str(c), str(dst)] + (["--gpu"] if a.gpu else []) + (["--train"] if mode == "train" else []) + (["--binary-weights", "--batch", "1"] if mode == "fwdbin" else [])
            t0 = time.time()
            try:
                p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=a.timeout)
                rc, log = p.returncode, p.stdout.decode(errors="replace")
                if rc == 0 and "DUMP_COMPLETE" not in log:
                    rc = -998     # exited 0 without finishing the dump
            except subprocess.TimeoutExpired:
                rc, log = -999, "TIMEOUT"
            exp = xfail.get(key) or xfail.get(c.stem)
            res = ("ok" if rc == 0 else "ERR") if not exp else ("XFAIL" if rc != 0 else "XPASS")
            if res == "ERR" and baseline and "DUMP_COMPLETE" in log:
                # data is valid; only teardown failed (upstream free_network calls cudaFree on a
                # host-allocated workspace when workspace_size == 0). Not allowed for new builds.
                res, exp = "CLEANUP", "free_network cuda_free(host workspace)"
            status[key] = dict(rc=rc, result=res, expected_fail=exp, secs=round(time.time() - t0, 2), log_tail=log[-1500:])
            print(f"{res:5s} {key:<32s} rc={rc} {status[key]['secs']}s" + (f"  [{exp}]" if exp else ""), flush=True)
    (out / "status.json").write_text(json.dumps(status, indent=1))
    bad = [k for k, v in status.items() if v["result"] in ("ERR", "XPASS")]
    print(f"{len(status) - len(bad)}/{len(status)} runs ok" + (f"; failed: {', '.join(bad)}" if bad else ""))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
