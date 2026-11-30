#!/usr/bin/env python3
"""Whole-model reference dumps: per-layer forward outputs of real models on real images.

  run_models.py --harness EXE --out DIR --darknet-root DIR --weights-dir DIR
                [--cfg-dir DIR] [--gpu] [--models a,b] [--images a.jpg,b.jpg] [--env K=V]

  --darknet-root  darknet tree; <cfg>.cfg is taken from its cfg/ directory, the default image is data/dog.jpg
  --weights-dir   directory with <model>.weights for every model in --models
  --cfg-dir       optional directory searched for <model>.cfg before <darknet-root>/cfg
"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path

MODELS = ["yolov3", "yolov3-tiny", "yolov4", "yolov4-tiny", "yolov4-csp", "yolov4x-mish",
          "yolov4-p6", "yolov7-tiny", "yolov7"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--harness", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--darknet-root", required=True, help="tree whose cfg/ (and data/dog.jpg) is used")
    ap.add_argument("--weights-dir", required=True, help="directory with <model>.weights")
    ap.add_argument("--cfg-dir", help="directory searched for <model>.cfg before <darknet-root>/cfg")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--images", help="comma list of images (default: <darknet-root>/data/dog.jpg)")
    ap.add_argument("--env", action="append", default=[])
    a = ap.parse_args()
    root = Path(a.darknet_root)
    images = a.images or str(root / "data" / "dog.jpg")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ); env.setdefault("DARKNET_TF32", "0"); env.update(kv.split("=", 1) for kv in a.env)
    status = {}
    for m in a.models.split(","):
        cfg = Path(a.cfg_dir) / f"{m}.cfg" if a.cfg_dir else None
        if cfg is None or not cfg.exists():
            cfg = root / "cfg" / f"{m}.cfg"
        for img in images.split(","):
            key = f"{m}.{Path(img).stem}"
            cmd = [a.harness, str(cfg), str(out / f"{key}.bin"), "--batch", "1",
                   "--weights", str(Path(a.weights_dir) / f"{m}.weights"), "--image", img] + (["--gpu"] if a.gpu else [])
            t0 = time.time()
            p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            log = p.stdout.decode(errors="replace")
            ok = "DUMP_COMPLETE" in log
            status[key] = dict(rc=p.returncode, result="ok" if ok and p.returncode == 0 else ("CLEANUP" if ok else "ERR"),
                               secs=round(time.time() - t0, 1), cfg=str(cfg), log_tail=log[-800:])
            print(f"{status[key]['result']:7s} {key:<28s} {status[key]['secs']}s", flush=True)
    (out / "status.json").write_text(json.dumps(status, indent=1))
    sys.exit(0 if all(v["result"] != "ERR" for v in status.values()) else 1)


if __name__ == "__main__":
    main()
