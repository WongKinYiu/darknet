#!/usr/bin/env python3
"""Run `darknet detector valid` for one model and score it with pycocotools.

Cross-platform (Linux / Windows): only uses subprocess + pathlib.

Data: either --coco-dir (plain COCO 2017 layout, val2017 only) or the darknet-format lists under
<work root>/data made by make_darknet_coco.py (work root = $DN_WORK_ROOT, else the repository root):
  data/coco/val2017.txt, data/annotations/instances_val2017.json, weights in <work root>/weights/.
The optional sets minival5k / val2017_clean need data/coco/<set>.txt and
data/annotations/instances_<set>.json prepared by the user.

Example:
  python coco_eval.py --darknet ./darknet --model yolov4 --tag gpu_fp16 \
      --coco-dir /data/coco --weights yolov4.weights --env CUDA_VISIBLE_DEVICES=0
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

# work root (results/, weights/, data/): $DN_WORK_ROOT, else the parent of this script's directory
ROOT = Path(os.environ.get("DN_WORK_ROOT", Path(__file__).resolve().parent.parent))
DATA = ROOT / "data"
ANN_VAL = DATA / "annotations" / "instances_val2017.json"
# evaluation sets: name -> (image list, annotation json).
# Weights trained on COCO 2014 trainval35k have seen most of val2017; use minival5k (COCO 2014 5k minival) for them.
SETS = {
    "val2017": (DATA / "coco" / "val2017.txt", ANN_VAL),
    "minival5k": (DATA / "coco" / "minival5k.txt", DATA / "annotations" / "instances_minival5k.json"),
    "val2017_clean": (DATA / "coco" / "val2017_clean.txt", DATA / "annotations" / "instances_val2017_clean.json"),
}

MODELS = [
    "yolov3", "yolov3-spp", "yolov3-tiny",
    "yolov4", "yolov4_new", "yolov4-tiny",
    "yolov4-csp", "yolov4-csp-swish", "yolov4-csp-x-swish", "yolov4-csp-s-mish",
    "yolov4-csp-x-mish", "yolov4x-mish", "yolov4-p5", "yolov4-p6",
    "yolov7-tiny", "yolov7", "yolov7x",
]


def write_list(n, out, lst=SETS["val2017"][0]):
    imgs = Path(lst).read_text().split()
    if n:
        imgs = imgs[:n]          # sorted by file name -> deterministic subset
    out.write_text("\n".join(imgs) + "\n")
    return [int(Path(p).stem) for p in imgs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--darknet", required=True, help="path to darknet executable")
    ap.add_argument("--model", required=True)
    ap.add_argument("--cfg", help="cfg path (default: <darknet dir>/cfg/<model>.cfg)")
    ap.add_argument("--weights", help="default: weights/<model>.weights")
    ap.add_argument("--tag", required=True, help="results sub-directory name, e.g. gpu_fp16")
    ap.add_argument("--n", type=int, default=0, help="first N images (0 = all 5000)")
    ap.add_argument("--set", default="val2017", choices=sorted(SETS))
    ap.add_argument("--size", type=int, default=0, help="override network width/height")
    ap.add_argument("--env", action="append", default=[], help="KEY=VALUE for the darknet process")
    ap.add_argument("--coco-dir", help="plain COCO layout (val2017/*.jpg, annotations/instances_val2017.json); "
                                       "overrides the darknet-format lists, val2017 only")
    ap.add_argument("--names", help="coco.names (default: <darknet dir>/cfg/coco.names)")
    ap.add_argument("--out-root", help="results root (default: <work root>/results/coco)")
    ap.add_argument("--darknet-args", default="", help="extra arguments for `darknet detector valid`, e.g. "
                    "'-nms 0.65 -greedy_nms -max_det 300' (official YOLOv7 protocol)")
    a = ap.parse_args()
    if a.coco_dir:
        cd = Path(a.coco_dir).resolve()
        lst = Path(a.out_root or ROOT / "results" / "coco") / "_val2017_from_coco_dir.txt"
        lst.parent.mkdir(parents=True, exist_ok=True)
        lst.write_text("\n".join(str(p) for p in sorted((cd / "val2017").glob("*.jpg"))) + "\n")
        SETS["val2017"] = (lst, cd / "annotations" / "instances_val2017.json")
        if a.set != "val2017":
            sys.exit("--coco-dir supports --set val2017 only")

    dn = Path(a.darknet).resolve()
    cfg = Path(a.cfg).resolve() if a.cfg else dn.parent / "cfg" / f"{a.model}.cfg"
    weights = Path(a.weights).resolve() if a.weights else ROOT / "weights" / f"{a.model}.weights"
    name = a.model + (f"_{a.size}" if a.size else "") + (f"_n{a.n}" if a.n else "") \
        + ("" if a.set == "val2017" else f"_{a.set}")
    out = Path(a.out_root or ROOT / "results" / "coco") / a.tag / name
    out.mkdir(parents=True, exist_ok=True)

    if a.size:   # make a resized copy of the cfg (only the first width/height in [net])
        lines, done = [], set()
        for ln in cfg.read_text().splitlines():
            k = ln.split("=")[0].strip()
            if k in ("width", "height") and k not in done:
                ln, _ = f"{k}={a.size}", done.add(k)
            lines.append(ln)
        cfg = out / cfg.name
        cfg.write_text("\n".join(lines) + "\n")

    ids = write_list(a.n, out / "valid.txt", SETS[a.set][0])
    data = out / "coco.data"
    data.write_text(
        f"classes=80\nvalid={out / 'valid.txt'}\nnames={Path(a.names).resolve() if a.names else (DATA / 'coco' / 'coco.names' if (DATA / 'coco' / 'coco.names').exists() else dn.parent / 'cfg' / 'coco.names')}\n"
        f"results={out}\neval=coco\n")

    env = dict(os.environ)
    for kv in a.env:
        k, v = kv.split("=", 1)
        env[k] = v
    cmd = [str(dn), "detector", "valid", str(data), str(cfg), str(weights), "-dont_show"] + a.darknet_args.split()
    t0 = time.time()
    with open(out / "darknet.log", "w") as log:
        rc = subprocess.call(cmd, cwd=dn.parent, env=env, stdout=log, stderr=subprocess.STDOUT)
    wall = time.time() - t0
    res = out / "coco_results.json"
    if rc != 0 or not res.exists():
        print(f"[{a.tag}] {name}: darknet failed rc={rc}, see {out / 'darknet.log'}")
        sys.exit(1)

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(SETS[a.set][1]))
        dt = gt.loadRes(str(res))
        ev = COCOeval(gt, dt, "bbox")
        ev.params.imgIds = ids
        ev.evaluate()
        ev.accumulate()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ev.summarize()
    keys = ["AP", "AP50", "AP75", "APs", "APm", "APl", "AR1", "AR10", "AR100", "ARs", "ARm", "ARl"]
    summary = {k: round(float(v) * 100, 3) for k, v in zip(keys, ev.stats)}
    summary.update(model=a.model, tag=a.tag, eval_set=a.set, size=a.size or None, n_images=len(ids),
                   wall_s=round(wall, 1), img_per_s=round(len(ids) / wall, 2), cmd=cmd)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "cocoeval.txt").write_text(buf.getvalue())
    print(f"[{a.tag}] {name}: AP={summary['AP']:.2f} AP50={summary['AP50']:.2f} "
          f"({len(ids)} imgs, {wall:.0f}s, {summary['img_per_s']} img/s)")


if __name__ == "__main__":
    main()
