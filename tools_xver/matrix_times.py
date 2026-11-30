#!/usr/bin/env python3
"""Per-image stage times of the batch 1 / 8 matrix, from the validator logs (results/xver/matrix/coco/<tag>/<model>/darknet.log).

    matrix_times.py [--out times.json]
pre = network resize + image load / resize / letterbox; infer = network (upload, forward, download);
post = boxes + NMS + JSON + write; total = measured wall time per image (validator loop). All in ms per image.
"""
import argparse, glob, json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xv_paths import ROOT  # noqa: E402

R = f"{ROOT}/results/xver/matrix"
PAT = re.compile(r"valid time per image \(ms\): resize ([\d.]+), load ([\d.]+), predict ([\d.]+), boxes\+nms\+json ([\d.]+), write ([\d.]+); total ([\d.]+)")
ap = argparse.ArgumentParser(); ap.add_argument("--out", default=f"{R}/times.json"); a = ap.parse_args()
out = {}; miss = []
for f in glob.glob(f"{R}/coco/*/*/darknet.log"):
    tag, model = f.split("/")[-3:-1]
    key = tag[:-(len(model) + 1)]
    m = PAT.findall(open(f, errors="replace").read())
    if not m:
        miss.append(tag); continue
    rs, ld, pr, po, wr, to = map(float, m[-1])
    out.setdefault(model, {})[key] = dict(pre_ms=round(rs + ld, 2), infer_ms=pr, post_ms=round(po + wr, 2), total_ms=to)
json.dump(out, open(a.out, "w"), indent=1)
r = [abs(v["pre_ms"] + v["infer_ms"] + v["post_ms"] - v["total_ms"]) / max(v["total_ms"], 1e-6) for d in out.values() for v in d.values()]
print(f"{len(r)} runs, {len(out)} models, no timing line: {len(miss)}; |pre + infer + post - total| / total: median {sorted(r)[len(r) // 2]:.4f}, max {max(r):.4f}")
