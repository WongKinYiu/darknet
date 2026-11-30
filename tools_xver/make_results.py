#!/usr/bin/env python3
"""docs/XVER_RESULTS.md from the registry (tools_xver/models.py) and results/xver/<name>/result.json:
a per-group summary and the per-model table (forward check, official AP, darknet AP, difference)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models as M  # noqa: E402

R = M.ROOT
rows, groups = [], {}
for m in M.MODELS:
    p = f"{R}/results/xver/{m['name']}/result.json"
    r = json.load(open(p)) if os.path.exists(p) else {}
    fw = r.get("fwd", "")
    fwd = "n/a" if m["family"] == "native" else ("pass" if r.get("fwd_pass") else "FAIL")
    e = ""
    if "head max rel error" in fw:
        e = fw.split("head max rel error")[1].split()[0]
    ref, dn = r.get("ref_ap"), r.get("dn_ap")
    d = round(dn - ref, 3) if ref is not None and dn is not None else None
    rows.append((m["group"], m["name"], m["size"] or "cfg", fwd, e, ref, dn, d))
    g = groups.setdefault(m["group"], dict(n=0, ok=0, d=[]))
    g["n"] += 1
    g["ok"] += fwd in ("pass", "n/a") and d is not None
    if d is not None:
        g["d"].append(d)

f = lambda v: "-" if v is None else (f"{v:+.3f}" if isinstance(v, float) and v != round(v, 1) or isinstance(v, float) else str(v))  # noqa: E731
out = ["# Cross-version inference: verification results", "",
       "For every model: a layer-by-layer comparison of darknet (FP32 build, generic attention) with the official PyTorch / Paddle "
       "code on the same input (rel error = max error / max(1, max absolute reference value)), and the COCO val2017 AP of the "
       "official repository's evaluation vs darknet `detector valid` (FP16 build, automatically selected attention backend), both "
       "scored with pycocotools. Evaluation protocols: [`XVER_GUIDE.md`](XVER_GUIDE.md).", "",
       "TensorRT export results: [`XVER_TRT_RESULTS.md`](XVER_TRT_RESULTS.md); batch 1 / 8 speed and per-stage times: "
       "[`XVER_SPEED.md`](XVER_SPEED.md).", "",
       f"{len(rows)} models in total; {sum(g['ok'] for g in groups.values())} pass the forward check and have both APs measured.", "",
       "## Per family", "", "| Family | Models | Forward pass + AP | AP difference (darknet − official) range | Mean |", "|---|---|---|---|---|"]
for k, g in groups.items():
    d = g["d"]
    rng = f"{min(d):+.3f} … {max(d):+.3f}" if d else "-"
    out.append(f"| {k} | {g['n']} | {g['ok']} | {rng} | {sum(d) / len(d):+.3f} |" if d else f"| {k} | {g['n']} | {g['ok']} | - | - |")
out += ["", "## All models", "", "| Family | Model | Size | Forward | Forward error | Official AP | darknet AP | Difference |", "|---|---|---|---|---|---|---|---|"]
for g, n, s, fwd, e, ref, dn, d in rows:
    out.append(f"| {g} | {n} | {s} | {fwd} | {e or '-'} | {'-' if ref is None else f'{ref:.3f}'} | {'-' if dn is None else f'{dn:.3f}'} | "
               f"{'-' if d is None else f'{d:+.3f}'} |")
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "XVER_RESULTS.md"), "w").write("\n".join(out) + "\n")
print(len(rows), sum(g["ok"] for g in groups.values()))
