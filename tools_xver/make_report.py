#!/usr/bin/env python3
"""docs/XVER_TRT_RESULTS.md, docs/XVER_SPEED.md and docs/xver_matrix.csv from the result files:
results/xver/<model>/result.json (verify.py), results/xver/matrix/<model>.json (bench_matrix.py: AP at inference batch 1 / 8),
results/xver/times_seq/<model>.json (bench_times.py: sequential stage times), results/xver/attn_bench/*.json (bench_models.py)."""
import csv, glob, json, os, statistics, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models as M  # noqa: E402

R = M.ROOT; X = f"{R}/results/xver"; D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs")
CF = ["dn_fp32", "dn_tf32", "dn_fp16"] + [f"t{v}_{p}" for v in (10, 11) for p in ("fp32", "tf32", "fp16", "int8")]
NAME = {"dn_fp32": "darknet FP32", "dn_tf32": "darknet TF32", "dn_fp16": "darknet FP16", **{f"t{v}_{p}": f"TRT {v} {p.upper()}" for v in (10, 11) for p in ("fp32", "tf32", "fp16", "int8")}}
TOL = {"fp32": .05, "tf32": .05, "fp16": .1, "int8": 3.0}
ld = lambda p: json.load(open(p)) if os.path.exists(p) else {}  # noqa: E731
res = {m["name"]: ld(f"{X}/{m['name']}/result.json") for m in M.MODELS}
mat = {m["name"]: ld(f"{X}/matrix/{m['name']}.json") for m in M.MODELS}
seq = {m["name"]: ld(f"{X}/times_seq/{m['name']}.json") for m in M.MODELS}
attn = {}
for f in sorted(glob.glob(f"{X}/attn_bench/*.json")):
    attn.update(json.load(open(f)))
fmt = lambda v, n=2: "-" if v is None else f"{v:.{n}f}"  # noqa: E731


def passes(cfg, ap, dn):
    p = cfg.split("_")[1]
    return ap >= dn - TOL[p] if p == "int8" else abs(ap - dn) <= TOL[p]


# ---------------- CSV (everything)
rows = []
for m in M.MODELS:
    n = m["name"]; dn = res[n].get("dn_ap")
    for c in CF:
        for b in (1, 8):
            k = f"{c}_b{b}"; a = mat[n].get(k, {}); s = seq[n].get(k, {})
            if not a and not s:
                continue
            rows.append(dict(model=n, group=m["group"], size=m["size"] or "", config=c, batch=b, official_ap=res[n].get("ref_ap"), darknet_ap=dn,
                             ap=a.get("ap"), ap50=a.get("ap50"), infer_batch=a.get("infer_batch"), error=a.get("error") or s.get("error") or "",
                             pre_ms=s.get("pre_ms"), infer_ms=s.get("infer_ms"), post_ms=s.get("post_ms"), total_ms=s.get("total_ms"),
                             pipelined_total_ms=(round(1000 / a["img_s"], 3) if a.get("img_s") else None)))
with open(f"{D}/xver_matrix.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

# ---------------- TensorRT accuracy
L = ["# TensorRT export results", "",
     "Every darknet model (except P7) is built into TensorRT 10.16 and 11.4 FP32 / TF32 / FP16 / INT8 engines with `darknet trt build`, "
     "and its COCO val2017 AP is measured with `detector valid -trt <engine>` (the same pre- and post-processing code as darknet), "
     "once at inference batch 1 and once at batch 8. The darknet rows are native darknet inference under the same protocol "
     "(FP32 / TF32 build and FP16 build). Building and usage: [`XVER_GUIDE.md`](XVER_GUIDE.md).", "",
     "Pass criteria (relative to the darknet AP): FP32 / TF32 ±0.05, FP16 ±0.1, INT8 no collapse (at most 3 lower).", "", "## Summary", "",
     "| Configuration | Models | Pass (batch 1) | Pass (batch 8) | Mean difference (batch 1) | Worst (batch 1) | Max batch 1 / 8 AP difference |", "|---|---|---|---|---|---|---|"]
for c in CF:
    d1, d8, ok1, ok8, bb, nm = [], [], 0, 0, [], 0
    for m in M.MODELS:
        n = m["name"]; dn = res[n].get("dn_ap"); a1, a8 = mat[n].get(f"{c}_b1", {}), mat[n].get(f"{c}_b8", {})
        if c.startswith("t") and m["size"] >= 1536 or dn is None:
            continue
        nm += 1
        if "ap" in a1:
            d1.append(a1["ap"] - dn); ok1 += passes(c, a1["ap"], dn)
        if "ap" in a8:
            d8.append(a8["ap"] - dn); ok8 += passes(c, a8["ap"], dn)
        if "ap" in a1 and "ap" in a8:
            bb.append(abs(a1["ap"] - a8["ap"]))
    L.append(f"| {NAME[c]} | {nm} | {ok1} | {ok8} | {statistics.mean(d1):+.3f} | {min(d1):+.3f} | {max(bb):.3f} |")
L += ["", "## Known limitations", "",
      "- **P7 (yolov4-p7, 1536) is outside the TensorRT scope**: neither TensorRT 10 nor 11 implements its 1280-channel stride-2 "
      "convolution (native darknet inference works, AP 55.08); native batch 8 runs out of memory on a 97 GB GPU (batch 1 works).",
      "- **yolov6n6 INT8**: about 3.0 AP lower with both TensorRT 10 and 11 (the re-parameterized RepVGG structure does not suit "
      "post-training quantization; the official INT8 models need RepOpt / QAT).",
      "- **TensorRT 10 INT8**: kernels are selected for the engine's maximum batch (selected at batch 1, some 1280 models compute every "
      "image after the first one wrongly at batch 8); when an explicit Q/DQ graph has no implementation, implicit INT8 (dynamic ranges) "
      "is used instead. Every engine passes the batch consistency check (8 copies of one image give identical outputs).",
      "- INT8 quantization: CNN convolutions in INT8, attention / token layers and prediction convolutions in FP16; on a collapse "
      "(more than 3 AP below darknet) a more conservative quantization level is used automatically.",
      "- In FP16 engines the attention logits / softmax and the q / k projections are computed in FP32 (no overflow), and constants "
      "are clamped to ±65504.", "",
      "## Per model (AP, batch 1; every batch 8 result is within 0.05 of batch 1, all numbers in `xver_matrix.csv`)", "",
      "| Family | Model | Official | darknet FP32 | FP16 | " + " | ".join(NAME[c].replace("TRT ", "T") for c in CF[3:]) + " |",
      "|---|---|---|---|---|" + "---|" * 8]
for m in M.MODELS:
    n = m["name"]; g = lambda c: mat[n].get(f"{c}_b1", {}).get("ap")  # noqa: E731
    L.append(f"| {m['group']} | {n} | {fmt(res[n].get('ref_ap'))} | {fmt(g('dn_fp32'))} | {fmt(g('dn_fp16'))} | " + " | ".join(fmt(g(c)) for c in CF[3:]) + " |")
open(f"{D}/XVER_TRT_RESULTS.md", "w").write("\n".join(L) + "\n")

# ---------------- speed
S = ["# Speed (batch 1 / batch 8)", "",
     "RTX PRO 6000 Blackwell (SM120), ms per image. **Sequential times**: `tools_xver/bench_times.py` with the parallel pipeline off "
     "(`DARKNET_VALID_PIPELINE=0`), the first 500 val2017 images, pre-processing → inference → post-processing one after the other; "
     "the three stages add up to the total (within 0.5 %):", "",
     "- Pre-processing = image load, resize / letterbox, network size adjustment (CPU, OpenMP)",
     "- Inference = upload, network forward, download (darknet or TensorRT engine)",
     "- Post-processing = decoding, NMS / top-k, COCO JSON output and file write (CPU)", "- Total = wall-clock time per image", "",
     "The default parallel pipeline of `detector valid` overlaps post-processing with the next batch for a higher throughput; the "
     "pipelined total over all 5000 images (ms per image = 1000 / img/s) is the CSV column `pipelined_total_ms`.", "",
     "**Reading the numbers**: pre- and post-processing run on the CPU, and the CPU and GPU of the measurement machine were shared "
     "with other jobs, so these two columns are very noisy (models of the same structure can differ several-fold at batch 1, e.g. "
     "the post-processing of yolov8s and yolov8n); compare darknet / TensorRT / precisions by the Inference column, whose noise is "
     "about ±5–10 %. Post-processing is lower at batch 8 because the 8 images are decoded in parallel threads. The native cfgs "
     "(YOLOv3 / v4 AlexeyAB) post-process image by image, which takes most of their time.", ""]
for c in CF:
    S += [f"## {NAME[c]}", "", "| Model | Size | b1 pre | b1 infer | b1 post | b1 total | b8 pre | b8 infer | b8 post | b8 total |", "|---|---|---|---|---|---|---|---|---|---|"]
    for m in M.MODELS:
        n = m["name"]; t1, t8 = seq[n].get(f"{c}_b1", {}), seq[n].get(f"{c}_b8", {})
        if not t1 and not t8:
            continue
        cells = lambda t: " | ".join(fmt(t.get(k)) for k in ("pre_ms", "infer_ms", "post_ms", "total_ms")) if "total_ms" in t else "- | - | - | " + ("OOM" if "memory" in t.get("error", "") else "-")  # noqa: E731
        S.append(f"| {n} | {m['size'] or 'cfg'} | {cells(t1)} | {cells(t8)} |")
    S.append("")
if attn:
    S += ["## Attention backends (network forward only, native darknet)", "",
          "`tools_xver/bench_models.py`: whole-model forward (including upload / download), median of 100 runs, ms per image "
          "(batch 8 = batch time / 8); auto = the per-layer choice after timing every backend (the default). For ViT-type models "
          "(ECDet, the large DEIMv2) auto is 1.4–1.8× faster than generic, for RF-DETR 1.1–1.4×, for the other families within "
          "about 10%; small models (3–6 ms in total) occasionally show auto about 10% slower than a fixed backend at batch 1, within "
          "the measurement noise of a shared GPU.", ""]
    for pr in ("fp16", "tf32", "fp32"):
        S += [f"### {pr.upper()}", "", "| Model | b1 auto | b1 fa2 | b1 cudnn | b1 generic | b8 auto | b8 fa2 | b8 cudnn | b8 generic |", "|---|---|---|---|---|---|---|---|---|"]
        for m in M.MODELS:
            d = attn.get(m["name"])
            if d:
                S.append(f"| {m['name']} | " + " | ".join(fmt(d.get(f"{be}_{pr}_b{b}"), 3) for b in (1, 8) for be in ("auto", "fa2", "cudnn", "generic")) + " |")
        S.append("")
open(f"{D}/XVER_SPEED.md", "w").write("\n".join(S) + "\n")
print(len(rows), "csv rows;", len(attn), "attention models")
