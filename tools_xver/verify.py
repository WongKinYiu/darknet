#!/usr/bin/env python3
"""xver verification driver: for each registry model (tools_xver/models.py) download, convert, forward-check (FP32 GPU
build), run the official reference evaluation and the darknet evaluation (release FP16 build), and record the result
in results/xver/<name>/result.json. Stages already done are skipped (delete the stage output to redo it).

    verify.py <name|group|all> [...] --gpu N [--stages dl,conv,fwd,ref,dn] [--force STAGE]
    verify.py --table          the summary table (markdown) of every recorded result
"""
import argparse
import glob
import json
import os
import re
import shlex
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models as M  # noqa: E402

R = M.ROOT
WT = M.REPO
PY, PYE, LD = M.PY, M.PY_EVAL, M.LD_PATH
DN_BIN = os.environ.get("XV_DN_BIN", f"{WT}/darknet")                              # release (FP16) build
FWD_LIB = os.environ.get("XV_FWD_LIB", f"{WT}/build_xver/gpu32/libdarknet.so")     # FP32 build for the forward checks
CONV = {"ultra": "ultra2darknet.py", "v5": "v52darknet.py", "wk9": "ultra2darknet.py", "scaled": "v52darknet.py", "v6": "yolov62darknet.py", "detr": "rtdetr2darknet.py",
        "urtdetr": "ultrartdetr2darknet.py", "rtv3": "rtv32darknet.py", "rfdetr": "rfdetr2darknet.py",
        "v7": "../tools_upgrade/yolov7_pt2darknet.py"}
FAM_DIR = {"ultra": "ultralytics", "v5": "yolov5", "wk9": "yolov9", "scaled": "scaled", "v6": "yolov6", "detr": "rtdetr", "urtdetr": "ultralytics", "rtv3": "rtdetrv3", "rfdetr": "rfdetr", "v7": "yolov7"}

ap = argparse.ArgumentParser()
ap.add_argument("names", nargs="*")
ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--stages", default="dl,conv,fwd,ref,dn")
ap.add_argument("--force", default="")
ap.add_argument("--cpu", action="store_true", help="forward check on the CPU (XV_FWD_LIB = a CPU build): result in fwd_cpu")
ap.add_argument("--trt", default="", help="TensorRT stage: versions x precisions, e.g. 10:fp32,fp16;11:fp16 (default all)")
ap.add_argument("--table", action="store_true")
a = ap.parse_args()


def run(cmd, log, env=None, timeout=7200):
    t0 = time.time()
    with open(log, "w") as fo:
        r = subprocess.run(cmd, shell=isinstance(cmd, str), stdout=fo, stderr=subprocess.STDOUT, env=env, timeout=timeout)
    return r.returncode, time.time() - t0


def tail(log, n=3):
    try:
        return "".join(open(log, errors="replace").readlines()[-n:]).strip()
    except OSError:
        return ""


TRT_TOL = {"fp32": 1e-3, "tf32": 2e-2, "fp16": 5e-2, "int8": 5e-1}   # engine vs darknet FP32 (detection-layer inputs)
# the pass criterion: |AP - darknet AP| (INT8: no collapse, at most 3 AP below)
AP_TOL = {"fp32": 0.05, "tf32": 0.05, "fp16": 0.1, "int8": 3.0}


def trt_stage(m, res, out, cfg, wts, env):
    """TensorRT engines (darknet trt build) per version / precision: output check vs darknet FP32, COCO AP via -trt"""
    name = m["name"]
    spec = a.trt or "10:fp32,tf32,fp16,int8;11:fp32,tf32,fp16,int8"
    tr = res.setdefault("trt", {})
    ed = f"{R}/weights_xver/trt"; os.makedirs(ed, exist_ok=True)
    big = m["size"] >= 1280
    mb = "8" if big else "32"
    force = set(a.force.split(",")) if a.force else set()
    for part in spec.split(";"):
        v, precs = part.split(":")
        dn_bin, lib32 = f"{WT}/build_xver/devT{v}/darknet", f"{WT}/build_xver/devT{v}32/libdarknet.so"
        for p in precs.split(","):
            key = f"t{v}_{p}"
            if key in tr and "ap" in tr[key] and "trt" not in force:
                continue
            r_ = {}
            eng = f"{ed}/{name}.t{v}.{p}.engine"
            extra = []
            if p == "int8":
                cal = f"{ed}/{name}.amax.txt"
                if not os.path.exists(cal):
                    rc, _ = run([f"{WT}/build_xver/devT10/darknet", "trt", "calib", cfg, wts, f"{R}/trt/calib_train2017_512.txt", cal, "-n", "512"], f"{out}/trt_calib.log", env)
                    if rc:
                        r_["error"] = "calib: " + tail(f"{out}/trt_calib.log"); tr[key] = r_; continue
                extra = ["-calib", cal]
            tol = max(TRT_TOL[p], 1e-2) if m["family"] in ("detr", "rfdetr", "rtv3", "urtdetr") else TRT_TOL[p]
            # INT8: quantization levels 0..3 (fewer quantized convolutions) until the engine passes the output check;
            # none passing -> the level with the smallest error
            cands = []
            # FP32: a rebuild when the engine fails the check (TensorRT 10 can pick a wrong tactic when several builds
            # run at once; a rebuild gives a correct engine). TF32 / FP16: the check is informative only (rounding can
            # reorder DETR top-k queries, a large output difference at an unchanged AP) and the criterion is the AP
            # (AP_TOL); INT8: quantization levels
            for ai, ql in enumerate(range(4) if p == "int8" else (0, 0, 0) if p == "fp32" else (0,)):
                e_ = eng + (f".q{ql}" if p == "int8" else f".r{ai}")
                bl, cl = f"{out}/trt_{key}_build.log", f"{out}/trt_{key}_check.log"
                rc, dt = run([dn_bin, "trt", "build", cfg, wts, e_, "-precision", p, "-maxbatch", mb] + extra, bl, dict(env, XV_TRT_QLEVEL=str(ql)))
                if rc or not os.path.exists(e_):
                    if not cands:
                        r_["error"] = "build: " + tail(bl)
                    continue
                r_.pop("error", None)
                bt = open(bl, errors="replace").read()
                mq = re.search(r"qlevel (\d)", bt)
                aq = int(mq.group(1)) if mq else ql
                rc, _ = run([PY, f"{WT}/tools_xver/check_trt.py", lib32, cfg, wts, e_, "--size", str(m["size"] or 0), "--gpu", "0", "--tol", str(tol)],
                            cl, dict(env, DARKNET_TF32="0", DARKNET_ATTN_BACKEND="generic"))
                last = [ln for ln in open(cl, errors="replace") if ln.startswith(("PASS", "FAIL"))]
                chk = last[-1].strip() if last else "FAIL (no result) " + tail(cl)
                me = re.search(r"max rel error ([\d.e+-]+)", chk)
                cands.append(dict(e=e_, ql=aq, dt=dt, chk=chk, ok=rc == 0, err=float(me.group(1)) if me else 1e9,
                                  detr=[ln.strip() for ln in open(cl, errors="replace") if "query-matched" in ln][-1:]))
                if rc == 0 or (p == "int8" and aq >= 3):
                    break
            if not cands:
                tr[key] = r_; json.dump(res, open(f"{out}/result.json", "w"), indent=1); continue
            best = next((c for c in cands if c["ok"]), min(cands, key=lambda c: c["err"]))
            if best["e"] != eng:
                os.replace(best["e"], eng)
            for c in cands:
                if c["e"] != eng and os.path.exists(c["e"]):
                    os.remove(c["e"])
            r_["build_s"] = round(best["dt"]); r_["mb"] = round(os.path.getsize(eng) / 1e6, 1)
            r_["check"] = best["chk"]; r_["check_pass"] = best["ok"]
            if p == "int8":
                r_["qlevel"] = best["ql"]; r_["qtried"] = [(c["ql"], c["ok"], c["err"]) for c in cands]
            def evaluate(engine):
                cmd = [PYE, f"{WT}/tools_upgrade/coco_eval.py", "--darknet", dn_bin, "--model", name, "--cfg", cfg, "--weights", wts,
                       "--tag", f"xvtrt_{key}_{name}", "--env", f"CUDA_VISIBLE_DEVICES={a.gpu}", "--env", f"LD_LIBRARY_PATH={LD}",
                       "--darknet-args", ((m["dn"] + " ") if m["dn"] else "") + f"-trt {engine}"]
                for e_ in m.get("env", "").split():
                    cmd += ["--env", e_]
                rc, _ = run(cmd, f"{out}/trt_{key}_dn.log", dict(os.environ, DN_WORK_ROOT=R))
                sp = f"{R}/results/coco/xvtrt_{key}_{name}/{name}/summary.json"
                return json.load(open(sp)) if rc == 0 and os.path.exists(sp) else None
            s_ = evaluate(eng)
            dn_ap = res.get("dn_ap")
            # INT8: AP-guided quantization level (a collapse, AP more than AP_TOL below darknet, the output check does not
            # always see): rebuild at the next levels until the AP holds; the best AP otherwise
            if p == "int8" and s_ is not None and dn_ap is not None and s_["AP"] < dn_ap - AP_TOL[p] and r_.get("qlevel", 0) < 3:
                tried = [(r_.get("qlevel", 0), s_["AP"])]
                os.replace(eng, eng + ".best"); best_s, best_q, best_chk = s_, r_.get("qlevel", 0), (r_["check"], r_["check_pass"])
                for ql in range(r_.get("qlevel", 0) + 1, 4):
                    bl = f"{out}/trt_{key}_build_q{ql}.log"
                    rc, dt = run([dn_bin, "trt", "build", cfg, wts, eng, "-precision", p, "-maxbatch", mb] + extra, bl, dict(env, XV_TRT_QLEVEL=str(ql)))
                    if rc or not os.path.exists(eng):
                        continue
                    mq = re.search(r"qlevel (\d)", open(bl, errors="replace").read()); aq = int(mq.group(1)) if mq else ql
                    s2 = evaluate(eng)
                    if s2 is None:
                        continue
                    tried.append((aq, s2["AP"]))
                    if s2["AP"] > best_s["AP"]:
                        os.replace(eng, eng + ".best"); best_s, best_q = s2, aq
                        best_chk = ("(AP-guided level, check not re-run)", False)
                    if s2["AP"] >= dn_ap - AP_TOL[p] or aq >= 3:
                        break
                # TensorRT 10: implicit INT8 (dynamic ranges) when every explicit level collapsed (explicit Q/DQ results
                # can vary strongly between builds of the same network)
                if v == "10" and best_s["AP"] < dn_ap - AP_TOL[p]:
                    bl = f"{out}/trt_{key}_build_implicit.log"
                    rc, dt = run([dn_bin, "trt", "build", cfg, wts, eng, "-precision", p, "-maxbatch", mb] + extra, bl, dict(env, XV_TRT_IMPLICIT="1"))
                    s2 = evaluate(eng) if rc == 0 and os.path.exists(eng) else None
                    if s2 is not None:
                        tried.append(("implicit", s2["AP"]))
                        if s2["AP"] > best_s["AP"]:
                            os.replace(eng, eng + ".best"); best_s, best_q = s2, "implicit"
                            best_chk = ("(implicit INT8, check not re-run)", False)
                if os.path.exists(eng + ".best"):
                    os.replace(eng + ".best", eng)
                if best_s is not s_:
                    s_ = evaluate(eng)          # the summary of the kept engine
                r_["qlevel"] = best_q; r_["ap_tried"] = tried; r_["check"], r_["check_pass"] = best_chk
                r_["mb"] = round(os.path.getsize(eng) / 1e6, 1)
            # TensorRT 10 INT8: batch consistency (8 copies of one image must give 8 equal outputs). Tactics timed at
            # batch 1 can compute every image after the first wrongly -> rebuilt with -maxbatch 1 (inference image by
            # image: correct, no batch speed-up)
            if p == "int8" and v == "10" and s_ is not None and os.path.exists(eng):
                cl = f"{out}/trt_{key}_same.log"
                run([PY, f"{WT}/tools_xver/check_trt.py", lib32, cfg, wts, eng, "--size", str(m["size"] or 0), "--gpu", "0", "--tol", "1",
                     "--batch", "8", "--same"], cl, dict(env, DARKNET_TF32="0", DARKNET_ATTN_BACKEND="generic"))
                diffs = [float(x) for x in re.findall(r"trt img1-img0 ([\d.e+-]+)", open(cl, errors="replace").read())]
                r_["batch_same_diff"] = max(diffs) if diffs else None
                if diffs and max(diffs) > 1e-3:
                    q = r_.get("qlevel", 0)
                    bl = f"{out}/trt_{key}_build_mb1.log"
                    rc, dt = run([dn_bin, "trt", "build", cfg, wts, eng, "-precision", p, "-maxbatch", "1"] + extra, bl,
                                 dict(env, XV_TRT_QLEVEL=str(q if isinstance(q, int) else 0), **({"XV_TRT_IMPLICIT": "1"} if q == "implicit" else {})))
                    s2 = evaluate(eng) if rc == 0 and os.path.exists(eng) else None
                    if s2 is not None:
                        s_ = s2; r_["batch1_only"] = True; r_["mb"] = round(os.path.getsize(eng) / 1e6, 1)
            if s_ is not None:
                r_.update(ap=s_["AP"], ap50=s_["AP50"], img_s=s_.get("img_per_s"))
                if dn_ap is not None:
                    r_["ap_pass"] = abs(s_["AP"] - dn_ap) <= AP_TOL[p] if p != "int8" else s_["AP"] >= dn_ap - AP_TOL[p]
            else:
                r_["error"] = "eval: " + tail(f"{out}/trt_{key}_dn.log")
            tr[key] = r_
            json.dump(res, open(f"{out}/result.json", "w"), indent=1)


def verify(m):
    name, fam = m["name"], m["family"]
    out = f"{R}/results/xver/{name}"
    os.makedirs(out, exist_ok=True)
    rp = f"{out}/result.json"
    res = json.load(open(rp)) if os.path.exists(rp) else {}
    res.update(name=name, family=fam, group=m["group"], size=m["size"])
    wdir = f"{R}/weights_xver/{FAM_DIR.get(fam, fam)}"
    if fam == "ultra" and os.path.basename(m["repo"]) != "ultralytics":
        wdir += "/" + os.path.basename(m["repo"])        # forks: same file names as upstream (yolov10n.pt, yolov12n.pt)
    os.makedirs(wdir, exist_ok=True)
    pt = (f"{wdir}/{name}.pdparams" if fam == "rtv3" else f"{wdir}/{name}.pth") if m["url"].startswith("gdrive:") else f"{wdir}/{os.path.basename(m['url'])}"
    if fam == "rfdetr":        # several checkpoints share one file name (checkpoint_best_regular.pth)
        pt = f"{wdir}/{name}.pth"
    cfg, wts = f"{R}/weights_xver/dn/{name}.cfg", f"{R}/weights_xver/dn/{name}.weights"
    if fam == "native":    # darknet cfg + weights: no conversion; the reference is the original AlexeyAB darknet
        cfg, wts, pt = m["repo"], m["url"], m["url"]
    st = a.stages.split(",")
    force = set(a.force.split(",")) if a.force else set()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.gpu), LD_LIBRARY_PATH=LD)

    if "dl" in st and not os.path.exists(pt):
        if m["url"].startswith("gdrive:"):        # Google Drive checkpoints (DEIM, RT-DETRv4, RT-DETRv3, DEIMv2)
            rc, _ = run([PY, "-m", "gdown", "-q", "-O", pt + ".part", m["url"][7:]], f"{out}/dl.log")
        else:
            rc, _ = run(["curl", "-sfL", "--max-time", "1800", "-o", pt + ".part", m["url"]], f"{out}/dl.log")
        if rc:
            res["error"] = f"download failed ({m['url']})"
            return res
        os.replace(pt + ".part", pt)
    if fam == "native":
        st = [x for x in st if x not in ("dl", "conv", "fwd")]
        res["fwd"], res["fwd_pass"] = "n/a (darknet cfg + weights)", True
    if "conv" in st and (not os.path.exists(cfg) or "conv" in force):
        cmd = [PY, f"{WT}/tools_xver/{CONV[fam]}", m["repo"], pt, cfg, wts, "--size", str(m["size"])] + shlex.split(m["conv"])
        rc, _ = run(cmd, f"{out}/conv.log", env)
        if rc:
            res["error"] = "convert: " + tail(f"{out}/conv.log")
            return res
    if a.cpu:
        if fam == "native":
            return res
        cmd = [PY, f"{WT}/tools_xver/check_forward.py", {"scaled": "v5", "v6": "npz", "detr": "npz", "urtdetr": "npz", "rtv3": "npz", "rfdetr": "npz", "v7": "v5"}.get(fam, fam),
               m["repo"], pt, FWD_LIB, cfg, wts, "--size", str(m["size"]), "--gpu", "-1"] + (["--tol", "1e-2"] if fam in ("detr", "urtdetr", "rtv3", "rfdetr") else [])
        rc, _ = run(cmd, f"{out}/fwd_cpu.log", dict(env, CUDA_VISIBLE_DEVICES=""))
        last = [ln for ln in open(f"{out}/fwd_cpu.log", errors="replace") if ln.startswith(("PASS", "FAIL"))]
        res["fwd_cpu"] = last[-1].strip() if last else "FAIL (no result) " + tail(f"{out}/fwd_cpu.log")
        res["fwd_cpu_pass"] = rc == 0
        json.dump(res, open(rp, "w"), indent=1)
        return res
    if "fwd" in st and ("fwd" not in res or "fwd" in force):
        cmd = [PY, f"{WT}/tools_xver/check_forward.py", {"scaled": "v5", "v6": "npz", "detr": "npz", "urtdetr": "npz", "rtv3": "npz", "rfdetr": "npz", "v7": "v5"}.get(fam, fam), m["repo"], pt, FWD_LIB, cfg, wts,
               "--size", str(m["size"]), "--gpu", "0"] + (["--tol", "1e-2"] if fam in ("detr", "urtdetr", "rtv3", "rfdetr") else [])
        # DETR decoders: the deformable sampling amplifies FP32 rounding of its inputs (sampling offsets) to ~1e-3
        rc, _ = run(cmd, f"{out}/fwd.log", dict(env, DARKNET_TF32="0", DARKNET_ATTN_BACKEND="generic"))   # FP32 everywhere
        last = [ln for ln in open(f"{out}/fwd.log", errors="replace") if ln.startswith(("PASS", "FAIL"))]
        res["fwd"] = last[-1].strip() if last else "FAIL (no result) " + tail(f"{out}/fwd.log")
        res["fwd_pass"] = rc == 0
    if "ref" in st and ("ref_ap" not in res or "ref" in force):
        if fam == "native":
            cmd = [PYE, f"{WT}/tools_upgrade/coco_eval.py", "--darknet", M.BASELINE_DARKNET, "--model", name, "--cfg", cfg,
                   "--weights", wts, "--tag", f"xver_ref_{name}", "--env", f"CUDA_VISIBLE_DEVICES={a.gpu}", "--env",
                   f"LD_LIBRARY_PATH={M.BASELINE_LD_PATH}", "--env", f"CUDA_CACHE_PATH={R}/tools/cuda_cache"]
            if m["dn"]:
                cmd += ["--darknet-args", m["dn"]]
            rc, dt = run(cmd, f"{out}/ref.log", dict(os.environ, DN_WORK_ROOT=R))
            sp = f"{R}/results/coco/xver_ref_{name}/{name}/summary.json"
        else:
            cmd = [PY, f"{WT}/tools_xver/ref_eval.py", fam, m["repo"], pt, f"{out}/ref"] + shlex.split(m["ref"])
            rc, dt = run(cmd, f"{out}/ref.log", env)
            sp = f"{out}/ref/summary.json"
        if rc == 0 and os.path.exists(sp):
            s = json.load(open(sp))
            res.update(ref_ap=s["AP"], ref_ap50=s["AP50"], ref_s=round(dt))
            res.pop("ref_error", None)
        else:
            res["ref_error"] = tail(f"{out}/ref.log")
    if "dn" in st and ("dn_ap" not in res or "dn" in force):
        cmd = [PYE, f"{WT}/tools_upgrade/coco_eval.py", "--darknet", DN_BIN, "--model", name, "--cfg", cfg,
               "--weights", wts, "--tag", f"xver_{name}", "--env", f"CUDA_VISIBLE_DEVICES={a.gpu}", "--env",
               f"LD_LIBRARY_PATH={LD}"] + (["--darknet-args", m["dn"]] if m["dn"] else [])
        for e_ in m.get("env", "").split():
            cmd += ["--env", e_]
        rc, dt = run(cmd, f"{out}/dn.log", dict(os.environ, DN_WORK_ROOT=R))
        sp = f"{R}/results/coco/xver_{name}/{name}/summary.json"
        if rc == 0 and os.path.exists(sp):
            s = json.load(open(sp))
            res.update(dn_ap=s["AP"], dn_ap50=s["AP50"], dn_img_s=s.get("img_per_s"))
            res.pop("dn_error", None)
        else:
            res["dn_error"] = tail(f"{out}/dn.log")
    if "trt" in st:
        trt_stage(m, res, out, cfg, wts, env)
    if "ref_ap" in res and "dn_ap" in res:
        res["diff"] = round(res["dn_ap"] - res["ref_ap"], 3)
    res.pop("error", None) if "dn_ap" in res else None
    json.dump(res, open(rp, "w"), indent=1)
    return res


if a.table:
    rows = [json.load(open(p)) for p in sorted(glob.glob(f"{R}/results/xver/*/result.json"))]
    order = {m["name"]: i for i, m in enumerate(M.MODELS)}
    rows.sort(key=lambda r: order.get(r["name"], 1e9))
    print("| group | model | size | forward | official AP | darknet AP | diff |\n|---|---|---|---|---|---|---|")
    for r in rows:
        fw = ("pass" if r.get("fwd_pass") else "FAIL") + (f" ({r['fwd'].split('error ')[-1].split(' ')[0]})" if "fwd" in r else "")
        print(f"| {r.get('group','')} | {r['name']} | {r['size']} | {fw} | {r.get('ref_ap','-')} | {r.get('dn_ap','-')} | "
              f"{r.get('diff','-'):+} |" if isinstance(r.get("diff"), float) else
              f"| {r.get('group','')} | {r['name']} | {r['size']} | {fw} | {r.get('ref_ap','-')} | {r.get('dn_ap','-')} | - |")
    sys.exit(0)

sel = []
for n in a.names:
    if n == "all":
        sel += M.MODELS
    else:
        g = [m for m in M.MODELS if m["group"] == n or m["name"] == n]
        if not g:
            sys.exit(f"unknown model / group {n}")
        sel += g
for m in sel:
    r = verify(m)
    if a.cpu:
        print(f"{m['name']:16s} cpu-fwd {r.get('fwd_cpu', 'n/a')[:120]}", flush=True)
        continue
    if "trt" in a.stages:
        t_ = r.get("trt", {})
        print(f"{m['name']:16s} dn {r.get('dn_ap', '-')}  " + "  ".join(f"{k} {v.get('ap', 'ERR')}{'' if v.get('check_pass') else '(chk!)'}" for k, v in t_.items()), flush=True)
        continue
    print(f"{m['name']:16s} fwd {'pass' if r.get('fwd_pass') else 'FAIL'}  ref {r.get('ref_ap', '-')}  dn {r.get('dn_ap', '-')}  "
          f"diff {r.get('diff', '-')}  {r.get('error', '')}{r.get('dn_error', '')[:200]}{r.get('ref_error', '')[:200]}", flush=True)
