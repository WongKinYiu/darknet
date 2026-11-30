#!/usr/bin/env python3
"""Forward check of a converted model: the official PyTorch model and the darknet conversion on the same input tensor,
compared at every tap the converter recorded (<cfg>.taps.json: darknet layer <-> PyTorch module output).

    check_forward.py <family> <repo> <model.pt> <libdarknet.so> <cfg> <weights> [--image img.jpg] [--size 640]
                     [--hw H,W] [--gpu N] [--tol 1e-3] [--all]
family: ultra (ultralytics and forks), v5 (yolov5 / yolov3 / ScaledYOLOv4 repos). The input is a plain letterbox of
the image to --hw (default size x size), RGB / 255, NCHW float32. Exit 0 when every head tap is within --tol
(max abs, relative to max(1, |ref| max)); --all also prints every module tap.
"""
import argparse
import ctypes
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xv_paths import REF, TEST_IMAGE  # noqa: E402

ap = argparse.ArgumentParser()
for k in ("family", "repo", "pt", "lib", "cfg", "weights"):
    ap.add_argument(k)
ap.add_argument("--image", default=TEST_IMAGE)
ap.add_argument("--size", type=int, default=640)
ap.add_argument("--hw", default=None)
ap.add_argument("--gpu", type=int, default=-1)
ap.add_argument("--tol", type=float, default=1e-3)
ap.add_argument("--all", action="store_true")
a = ap.parse_args()
H, W = (int(v) for v in a.hw.split(",")) if a.hw else (a.size, a.size)

img0 = cv2.imread(a.image)
r = min(H / img0.shape[0], W / img0.shape[1])
nw, nh = int(round(img0.shape[1] * r)), int(round(img0.shape[0] * r))
im = cv2.resize(img0, (nw, nh), interpolation=cv2.INTER_LINEAR)
top, left = (H - nh) // 2, (W - nw) // 2
im = cv2.copyMakeBorder(im, top, H - nh - top, left, W - nw - left, cv2.BORDER_CONSTANT, value=(114, 114, 114))
x = np.ascontiguousarray(im[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32)[None] / 255.0

# ---------------------------------------------------------------- darknet
lib = ctypes.CDLL(a.lib)
lib.xv_load.restype = ctypes.c_void_p
lib.xv_load.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
lib.xv_forward.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
lib.xv_layer_output.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
lib.xv_layer_info.argtypes = [ctypes.c_void_p, ctypes.c_int] + [ctypes.POINTER(ctypes.c_int)] * 3 + [ctypes.c_char_p, ctypes.c_int]
net = lib.xv_load(a.cfg.encode(), a.weights.encode(), 1, a.gpu)
lib.xv_forward(net, x.ctypes.data, W, H)


def dn_out(i):
    w, h, c = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    t = ctypes.create_string_buffer(32)
    n = lib.xv_layer_info(net, i, ctypes.byref(w), ctypes.byref(h), ctypes.byref(c), t, 32)
    buf = np.zeros(n, np.float32)
    assert lib.xv_layer_output(net, i, buf.ctypes.data, n) == n
    return buf.reshape(c.value, h.value, w.value), t.value.decode()


# ---------------------------------------------------------------- PyTorch
if a.family == "npz":       # converters that saved the PyTorch reference of the test input (<cfg>.ref.npz)
    z = np.load(a.cfg + ".ref.npz")
    taps = json.load(open(a.cfg + ".taps.json"))["taps"]
    ok, worst, feat_ok = True, 0.0, True
    for t in taps:
        if t["module"] not in z:
            continue
        want = z[t["module"]]
        got, typ = dn_out(t["layer"])
        if got.size != want.size:
            print(f"FAIL L{t['layer']:03d} {t['module']}: size {got.shape} vs {want.shape}"); ok = False; continue
        e = np.abs(got.reshape(want.shape) - want).max() / max(1.0, np.abs(want).max())
        worst = max(worst, e); ok &= e <= a.tol
        if t["module"].startswith(("backbone", "encoder", "stage", "projector")):
            feat_ok &= e <= a.tol
        print(f"{'ok  ' if e <= a.tol else 'FAIL'} L{t['layer']:03d} {typ:14s} {t['module']:10s} {t['note'][:40]:40s} rel_max {e:.2e}")
    li = {t["module"]: t["layer"] for t in taps}
    if not ok and feat_ok and "boxes" in z and "logits" in z and "boxes" in li and "logits" in li:
        # DETR query selection: near-tied encoder scores ([xv_topk] in FP32 on the GPU vs PyTorch) can swap the order of
        # the selected queries, which moves every later per-query tap. Order-invariant check of the outputs: each darknet
        # query matched to the PyTorch query with the nearest box; pass when the matching is one-to-one, >= 98% of the
        # queries agree within tol and the 50 highest-scoring ones all do.
        gb, _ = dn_out(li["boxes"]); gl, _ = dn_out(li["logits"])
        wb, wl = z["boxes"].reshape(4, -1), z["logits"].reshape(z["logits"].shape[0], -1)
        gb, gl = gb.reshape(4, -1), gl.reshape(wl.shape[0], -1)
        mt = np.abs(gb.T[:, None] - wb.T[None]).sum(-1).argmin(1)
        good = (np.abs(gb - wb[:, mt]).max(0) <= a.tol) & (np.abs(gl - wl[:, mt]).max(0) / max(1.0, np.abs(wl).max()) <= a.tol)
        uniq = len(set(mt.tolist())) == mt.size
        top = np.argsort(-wl[:, mt].max(0))[:50]
        ok = uniq and good.mean() >= 0.98 and good[top].all()
        print(f"{'ok  ' if ok else 'FAIL'} query order-invariant: one-to-one {uniq}, within tol {100 * good.mean():.1f}%, top-50 {good[top].all()}")
        if ok:
            worst = float(np.abs(gb - wb[:, mt]).max())
    print(f"{'PASS' if ok else 'FAIL'} {os.path.basename(a.pt)}: head max rel error {worst:.2e} (input {H}x{W})")
    sys.exit(0 if ok else 1)
sys.path.insert(0, os.path.abspath(a.repo))
sys.path.append(f"{REF}/ultralytics")   # yolov5 v7.0 imports the ultralytics package
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "shims"))   # mish_cuda (ScaledYOLOv4)
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import torch  # noqa: E402

ck = torch.load(a.pt, map_location="cpu", weights_only=False)
model = ((ck.get("ema") or ck["model"]) if isinstance(ck, dict) else ck).float().eval()
if os.path.exists(a.cfg + ".taps.json"):
    taps = json.load(open(a.cfg + ".taps.json"))["taps"]
else:                   # converters without taps (tools_upgrade/yolov9_pt2darknet.py): the layer before each [yolo_af]
    secs = [ln.strip() for ln in open(a.cfg) if ln.strip().startswith("[")][1:]
    taps = [dict(layer=i - 1, module=f"head.{k}", note="cat(box, cls)")
            for k, i in enumerate([i for i, t in enumerate(secs) if t == "[yolo_af]"])]
ref = {}
hooks = []
for i, m in enumerate(model.model):
    hooks.append(m.register_forward_hook(lambda mod, inp, out, i=i: ref.__setitem__(f"model.{i}", out)))
det = model.model[-1]
det_in = {}
hooks.append(det.register_forward_pre_hook(lambda mod, inp: det_in.__setitem__("x", [t.clone() for t in inp[0]])))   # Detect overwrites its input list
with torch.no_grad():
    model(torch.from_numpy(x))
for h in hooks:
    h.remove()
# head taps: raw per-level maps of the branch the converter wrote
hdr = open(a.cfg).readline()
one2one = ", one2one," in hdr
with torch.no_grad():
    if a.family in ("ultra", "wk9"):
        cvb, cvc = (det.one2one_cv2, det.one2one_cv3) if one2one else (det.cv2, det.cv3)
        for li, xi in enumerate(det_in["x"]):
            ref[f"head.{li}"] = torch.cat((cvb[li](xi), cvc[li](xi)), 1)
    elif a.family == "v5":
        for li, xi in enumerate(det_in["x"]):
            ref[f"head.{li}"] = torch.sigmoid(det.m[li](xi))   # darknet: the conv with activation=logistic

ok, worst = True, 0.0
for t in taps:
    want = ref.get(t["module"])
    if want is None or not isinstance(want, torch.Tensor):
        continue
    want = want.detach().double().numpy()[0]
    got, typ = dn_out(t["layer"])
    if got.size != want.size:      # a head size mismatch fails; a module tap can differ in form (ZeroPad2d folded)
        if t["module"].startswith("head."):
            print(f"FAIL L{t['layer']:03d} {t['module']}: size {got.shape} vs {want.shape}")
            ok = False
        elif a.all:
            print(f"skip L{t['layer']:03d} {t['module']}: size {got.shape} vs {want.shape} (folded form)")
        continue
    e = np.abs(got.reshape(want.shape) - want).max() / max(1.0, np.abs(want).max())
    is_head = t["module"].startswith("head.")
    if is_head:
        worst = max(worst, e)
        ok &= e <= a.tol
    if is_head or a.all:
        print(f"{'ok  ' if e <= a.tol else 'FAIL'} L{t['layer']:03d} {typ:14s} {t['module']:10s} {t['note'][:40]:40s} rel_max {e:.2e}")
print(f"{'PASS' if ok else 'FAIL'} {os.path.basename(a.pt)}: head max rel error {worst:.2e} (input {H}x{W})")
sys.exit(0 if ok else 1)
