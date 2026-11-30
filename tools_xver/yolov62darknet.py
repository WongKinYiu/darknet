#!/usr/bin/env python3
"""Convert a meituan/YOLOv6 model (3.0 / 4.0: N/S/M/L, N6..L6, mbla, base, qa) to a darknet cfg + weights.

    yolov62darknet.py <YOLOv6 repo> <model.pt> <out.cfg> <out.weights> [--size 640] [--shrink N]

As the official evaler: every RepVGG / QARepVGG block switched to its deploy form. The backbone, neck and the head
convs up to each level's reg / cls predictions are traced with torch.fx (tools_xver/fx2darknet.py); per level
[route reg, cls] -> [yolo_af] (DFL: reg_max + 1 = 17 bins side-major, proj 0..16; no DFL (N / S): 4 distances).
Eval protocol (tools/eval.py --reproduce_640_eval): square letterbox to the size after a first resize to
size - shrink (int(), INTER_AREA when shrinking), conf 0.03, NMS 0.65, max_det 300, separate x / y gains and
integer pads (scale_coords with ratio_pad).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xv_emit import Emitter  # noqa: E402
from fx2darknet import fx_emit, save_reference  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("repo"); ap.add_argument("pt"); ap.add_argument("cfg"); ap.add_argument("weights")
ap.add_argument("--size", type=int, default=640)
ap.add_argument("--shrink", type=int, default=0)
a = ap.parse_args()
sys.path.insert(0, os.path.abspath(a.repo))
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from yolov6.utils.checkpoint import load_checkpoint  # noqa: E402
from yolov6.layers.common import RepVGGBlock  # noqa: E402
model = load_checkpoint(a.pt, map_location="cpu").float().eval()     # fuse_model (conv + BN), as the evaler
for m in model.modules():
    if isinstance(m, RepVGGBlock):
        m.switch_to_deploy()
det = model.detect


class Heads(nn.Module):
    """backbone -> neck -> per level (reg prediction, cls prediction) before DFL / sigmoid"""
    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, x):
        feats = self.m.neck(self.m.backbone(x))
        d = self.m.detect
        outs = []
        for i in range(d.nl):
            s = d.stems[i](feats[i])
            outs.append(d.reg_preds[i](d.reg_convs[i](s)))
            outs.append(d.cls_preds[i](d.cls_convs[i](s)))
        return tuple(outs)


H = Heads(model).eval()
E = Emitter()
class _Root(nn.Module):
    """fx traces the class forward of the root module; fused ConvModules only work through their instance forward"""
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, x):
        return self.m(x)


def mbla_handler(E_, m, in_layers, in_tensors):
    """MBLABlock (YOLOv6 *_mbla): (y0, y1, ...) = cv1(x) split in c-channel parts; branch i: y_i, then its BottleRep3
    blocks one after the other; cv2(cat of every part / block output)"""
    x = in_tensors[0]
    with torch.no_grad():
        y = m.cv1(x)
    c1 = fx_emit(E_, _Root(m.cv1), inputs=[x], in_layers=in_layers, custom=CUSTOM)[0]
    nb = len(m.split_num)
    parts = [E_.emit("route", layers=str(c1), groups=nb, group_id=i) for i in range(nb)]
    all_l, all_t = [parts[0]], [y[:, :m.c]]
    for i, mi in enumerate(m.m):
        all_l.append(parts[i + 1]); all_t.append(y[:, (i + 1) * m.c:(i + 2) * m.c])
        for blk in mi:
            all_l.append(fx_emit(E_, _Root(blk), inputs=[all_t[-1]], in_layers=[all_l[-1]], custom=CUSTOM)[0])
            with torch.no_grad():
                all_t.append(blk(all_t[-1]))
    cat = E_.route(*all_l)
    return fx_emit(E_, _Root(m.cv2), inputs=[torch.cat(all_t, 1)], in_layers=[cat], custom=CUSTOM)[0]


CUSTOM = {"MBLABlock": mbla_handler}
outs = fx_emit(E, H, a.size, custom=CUSTOM)
reg_max = det.reg_preds[0].out_channels // 4     # 17 bins (DFL) or 1 (N / S: 4 distances; the use_dfl flag can disagree)
names = []
for li in range(det.nl):
    r = E.route(outs[2 * li], outs[2 * li + 1])
    E.tap(r, f"head.{li}", f"level {li}: cat(reg {4 * reg_max}, cls {det.nc})")
    names += [f"reg.{li}", f"cls.{li}"]
    E.emit("yolo_af", classes=det.nc, reg_max=reg_max, max=1000)
save_reference(a.cfg + ".ref.npz", H, a.size, names)
import numpy as np  # noqa: E402
z = dict(np.load(a.cfg + ".ref.npz"))
for li in range(det.nl):     # the head taps of the forward check: cat(reg, cls) as the [route] before [yolo_af]
    z[f"head.{li}"] = np.concatenate([z[f"reg.{li}"], z[f"cls.{li}"]], 0)
np.savez(a.cfg + ".ref.npz", **z)

net = dict(batch=1, subdivisions=1, width=a.size, height=a.size, channels=3, xv_square=1, xv_shrink=a.shrink, xv_gain_xy=1,
           xv_int_pad=1)
hdr = (f"converted from {os.path.basename(a.pt)} (YOLOv6, nc {det.nc}, {det.nl} levels, reg_max {reg_max}) by tools_xver/yolov62darknet.py\n"
       f"eval (tools/eval.py --reproduce_640_eval): -thresh 0.03 -nms 0.65 -greedy_nms -max_det 300 -rect 32")
nl, nw = E.write(a.cfg, a.weights, net, hdr)
print(f"{a.pt}: {nl} darknet layers, {nw} weights -> {a.cfg}")
