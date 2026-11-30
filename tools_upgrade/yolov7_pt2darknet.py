#!/usr/bin/env python3
"""Convert an official YOLOv7 PyTorch checkpoint (github.com/WongKinYiu/yolov7) to a darknet cfg + weights.

    yolov7_pt2darknet.py <repo dir> <model.pt | training.yaml> <out.cfg> <out.weights> [--size N] [--form deploy|train]
(a yaml from cfg/training/ gives the training cfg plus the official random initialisation as weights)

Supported: Conv, Concat, MP, SP, SPPCSPC, Upsample, RepConv, ReOrg, DownC, Shortcut, Detect, IDetect, IAuxDetect.
Two forms (--form, default: deploy for a Detect head, train for IDetect / IAuxDetect checkpoints):
  deploy  RepConv fused into one 3x3 conv; only a Detect head is accepted
  train   RepConv kept as 3x3 conv+BN || 1x1 conv+BN (|| identity BN) -> [shortcut] + activation (also covers
          RepConvN = RepConv without identity); IDetect: ImplicitA = [implicit] + [scale_channels] op=add,
          ImplicitM = [implicit] + [scale_channels] (mul, logistic); IAuxDetect aux heads -> [yolo] aux=1
Mapping:
  Conv(k,s,g,act)  -> [convolutional] batch_normalize=1 ([net] bn_eps / bn_momentum = PyTorch eps / momentum),
                      activation swish (SiLU) / leaky (LeakyReLU 0.1)
  RepConv          -> fused 3x3 [convolutional] with bias (same as RepConv.fuse_repvgg_block)
  Concat           -> [route]          MP / SP -> [maxpool]          Upsample -> [upsample]
  ReOrg            -> [space_to_depth] (2x2, YOLOv7 channel order)  Shortcut -> [shortcut]
  Detect           -> per level: [route] + 1x1 [convolutional] (logistic) + [yolo] new_coords=1 scale_x_y=2
Run with a Python environment that has PyTorch and the official repository's requirements; the official repository
is only imported, never modified.
"""
import argparse
import os
import struct
import sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("repo")
ap.add_argument("pt")
ap.add_argument("cfg")
ap.add_argument("weights")
ap.add_argument("--size", type=int, default=640)
ap.add_argument("--form", choices=("deploy", "train"))
ap.add_argument("--hyp", help="official hyp yaml for the train-form loss gains (default: data/hyp.scratch.{tiny,p5,p6}.yaml)")
ap.add_argument("--variant", choices=("qarep", "orepa", "pbconv", "refconv"),
                help="replace every RepConv (train form; tools_upgrade/yolov7_repvariants.py)")
ap.add_argument("--variant-seed", type=int, default=1234)
ap.add_argument("--calibrate", action="store_true", help="verification only: see yolov7_repvariants._calibrate")
ap.add_argument("--pb-struct", help="PBConv small kernels, e.g. '1x3@0,0;3x1@0,2' (kh x kw @ row, col)")
ap.add_argument("--from-darknet", nargs=2, metavar=("MAP_JSON", "WEIGHTS"),
                help="start from darknet weights of the yaml's model (e.g. a trained RepConv model for --variant refconv)")
a = ap.parse_args()
sys.path.insert(0, os.path.abspath(a.repo))
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from models.common import Conv, Concat, MP, SP, SPPCSPC, RepConv, ReOrg, DownC, Shortcut  # noqa: E402
from models.yolo import Detect, IDetect, IAuxDetect  # noqa: E402

if a.from_darknet:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from yolov7_darknet2pt import load_darknet  # noqa: E402
    model, _miss = load_darknet(a.repo, a.pt, a.from_darknet[0], a.from_darknet[1])
    assert not _miss, _miss
    model = model.float().eval()
elif a.pt.endswith((".yaml", ".yml")):     # official training yaml: freshly initialised model (official init)
    from models.yolo import Model  # noqa: E402
    torch.manual_seed(0)
    model = Model(a.pt, ch=3, nc=80).float().eval()
else:
    ck = torch.load(a.pt, map_location="cpu", weights_only=False)
    model = (ck.get("ema") or ck["model"]).float().eval()
if a.variant:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from yolov7_repvariants import apply_variant, parse_struct, QARepConv, PBRepConv, RefRepConv  # noqa: E402
    from models.common import RepConv_OREPA  # noqa: E402
    apply_variant(model, a.variant, a.variant_seed, parse_struct(a.pb_struct) if a.pb_struct else None, a.calibrate)
    model.eval()
else:
    QARepConv = PBRepConv = RefRepConv = RepConv_OREPA = ()
HEAD = type(model.model[-1]).__name__
_bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
BN_EPS = _bns[0].eps if _bns else 1e-3              # official: eps 1e-3, momentum 0.03 (models/yolo.py initialize_weights)
BN_MOM = _bns[0].momentum if _bns else 0.03
assert all(abs(m.eps - BN_EPS) < 1e-12 and abs(m.momentum - BN_MOM) < 1e-12 for m in _bns), "mixed BN settings"
FORM = a.form or ("deploy" if HEAD == "Detect" else "train")
if FORM == "deploy" and HEAD != "Detect":
    sys.exit(f"{HEAD} head: deploy form needs re-parameterisation (implicit folding); use --form train")

NAME = {id(m): n for n, m in model.named_modules()}
PMAP = []            # darknet layer -> official parameter names (written to <cfg>.map.json)
sections = []        # list of (name, dict)
wbuf = []            # float32 arrays in darknet order
out_of = {}          # pytorch module index -> darknet layer index of its output


def act_name(act):
    if isinstance(act, nn.SiLU):
        return "swish"
    if isinstance(act, nn.LeakyReLU):
        assert abs(act.negative_slope - 0.1) < 1e-9, act.negative_slope
        return "leaky"
    if isinstance(act, nn.Identity):
        return "linear"
    raise ValueError(f"unsupported activation {act}")


def emit(name, **opts):
    sections.append((name, opts))
    return len(sections) - 1


def emit_conv_bn(conv, bn, act):
    k, s = conv.kernel_size[0], conv.stride[0]
    assert conv.kernel_size[0] == conv.kernel_size[1] and conv.padding[0] == k // 2 and conv.dilation[0] == 1
    idx = emit("convolutional", batch_normalize=1, filters=conv.out_channels, size=k, stride=s, pad=1,
               groups=conv.groups, activation=act)
    var = bn.running_var.detach().numpy()          # [net] bn_eps = PyTorch eps
    wbuf.extend([bn.bias.detach().numpy(), bn.weight.detach().numpy(), bn.running_mean.detach().numpy(), var,
                 conv.weight.detach().numpy().ravel()])
    b = NAME[id(bn)]
    PMAP.append(dict(layer=idx, weights=NAME[id(conv)] + ".weight", biases=b + ".bias", scales=b + ".weight",
                     rolling_mean=b + ".running_mean", rolling_variance=b + ".running_var"))
    return idx


def emit_conv_bias(weight, bias, k, s, act, groups=1, module=None):
    idx = emit("convolutional", batch_normalize=0, filters=weight.shape[0], size=k, stride=s, pad=1, groups=groups,
               activation=act)
    wbuf.extend([bias, weight.ravel()])
    if module is not None:
        PMAP.append(dict(layer=idx, weights=NAME[id(module)] + ".weight", biases=NAME[id(module)] + ".bias"))
    return idx


def emit_bn(bn):
    idx = emit("batchnorm")
    var = bn.running_var.detach().numpy()
    wbuf.extend([bn.bias.detach().numpy(), bn.weight.detach().numpy(), bn.running_mean.detach().numpy(), var])
    b = NAME[id(bn)]
    PMAP.append(dict(layer=idx, biases=b + ".bias", scales=b + ".weight", rolling_mean=b + ".running_mean",
                     rolling_variance=b + ".running_var"))
    return idx


def emit_wgen_conv(kind, names, tensors, bn, filters, s, kernel_of):
    """[convolutional] wgen=<kind> batch_normalize=1: BN parameters, then the generator tensors (src/conv_wgen.c)"""
    idx = emit("convolutional", batch_normalize=1, filters=filters, size=3, stride=s, pad=1, activation="linear", wgen=kind)
    wbuf.extend([bn.bias.detach().numpy(), bn.weight.detach().numpy(), bn.running_mean.detach().numpy(),
                 bn.running_var.detach().numpy()] + [t.detach().numpy().ravel() for t in tensors])
    b = NAME[id(bn)]
    PMAP.append(dict(layer=idx, wgen=names, biases=b + ".bias", scales=b + ".weight", rolling_mean=b + ".running_mean",
                     rolling_variance=b + ".running_var", kernel_of=kernel_of))
    return idx


def emit_variant(m):
    """RepConv replacements (tools_upgrade/yolov7_repvariants.py) -> darknet layers"""
    x_in = len(sections) - 1
    act = act_name(m.act if hasattr(m, "act") else m.nonlinearity)
    if isinstance(m, QARepConv):          # BN3(conv3) || conv1 (no bias) -> [shortcut] -> [batchnorm] -> [activation]
        b3 = emit_conv_bn(m.rbr_dense[0], m.rbr_dense[1], "linear")
        PMAP[-1]["shift_free"] = 1   # BN3 bias: removed by the post-BN mean (zero gradient), only numerical noise moves it
        emit("route", layers=str(x_in))
        c1 = m.rbr_1x1
        idx = emit("convolutional", batch_normalize=0, bias=0, filters=c1.out_channels, size=1, stride=c1.stride[0], pad=1,
                   activation="linear")
        wbuf.extend([np.zeros(c1.out_channels, np.float32), c1.weight.detach().numpy().ravel()])
        PMAP.append(dict(layer=idx, weights=NAME[id(c1)] + ".weight", nobias=c1.out_channels))
        emit("shortcut", **{"from": str(b3), "activation": "linear"})
        emit_bn(m.bn)
        return emit("activation", activation=act)
    if isinstance(m, RepConv_OREPA):     # OREPA_3x3_RepConv (wgen=orepa) || ConvBN 1x1 -> [shortcut] act
        d = m.rbr_dense
        assert m.rbr_identity is None and d.groups == 1 and hasattr(d, "weight_rbr_1x1_kxk_idconv1")
        assert d.vector.shape[0] == 5, "OREPA identity branch not supported"
        pre = NAME[id(d)] + "."
        tn = ["weight_rbr_origin", "weight_rbr_avg_conv", "weight_rbr_pfir_conv", "weight_rbr_1x1_kxk_idconv1",
              "weight_rbr_1x1_kxk_conv2", "weight_rbr_gconv_dw", "weight_rbr_gconv_pw", "vector"]
        b3 = emit_wgen_conv("orepa", [pre + t for t in tn], [getattr(d, t) for t in tn], d.bn, d.out_channels, d.stride,
                            NAME[id(d)])
        emit("route", layers=str(x_in))
        emit_conv_bn(m.rbr_1x1.conv, m.rbr_1x1.bn, "linear")
        return emit("shortcut", **{"from": str(b3), "activation": act})
    if isinstance(m, RefRepConv):        # BN3(RefConv) (wgen=refconv) || BN1(conv1) -> [shortcut] act
        r = m.rbr_dense[0]
        pre = NAME[id(r)] + "."
        b3 = emit_wgen_conv("refconv", [pre + "weight", pre + "convmap.weight"], [r.weight, r.convmap.weight], m.rbr_dense[1],
                            r.weight.shape[0], r.stride[0], NAME[id(r)])
        emit("route", layers=str(x_in))
        emit_conv_bn(m.rbr_1x1[0], m.rbr_1x1[1], "linear")
        return emit("shortcut", **{"from": str(b3), "activation": act})
    if isinstance(m, PBRepConv):         # BN0(conv3) || BN_l(masked 3x3 conv) ... -> [shortcut] act
        froms = [emit_conv_bn(m.rbr_dense[0], m.rbr_dense[1], "linear")]
        for b in m.branches:
            kh, kw, h0, w0 = b.geom
            mask = sum(1 << (y * 3 + x) for y in range(h0, h0 + kh) for x in range(w0, w0 + kw))
            emit("route", layers=str(x_in))
            idx = emit("convolutional", batch_normalize=1, filters=b.weight.shape[0], size=3, stride=b.s, pad=1,
                       activation="linear", kmask=mask)
            bn = b.bn
            wbuf.extend([bn.bias.detach().numpy(), bn.weight.detach().numpy(), bn.running_mean.detach().numpy(),
                         bn.running_var.detach().numpy(), b.kernel3().detach().numpy().ravel()])
            bb = NAME[id(bn)]
            PMAP.append(dict(layer=idx, weights=NAME[id(b)] + ".weight", kpad=list(b.geom), biases=bb + ".bias",
                             scales=bb + ".weight", rolling_mean=bb + ".running_mean", rolling_variance=bb + ".running_var"))
            froms.append(idx)
        return emit("shortcut", **{"from": ",".join(map(str, froms[:-1])), "activation": act})
    raise ValueError(type(m))


def emit_Conv(m):
    return emit_conv_bn(m.conv, m.bn, act_name(m.act))


def src(i_from, cur):
    """darknet layer index of the output of PyTorch module index i_from (relative or absolute)"""
    j = cur + i_from if i_from < 0 else i_from
    return out_of[j]


def route_to(layers):
    if len(layers) == 1 and layers[0] == len(sections) - 1:
        return layers[0]
    return emit("route", layers=",".join(str(x) for x in layers))


for i, m in enumerate(model.model):
    f = m.f if isinstance(m.f, list) else [m.f]
    if isinstance(m, (Detect, IDetect, IAuxDetect)):
        break
    inputs = [src(x, i) if x != -1 else (out_of[i - 1] if i > 0 else -1) for x in f]
    if i == 0:
        inputs = [-1]           # network input
    if not isinstance(m, (Concat, Shortcut)):
        assert len(inputs) == 1
        if inputs[0] != -1:
            route_to(inputs)
    if isinstance(m, Conv):
        out_of[i] = emit_Conv(m)
    elif isinstance(m, RepConv) and FORM == "deploy":
        m.fuse_repvgg_block()
        c = m.rbr_reparam
        out_of[i] = emit_conv_bias(c.weight.detach().numpy(), c.bias.detach().numpy(), 3, c.stride[0], act_name(m.act))
    elif isinstance(m, RepConv):
        assert not hasattr(m, "rbr_reparam") or m.rbr_reparam is None, "RepConv already fused"
        x_in = len(sections) - 1
        b3 = emit_conv_bn(m.rbr_dense[0], m.rbr_dense[1], "linear")
        emit("route", layers=str(x_in))
        b1 = emit_conv_bn(m.rbr_1x1[0], m.rbr_1x1[1], "linear")
        froms = [b3]
        if m.rbr_identity is not None:
            emit("route", layers=str(x_in))
            froms.append(emit_bn(m.rbr_identity))
        out_of[i] = emit("shortcut", **{"from": ",".join(map(str, froms)), "activation": act_name(m.act)})
    elif a.variant and isinstance(m, (QARepConv, PBRepConv, RefRepConv, RepConv_OREPA)):
        assert FORM == "train", "RepConv variants: train form only"
        out_of[i] = emit_variant(m)
    elif isinstance(m, Concat):
        out_of[i] = emit("route", layers=",".join(str(x) for x in inputs))
    elif isinstance(m, Shortcut):
        route_to([inputs[0]])
        out_of[i] = emit("shortcut", **{"from": inputs[1], "activation": "linear"})
    elif isinstance(m, MP):
        out_of[i] = emit("maxpool", size=m.m.kernel_size, stride=m.m.stride)
    elif isinstance(m, SP):
        assert m.m.padding == m.m.kernel_size // 2
        out_of[i] = emit("maxpool", size=m.m.kernel_size, stride=m.m.stride)
    elif isinstance(m, nn.Upsample):
        assert m.mode == "nearest" and int(m.scale_factor) == 2
        out_of[i] = emit("upsample", stride=2)
    elif isinstance(m, ReOrg):
        out_of[i] = emit("space_to_depth", stride=2)
    elif isinstance(m, SPPCSPC):
        x_in = len(sections) - 1
        a1 = emit_Conv(m.cv1)
        emit_Conv(m.cv3)
        x1 = emit_Conv(m.cv4)
        pools = []
        for mp in m.m:
            route_to([x1])
            pools.append(emit("maxpool", size=mp.kernel_size, stride=1))
        emit("route", layers=",".join(str(x) for x in [x1] + pools))
        emit_Conv(m.cv5)
        y1 = emit_Conv(m.cv6)
        emit("route", layers=str(x_in))
        y2 = emit_Conv(m.cv2)
        emit("route", layers=f"{y1},{y2}")
        out_of[i] = emit_Conv(m.cv7)
        del a1   # cv1 output is consumed by cv3 (sequential)
    elif isinstance(m, DownC):
        x_in = len(sections) - 1
        emit_Conv(m.cv1)
        b1 = emit_Conv(m.cv2)
        emit("route", layers=str(x_in))
        emit("maxpool", size=m.mp.kernel_size, stride=m.mp.stride)
        b2 = emit_Conv(m.cv3)
        out_of[i] = emit("route", layers=f"{b1},{b2}")
    else:
        raise ValueError(f"unsupported module {type(m).__name__} at {i}")

det = model.model[-1]
anchors = (det.anchor_grid.view(det.nl, det.na, 2) if hasattr(det, "anchor_grid") and det.anchor_grid.numel()
           else det.anchors.view(det.nl, det.na, 2) * det.stride.view(-1, 1, 1))
anchors = anchors.reshape(-1, 2).detach().numpy()
anchors_s = ", ".join(f"{int(round(w))},{int(round(h))}" for w, h in anchors)


OTA = {}
if FORM == "train":     # official train.py: hyp gains scaled by levels / classes / image size; [yolo] loss=ota
    import yaml  # noqa: E402
    hp = a.hyp or os.path.join(a.repo, "data", "hyp.scratch." + ("p6" if HEAD == "IAuxDetect" else
                                                                 "tiny" if "tiny" in os.path.basename(a.pt) else "p5") + ".yaml")
    hyp = yaml.safe_load(open(hp))
    nl_, nc_ = det.nl, det.nc
    bal = {3: [4.0, 1.0, 0.4]}.get(nl_, [4.0, 1.0, 0.25, 0.06, .02])
    OTA = dict(loss="ota", ota_box=f"{hyp['box'] * 3. / nl_:.9g}", ota_cls=f"{hyp['cls'] * nc_ / 80. * 3. / nl_:.9g}",
               ota_obj=f"{hyp['obj'] * (a.size / 640) ** 2 * 3. / nl_:.9g}", ota_anchor_t=hyp["anchor_t"],
               ota_topk=20 if HEAD == "IAuxDetect" else 10)
    if HEAD == "IAuxDetect":
        OTA["ota_aux_weight"] = 0.25
    print(f"train form: {os.path.basename(hp)} -> {OTA}")
HEAD_ACT = "linear" if FORM == "train" else "logistic"     # loss=ota layers take logits


def emit_yolo(li, **extra):
    if OTA:
        extra = dict(extra, ota_balance=bal[li], **OTA)
    emit("yolo", mask=",".join(str(li * det.na + k) for k in range(det.na)), anchors=anchors_s, classes=det.nc,
         num=det.nl * det.na, new_coords=1, scale_x_y=2.0, iou_loss="ciou", nms_kind="greedynms", beta_nms=0.6,
         iou_thresh=0.2, cls_normalizer=0.5, iou_normalizer=0.05, obj_normalizer=1.0, max_delta=20, jitter=0.1,
         resize=1.5, random=0, **extra)


def np_(t):
    return t.detach().numpy().reshape(-1)


for li in range(det.nl):          # lead heads (yolo layers in the same order as the PyTorch outputs)
    route_to([out_of[det.f[li]]])
    conv = det.m[li]
    if HEAD == "Detect":
        emit_conv_bias(conv.weight.detach().numpy(), np_(conv.bias), 1, 1, HEAD_ACT, module=conv)
    else:                         # x = im * conv(x + ia), then sigmoid
        PMAP.append(dict(layer=emit("implicit", filters=conv.in_channels, mean=0.0, std=0.02),
                         weights=NAME[id(det.ia[li])] + ".implicit"))
        wbuf.append(np_(det.ia[li].implicit))
        emit("scale_channels", **{"from": -2, "op": "add"})
        emit_conv_bias(conv.weight.detach().numpy(), np_(conv.bias), 1, 1, "linear", module=conv)
        PMAP.append(dict(layer=emit("implicit", filters=conv.out_channels, mean=1.0, std=0.02),
                         weights=NAME[id(det.im[li])] + ".implicit"))
        wbuf.append(np_(det.im[li].implicit))
        emit("scale_channels", **{"from": -2, "activation": HEAD_ACT})
    emit_yolo(li)
if HEAD == "IAuxDetect":          # auxiliary heads: plain 1x1 conv, training only
    for li in range(det.nl):
        route_to([out_of[det.f[det.nl + li]]])
        conv = det.m2[li]
        emit_conv_bias(conv.weight.detach().numpy(), np_(conv.bias), 1, 1, HEAD_ACT, module=conv)
        emit_yolo(li, aux=1)

with open(a.cfg, "w") as fo:
    fo.write(f"# converted from {os.path.basename(a.pt)} ({HEAD}, {FORM} form) by tools_upgrade/yolov7_pt2darknet.py\n")
    fo.write(f"[net]\nbatch=1\nsubdivisions=1\nwidth={a.size}\nheight={a.size}\nchannels=3\nletter_box=1\n"
             "momentum=0.937\ndecay=0.0005\nlearning_rate=0.01\nburn_in=1000\nmax_batches=500500\npolicy=steps\n"
             f"steps=400000,450000\nscales=.1,.1\nbn_eps={BN_EPS:g}\nbn_momentum={BN_MOM:g}\n\n")
    for name, opts in sections:
        fo.write(f"[{name}]\n" + "".join(f"{k}={v}\n" for k, v in opts.items()) + "\n")
with open(a.weights, "wb") as fo:
    fo.write(struct.pack("<iii", 0, 2, 5))
    fo.write(struct.pack("<Q", 0))
    for arr in wbuf:
        fo.write(np.ascontiguousarray(arr, dtype=np.float32).reshape(-1).tobytes())
import json  # noqa: E402
with open(a.cfg + ".map.json", "w") as fo:
    json.dump(PMAP, fo, indent=0)
print(f"{a.pt}: {len(sections)} darknet layers, {sum(x.size for x in wbuf)} weights -> {a.cfg}")
