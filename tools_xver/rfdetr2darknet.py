#!/usr/bin/env python3
"""Convert an RF-DETR (Roboflow, roboflow/rf-detr) COCO detection checkpoint to a darknet cfg + weights.

    rfdetr2darknet.py <rf-detr dir> <checkpoint.pth> <out.cfg> <out.weights> --variant RFDETRNano [--size N]

Darknet graph (the PyTorch token order is kept: windows back to back on the token axis):
  windowed DINOv2 (registers)   patch conv + interpolated position embedding ([xv_const]); [xv_gather] with constant
                                indices = window partition with each window's [cls, registers] prefix; blocks: LayerNorm,
                                [attention] (area = windows^2 for the windowed blocks, 1 = full attention), LayerScale
                                folded, MLP; stage outputs: final LayerNorm, [xv_gather] back to the patch grid, [xv_slice]
  projector (P4)                concat of the stages, C2f (conv + channel LayerNorm + SiLU), LayerNorm
  two-stage query selection     enc_output + LayerNorm, class head, [xv_topk] / [xv_gather], box head, bbox reparam
                                (cxcy = d_xy * wh + cxcy, wh = exp(d_wh) * wh) of the proposals, then of the learned
                                reference points; learned query features ([xv_const])
  decoder                       sine embedding of the references (1x1 conv + [xv_eltwise op=sin]), ref_point_head MLP
                                (once: lite refpoint refine), post-norm layers: self-attention, [xv_msda], FFN; norm
  head                          class_embed (91: the index is the COCO category id, [net] xv_class_map=1), bbox_embed
                                + reparam; [xv_detr] top-300 (query, class)
Eval (rf-detr val transform): stretch to size x size (PIL bilinear), / 255, ImageNet mean / std; top-300, no NMS.
"""
import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xv_emit import Emitter, f64  # noqa: E402
from fx2darknet import test_input  # noqa: E402
import xv_tfm as T  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("repo"); ap.add_argument("pt"); ap.add_argument("cfg"); ap.add_argument("weights")
ap.add_argument("--variant", required=True, help="rfdetr class: RFDETRNano / RFDETRSmall / RFDETRMedium / RFDETRLarge / RFDETRBase")
ap.add_argument("--size", type=int, default=0, help="0: the variant's resolution")
a = ap.parse_args()
sys.path.insert(0, os.path.join(os.path.abspath(a.repo), "src"))
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import rfdetr  # noqa: E402

wrap = getattr(rfdetr, a.variant)(pretrain_weights=a.pt)
net = wrap.model.model.eval()
S = a.size or wrap.model_config.resolution
E = Emitter()
cn = lambda m: type(m).__name__  # noqa: E731

bbw = net.backbone[0]                       # Backbone: encoder (DinoV2 wrapper) + projector
dino = next(m for m in bbw.encoder.modules() if cn(m) == "WindowedDinov2WithRegistersBackbone")
cfgd = dino.config
assert not net.training and net.two_stage and net.bbox_reparam
tr = net.transformer; dec = tr.decoder
assert dec.lite_refpoint_refine and dec.bbox_reparam and getattr(tr, "num_registers", 0) == 0

# ---- reference outputs
REFI, hooks = {}, []


def keep_list(prefix):
    def h(m, i, o):
        for k, t in enumerate(o):
            REFI[f"{prefix}.{k}"] = t.clone()
    return h


def keep(key, f=lambda o: o):
    def h(m, i, o):
        if key not in REFI:
            REFI[key] = f(o).clone()
    return h


hooks.append(bbw.encoder.register_forward_hook(keep_list("stage")))
hooks.append(bbw.projector.register_forward_hook(keep_list("projector")))
hooks.append(dec.ref_point_head.register_forward_hook(keep("query_pos")))
hooks.append(dec.register_forward_hook(keep("hs", lambda o: o[0][-1])))
x0 = torch.from_numpy(test_input(S, S))
with torch.no_grad():
    REF = net(x0)
for h in hooks:
    h.remove()

# ---- windowed DINOv2
p = cfgd.patch_size; nw = cfgd.num_windows; C = cfgd.hidden_size; heads = cfgd.num_attention_heads; R = cfgd.num_register_tokens
Hp = Wp = S // p
assert Hp % nw == 0, (S, p, nw)
hpw, wpw = Hp // nw, Wp // nw
P = hpw * wpw; Tw = 1 + R + P                       # tokens per window
emb = dino.embeddings
pe = E.conv(f64(emb.patch_embeddings.projection.weight), f64(emb.patch_embeddings.projection.bias), p, 0, 1, 1, "linear", "patch_embed")
with torch.no_grad():
    pos = emb.interpolate_pos_encoding(torch.zeros(1, 1 + Hp * Wp, C), S, S)[0]     # (1 + HW) x C
pc = T.const(E, f64(pos[1:]).T.reshape(C, Hp, Wp), "pos_embed")
pe = T.add(E, pe, pc)
pre = [f64(emb.cls_token[0, 0]) + f64(pos[0])] + ([f64(t) for t in emb.register_tokens[0]] if R else [])
prec = T.const(E, np.stack(pre, 1).reshape(C, 1, 1 + R), "cls_register_tokens")
base = E.emit("xv_flatcat", layers=f"{prec},{pe}")            # C x 1 x (1 + R + HW): [cls, registers, grid row-major]
widx = []
for wy in range(nw):
    for wx in range(nw):
        widx += list(range(1 + R))
        for r in range(hpw):
            for c in range(wpw):
                widx.append(1 + R + (wy * hpw + r) * Wp + wx * wpw + c)
wi = T.const(E, np.array(widx, np.float64).reshape(1, 1, -1), "window_index")
x = E.emit("xv_gather", **{"from": base, "idx": wi})           # C x 1 x nw^2 * Tw
uidx = [((r // hpw) * nw + c // wpw) * Tw + 1 + R + (r % hpw) * wpw + (c % wpw) for r in range(Hp) for c in range(Wp)]
ui = T.const(E, np.array(uidx, np.float64).reshape(1, 1, -1), "unwindow_index")
stages = [int(s[5:]) for s in cfgd.out_features]
win = set(cfgd.window_block_indexes) if nw > 1 else set()


def ls_fold(lin_w, lin_b, ls):
    w = f64(lin_w); b = f64(lin_b) if lin_b is not None else np.zeros(w.shape[0])
    if ls is not None:
        g = f64(ls.lambda1)
        w, b = w * g[:, None], b * g
    return w, b


feats = []
for i, L in enumerate(dino.encoder.layer[:max(stages)]):
    at = L.attention
    sa = at.attention
    h = T.layernorm(E, L.norm1, x)
    q = T.lin(E, sa.query, h, name=f"layer.{i}.q"); k = T.lin(E, sa.key, h, name=f"layer.{i}.k"); v = T.lin(E, sa.value, h, name=f"layer.{i}.v")
    hd = C // heads
    E.emit("attention", heads=heads, head_dim=hd, v_dim=hd, q=q, q_offset=0, q_stride=hd, k=k, k_offset=0, k_stride=hd,
           v=v, v_offset=0, v_stride=hd, scale=f"{hd ** -0.5:.9g}", area=nw * nw if i in win else 1)
    w_, b_ = ls_fold(at.output.dense.weight, at.output.dense.bias, L.layer_scale1)
    x = T.add(E, x, T.raw_linear(E, w_, b_, E.last, name=f"layer.{i}.attn_out"))
    h = T.layernorm(E, L.norm2, x)
    mlp = L.mlp
    if hasattr(mlp, "fc1"):
        hid = T.lin(E, mlp.fc1, h, T.act_of(mlp.activation), f"layer.{i}.fc1"); last = mlp.fc2
    else:                                                     # SwiGLU (weights_in: 2 x hidden, weights_out)
        w12 = T.lin(E, mlp.weights_in, h, name=f"layer.{i}.w12")
        x1 = E.emit("route", layers=str(w12), groups=2, group_id=0); E.at(x1); x1 = E.emit("activation", activation="swish")
        x2 = E.emit("route", layers=str(w12), groups=2, group_id=1)
        hid = E.emit("xv_eltwise", op="mul", a=x1, b=x2); last = mlp.weights_out
    w_, b_ = ls_fold(last.weight, last.bias, L.layer_scale2)
    x = T.add(E, x, T.raw_linear(E, w_, b_, hid, name=f"layer.{i}.mlp_out"))
    if i + 1 in stages:
        xn = T.layernorm(E, dino.layernorm, x)
        g = E.emit("xv_gather", **{"from": xn, "idx": ui})
        feats.append(E.emit("xv_slice", **{"from": g, "start": 0, "w": Wp, "h": Hp}))
        E.tap(feats[-1], f"stage.{len(feats) - 1}")


# ---- projector (MultiScaleProjector, P4 only: no sampling layers)
def chan_ln(m, src, act="linear"):
    """the projector LayerNorm (over the channels of each position) + optional activation"""
    E.at(src); E.emit("xv_norm", type="layer", eps=f"{m.eps:g}")
    return T.affine(E, E.last, f64(m.weight), f64(m.bias), act)


def convx(m, src):
    act = T.act_of(m.act) if cn(m.act) != "Identity" else "linear"
    E.at(src)
    if cn(m.bn) == "LayerNorm":
        c = E.conv(f64(m.conv.weight), None, m.conv.stride, m.conv.padding, m.conv.groups, m.conv.dilation, "linear")
        return chan_ln(m.bn, c, act)
    assert cn(m.bn) == "BatchNorm2d", cn(m.bn)
    return E.conv_bn(m.conv, m.bn, act)


def c2f(m, src):
    y = convx(m.cv1, src)
    ys = [E.emit("route", layers=str(y), groups=2, group_id=0), E.emit("route", layers=str(y), groups=2, group_id=1)]
    for b in m.m:
        t = convx(b.cv2, convx(b.cv1, ys[-1]))
        if b.add:
            E.at(t); t = E.emit("shortcut", **{"from": str(ys[-1]), "activation": "linear"})
        ys.append(t)
    return convx(m.cv2, E.route(*ys))


pj = bbw.projector
assert len(pj.stages) == 1 and all(len(s) == 0 for s in pj.stages_sampling[0]) and not pj.use_extra_pool, "P4-only projectors"
fuse = E.route(*feats) if len(feats) > 1 else feats[0]
st = pj.stages[0]
src = chan_ln(st[1], c2f(st[0], fuse))
E.tap(src, "projector.0")

# ---- two-stage query selection
Hm, Wm = Hp, Wp
memory = E.emit("xv_flatcat", layers=str(src))                 # d x 1 x L
from rfdetr.models.transformer import gen_encoder_output_proposals  # noqa: E402
with torch.no_grad():
    om_t, prop_t = gen_encoder_output_proposals(torch.ones(1, Hm * Wm, 1), None, [(Hm, Wm)], unsigmoid=False)
valid_np = f64(om_t[0]).T                                     # 1 x L: 1 valid, 0 invalid
prop = T.const(E, f64(prop_t[0]).T, "proposals")             # 4 x L (cx cy w h; 0 at invalid)
valid = T.const(E, valid_np, "valid")
mv = E.emit("xv_eltwise", op="mul", a=memory, b=valid)
pren = T.lin(E, tr.enc_output[0], mv, name="enc_output")
onorm = T.layernorm(E, tr.enc_output_norm[0], pren)
cls_e = T.lin(E, tr.enc_out_class_embed[0], onorm, name="enc_class")
Q = tr.num_queries
idx = E.emit("xv_topk", **{"from": cls_e, "k": Q})
tgt_ts = E.emit("xv_gather", **{"from": onorm, "idx": idx})
prop_s = E.emit("xv_gather", **{"from": prop, "idx": idx})
mact = "relu"
delta = T.mlp(E, tr.enc_out_bbox_embed[0].layers, tgt_ts, mact, name="enc_bbox")


def reparam(d, base_):
    """bbox reparam: (d_xy * wh_base + xy_base, exp(d_wh) * wh_base) of 4-channel (cx cy w h) layers"""
    dxy = E.emit("route", layers=str(d), groups=2, group_id=0)
    dwh = E.emit("route", layers=str(d), groups=2, group_id=1)
    bxy = E.emit("route", layers=str(base_), groups=2, group_id=0)
    bwh = E.emit("route", layers=str(base_), groups=2, group_id=1)
    cxcy = T.add(E, E.emit("xv_eltwise", op="mul", a=dxy, b=bwh), bxy)
    wh = E.emit("xv_eltwise", op="mul", a=E.emit("xv_eltwise", op="exp", a=dwh), b=bwh)
    return E.route(cxcy, wh)


ref_ts = reparam(delta, prop_s)
lrp = T.const(E, f64(net.refpoint_embed.weight[:Q]).T, "refpoint_embed")    # 4 x Q (learned, relative)
ref = reparam(lrp, ref_ts)
tgt = T.const(E, f64(net.query_feat.weight[:Q]).T, "query_feat")             # d x Q
E.tap(ref, "ref")

# ---- decoder
d_model = dec.d_model
half = d_model // 2
Wsin = np.zeros((4 * half, 4)); bsin = np.zeros(4 * half)
for blk, coord in enumerate((1, 0, 2, 3)):                   # (y, x, w, h)
    for j in range(half):
        Wsin[blk * half + j, coord] = 2 * math.pi / (10000 ** (2 * (j // 2) / half))
        bsin[blk * half + j] = 0.0 if j % 2 == 0 else math.pi / 2       # cos x = sin(x + pi / 2)
ang = T.raw_linear(E, Wsin, bsin, ref, name="sine_embed")
sine = E.emit("xv_eltwise", op="sin", a=ang)
qpos = T.mlp(E, dec.ref_point_head.layers, sine, "relu", name="ref_point_head")
E.tap(qpos, "query_pos")
for i, L in enumerate(dec.layers):
    att = T.mha(E, L.self_attn, T.add(E, tgt, qpos), tgt, f"decoder.{i}.self_attn")
    t1 = T.layernorm(E, L.norm1, T.add(E, tgt, att))
    ca = L.cross_attn
    ca.num_heads = ca.n_heads
    c = T.msda(E, ca, T.add(E, t1, qpos), ref, memory, [src], [ca.n_points] * ca.n_levels, "bilinear", name=f"decoder.{i}.cross_attn")
    t2 = T.layernorm(E, L.norm2, T.add(E, t1, c))
    f = T.lin(E, L.linear2, T.lin(E, L.linear1, t2, T.act_of(getattr(L, "activation", F.relu))))
    tgt = T.layernorm(E, L.norm3, T.add(E, t2, f))
hs = T.layernorm(E, dec.norm, tgt)
E.tap(hs, "hs")
# ---- head
bd = T.mlp(E, net.bbox_embed.layers, hs, "relu", name="bbox_embed")
boxes = reparam(bd, ref)
logits = T.lin(E, net.class_embed, hs, name="class_embed")
E.tap(logits, "logits"); E.tap(boxes, "boxes")
E.emit("xv_detr", logits=logits, boxes=boxes, topk=300)

ext = {}
for k_, v_ in REFI.items():
    t_ = f64(v_[0])
    ext[k_] = t_.T[:, None, :] if t_.ndim == 2 else t_
np.savez(a.cfg + ".ref.npz", logits=f64(REF["pred_logits"][0]).T[:, None, :], boxes=f64(REF["pred_boxes"][0]).T[:, None, :], **ext)
net_opts = dict(batch=1, subdivisions=1, width=S, height=S, channels=3, xv_resize="stretch", xv_interp="pil_bilinear",
                xv_mean="0.485,0.456,0.406", xv_std="0.229,0.224,0.225", xv_class_map=1)
hdr = (f"converted from {os.path.basename(a.pt)} ({a.variant}: windowed DINOv2 patch {p}, {nw}x{nw} windows, {len(dec.layers)} decoder layers) by tools_xver/rfdetr2darknet.py\n"
       "eval: -thresh 0 -max_det 300 -rect 32 (stretch to the network size, top-300 (query, class) pairs; classes = COCO category ids)")
nl, nw_ = E.write(a.cfg, a.weights, net_opts, hdr)
print(f"{a.pt}: {nl} darknet layers, {nw_} weights -> {a.cfg}")
