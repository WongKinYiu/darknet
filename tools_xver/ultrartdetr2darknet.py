#!/usr/bin/env python3
"""Convert an ultralytics RT-DETR checkpoint (rtdetr-l / rtdetr-x: HGNet backbone, AIFI + CCFF neck, RTDETRDecoder)
to a darknet cfg + weights.

    ultrartdetr2darknet.py <ultralytics dir> <rtdetr-l.pt> <out.cfg> <out.weights> [--size 640]

The model graph (model.model, a layer list with `f` sources) is emitted module by module: Conv / HGStem / HGBlock /
DWConv / RepC3 with torch.fx (tools_xver/fx2darknet.py), Concat = [route], nn.Upsample = [upsample], AIFI = the
transformer encoder layer (sin-cos position embedding at the conversion size as an [xv_const]); RTDETRDecoder as in
tools_xver/rtdetr2darknet.py (family A: query selection by [xv_topk], [xv_msda] cross-attention, box refinement).
Eval (RTDETRValidator): stretch to size x size (cv2 INTER_LINEAR), / 255, top-300 (query, class) pairs, conf 0.001.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xv_emit import Emitter, f64  # noqa: E402
from fx2darknet import fx_emit, test_input  # noqa: E402
import xv_tfm as T  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("repo"); ap.add_argument("pt"); ap.add_argument("cfg"); ap.add_argument("weights")
ap.add_argument("--size", type=int, default=640)
a = ap.parse_args()
sys.path.insert(0, os.path.abspath(a.repo))
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import torch  # noqa: E402
from ultralytics import RTDETR  # noqa: E402

model = RTDETR(a.pt).model.float().eval()
seq = model.model
dec = seq[-1]
assert type(dec).__name__ == "RTDETRDecoder", type(dec).__name__
S = a.size
E = Emitter()
cn = lambda m: type(m).__name__  # noqa: E731
mlp_act = lambda m: T.act_of(getattr(m, "act", torch.nn.ReLU()))      # older checkpoints: MLP without .act (ReLU)  # noqa: E731

# inputs of every module (example tensors for the fx shape propagation) and the reference outputs
CAP, hooks = {}, []
for i, m in enumerate(seq):
    hooks.append(m.register_forward_pre_hook(lambda mod, inp, i=i: CAP.__setitem__(i, inp[0])))
for i, m in enumerate(dec.input_proj):
    hooks.append(m.register_forward_pre_hook(lambda mod, inp, i=i: CAP.__setitem__(f"dip{i}", inp[0])))
x0 = torch.from_numpy(test_input(S, S))
with torch.no_grad():
    REF = model(x0)
for h in hooks:
    h.remove()
dec_bboxes, dec_scores = REF[1][0], REF[1][1]          # (1, bs, Q, 4) sigmoid boxes, (1, bs, Q, nc) logits


def aifi(m, src, C, H, W, name):
    """AIFI (TransformerEncoderLayer, post-norm): q = k = x + pos, v = x; norm1(x + attn); norm2(x + fc2(act(fc1(x))))"""
    assert not m.normalize_before
    pos = m.build_2d_sincos_position_embedding(W, H, C, like=CAP_AIFI[name])     # 1, HW, C
    pc = T.const(E, f64(pos[0]).T.reshape(C, H, W), f"{name}.pos_embed")
    qp = T.add(E, src, pc)
    att = T.mha(E, m.ma, qp, src, f"{name}.self_attn")
    s1 = T.layernorm(E, m.norm1, T.add(E, src, att))
    f = T.lin(E, m.fc1, s1, T.act_of(m.act))
    f = T.lin(E, m.fc2, f)
    return T.layernorm(E, m.norm2, T.add(E, s1, f))


# ---- backbone + neck
CAP_AIFI = {}
L = {}                                     # model layer index -> darknet layer
for i, m in enumerate(seq[:-1]):
    f = m.f if isinstance(m.f, list) else [m.f]
    srcs = [-1 if j == -1 and i == 0 else L[i + j if j < 0 else j] for j in f]
    t = cn(m)
    if t == "Concat":
        L[i] = E.route(*srcs)
    elif t == "Upsample":
        assert m.mode == "nearest" and int(m.scale_factor) == 2
        E.at(srcs[0]); L[i] = E.emit("upsample", stride=2)
    elif t == "AIFI":
        _, C, H, W = CAP[i].shape
        CAP_AIFI[f"model.{i}"] = CAP[i]
        L[i] = aifi(m, srcs[0], C, H, W, f"model.{i}")
    else:
        L[i] = fx_emit(E, m, inputs=[CAP[i]], in_layers=srcs)[0]
    E.tap(L[i], f"model.{i}")

# ---- decoder (RTDETRDecoder)
lev = [fx_emit(E, dec.input_proj[k], inputs=[CAP[f"dip{k}"]], in_layers=[L[j]])[0] for k, j in enumerate(dec.f)]
memory = E.emit("xv_flatcat", layers=",".join(map(str, lev)))
shapes = [list(CAP[f"dip{k}"].shape[2:]) for k in range(len(lev))]
anchors_t, valid_t = dec._generate_anchors(shapes, x0)
anchors_np = f64(anchors_t[0]).T                                          # 4 x L (logit space, +inf where invalid)
anchors = T.const(E, np.where(np.isfinite(anchors_np), anchors_np, 1e4), "decoder.anchors")
valid = T.const(E, f64(valid_t[0].float()).T, "decoder.valid_mask")       # 1 x L
mv = E.emit("xv_eltwise", op="mul", a=memory, b=valid)
om = T.layernorm(E, dec.enc_output[1], T.lin(E, dec.enc_output[0], mv))
logit_e = T.lin(E, dec.enc_score_head, om)
assert not dec.learnt_init_query
for mm in [dec.enc_bbox_head, dec.query_pos_head, *dec.dec_bbox_head]:
    assert not getattr(mm, "sigmoid", False) and not getattr(mm, "residual", False) and cn(getattr(mm, "out_norm", torch.nn.Identity())) == "Identity"
idx = E.emit("xv_topk", **{"from": logit_e, "k": dec.num_queries})
tgt = E.emit("xv_gather", **{"from": om, "idx": idx})
anc = E.emit("xv_gather", **{"from": anchors, "idx": idx})
mact = mlp_act(dec.enc_bbox_head)
ref = E.emit("xv_eltwise", op="sigmoid", a=T.add(E, T.mlp(E, dec.enc_bbox_head.layers, tgt, mact), anc))
D = dec.decoder
qact = mlp_act(dec.query_pos_head)
for i, Ly in enumerate(D.layers):
    pos = T.mlp(E, dec.query_pos_head.layers, ref, qact, name=f"decoder.{i}.query_pos")
    att = T.mha(E, Ly.self_attn, T.add(E, tgt, pos), tgt, f"decoder.{i}.self_attn")
    t1 = T.layernorm(E, Ly.norm1, T.add(E, tgt, att))
    ca = Ly.cross_attn
    ca.num_heads = ca.n_heads                    # the xv_tfm.msda attribute name
    c = T.msda(E, ca, T.add(E, t1, pos), ref, memory, lev, [ca.n_points] * ca.n_levels, "bilinear", name=f"decoder.{i}.cross_attn")
    t2 = T.layernorm(E, Ly.norm2, T.add(E, t1, c))
    f = T.lin(E, Ly.linear2, T.lin(E, Ly.linear1, t2, T.act_of(getattr(Ly, "act", torch.nn.ReLU()))))
    t3 = T.layernorm(E, Ly.norm3, T.add(E, t2, f))
    bb = T.mlp(E, dec.dec_bbox_head[i].layers, t3, mlp_act(dec.dec_bbox_head[i]))
    new_ref = E.emit("xv_eltwise", op="sigmoid", a=T.add(E, bb, E.emit("xv_eltwise", op="inv_sigmoid", a=ref)))
    if i == D.eval_idx:
        lg = T.lin(E, dec.dec_score_head[i], t3)
        E.tap(lg, "logits"); E.tap(new_ref, "boxes")
        E.emit("xv_detr", logits=lg, boxes=new_ref, topk=300)
        break
    tgt, ref = t3, new_ref

np.savez(a.cfg + ".ref.npz", logits=f64(dec_scores[0, 0]).T[:, None, :], boxes=f64(dec_bboxes[0, 0]).T[:, None, :])
net = dict(batch=1, subdivisions=1, width=S, height=S, channels=3, xv_resize="stretch", xv_interp="linear")
hdr = (f"converted from {os.path.basename(a.pt)} (ultralytics RT-DETR, {len(D.layers)} decoder layers, eval_idx {D.eval_idx}) by tools_xver/ultrartdetr2darknet.py\n"
       "eval: -thresh 0.001 -max_det 300 -rect 32 (stretch to the network size, top-300 (query, class) pairs, conf 0.001)")
nl, nw = E.write(a.cfg, a.weights, net, hdr)
print(f"{a.pt}: {nl} darknet layers, {nw} weights -> {a.cfg}")
