#!/usr/bin/env python3
"""Convert an RT-DETR-family model built by the lyuwenyu/RT-DETR rtdetrv2_pytorch code (RT-DETR v1 / v2 configs;
DEIM's rtdetrv2 decoder variant with --repo DEIM) to a darknet cfg + weights.

    rtdetr2darknet.py <code dir> <checkpoint.pth> <out.cfg> <out.weights> --config <yml> [--size 640]

<code dir> holds `src` (rtdetrv2_pytorch) or `engine` (DEIM). The model is built from the config, loaded with the
checkpoint (ema.module or model) and switched to deploy (RepVGG fusion). Darknet graph:
  backbone (PResNet / HGNetv2)         torch.fx (tools_xver/fx2darknet.py)
  HybridEncoder                        input_proj, AIFI ([attention], [xv_norm], sin-cos [xv_const]), FPN / PAN (fx)
  decoder                              input_proj, [xv_flatcat] memory, valid mask / anchors ([xv_const]),
                                       enc_output + score / bbox heads, [xv_topk] / [xv_gather] query selection,
                                       layers: self-attention, [xv_msda] cross-attention, FFN, box refinement
                                       sigmoid(bbox_head(x) + inverse_sigmoid(ref)); [xv_detr] at eval_idx
Eval: 640 x 640 stretch, PIL bilinear (torchvision Resize on the PIL image), / 255; top-300 (query, class), no NMS.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xv_emit import Emitter, f64  # noqa: E402
from fx2darknet import fx_emit, test_input, CUSTOM_DETR  # noqa: E402
import xv_tfm as T  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("repo"); ap.add_argument("pt"); ap.add_argument("cfg"); ap.add_argument("weights")
ap.add_argument("--config", required=True)
ap.add_argument("--size", type=int, default=640)
ap.add_argument("--interp", default="pil_bilinear", help="eval resize: pil_bilinear (torchvision Resize on PIL) / cubic (cv2, PaddleDetection)")
a = ap.parse_args()
sys.path.insert(0, os.path.abspath(a.repo))
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import torch  # noqa: E402
os.chdir(os.path.abspath(a.repo))
try:
    from src.core import YAMLConfig  # noqa: E402
except ImportError:
    from engine.core import YAMLConfig  # noqa: E402  (DEIM / D-FINE layout)

cfg = YAMLConfig(os.path.abspath(a.config) if os.path.exists(a.config) else a.config,
                 HGNetv2={"pretrained": False}, PResNet={"pretrained": False},      # the checkpoint holds every weight
                 ViTAdapter={"skip_load_backbone": True})
model = cfg.model
ck = torch.load(a.pt, map_location="cpu", weights_only=False)
state = ck["ema"]["module"] if "ema" in ck else ck["model"]
missing = model.load_state_dict(state, strict=False)
assert not missing.missing_keys, missing.missing_keys[:5]
model = model.deploy() if hasattr(model, "deploy") else model
model.eval()


def _unsync(mod):
    """SyncBatchNorm (DEIMv2 DINOv3STAs) -> BatchNorm2d: the same eval computation, a module fx / the emitters know"""
    for k, ch in mod.named_children():
        if isinstance(ch, torch.nn.SyncBatchNorm):
            bn = torch.nn.BatchNorm2d(ch.num_features, ch.eps, ch.momentum, ch.affine, ch.track_running_stats)
            bn.load_state_dict(ch.state_dict()); bn.eval()
            setattr(mod, k, bn)
        else:
            _unsync(ch)


_unsync(model)
S = a.size
E = Emitter()
cn = lambda m: type(m).__name__  # noqa: E731

# capture the inputs of the submodules converted with fx (example tensors for the shape propagation)
CAP = {}
hooks = []


def cap(m, key):
    det = lambda t: [u.detach() for u in t] if isinstance(t, (list, tuple)) else t.detach()  # noqa: E731
    hooks.append(m.register_forward_pre_hook(lambda mod, inp: CAP.__setitem__(key, [det(t) for t in inp])))


enc, dec = model.encoder, model.decoder
LITE = cn(enc) == "LiteEncoder"            # DEIMv2 Atto / Femto / Pico: one backbone level, conv-only fusion
cap(enc, "enc")
if not LITE:
    for i, m in enumerate(getattr(enc, "input_proj", [])): cap(m, f"ip{i}")
    for i, m in enumerate(enc.lateral_convs): cap(m, f"lat{i}")
    for i, m in enumerate(enc.fpn_blocks): cap(m, f"fpn{i}")
    for i, m in enumerate(enc.downsample_convs): cap(m, f"down{i}")
    for i, m in enumerate(enc.pan_blocks): cap(m, f"pan{i}")
for i, m in enumerate(dec.input_proj): cap(m, f"dip{i}")
REFI = {}
if hasattr(dec.decoder, "lqe_layers"):
    for i, L in enumerate(dec.decoder.layers):
        hooks.append(L.register_forward_hook(lambda mod, inp, out, i=i: REFI.__setitem__(f"dec_out.{i}", out.clone())))
    _bh = []                                   # bbox head outputs in call order (DEIMv2 shares one head across layers)
    for hm in {id(h_): h_ for h_ in dec.dec_bbox_head}.values():
        hooks.append(hm.register_forward_hook(lambda mod, inp, out: REFI.__setitem__(f"bbox_head.{len(_bh)}", out.clone()) or _bh.append(1)))
    L0 = dec.decoder.layers[0]
    def keep(key, f=lambda t: t):
        """a forward hook that records (the first) output; it must return None (a returned value replaces the output)"""
        def h(mod, inp, out):
            if key not in REFI:
                REFI[key] = f(out).clone()
        return h
    hooks.append(L0.norm1.register_forward_hook(keep("l0.norm1")))
    hooks.append(L0.cross_attn.register_forward_hook(keep("l0.cross")))
    if getattr(L0, "gateway", None) is not None and getattr(L0, "use_gateway", True):
        hooks.append(L0.gateway.register_forward_hook(keep("l0.gate")))
    hooks.append(dec.query_pos_head.register_forward_hook(keep("l0.qpos", lambda t: t.clamp(-10, 10))))
    _qn = [0]
    def _qp(mod, inp, out):
        REFI[f"qpos.{_qn[0]}"] = out.clamp(-10, 10).clone(); REFI[f"qref.{_qn[0]}"] = inp[0].clone(); _qn[0] += 1
    hooks.append(dec.query_pos_head.register_forward_hook(_qp))
    def _pre0(mod, inp):
        REFI.setdefault("l0.tgt", inp[0]); REFI.setdefault("l0.ref", inp[1][:, :, 0])
    hooks.append(L0.register_forward_pre_hook(_pre0))
    k_ = dec.decoder.eval_idx
    hooks.append(dec.dec_score_head[k_].register_forward_hook(lambda mod, inp, out: REFI.__setitem__("score_head", out)))
    hooks.append(dec.decoder.lqe_layers[k_].reg_conf.register_forward_hook(lambda mod, inp, out: REFI.__setitem__("lqe", out)))
for i, o in enumerate(getattr(enc, "pan_blocks", [])): hooks.append(o.register_forward_hook(lambda mod, inp, out, i=i: REFI.__setitem__(f"encoder.{i + 1}", out)))
hooks.append(model.backbone.register_forward_hook(
    lambda mod, inp, out: [REFI.__setitem__(f"backbone.{k}", t.clone()) for k, t in enumerate(out)] and None))
x0 = torch.from_numpy(test_input(S, S))
with torch.no_grad():
    REF = model(x0)
for h in hooks:
    h.remove()


def fx_block(m, key, src):
    return fx_emit(E, m, inputs=CAP[key], in_layers=[src], custom=CUSTOM_DETR)[0]


# ---- backbone
if cn(model.backbone) == "DINOv3STAs":       # DEIMv2 S / M / L / X: ViT (RoPE) + STA convs (tools_xver/xv_vit.py)
    import xv_vit
    feats = xv_vit.dinov3_stas(E, model.backbone, S, fx_emit, CUSTOM_DETR)
elif cn(model.backbone) == "ViTAdapter":     # EdgeCrafter ECViT
    import xv_vit
    feats = xv_vit.ec_vit_adapter(E, model.backbone, S, fx_emit, CUSTOM_DETR)
else:
    feats = fx_emit(E, model.backbone, S, custom=CUSTOM_DETR)
for i, f in enumerate(feats):
    E.tap(f, f"backbone.{i}")
# ---- hybrid encoder
class _ListIn1(torch.nn.Module):
    """an encoder taking a list of (one) map, as a module of a tensor input (fx cannot trace *args)"""
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, x0):
        return tuple(self.m([x0]))


if LITE:
    assert len(feats) == 1, len(feats)
    outs = fx_emit(E, _ListIn1(enc), inputs=list(CAP["enc"][0]), in_layers=list(feats), custom=CUSTOM_DETR)
    proj = []
elif hasattr(enc, "input_proj"):
    proj = [fx_block(enc.input_proj[i], f"ip{i}", f) for i, f in enumerate(feats)]
else:                                     # EdgeCrafter: the backbone adapter projects already
    proj = list(feats)
SUM = getattr(enc, "fuse_op", "cat") == "sum"
fuse = (lambda x, y: T.add(E, x, y)) if SUM else (lambda x, y: E.route(x, y))  # noqa: E731
for i, enc_ind in enumerate([] if LITE else enc.use_encoder_idx):
    src = proj[enc_ind]
    H, W = CAP["enc"][0][enc_ind].shape[2:]           # the level size (input_proj keeps it)
    pos = getattr(enc, f"pos_embed{enc_ind}", None)
    if pos is None:                                   # no eval_spatial_size (RT-DETR v1 configs): built as the code does
        pos = enc.build_2d_sincos_position_embedding(W, H, enc.hidden_dim, enc.pe_temperature)
    pc = T.const(E, f64(pos[0]).T.reshape(enc.hidden_dim, H, W), f"encoder.pos_embed{enc_ind}")
    for j, L in enumerate(enc.encoder[i].layers):
        assert not L.normalize_before
        qp = T.add(E, src, pc)
        att = T.mha(E, L.self_attn, qp, src, f"encoder.{i}.{j}.self_attn")
        s1 = T.layernorm(E, L.norm1, T.add(E, src, att))
        f = T.lin(E, L.linear1, s1, T.act_of(L.activation))
        f = T.lin(E, L.linear2, f)
        src = T.layernorm(E, L.norm2, T.add(E, s1, f))
    proj[enc_ind] = src
n = len(proj)
inner = [proj[-1]] if proj else []
for idx in range(n - 1, 0, -1):
    k = n - 1 - idx
    hgh = fx_block(enc.lateral_convs[k], f"lat{k}", inner[0])
    inner[0] = hgh
    E.at(hgh); up = E.emit("upsample", stride=2)
    cat = fuse(up, proj[idx - 1])
    inner.insert(0, fx_block(enc.fpn_blocks[k], f"fpn{k}", cat))
if not LITE:
    outs = [inner[0]]
for idx in range(n - 1):
    d = fx_block(enc.downsample_convs[idx], f"down{idx}", outs[-1])
    cat = fuse(d, inner[idx + 1])
    outs.append(fx_block(enc.pan_blocks[idx], f"pan{idx}", cat))
for i, o in enumerate(outs):
    E.tap(o, f"encoder.{i}")

# ---- decoder
lev = [fx_block(dec.input_proj[i], f"dip{i}", o) if cn(dec.input_proj[i]) != "Identity" else o for i, o in enumerate(outs)]
for i in range(len(outs), getattr(dec, "num_levels", len(outs))):
    lev.append(fx_block(dec.input_proj[i], f"dip{i}", outs[-1] if i == len(outs) else lev[-1]))
memory = E.emit("xv_flatcat", layers=",".join(map(str, lev)))
if getattr(dec, "anchors", None) is None:      # computed per input size (no eval_spatial_size): at the conversion size
    shp = [list(CAP[f"dip{i}"][0].shape[2:]) for i in range(len(lev))]
    dec.anchors, dec.valid_mask = dec._generate_anchors(shp)
anchors = T.const(E, f64(dec.anchors[0]).T, "decoder.anchors")            # 4 x L (logit space, +inf at invalid)
anchors_np = f64(dec.anchors[0]).T
if not np.isfinite(anchors_np).all():      # +inf (invalid) -> a large finite logit: sigmoid = 1 as in PyTorch
    E.wbuf[-1] = np.where(np.isfinite(anchors_np), anchors_np, 1e4).reshape(-1)
valid = T.const(E, f64(dec.valid_mask[0]).T, "decoder.valid_mask")        # 1 x L
mv = E.emit("xv_eltwise", op="mul", a=memory, b=valid)
eo = getattr(dec, "enc_output", None)
if eo is None:                             # DEIMv2: the scores / boxes straight from the (masked) memory
    om = mv
else:
    om = T.lin(E, eo.proj if hasattr(eo, "proj") else eo[0], mv)
    om = T.layernorm(E, eo.norm if hasattr(eo, "norm") else eo[1], om)
mact = T.act_of(getattr(dec.enc_bbox_head, "act", torch.nn.ReLU()))
logit_e = T.lin(E, dec.enc_score_head, om)
assert getattr(dec, "query_select_method", "default") == "default" and not getattr(dec, "learn_query_content", False) \
    and not getattr(dec, "learnt_init_query", False)
idx = E.emit("xv_topk", **{"from": logit_e, "k": dec.num_queries})
tgt = E.emit("xv_gather", **{"from": om, "idx": idx})
D = dec.decoder
FDR = hasattr(D, "lqe_layers")          # D-FINE / DEIM / RT-DETRv4 decoder (fine-grained distribution refinement)
if FDR:                                  # enc_bbox_head after the gather (same values as before it)
    anc = E.emit("xv_gather", **{"from": anchors, "idx": idx})
    ref_un = T.add(E, T.mlp(E, dec.enc_bbox_head.layers, tgt, mact), anc)
else:
    coord = T.add(E, T.mlp(E, dec.enc_bbox_head.layers, om, mact), anchors)
    ref_un = E.emit("xv_gather", **{"from": coord, "idx": idx})
ref = E.emit("xv_eltwise", op="sigmoid", a=ref_un)


def integral(corners, rm):
    """softmax over each side's rm + 1 bins, dot with the project weights -> 4 distances"""
    sm = E.emit("xv_softmax", **{"from": corners, "axis": "channel", "groups": 4})
    pw = f64(D.project).reshape(1, -1)
    w = np.zeros((4, rm + 1, 1, 1)); w[:, :, 0, 0] = pw
    return sm, E.conv(w, np.zeros(4), 1, 0, 4, 1, "linear", "integral")


def dist2bbox(ref0, dist, rs):
    """D-FINE distance2bbox (ref0 cx cy w h, dist l t r b), as cx cy w h: (cx + (r - l) w / 2s, cy + (b - t) h / 2s,
    w (1 + (l + r) / s), h (1 + (t + b) / s))"""
    A = np.array([[-.5 / rs, 0, .5 / rs, 0], [0, -.5 / rs, 0, .5 / rs], [1 / rs, 0, 1 / rs, 0], [0, 1 / rs, 0, 1 / rs]])
    a_ = T.raw_linear(E, A, [0, 0, 1, 1], dist, name="dist2bbox.a")
    wh = T.raw_linear(E, np.array([[0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], float), np.zeros(4), ref0, name="dist2bbox.wh")
    m_ = E.emit("xv_eltwise", op="mul", a=a_, b=wh)
    c0 = T.raw_linear(E, np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], float), np.zeros(4), ref0, name="dist2bbox.c")
    return T.add(E, m_, c0)


if FDR:
    rm, rs = D.reg_max, abs(float(dec.reg_scale))
    qact = T.act_of(getattr(dec.query_pos_head, "act", torch.nn.ReLU()))
    prev_out = prev_corners = ref0 = None
    V2 = hasattr(D.layers[0], "swish_ffn")          # DEIMv2 layer: RMSNorm, optional gateway, SwiGLU FFN; query_pos once
    EC = not V2 and not hasattr(D.layers[0], "norm3")   # EdgeCrafter: gateway, FFN, its norm2 after the FFN; query_pos once

    def norm(nm, src):
        return T.rmsnorm(E, nm.scale, nm.eps, src) if cn(nm) == "RMSNorm" else T.layernorm(E, nm, src)
    pos = None
    for i, L in enumerate(D.layers):
        if pos is None or not (V2 or EC):
            pos = E.emit("xv_eltwise", op="clamp", a=T.mlp(E, dec.query_pos_head.layers, ref, qact, name=f"decoder.{i}.query_pos"), min=-10, max=10)
        E.tap(pos, f"qpos.{i}"); E.tap(ref, f"qref.{i}")
        qp = T.add(E, tgt, pos)
        att = T.mha(E, L.self_attn, qp, tgt, f"decoder.{i}.self_attn")
        t1 = norm(L.norm1, T.add(E, tgt, att))
        q2 = T.add(E, t1, pos)
        ca = L.cross_attn
        assert getattr(ca, "method", "default") == "default" and abs(getattr(ca, "offset_scale", 0.5) - 0.5) < 1e-9
        c = T.msda(E, ca, q2, ref, memory, lev, list(ca.num_points_list), "bilinear", name=f"decoder.{i}.cross_attn")
        if EC or getattr(L, "use_gateway", True):
            gw = L.gateway
            gi = E.route(t1, c)
            g = T.lin(E, gw.gate, gi, "logistic", f"decoder.{i}.gate")
            g1 = E.emit("route", layers=str(g), groups=2, group_id=0)
            g2 = E.emit("route", layers=str(g), groups=2, group_id=1)
            a1 = E.emit("xv_eltwise", op="mul", a=g1, b=t1)
            a2 = E.emit("xv_eltwise", op="mul", a=g2, b=c)
            t2 = norm(gw.norm, T.add(E, a1, a2))
        else:
            t2 = norm(L.norm2, T.add(E, t1, c))
        if i == 0:
            E.tap(pos, "l0.qpos"); E.tap(t1, "l0.norm1"); E.tap(c, "l0.cross"); E.tap(t2, "l0.gate"); E.tap(tgt, "l0.tgt"); E.tap(ref, "l0.ref")
        if V2:                                   # SwiGLU: w3(silu(x1) * x2), (x1, x2) = halves of w12(x)
            w12 = T.lin(E, L.swish_ffn.w12, t2, name=f"decoder.{i}.w12")
            x1 = E.emit("route", layers=str(w12), groups=2, group_id=0)
            E.at(x1); x1 = E.emit("activation", activation="swish")
            x2 = E.emit("route", layers=str(w12), groups=2, group_id=1)
            f = T.lin(E, L.swish_ffn.w3, E.emit("xv_eltwise", op="mul", a=x1, b=x2))
        else:
            f = T.lin(E, L.linear1, t2, T.act_of(L.activation))
            f = T.lin(E, L.linear2, f)
        t3 = norm(L.norm2 if EC else L.norm3, T.add(E, t2, f))
        if i == 0:
            pre = T.mlp(E, dec.pre_bbox_head.layers, t3, mact)
            ref0 = E.emit("xv_eltwise", op="sigmoid", a=T.add(E, pre, E.emit("xv_eltwise", op="inv_sigmoid", a=ref)))
        x_in = t3 if prev_out is None else T.add(E, t3, prev_out)
        corners = T.mlp(E, dec.dec_bbox_head[i].layers, x_in, mact)
        if prev_corners is not None:
            corners = T.add(E, corners, prev_corners)
        E.tap(corners, f"corners.{i}"); E.tap(t3, f"dec_out.{i}")
        sm, dist = integral(corners, rm)
        box = dist2bbox(ref0, dist, rs)
        if i == D.eval_idx:
            lg = T.lin(E, dec.dec_score_head[i], t3)
            E.tap(lg, "score_head")
            lq = D.lqe_layers[i]
            tk = E.emit("xv_ctopk", **{"from": sm, "groups": 4, "k": lq.k})
            Wst = np.zeros((4 * (lq.k + 1), 4 * lq.k))          # per side [top-k ..., mean]
            for sd in range(4):
                for j in range(lq.k):
                    Wst[sd * (lq.k + 1) + j, sd * lq.k + j] = 1
                    Wst[sd * (lq.k + 1) + lq.k, sd * lq.k + j] = 1.0 / lq.k
            st_ = T.raw_linear(E, Wst, np.zeros(4 * (lq.k + 1)), tk, name="lqe.stat")
            qs = T.mlp(E, lq.reg_conf.layers, st_, T.act_of(getattr(lq.reg_conf, "act", torch.nn.ReLU())), name="lqe")
            E.tap(qs, "lqe"); E.tap(tk, "lqe_topk")
            lg = E.emit("xv_eltwise", op="add", a=lg, b=qs)
            E.tap(lg, "logits"); E.tap(box, "boxes")
            E.emit("xv_detr", logits=lg, boxes=box, topk=300)
            break
        prev_corners, prev_out, ref, tgt = corners, t3, box, t3
    ext = {}
    for k_, v_ in REFI.items():
        t_ = f64(v_[0])
        ext[k_] = t_.T[:, None, :] if t_.ndim == 2 else t_
    acc = 0
    for i in range(D.eval_idx + 1):          # the accumulated corners
        acc = acc + f64(REFI[f"bbox_head.{i}"][0]).T[:, None, :]
        ext[f"corners.{i}"] = acc
    np.savez(a.cfg + ".ref.npz", logits=f64(REF["pred_logits"][0]).T[:, None, :], boxes=f64(REF["pred_boxes"][0]).T[:, None, :], **ext)
    net = dict(batch=1, subdivisions=1, width=S, height=S, channels=3, xv_resize="stretch", xv_interp=a.interp)
    hdr = (f"converted from {os.path.basename(a.pt)} ({cn(model.backbone)}, D-FINE decoder, {len(D.layers)} layers, eval_idx {D.eval_idx}) by tools_xver/rtdetr2darknet.py\n"
           "eval: -thresh 0 -max_det 300 -rect 32 (stretch to the network size, top-300 (query, class) pairs)")
    nl, nw = E.write(a.cfg, a.weights, net, hdr)
    print(f"{a.pt}: {nl} darknet layers, {nw} weights -> {a.cfg}")
    sys.exit(0)
eval_idx = D.eval_idx
qact = T.act_of(getattr(dec.query_pos_head, "act", torch.nn.ReLU()))
for i, L in enumerate(D.layers):
    pos = T.mlp(E, dec.query_pos_head.layers, ref, qact, name=f"decoder.{i}.query_pos")
    qp = T.add(E, tgt, pos)
    att = T.mha(E, L.self_attn, qp, tgt, f"decoder.{i}.self_attn")
    t1 = T.layernorm(E, L.norm1, T.add(E, tgt, att))
    q2 = T.add(E, t1, pos)
    ca = L.cross_attn
    npts = list(ca.num_points_list) if hasattr(ca, "num_points_list") else [ca.num_points] * ca.num_levels
    c = T.msda(E, ca, q2, ref, memory, lev, npts, "discrete" if getattr(ca, "method", "default") == "discrete" else "bilinear",
               name=f"decoder.{i}.cross_attn")
    t2 = T.layernorm(E, L.norm2, T.add(E, t1, c))
    f = T.lin(E, L.linear1, t2, T.act_of(L.activation))
    f = T.lin(E, L.linear2, f)
    t3 = T.layernorm(E, L.norm3, T.add(E, t2, f))
    bb = T.mlp(E, dec.dec_bbox_head[i].layers, t3, mact)
    inv = E.emit("xv_eltwise", op="inv_sigmoid", a=ref)
    new_ref = E.emit("xv_eltwise", op="sigmoid", a=T.add(E, bb, inv))
    if i == eval_idx:
        lg = T.lin(E, dec.dec_score_head[i], t3)
        E.tap(lg, "logits"); E.tap(new_ref, "boxes")
        E.emit("xv_detr", logits=lg, boxes=new_ref, topk=300)
        break
    tgt, ref = t3, new_ref

np.savez(a.cfg + ".ref.npz", logits=f64(REF["pred_logits"][0]).T[:, None, :], boxes=f64(REF["pred_boxes"][0]).T[:, None, :])
net = dict(batch=1, subdivisions=1, width=S, height=S, channels=3, xv_resize="stretch", xv_interp=a.interp)
hdr = (f"converted from {os.path.basename(a.pt)} ({cn(model.backbone)}, {len(D.layers)} decoder layers, eval_idx {eval_idx}) by tools_xver/rtdetr2darknet.py\n"
       "eval: -thresh 0 -max_det 300 -rect 32 (stretch to the network size, top-300 (query, class) pairs)")
nl, nw = E.write(a.cfg, a.weights, net, hdr)
print(f"{a.pt}: {nl} darknet layers, {nw} weights -> {a.cfg}")
