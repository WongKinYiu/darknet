"""ViT backbones as darknet layers (DEIMv2 DINOv3STAs: ViT-Tiny / ViT-Tiny+ and DINOv3 ViT-S16 / S16+).

Token layout: a C x 1 x N map ([class token, (register tokens,) patch tokens], N = 1 + R + H*W), built with
[xv_flatcat] from [xv_const] tokens and the patch-embedding conv; blocks = LayerNorm ([xv_norm]), [attention] over the
N tokens, MLP; the patch grid comes back with [xv_slice]. 2D RoPE (DINOv3 / DEIMv2 ViT: rotate-half form, patches only)
at the conversion size: q|k -> q|k * cos + R(q|k) * sin with R (rotate-half, block diagonal per head) folded into a
second q|k projection, cos / sin = [xv_const] maps (class / register tokens: cos 1, sin 0).
"""
import numpy as np
import torch

from xv_emit import f64
import xv_tfm as T


def rope_consts(sin, cos, heads, n_prefix, C):
    """sin / cos (1, 1, HW, hd) -> (2C x N) maps for the q|k channels (heads blocks of hd per q and k)"""
    hd = sin.shape[-1]
    s_ = f64(sin).reshape(-1, hd); c_ = f64(cos).reshape(-1, hd)    # HW x hd
    hw = s_.shape[0]
    assert heads * hd == C, (heads, hd, C)
    S = np.zeros((2 * C, n_prefix + hw)); Cc = np.zeros((2 * C, n_prefix + hw))
    Cc[:, :n_prefix] = 1.0
    for blk in range(2 * heads):
        S[blk * hd:(blk + 1) * hd, n_prefix:] = s_.T
        Cc[blk * hd:(blk + 1) * hd, n_prefix:] = c_.T
    return S, Cc


def rot_half(hd, nblk):
    """rotate_half per head: [x1, x2] -> [-x2, x1] (block diagonal, nblk blocks of hd)"""
    r = np.zeros((hd, hd)); h = hd // 2
    r[:h, h:] = -np.eye(h); r[h:, :h] = np.eye(h)
    return np.kron(np.eye(nblk), r)


def attn_rope(E, x, qkv_w, qkv_b, proj, heads, C, rope, name, gamma=None):
    """self-attention with RoPE: qkv (3C x C), proj nn.Linear (gamma: a LayerScale after it, folded); rope = (Smap,
    Cmap) or None -> output layer"""
    hd = C // heads
    W = f64(qkv_w); B = f64(qkv_b) if qkv_b is not None else np.zeros(3 * C)
    qk = T.raw_linear(E, W[:2 * C], B[:2 * C], x, name=f"{name}.qk")
    v = T.raw_linear(E, W[2 * C:], B[2 * C:], x, name=f"{name}.v")
    if rope is not None:
        Rm = rot_half(hd, 2 * heads)
        rq = T.raw_linear(E, Rm @ W[:2 * C], Rm @ B[:2 * C], x, name=f"{name}.qk_rot")
        sc, cc = rope
        a1 = E.emit("xv_eltwise", op="mul", a=qk, b=cc)
        a2 = E.emit("xv_eltwise", op="mul", a=rq, b=sc)
        qk = T.add(E, a1, a2)
    E.emit("attention", heads=heads, head_dim=hd, v_dim=hd, q=qk, q_offset=0, q_stride=hd, k=qk, k_offset=C, k_stride=hd,
           v=v, v_offset=0, v_stride=hd, scale=f"{hd ** -0.5:.9g}")
    pw = f64(proj.weight); pb = f64(proj.bias) if proj.bias is not None else np.zeros(C)
    if gamma is not None:
        pw, pb = pw * gamma[:, None], pb * gamma
    return T.raw_linear(E, pw, pb, E.last, name=f"{name}.proj")


def _gamma(ls):
    return f64(ls.gamma) if hasattr(ls, "gamma") else None


def dinov3(E, vt, S, layers, src):
    """DEIMv2 engine/backbone/dinov3 DinoVisionTransformer.get_intermediate_layers(n=layers, norm=True): class +
    storage tokens, pre-norm blocks with LayerScale (folded into proj / fc2), Mlp or SwiGLU FFN, RoPE on the patches"""
    p = vt.patch_size; C = vt.embed_dim; Hc = Wc = S // p
    heads = vt.num_heads
    E.at(src)
    pe = E.conv(f64(vt.patch_embed.proj.weight), f64(vt.patch_embed.proj.bias), p, 0, 1, 1, "linear", "patch_embed")
    if type(vt.patch_embed.norm).__name__ != "Identity":
        pe = T.layernorm(E, vt.patch_embed.norm, pe)
    pre = [f64(vt.cls_token[0, 0])] + ([f64(t) for t in vt.storage_tokens[0]] if vt.n_storage_tokens else [])
    npre = len(pre)
    pc = T.const(E, np.stack(pre, 1).reshape(C, 1, npre), "cls_storage_tokens")
    x = E.emit("xv_flatcat", layers=f"{pc},{pe}")
    with torch.no_grad():
        sin, cos = vt.rope_embed(H=Hc, W=Wc)
    Sm, Cm = rope_consts(sin, cos, heads, npre, C)
    rope = (T.const(E, Sm, "rope.sin"), T.const(E, Cm, "rope.cos"))
    outs = []
    for i, blk in enumerate(vt.blocks):
        qkv = blk.attn.qkv
        qb = f64(qkv.bias) * (f64(qkv.bias_mask) if hasattr(qkv, "bias_mask") else 1.0) if qkv.bias is not None else None
        a = attn_rope(E, T.layernorm(E, blk.norm1, x), qkv.weight, qb, blk.attn.proj, heads, C, rope, f"blocks.{i}.attn", _gamma(blk.ls1))
        x = T.add(E, x, a)
        mlp = blk.mlp; g2 = _gamma(blk.ls2)
        h_in = T.layernorm(E, blk.norm2, x)
        if hasattr(mlp, "w1"):                                     # SwiGLU: w3(silu(w1 x) * w2 x)
            x1 = T.lin(E, mlp.w1, h_in, "swish", f"blocks.{i}.mlp.w1")
            x2 = T.lin(E, mlp.w2, h_in, name=f"blocks.{i}.mlp.w2")
            hid, last = E.emit("xv_eltwise", op="mul", a=x1, b=x2), mlp.w3
        else:
            hid, last = T.lin(E, mlp.fc1, h_in, T.act_of(mlp.act), f"blocks.{i}.mlp.fc1"), mlp.fc2
        lw = f64(last.weight); lb = f64(last.bias) if last.bias is not None else np.zeros(C)
        if g2 is not None:
            lw, lb = lw * g2[:, None], lb * g2
        x = T.add(E, x, T.raw_linear(E, lw, lb, hid, name=f"blocks.{i}.mlp.out"))
        if i in layers:
            xn = T.layernorm(E, vt.norm, x)
            outs.append(E.emit("xv_slice", **{"from": xn, "start": npre, "w": Wc, "h": Hc}))
    return outs


def vit_tiny(E, vt, S, src=-1):
    """DEIMv2 engine/backbone/vit_tiny.VisionTransformer (pre-norm blocks, GELU MLP, RoPE, 1 class token) on the
    S x S input; returns the patch-grid maps (C x S/p x S/p) after the return_layers blocks"""
    m = vt._model
    p = vt.patch_size
    C = vt.embed_dim
    Hc = Wc = S // p
    heads = m.blocks[0].attn.num_heads
    E.at(src)
    pe = E.conv(f64(m.patch_embed.proj.weight), f64(m.patch_embed.proj.bias), p, 0, 1, 1, "linear", "patch_embed")
    cls = T.const(E, f64(m.cls_token[0, 0]).reshape(C, 1, 1), "cls_token")
    x = E.emit("xv_flatcat", layers=f"{cls},{pe}")
    with torch.no_grad():
        sin, cos = m.rope_embed(H=Hc, W=Wc)
    Sm, Cm = rope_consts(sin, cos, heads, 1, C)
    rope = (T.const(E, Sm, "rope.sin"), T.const(E, Cm, "rope.cos"))
    outs = []
    for i, blk in enumerate(m.blocks):
        a = attn_rope(E, T.layernorm(E, blk.norm1, x), blk.attn.qkv.weight, blk.attn.qkv.bias, blk.attn.proj, heads, C, rope, f"blocks.{i}.attn")
        x = T.add(E, x, a)
        h = T.lin(E, blk.mlp.fc1, T.layernorm(E, blk.norm2, x), T.act_of(blk.mlp.act), f"blocks.{i}.mlp.fc1")
        x = T.add(E, x, T.lin(E, blk.mlp.fc2, h, name=f"blocks.{i}.mlp.fc2"))
        if i in vt.return_layers:
            outs.append(E.emit("xv_slice", **{"from": x, "start": 1, "w": Wc, "h": Hc}))
    return outs


def dinov3_stas(E, bb, S, fx_emit, custom):
    """DEIMv2 DINOv3STAs: ViT features at 2x / 1x / 0.5x (bilinear) + the STA conv branch, concat, 1x1 conv + BN"""
    assert E.last == -1, "the backbone must be the first layers (it reads the network input twice)"
    img = E.conv(np.eye(3).reshape(3, 3, 1, 1), np.zeros(3), name="input")    # layer 0: the image, for both branches
    if type(bb.dinov3).__name__ == "VisionTransformer":
        feats = vit_tiny(E, bb.dinov3, S, img)
    else:
        feats = dinov3(E, bb.dinov3, S, list(bb.interaction_indexes), img)
    if len(feats) == 1:
        feats = feats * 3
    Hc = S // 16
    ns = len(feats) - 2
    sem = []
    for i, f in enumerate(feats):
        r = int(Hc * 2 ** (ns - i))
        sem.append(f if r == Hc else E.emit("xv_resize", **{"from": f, "w": r, "h": r}))
    if bb.use_sta:
        det = fx_emit(E, bb.sta, inputs=[torch.zeros(1, 3, S, S)], in_layers=[img], custom=custom)
        sem = [E.route(s_, d_) for s_, d_ in zip(sem, det)]
    outs = []
    for i in range(3):
        E.at(sem[i])
        outs.append(E.conv_bn(bb.convs[i], bb.norms[i], name=f"backbone.convs.{i}"))
    return outs


def ec_vit_adapter(E, ad, S, fx_emit, custom):
    """EdgeCrafter ViTAdapter: ECViT (conv-pyramid patch embedding, 1 register token, pre-norm blocks, RoPE) ->
    mean of the return_layers token maps -> 2x / 1x / 0.5x (bilinear) -> ConvNorm projector(s)"""
    vt = ad.backbone
    C = vt.embed_dim; p = ad.patch_size; Hc = Wc = S // p
    heads = vt.blocks[0].attn.num_heads
    assert E.last == -1
    pe = fx_emit(E, vt.patch_embed, S, custom=custom)[0]
    reg = T.const(E, f64(vt.register_token[0, 0]).reshape(C, 1, 1), "register_token")
    x = E.emit("xv_flatcat", layers=f"{reg},{pe}")
    with torch.no_grad():
        sin, cos = vt.rope_embed(H=Hc, W=Wc)
    Sm, Cm = rope_consts(sin, cos, heads, 1, C)
    rope = (T.const(E, Sm, "rope.sin"), T.const(E, Cm, "rope.cos"))
    outs = []
    for i, blk in enumerate(vt.blocks):
        a_ = attn_rope(E, T.layernorm(E, blk.norm1, x), blk.attn.qkv.weight, blk.attn.qkv.bias, blk.attn.proj, heads, C, rope, f"blocks.{i}.attn")
        x = T.add(E, x, a_)
        h = T.lin(E, blk.mlp.fc1, T.layernorm(E, blk.norm2, x), T.act_of(blk.mlp.act), f"blocks.{i}.mlp.fc1")
        x = T.add(E, x, T.lin(E, blk.mlp.fc2, h, name=f"blocks.{i}.mlp.fc2"))
        if i in vt.return_layers:
            outs.append(E.emit("xv_slice", **{"from": x, "start": 1, "w": Wc, "h": Hc}))
    m = outs[0]
    for o in outs[1:]:
        m = T.add(E, m, o)
    if len(outs) > 1:
        m = T.affine(E, m, np.full(C, 1.0 / len(outs)), np.zeros(C))
    lv = []
    for i in range(ad.num_levels):
        r = int(Hc * 2 ** (1 - i))
        lv.append(m if r == Hc else E.emit("xv_resize", **{"from": m, "w": r, "h": r}))
    if len(ad.projector) == 1:
        r = int(Hc * 2 ** (1 - (ad.num_levels - 1)))
        lv[-1] = fx_emit(E, ad.projector[-1], inputs=[torch.zeros(1, C, r, r)], in_layers=[lv[-1]], custom=custom)[0]
    else:
        lv = [fx_emit(E, pj, inputs=[torch.zeros(1, C, int(Hc * 2 ** (1 - i)), int(Hc * 2 ** (1 - i)))], in_layers=[f], custom=custom)[0]
              for i, (pj, f) in enumerate(zip(ad.projector, lv))]
    return lv
