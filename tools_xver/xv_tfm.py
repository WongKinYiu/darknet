"""Transformer building blocks for the DETR / ViT converters (darknet layers via xv_emit.Emitter).

Tokens are the positions of darknet maps: a C x H x W map is H*W tokens of dimension C (an encoder level), a decoder
query set is C x 1 x Q. Linear = 1x1 conv; nn.MultiheadAttention = q|k conv on (x + pos), v conv on x, [attention],
out_proj; LayerNorm = [xv_norm type=layer] + per-channel affine (1x1 depthwise conv).
"""
import numpy as np

from xv_emit import act_name, f64

ACT = {"relu": "relu", "gelu": "gelu_erf", "silu": "swish", "ReLU": "relu", "GELU": "gelu_erf", "SiLU": "swish",
       "GELUActivation": "gelu_erf"}     # transformers GELUActivation: the exact (erf) GELU


def act_of(a):
    """darknet activation of an activation module or function (F.relu, F.gelu, ...)"""
    n = type(a).__name__ if isinstance(a, object) and type(a).__name__ not in ("function", "builtin_function_or_method") else a.__name__
    return ACT.get(n, ACT.get(n.lower(), n))


def lin(E, m, src, act="linear", name=None, rows=None, extra_bias=None):
    """nn.Linear m on the tokens of layer src (rows: a subset of the outputs)"""
    w = f64(m.weight); b = f64(m.bias) if m.bias is not None else np.zeros(w.shape[0])
    if rows is not None:
        w, b = w[rows], b[rows]
    if extra_bias is not None:
        b = b + extra_bias
    E.at(src)
    return E.conv(w[:, :, None, None], b, 1, 0, 1, 1, act, name)


def raw_linear(E, w, b, src, act="linear", name=None):
    E.at(src)
    return E.conv(np.asarray(w, np.float64)[:, :, None, None], np.asarray(b, np.float64), 1, 0, 1, 1, act, name)


def affine(E, src, scale, shift, act="linear", name=None):
    E.at(src)
    c = scale.size
    return E.conv(scale.reshape(c, 1, 1, 1), shift, 1, 0, c, 1, act, name)


def layernorm(E, ln, src, name=None):
    """nn.LayerNorm over the channels of every token"""
    E.at(src)
    E.emit("xv_norm", type="layer", eps=f"{ln.eps:g}")
    c = ln.normalized_shape[0]
    w = f64(ln.weight) if ln.weight is not None else np.ones(c)
    b = f64(ln.bias) if getattr(ln, "bias", None) is not None else np.zeros(c)
    return affine(E, E.last, w, b, "linear", name)


def rmsnorm(E, scale, eps, src, name=None):
    E.at(src)
    E.emit("xv_norm", type="rms", eps=f"{eps:g}")
    return affine(E, E.last, f64(scale), np.zeros(scale.numel()), "linear", name)


def add(E, a, b):
    E.at(a)
    return E.emit("shortcut", **{"from": str(b), "activation": "linear"})


def mha(E, m, q_src, v_src, name=""):
    """nn.MultiheadAttention (batch_first, no masks): q = k = q_src tokens, v = v_src tokens -> out_proj output"""
    C = m.embed_dim; nh = m.num_heads; hd = C // nh
    W = f64(m.in_proj_weight); B = f64(m.in_proj_bias) if m.in_proj_bias is not None else np.zeros(3 * C)
    qk = raw_linear(E, W[:2 * C], B[:2 * C], q_src, name=f"{name}.qk")
    v = raw_linear(E, W[2 * C:], B[2 * C:], v_src, name=f"{name}.v")
    E.emit("attention", heads=nh, head_dim=hd, v_dim=hd, q=qk, q_offset=0, q_stride=hd, k=qk, k_offset=C, k_stride=hd,
           v=v, v_offset=0, v_stride=hd, scale=f"{hd ** -0.5:.9g}")
    return lin(E, m.out_proj, E.last, name=f"{name}.out_proj")


def mlp(E, layers, src, act="relu", last_act="linear", name=""):
    """an MLP (list of nn.Linear) with act between the layers"""
    y = src
    for i, l in enumerate(layers):
        y = lin(E, l, y, ACT.get(act, act) if i < len(layers) - 1 else last_act, f"{name}.{i}")
    return y


def const(E, arr, name=None):
    """a constant C x H x W (or C x N) tensor from the weights file"""
    a = np.asarray(arr, np.float64)
    if a.ndim == 2:
        a = a[:, None, :]
    c, h, w = a.shape
    idx = E.emit("xv_const", c=c, h=h, w=w)
    E.wbuf.append(a.reshape(-1))
    if name:
        E.pmap.append(dict(layer=idx, module=name))
    return idx


def msda(E, m, query_src, ref_src, value_src, levels, points, method="bilinear", value_proj=True, output_proj=True, name=""):
    """MSDeformableAttention (RT-DETRv2 / D-FINE form): offsets / attention weights from the query tokens, the
    (projected) value = flattened memory levels; ref = 4 x Q (cx cy w h). Returns the layer of the output."""
    v = lin(E, m.value_proj, value_src, name=f"{name}.value_proj") if value_proj and getattr(m, "value_proj", None) is not None else value_src
    off = lin(E, m.sampling_offsets, query_src, name=f"{name}.sampling_offsets")
    att = lin(E, m.attention_weights, query_src, name=f"{name}.attention_weights")
    o = E.emit("xv_msda", value=v, offsets=off, attn=att, ref=ref_src, levels=",".join(map(str, levels)),
               points=",".join(map(str, points)), heads=m.num_heads, method=method)
    if output_proj and getattr(m, "output_proj", None) is not None:
        o = lin(E, m.output_proj, o, name=f"{name}.output_proj")
    return o
