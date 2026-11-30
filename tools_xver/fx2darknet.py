"""torch.fx -> darknet layers, for CNN graphs that are not an ultralytics-style module list (YOLOv6, ...).

    outs = fx_emit(E, module, size)   # E: xv_emit.Emitter; module(x) returns a tensor or a list / tuple of tensors
                                      # returns the darknet layer index of every output

Leaf modules: Conv2d, BatchNorm2d, activations, MaxPool2d, Upsample, ConvTranspose2d, Identity. A Conv2d followed by
its only user BatchNorm2d and then its only user activation is one [convolutional] (BN folded in float64). Functions:
cat (channels), add (a + b, alpha * a + b with a scalar / per-channel parameter), mul by a parameter, chunk / split into
equal channel halves, interpolate nearest (integer factor). ConvTranspose2d(k=2, s=2, p=0) = 1x1 conv to 4 x C_out
channels + [space_to_depth reverse=1] (depth to space). Anything else raises.

Also: reference outputs for the forward check (save_reference): the same test input as tools_xver/check_forward.py.
"""
import operator

import numpy as np
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F
from torch.fx.passes.shape_prop import ShapeProp

from xv_emit import act_name, f64
from xv_paths import TEST_IMAGE

ACT_T = (nn.ReLU, nn.SiLU, nn.Hardswish, nn.Hardsigmoid, nn.LeakyReLU, nn.Sigmoid, nn.Mish, nn.GELU, nn.ReLU6, nn.Tanh)
LEAF = (nn.Conv2d, nn.BatchNorm2d, nn.MaxPool2d, nn.AvgPool2d, nn.Upsample, nn.ConvTranspose2d, nn.Identity) + ACT_T
LEAF_NAMES = ("FrozenBatchNorm2d",)      # BN-like modules traced as one node
F_ACT = {F.relu: "relu", F.silu: "swish", torch.sigmoid: "logistic", F.sigmoid: "logistic", F.gelu: "gelu_erf",
         torch.relu: "relu", F.hardswish: "hard_swish", F.relu6: "relu6"}


class _Tracer(fx.Tracer):
    custom = ()

    def is_leaf_module(self, m, qn):
        return isinstance(m, LEAF) or type(m).__name__ in LEAF_NAMES or type(m).__name__ in self.custom


def _bn_affine(m):
    """scale, shift of an eval BN (BatchNorm2d / FrozenBatchNorm2d)"""
    w = f64(m.weight) if getattr(m, "weight", None) is not None else np.ones(m.running_mean.numel())
    b = f64(m.bias) if getattr(m, "bias", None) is not None else np.zeros(m.running_mean.numel())
    sc = w / np.sqrt(f64(m.running_var) + getattr(m, "eps", 1e-5))
    return sc, b - f64(m.running_mean) * sc


def test_input(H, W, image=TEST_IMAGE):
    """the check_forward.py input: plain letterbox to H x W, RGB / 255, NCHW float32"""
    import cv2
    img0 = cv2.imread(image)
    r = min(H / img0.shape[0], W / img0.shape[1])
    nw, nh = int(round(img0.shape[1] * r)), int(round(img0.shape[0] * r))
    im = cv2.resize(img0, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = (H - nh) // 2, (W - nw) // 2
    im = cv2.copyMakeBorder(im, top, H - nh - top, left, W - nw - left, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return np.ascontiguousarray(im[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32)[None] / 255.0


def save_reference(path, module, size, names):
    """run module on the test input; save its outputs as names[i] (forward check of converters with ref.npz)"""
    x = torch.from_numpy(test_input(size, size))
    with torch.no_grad():
        out = module(x)
    out = [out] if isinstance(out, torch.Tensor) else list(out)
    np.savez(path, **{n: o.detach().double().numpy()[0] for n, o in zip(names, out)})


def fx_emit(E, module, size=None, inputs=None, in_layers=None, custom=None):
    """inputs: example tensors (default one 1 x 3 x size x size); in_layers: the darknet layer of each placeholder
    (default: the network input); custom: {class name: handler(E, module, in_layers, in_tensors) -> layer} for
    modules fx cannot trace (handled as leaves; a handler can call fx_emit on their parts)"""
    custom = custom or {}
    if type(module).__name__ in custom:          # the root itself is a custom module
        return [custom[type(module).__name__](E, module, in_layers if in_layers is not None else [-1], inputs or [torch.zeros(1, 3, size, size)])]
    tr = _Tracer(); tr.custom = tuple(custom)
    gm = fx.GraphModule(module, tr.trace(module))
    if inputs is None:
        inputs = [torch.zeros(1, 3, size, size)]
    ShapeProp(gm).propagate(*inputs)
    ph_i = 0
    mods = dict(gm.named_modules())
    nodes = list(gm.graph.nodes)
    users = {n: list(n.users) for n in nodes}
    val = {}          # node -> darknet layer index | ("param", tensor) | ("list", [layers]) | ("scalar", v)
    done = set()      # nodes folded into an earlier layer

    def shape(n):
        return n.meta["tensor_meta"].shape

    def mod_of(n):
        return mods[n.target] if n.op == "call_module" else None

    def only_user(n, types):
        u = users[n]
        if len(u) == 1 and u[0].op == "call_module" and (isinstance(mods[u[0].target], types) or
                                                         (types is nn.BatchNorm2d and type(mods[u[0].target]).__name__ in LEAF_NAMES)):
            return u[0]
        return None

    def only_user_fact(n):
        """a functional activation as the only user"""
        u = users[n]
        if len(u) == 1 and u[0].op in ("call_function", "call_method") and u[0].target in F_ACT and len(u[0].args) == 1:
            return u[0]
        return None

    def src(n):
        v = val[n]
        if isinstance(v, tuple):
            raise ValueError(f"{n} is not a feature map ({v[0]})")
        return v

    def emit_conv_like(n, w, b, stride, padding, groups, dilation):
        """conv node n with weight w / bias b: fold a following BN and activation"""
        last = n
        bn = only_user(n, nn.BatchNorm2d)
        if bn is not None:
            sc, sh = _bn_affine(mods[bn.target])
            w = w * sc.reshape(-1, *([1] * (w.ndim - 1)))
            b = b * sc + sh
            done.add(bn); last = bn
        act = "linear"
        an = only_user(last, ACT_T)
        if an is not None:
            act = act_name(mods[an.target]); done.add(an); last = an
        else:
            fa = only_user_fact(last)
            if fa is not None:
                act = F_ACT[fa.target]; done.add(fa); last = fa
        return w, b, act, last

    for n in nodes:
        if n in done:
            continue
        if n.op == "placeholder":
            if in_layers is not None:
                val[n] = in_layers[ph_i]; ph_i += 1
            elif len(users[n]) > 1:
                val[n] = E.emit("silence")      # the input is read by several layers: a copy at layer 0
            else:
                val[n] = -1
            continue
        if n.op == "get_attr":
            t = gm
            for p in n.target.split("."):
                t = getattr(t, p)
            val[n] = ("param", t.detach())
            continue
        if n.op == "output":
            outs = n.args[0]
            outs = [outs] if isinstance(outs, fx.Node) else list(outs)
            return [src(o) for o in outs]
        m = mod_of(n)
        args = n.args
        if m is not None and type(m).__name__ in custom:
            ins = [a_ for a_ in args if isinstance(a_, fx.Node)]
            val[n] = custom[type(m).__name__](E, m, [src(a_) for a_ in ins],
                                              [torch.zeros(tuple(a_.meta["tensor_meta"].shape)) for a_ in ins])
            continue
        if isinstance(m, nn.Conv2d):
            x = src(args[0])
            if x >= 0:
                E.at(x)
            w = f64(m.weight); b = f64(m.bias) if m.bias is not None else np.zeros(w.shape[0])
            w, b, act, last = emit_conv_like(n, w, b, m.stride, m.padding, m.groups, m.dilation)
            idx = E.conv(w, b, m.stride, m.padding, m.groups, m.dilation, act, n.target)
            val[n] = val[last] = idx
        elif isinstance(m, nn.ConvTranspose2d):
            assert m.kernel_size == (2, 2) and m.stride == (2, 2) and m.padding == (0, 0) and m.groups == 1, m
            x = src(args[0])
            E.at(x)
            W = f64(m.weight)                      # [C_in, C_out, 2, 2]
            ci, co = W.shape[:2]
            b0 = f64(m.bias) if m.bias is not None else np.zeros(co)
            # group g = (dy, dx) in the ReOrg order (0,0), (1,0), (0,1), (1,1); rows g * C_out + o
            rows = [W[:, :, dy, dx].T for dy, dx in ((0, 0), (1, 0), (0, 1), (1, 1))]
            w1 = np.concatenate(rows, 0).reshape(4 * co, ci, 1, 1)
            b1 = np.tile(b0, 4)
            E.conv(w1, b1, 1, 0, 1, 1, "linear", n.target)
            val[n] = E.emit("space_to_depth", reverse=1)   # a following BN / activation: their own nodes below
        elif isinstance(m, nn.BatchNorm2d) or type(m).__name__ in LEAF_NAMES:   # a BN not after a conv: affine
            x = src(args[0])
            E.at(x)
            sc, sh = _bn_affine(m)
            act = "linear"; last = n
            an = only_user(n, ACT_T)
            if an is not None:
                act = act_name(mods[an.target]); done.add(an); last = an
            val[n] = val[last] = E.conv(sc.reshape(-1, 1, 1, 1), sh, 1, 0, sc.size, 1, act, n.target)
        elif isinstance(m, ACT_T):
            E.at(src(args[0]))
            val[n] = E.emit("activation", activation=act_name(m))
        elif n.op in ("call_function", "call_method") and n.target in F_ACT and len(args) == 1:
            E.at(src(args[0]))
            val[n] = E.emit("activation", activation=F_ACT[n.target])
        elif (isinstance(m, nn.AdaptiveAvgPool2d) and m.output_size in (1, (1, 1))) or \
                (n.op == "call_function" and n.target is F.adaptive_avg_pool2d and args[1] in (1, (1, 1))):
            E.at(src(args[0]))                       # global average: C x 1 x 1
            val[n] = E.emit("xv_reduce", op="mean")
        elif isinstance(m, nn.AvgPool2d):
            k = m.kernel_size if isinstance(m.kernel_size, int) else m.kernel_size[0]
            s_ = m.stride if isinstance(m.stride, int) else m.stride[0]
            p = m.padding if isinstance(m.padding, int) else m.padding[0]
            hi = shape(args[0])[2]; wi = shape(args[0])[3]
            assert not m.ceil_mode or ((hi + 2 * p - k) % s_ == 0 and (wi + 2 * p - k) % s_ == 0), m   # ceil = floor here
            E.at(src(args[0]))
            if p and m.count_include_pad:        # PyTorch default: the zero padding counts (darknet's average excludes it)
                E.emit("xv_pad", **{"from": src(args[0]), "left": p, "right": p, "top": p, "bottom": p})
                val[n] = E.emit("local_avgpool", size=k, stride=s_, padding=0)
            else:
                val[n] = E.emit("local_avgpool", size=k, stride=s_, padding=2 * p)
        elif n.op == "call_function" and n.target in (F.max_pool2d, F.avg_pool2d):
            names = ("input", "kernel_size", "stride", "padding")
            kv = dict(zip(names, args)); kv.update(n.kwargs)
            k = kv["kernel_size"]; k = k if isinstance(k, int) else k[0]
            s_ = kv.get("stride") or k; s_ = s_ if isinstance(s_, int) else s_[0]
            p = kv.get("padding", 0); p = p if isinstance(p, int) else p[0]
            hi, wi = shape(args[0])[2], shape(args[0])[3]
            ceil = kv.get("ceil_mode", False)
            assert not ceil or ((hi + 2 * p - k) % s_ == 0 and (wi + 2 * p - k) % s_ == 0), n   # ceil = floor here
            E.at(src(args[0]))
            if n.target is F.max_pool2d:
                val[n] = E.emit("maxpool", size=k, stride=s_, padding=2 * p)
            else:
                assert p == 0, "avg_pool2d with padding"
                val[n] = E.emit("local_avgpool", size=k, stride=s_, padding=0)
        elif n.op == "call_function" and n.target is F.pad:
            pd = args[1] if len(args) > 1 else n.kwargs["pad"]
            assert len(pd) == 4 and n.kwargs.get("value", 0) in (0, 0.0, None) and n.kwargs.get("mode", "constant") == "constant", n
            E.at(src(args[0]))
            val[n] = E.emit("xv_pad", left=pd[0], right=pd[1], top=pd[2], bottom=pd[3])
        elif isinstance(m, nn.Identity):
            val[n] = val[args[0]]
        elif isinstance(m, nn.MaxPool2d):
            k = m.kernel_size if isinstance(m.kernel_size, int) else m.kernel_size[0]
            s = m.stride if isinstance(m.stride, int) else m.stride[0]
            p = m.padding if isinstance(m.padding, int) else m.padding[0]
            assert m.dilation == 1 or m.dilation == (1, 1)
            hi, ho = shape(args[0])[2], shape(n)[2]
            assert ho == (hi + 2 * p - k) // s + 1, (m, hi, ho)     # ceil_mode only where it equals floor
            E.at(src(args[0]))
            val[n] = E.emit("maxpool", size=k, stride=s, padding=2 * p)
        elif isinstance(m, nn.Upsample) or (n.op == "call_function" and n.target is F.interpolate):
            mode = m.mode if m is not None else n.kwargs.get("mode", "nearest")
            assert mode == "nearest", mode
            hi, ho = shape(args[0])[2], shape(n)[2]
            assert ho % hi == 0
            E.at(src(args[0]))
            val[n] = E.emit("upsample", stride=ho // hi)
        elif n.op == "call_function" and n.target in (torch.cat, torch.concat, torch.concatenate) or (n.op == "call_method" and n.target == "cat"):
            dim = n.kwargs.get("dim", args[1] if len(args) > 1 else 0)
            dim = n.kwargs.get("axis", dim)
            assert dim in (1, -3), dim
            val[n] = E.route(*[src(a) for a in args[0]])
        elif (n.op == "call_function" and n.target in (operator.add, torch.add)) or (n.op == "call_method" and n.target == "add"):
            a_, b_ = args[0], args[1]
            pv = [t for t in (a_, b_) if not isinstance(t, fx.Node) or isinstance(val[t], tuple)]
            if pv:                                  # x + parameter / scalar: per-channel bias (1x1 depthwise conv)
                t = pv[0]; x_ = b_ if t is a_ else a_
                c = shape(x_)[1]
                bv = f64(val[t][1]).reshape(-1) if isinstance(t, fx.Node) else np.array([float(t)])
                bv = np.full(c, bv[0]) if bv.size == 1 else bv
                E.at(src(x_))
                val[n] = E.conv(np.ones((c, 1, 1, 1)), bv, 1, 0, c, 1, "linear", f"{n.name}.bias")
            elif tuple(shape(a_)) != tuple(shape(b_)):    # broadcast (C x 1 x 1 or 1 x H x W): [xv_eltwise op=add]
                big, sml = (a_, b_) if np.prod(shape(a_)) >= np.prod(shape(b_)) else (b_, a_)
                val[n] = E.emit("xv_eltwise", op="add", a=src(big), b=src(sml))
            else:
                ins = [src(t) for t in (a_, b_)]
                E.at(ins[0])
                val[n] = E.emit("shortcut", **{"from": str(ins[1]), "activation": "linear"})
        elif (n.op == "call_function" and n.target in (operator.mul, torch.mul)) or (n.op == "call_method" and n.target == "mul"):
            a_, b_ = args
            if isinstance(a_, fx.Node) and isinstance(val[a_], tuple) and val[a_][0] == "param":
                p_, x_ = val[a_][1], b_
            elif isinstance(b_, fx.Node) and isinstance(val[b_], tuple) and val[b_][0] == "param":
                p_, x_ = val[b_][1], a_
            elif isinstance(a_, (int, float)):
                p_, x_ = torch.tensor([float(a_)]), b_
            elif isinstance(b_, (int, float)):
                p_, x_ = torch.tensor([float(b_)]), a_
            else:                                   # two feature maps: elementwise (broadcast: 1 position / 1 channel)
                val[n] = E.emit("xv_eltwise", op="mul", a=src(a_), b=src(b_))
                continue
            c = shape(x_)[1]
            sc = f64(p_).reshape(-1)
            sc = np.full(c, sc[0]) if sc.size == 1 else sc
            E.at(src(x_))
            idx = E.conv(sc.reshape(-1, 1, 1, 1), np.zeros(c), 1, 0, c, 1, "linear", f"{n.name}.scale")
            val[n] = idx
        elif (n.op == "call_method" and n.target in ("chunk", "split")) or (n.op == "call_function" and n.target in (torch.chunk, torch.split)):
            x_ = args[0]
            c = shape(x_)[1]
            if n.target in ("chunk", torch.chunk):
                k = args[1] if len(args) > 1 else n.kwargs["chunks"]
            else:
                sz = args[1] if len(args) > 1 else n.kwargs["split_size_or_sections"]
                k = c // sz if isinstance(sz, int) else len(sz)
                assert isinstance(sz, int) or len(set(sz)) == 1, "equal splits only"
            dim = n.kwargs.get("dim", args[2] if len(args) > 2 else 0)
            assert dim in (1, -3) and c % k == 0
            val[n] = ("split", src(x_), k)
        elif n.op == "call_function" and n.target is operator.getitem:
            v = val[args[0]]
            if isinstance(v, tuple) and v[0] == "split":
                _, x_, k = v
                val[n] = E.emit("route", layers=str(x_), groups=k, group_id=args[1])
            elif isinstance(v, tuple) and v[0] == "list":
                val[n] = v[1][args[1]]
            else:
                raise ValueError(f"getitem on {v} at {n}")
        else:
            raise ValueError(f"fx2darknet: unsupported node {n.op} {n.target} ({n.name})")
    raise ValueError("no output node")


def elan4_handler(E, m, in_layers, in_tensors):
    """RepNCSPELAN4 (D-FINE / DEIM HybridEncoder): cv1 -> halves (a, b); c = cv2(b), d = cv3(c); cv4(cat(a, b, c, d))"""
    x = in_tensors[0]
    with torch.no_grad():
        y1 = m.cv1(x)
        h = y1.shape[1] // 2
        t2 = m.cv2(y1[:, h:])
        t3 = m.cv3(t2)
    c1 = fx_emit(E, m.cv1, inputs=[x], in_layers=in_layers, custom=CUSTOM_DETR)[0]
    b = E.emit("route", layers=str(c1), groups=2, group_id=1)
    c2 = fx_emit(E, m.cv2, inputs=[y1[:, h:]], in_layers=[b], custom=CUSTOM_DETR)[0]
    c3 = fx_emit(E, m.cv3, inputs=[t2], in_layers=[c2], custom=CUSTOM_DETR)[0]
    cat = E.route(c1, c2, c3)
    return fx_emit(E, m.cv4, inputs=[torch.cat([y1, t2, t3], 1)], in_layers=[cat], custom=CUSTOM_DETR)[0]


def csp2_handler(E, m, in_layers, in_tensors):
    """CSPLayer2 (DEIMv2 HybridEncoder / LiteEncoder; RepC3-like): (a, b) = halves of conv1(x); conv3(a + bottlenecks(b))"""
    x = in_tensors[0]
    with torch.no_grad():
        y = m.conv1(x)
        h = y.shape[1] // 2
        bt = m.bottlenecks(y[:, h:])
    c1 = fx_emit(E, m.conv1, inputs=[x], in_layers=in_layers, custom=CUSTOM_DETR)[0]
    a_ = E.emit("route", layers=str(c1), groups=2, group_id=0)
    b_ = E.emit("route", layers=str(c1), groups=2, group_id=1)
    bo = fx_emit(E, m.bottlenecks, inputs=[y[:, h:]], in_layers=[b_], custom=CUSTOM_DETR)[0]
    E.at(a_)
    s_ = E.emit("shortcut", **{"from": str(bo), "activation": "linear"})
    if isinstance(m.conv3, nn.Identity):
        return s_
    return fx_emit(E, m.conv3, inputs=[y[:, :h] + bt], in_layers=[s_], custom=CUSTOM_DETR)[0]


CUSTOM_DETR = {"RepNCSPELAN4": elan4_handler, "RepNCSPELAN5": elan4_handler, "CSPLayer2": csp2_handler}   # ELAN5: the same graph
