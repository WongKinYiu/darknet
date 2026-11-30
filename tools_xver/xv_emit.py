"""Shared darknet cfg / weights writer for the PyTorch -> darknet converters (tools_xver/*2darknet.py).

Every convolution is written as a [convolutional] with bias and no batch norm: a following BatchNorm2d is folded in
float64 (w' = w * g / sqrt(var + eps), b' = (b - mean) * g / sqrt(var + eps) + beta), as the official evaluations run
the fused model (ultralytics fuse(), YOLOv5 / v7 fuse, RepVGG deploy). Layer indices are darknet indices; route
sources are absolute indices. A "taps" list (darknet layer, PyTorch module name, note) is written next to the cfg for
the forward checks (tools_xver/check_forward.py).
"""
import json
import struct

import numpy as np

ACT = {"SiLU": "swish", "ReLU": "relu", "Identity": "linear", "Mish": "mish", "Sigmoid": "logistic",
       "GELU": "gelu_erf", "ReLU6": "relu6", "Hardswish": "hard_swish", "Hardsigmoid": "hard_sigmoid", "LeakyReLU": "leaky", "Tanh": "tanh"}


def act_name(m):
    """darknet activation of a torch activation module (None / Identity / False -> linear)"""
    if m is None or m is False:
        return "linear"
    n = type(m).__name__
    if n == "LeakyReLU" and abs(m.negative_slope - 0.1) > 1e-9:
        raise ValueError(f"LeakyReLU slope {m.negative_slope}")
    if n == "GELU" and getattr(m, "approximate", "none") != "none":
        raise ValueError("GELU tanh approximation")
    if n not in ACT:
        raise ValueError(f"activation {n}")
    return ACT[n]


def f64(t):
    if isinstance(t, np.ndarray):
        return t.astype(np.float64)
    return t.detach().double().cpu().numpy()


class Emitter:
    def __init__(self):
        self.sections, self.wbuf, self.pmap, self.taps = [], [], [], []

    @property
    def last(self):
        return len(self.sections) - 1

    def emit(self, name, **opts):
        self.sections.append((name, opts))
        return self.last

    def route(self, *srcs, **kw):
        srcs = [s for s in srcs]
        if len(srcs) == 1 and srcs[0] == self.last and not kw:
            return self.last            # already the current output
        return self.emit("route", layers=",".join(str(s) for s in srcs), **kw)

    def at(self, src):
        """make `src` the input of the next layer (a route when it is not the last layer)"""
        if src != self.last:
            self.emit("route", layers=str(src))
        return self.last

    def conv(self, w, b, stride=1, padding=0, groups=1, dilation=1, act="linear", name=None):
        """w: OIHW float64, b: O or None. Square kernels / strides."""
        o, i, kh, kw = w.shape
        assert kh == kw, "square kernels only"
        s = stride if isinstance(stride, int) else stride[0]
        if not isinstance(stride, int):
            assert stride[0] == stride[1]
        p = padding if isinstance(padding, int) else padding[0]
        if not isinstance(padding, int):
            assert padding[0] == padding[1], "symmetric padding only"
        d = dilation if isinstance(dilation, int) else dilation[0]
        idx = self.emit("convolutional", filters=o, size=kh, stride=s, padding=p, groups=groups, dilation=d,
                        activation=act)
        self.wbuf.append(np.zeros(o) if b is None else b)
        self.wbuf.append(w)
        if name:
            self.pmap.append(dict(layer=idx, module=name))
        return idx

    def conv_bn(self, conv, bn, act="linear", name=None):
        w = f64(conv.weight)
        b = f64(conv.bias) if conv.bias is not None else np.zeros(w.shape[0])
        if bn is not None:
            g = f64(bn.weight) if bn.weight is not None else np.ones(w.shape[0])
            beta = f64(bn.bias) if bn.bias is not None else np.zeros(w.shape[0])
            sc = g / np.sqrt(f64(bn.running_var) + bn.eps)
            w = w * sc[:, None, None, None]
            b = (b - f64(bn.running_mean)) * sc + beta
        return self.conv(w, b, conv.stride, conv.padding, conv.groups, conv.dilation, act, name)

    def tap(self, layer, module, note=""):
        self.taps.append(dict(layer=layer, module=module, note=note))

    def write(self, cfg, weights, net, header=""):
        with open(cfg, "w") as fo:
            if header:
                fo.write("".join(f"# {ln}\n" for ln in header.splitlines()))
            fo.write("[net]\n" + "".join(f"{k}={v}\n" for k, v in net.items()) + "\n")
            for name, opts in self.sections:
                fo.write(f"[{name}]\n" + "".join(f"{k}={v}\n" for k, v in opts.items()) + "\n")
        with open(weights, "wb") as fo:
            fo.write(struct.pack("<iii", 0, 2, 5))
            fo.write(struct.pack("<Q", 0))
            for arr in self.wbuf:
                fo.write(np.ascontiguousarray(arr, dtype=np.float32).reshape(-1).tobytes())
        with open(cfg + ".taps.json", "w") as fo:
            json.dump(dict(taps=self.taps, map=self.pmap), fo, indent=0)
        return len(self.sections), int(sum(np.asarray(a).size for a in self.wbuf))
