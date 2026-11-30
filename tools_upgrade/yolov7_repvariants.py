"""RepConv replacements for YOLOv7 (PyTorch references; darknet: tools_upgrade/yolov7_pt2darknet.py --variant).

apply_variant(model, name, ...) replaces every RepConv (no identity branch in the YOLOv7 P5 configs) in place:
  qarep    QARepVGG block (Chu et al., "Make RepVGG Greater Again: A Quantization-aware Approach", AAAI 2024; YOLOv6
           QARepVGGBlock): act(BN(BN3(conv3x3 x) + conv1x1 x)), 1x1 without BN / bias, post-BN, normal L2 (M1)
  orepa    the official YOLOv7 RepConv_OREPA (models/common.py; Hu et al., "Online Convolutional
           Re-parameterization", CVPR 2022): act(BN(conv(x, W_orepa)) + BN1(conv1x1 x))
  pbconv   PBConv (Hao, Chen, Ding, "Exploiting Position Information in Convolutional Kernels for Structural
           Re-parameterization", IJCAI 2025): act(BN0(conv3x3 x) + sum_l BN_l(conv_{kh x kw at (h,w)} x)); the small
           kernels are given as [(kh, kw, h0, w0), ...] (pbconv_candidates() generates them as in Sec. 4.3)
  refconv  RefConv (Cai et al., ICLR 2024; github.com/Aiolus-X/RefConv): the 3x3 conv of the (trained) RepConv
           becomes W = Wb + Wb (*) Wr with Wb the frozen trained kernel; BN3, the 1x1 branch and act stay
New parameters are initialised with a fixed seed (same in the converter and in the PyTorch reference), then the
official initialize_weights() BN settings (eps 1e-3, momentum 0.03) are applied again.
"""
import random

import torch
import torch.nn as nn
import torch.nn.functional as F


def _dims(m):   # (c1, c2, stride) of a RepConv (checkpoint-pickled RepConv objects may lack out_channels)
    w = m.rbr_dense[0].weight
    return w.shape[1], w.shape[0], m.rbr_dense[0].stride[0]


class QARepConv(nn.Module):
    def __init__(self, m):
        super().__init__()
        c1, c2, s = _dims(m)
        self.rbr_dense = nn.Sequential(nn.Conv2d(c1, c2, 3, s, 1, bias=False), nn.BatchNorm2d(c2))
        self.rbr_1x1 = nn.Conv2d(c1, c2, 1, s, 0, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = m.act
        self.f, self.i, self.type, self.np = m.f, m.i, "QARepConv", 0

    def forward(self, x):
        return self.act(self.bn(self.rbr_dense(x) + self.rbr_1x1(x)))


class PBBranch(nn.Module):
    """kh x kw kernel at (h0, w0) inside the 3x3 window (padding 1): a 3x3 conv whose other weights are 0"""
    def __init__(self, c1, c2, s, kh, kw, h0, w0):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(c2, c1, kh, kw))
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)       # nn.Conv2d default for a kh x kw kernel
        self.bn = nn.BatchNorm2d(c2)
        self.s, self.geom = s, (kh, kw, h0, w0)

    def kernel3(self):
        kh, kw, h0, w0 = self.geom
        return F.pad(self.weight, (w0, 3 - w0 - kw, h0, 3 - h0 - kh))

    def forward(self, x):
        return self.bn(F.conv2d(x, self.kernel3(), None, self.s, 1))


class PBRepConv(nn.Module):
    def __init__(self, m, struct):
        super().__init__()
        c1, c2, s = _dims(m)
        self.rbr_dense = nn.Sequential(nn.Conv2d(c1, c2, 3, s, 1, bias=False), nn.BatchNorm2d(c2))
        self.branches = nn.ModuleList(PBBranch(c1, c2, s, *g) for g in struct)
        self.act = m.act
        self.f, self.i, self.type, self.np = m.f, m.i, "PBRepConv", 0

    def forward(self, x):
        y = self.rbr_dense(x)
        for b in self.branches:
            y = y + b(x)
        return self.act(y)

    def equivalent_kernel(self):   # BN-fused 3x3 kernel (running statistics), for the structure search
        def fuse(w, bn):
            return w * (bn.weight / (bn.running_var + bn.eps).sqrt()).reshape(-1, 1, 1, 1)
        k = fuse(self.rbr_dense[0].weight, self.rbr_dense[1])
        for b in self.branches:
            k = k + fuse(b.kernel3(), b.bn)
        return k


class RefConv3(nn.Module):
    def __init__(self, conv):
        super().__init__()
        self.register_buffer("weight", conv.weight.detach().clone())     # basis Wb, frozen
        self.c = conv.weight.shape[0] * conv.weight.shape[1]
        self.convmap = nn.Conv2d(self.c, self.c, 3, 1, 1, groups=self.c, bias=False)   # default init (official code)
        self.stride = conv.stride

    def kernel(self):
        w = self.weight
        return w + self.convmap(w.view(1, self.c, 3, 3)).view(w.shape)

    def forward(self, x):
        return F.conv2d(x, self.kernel(), None, self.stride, 1)


class RefRepConv(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.rbr_dense = nn.Sequential(RefConv3(m.rbr_dense[0]), m.rbr_dense[1])
        self.rbr_1x1 = m.rbr_1x1
        self.act = m.act
        self.f, self.i, self.type, self.np = m.f, m.i, "RefRepConv", 0

    def forward(self, x):
        return self.act(self.rbr_dense(x) + self.rbr_1x1(x))


def pbconv_candidates(n=10, seed=0, K=3):
    """Sec. 4.3: pick t in {1,2,3} kernel types (uniform) among the K*K-1 smaller ones, add kernels of those types in
    random order until every position is covered; each kernel is placed by (1) most uncovered positions, (2) covering
    the centre, (3) top-to-bottom, left-to-right. Returns n structures [(kh, kw, h0, w0), ...]."""
    rng = random.Random(seed)
    types = [(h, w) for h in range(1, K + 1) for w in range(1, K + 1) if (h, w) != (K, K)]
    out = []
    while len(out) < n:
        t = rng.choice((1, 2, 3))
        chosen = rng.sample(types, t)
        cov = [[0] * K for _ in range(K)]
        st = []
        while sum(map(sum, cov)) < K * K:
            kh, kw = rng.choice(chosen)
            best = None
            for h0 in range(K - kh + 1):
                for w0 in range(K - kw + 1):
                    cells = [(y, x) for y in range(h0, h0 + kh) for x in range(w0, w0 + kw)]
                    new = sum(1 for y, x in cells if not cov[y][x])
                    centre = int((K // 2, K // 2) in cells)
                    key = (-new, -centre, h0, w0)
                    if best is None or key < best[0]:
                        best = (key, (kh, kw, h0, w0), cells)
            st.append(best[1])
            for y, x in best[2]:
                cov[y][x] = 1
        if st not in out:
            out.append(st)
    return out


def parse_struct(s):    # "1x3@0,0;3x1@0,2" -> [(1, 3, 0, 0), (3, 1, 0, 2)]
    res = []
    for p in s.split(";"):
        k, o = p.split("@")
        kh, kw = map(int, k.split("x"))
        h0, w0 = map(int, o.split(","))
        res.append((kh, kw, h0, w0))
    return res


def format_struct(st):
    return ";".join(f"{kh}x{kw}@{h0},{w0}" for kh, kw, h0, w0 in st)


def _copy_bn(dst, src, scale=1.0):
    with torch.no_grad():
        dst.weight.copy_(src.weight * scale); dst.bias.copy_(src.bias * scale)
        dst.running_mean.copy_(src.running_mean); dst.running_var.copy_(src.running_var)


def _calibrate(new, m):
    """verification only (yolov7_compare_train.py --calibrate): give the new BNs the trained RepConv BN affine /
    statistics, so that a replacement inside a trained network keeps its activations in the trained range (random
    replacement modules otherwise drive the trained head to extreme logits, where the float32 sigmoid-domain BCE / OTA
    costs of darknet and the logit-domain ones of PyTorch legitimately diverge). All new tensors stay random."""
    b3, b1 = m.rbr_dense[1], m.rbr_1x1[1]
    if isinstance(new, QARepConv):
        _copy_bn(new.rbr_dense[1], b3); _copy_bn(new.bn, b3)
    elif isinstance(new, PBRepConv):
        _copy_bn(new.rbr_dense[1], b3)
        for b in new.branches:
            _copy_bn(b.bn, b1, 1.0 / len(new.branches))
    elif type(new).__name__ == "RepConv_OREPA":
        _copy_bn(new.rbr_dense.bn, b3); _copy_bn(new.rbr_1x1.bn, b1)


def apply_variant(model, name, seed=1234, pb_struct=None, calibrate=False):
    from models.common import RepConv, RepConv_OREPA
    from utils.torch_utils import initialize_weights
    if not name:
        return model
    torch.manual_seed(seed)
    n = 0
    for k, m in enumerate(model.model):
        if not isinstance(m, RepConv):
            continue
        assert m.rbr_identity is None, "identity branch: not needed for the YOLOv7 P5 configs"
        if name == "qarep":
            new = QARepConv(m)
        elif name == "orepa":
            c1, c2, s_ = _dims(m)
            new = RepConv_OREPA(c1, c2, 3, s_, nonlinear=m.act)
            new.f, new.i, new.type, new.np = m.f, m.i, "RepConv_OREPA", 0
        elif name == "pbconv":
            new = PBRepConv(m, pb_struct)
        elif name == "refconv":
            new = RefRepConv(m)
        else:
            raise ValueError(name)
        if calibrate:
            _calibrate(new, m)
        model.model[k] = new
        n += 1
    initialize_weights(model)
    assert n, "no RepConv in the model"
    return model
