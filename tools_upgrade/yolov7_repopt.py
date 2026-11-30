#!/usr/bin/env python3
"""Turn the RepConv / RepConvN blocks of a darknet YOLOv7 training model into RepOpt convolutions.

    yolov7_repopt.py <train.cfg> <train.weights> <repopt.cfg> <repopt.weights> [--alpha 1] [--beta 1] [--gamma 1]
                     [--map <train.cfg.map.json>]

RepOpt (Ding et al., "Re-parameterizing Your Optimizers rather than Architectures", ICLR 2023): instead of the
multi-branch RepConv  act(BN3(conv3(x)) + BN1(conv1(x)) [+ BNid(x)])  the model trains ONE 3x3 conv + BN + act:

    act(BN(W' * x)),  W' = alpha W3 + beta pad(W1) [+ gamma I]

with the gradient multiplier M = alpha^2 (+ beta^2 at the kernel centre) in the optimiser ([convolutional] repopt=1,
src/yolov7_optim.c). Because SGD with momentum / nesterov, weight decay and the EMA are linear in the weights and the
gradient, this is exactly the training of the constant-scale branch model ("CSLA")  act(BN(alpha conv3(x) +
beta conv1(x) [+ gamma x]))  - one 3x3 conv, one BN and one activation map instead of two convs, three BNs and three
maps. The per-branch BNs of RepConv are replaced by the constants (alpha, beta, gamma) and one BN after the sum; at the
official initialisation both branches have the same output variance, so alpha = beta = 1 reproduces RepConv's equal
branch weighting at the start (only the ratio matters: the BN after the sum is scale invariant).

The 3x3 / 1x1 kernels of the input weights initialise W' (BN of the RepOpt conv: scale 1, bias 0, mean 0, var 1).
The deploy form is the RepOpt conv itself (yolov7_reparam.py folds its BN like any conv).
--map: also write <repopt.cfg>.map.json for tools_upgrade/yolov7_compare_train.py --repopt (PyTorch CSLA keys).
numpy only. Layer references are renumbered.
"""
import os
import argparse
import json
import struct
import sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("cfg"); ap.add_argument("weights"); ap.add_argument("out_cfg"); ap.add_argument("out_weights")
ap.add_argument("--alpha", type=float, default=1.0)
ap.add_argument("--beta", type=float, default=1.0)
ap.add_argument("--gamma", type=float, default=1.0)
ap.add_argument("--map", default=None)
a = ap.parse_args()


def read_cfg(path):
    secs = []
    for ln in open(path).read().splitlines():
        ln = ln.split("#")[0].strip()
        if not ln:
            continue
        if ln.startswith("["):
            secs.append([ln.strip("[]"), {}])
        else:
            k, v = ln.split("=", 1)
            secs[-1][1][k.strip()] = v.strip()
    return secs[0], secs[1:]


def ints(s):
    return [int(x) for x in str(s).split(",") if x.strip()]


def absref(x, i):
    return x + i if x < 0 else x


net_sec, L = read_cfg(a.cfg)
n = len(L)
cin, cout = [0] * n, [0] * n
c_prev = int(net_sec[1].get("channels", 3))
for i, (t, o) in enumerate(L):
    c_in = cout[i - 1] if i else c_prev
    cin[i] = c_in
    if t == "convolutional":
        cout[i] = int(o["filters"])
    elif t == "route":
        src = [absref(x, i) for x in ints(o["layers"])]
        cout[i] = sum(cout[s] for s in src) // int(o.get("groups", 1))
    elif t == "scale_channels":
        cout[i] = cout[absref(int(o["from"]), i)]
    elif t == "implicit":
        cout[i] = int(o["filters"])
    elif t == "space_to_depth":
        cout[i] = c_in * 4
    else:
        cout[i] = c_in

raw = open(a.weights, "rb").read()
major, minor, rev = struct.unpack_from("<iii", raw, 0)
off = 12 + (8 if major * 10 + minor >= 2 else 4)
header = raw[:off]
W = [None] * n


def take(k):
    global off
    v = np.frombuffer(raw, np.float32, k, off).copy()
    off += 4 * k
    return v


for i, (t, o) in enumerate(L):
    if t == "convolutional":
        f, k, g = int(o["filters"]), int(o.get("size", 1)), int(o.get("groups", 1))
        d = {"b": take(f)}
        if int(o.get("batch_normalize", 0)):
            d["s"], d["m"], d["v"] = take(f), take(f), take(f)
        d["w"] = take(f * (cin[i] // g) * k * k).reshape(f, cin[i] // g, k, k)
        W[i] = d
    elif t == "batchnorm":
        c = cin[i]
        W[i] = {"b": take(c), "s": take(c), "m": take(c), "v": take(c)}
    elif t == "implicit":
        W[i] = {"w": take(int(o["filters"]) * int(o.get("atoms", 1)))}
    elif t == "shortcut" and o.get("weights_type", "none") != "none":
        sys.exit("weighted shortcut not supported")
if off != len(raw):
    sys.exit(f"weights size mismatch: read {off} of {len(raw)} bytes")

# ---- find RepConv blocks:  [x = a-1] [a: conv 3x3 BN linear] [route x] [conv 1x1 BN linear] ([route x] [batchnorm])
#                            [i: shortcut from=a(,id) act]
removed, newsec, blocks = set(), {}, []
for i, (t, o) in enumerate(L):
    if t != "shortcut" or i < 3:
        continue
    src = [absref(x, i) for x in ints(o["from"])]
    a3, b1 = src[0], i - 1
    if len(src) == 2:    # identity branch [route x] [batchnorm] sits right before the shortcut
        b1 = src[1] - 2
    if not (L[a3][0] == "convolutional" and int(L[a3][1].get("size", 1)) == 3 and L[a3][1].get("activation") == "linear"
            and int(L[a3][1].get("batch_normalize", 0)) and L[b1][0] == "convolutional"
            and int(L[b1][1].get("size", 1)) == 1 and L[b1][1].get("activation") == "linear"
            and int(L[b1][1].get("batch_normalize", 0)) and L[b1 - 1][0] == "route"
            and absref(ints(L[b1 - 1][1]["layers"])[0], b1 - 1) == a3 - 1 and b1 - 1 == a3 + 1):
        continue
    if int(L[a3][1].get("groups", 1)) != 1:
        sys.exit(f"RepConv at {a3}: groups != 1 not supported")
    w = a.alpha * W[a3]["w"]
    w[:, :, 1:2, 1:2] += a.beta * W[b1]["w"]
    has_id = len(src) == 2
    if has_id:
        idl = src[1]
        if not (L[idl][0] == "batchnorm" and L[idl - 1][0] == "route" and absref(ints(L[idl - 1][1]["layers"])[0], idl - 1) == a3 - 1):
            sys.exit(f"RepConv at {a3}: unexpected identity branch layout")
        for ch in range(w.shape[0]):
            w[ch, ch % w.shape[1], 1, 1] += a.gamma
        removed.update((idl - 1, idl))
    c = w.shape[0]
    opts = dict(batch_normalize=1, filters=c, size=3, stride=L[a3][1].get("stride", 1), pad=1, groups=1,
                activation=o.get("activation", "linear"), repopt=1, repopt_alpha=a.alpha, repopt_beta=a.beta)
    newsec[i] = ("convolutional", opts, {"b": np.zeros(c, np.float32), "s": np.ones(c, np.float32),
                                         "m": np.zeros(c, np.float32), "v": np.ones(c, np.float32), "w": w})
    removed.update((a3, a3 + 1, b1))
    blocks.append((a3, b1, i, has_id))
    print(f" RepConv at layers {a3}..{i}{' (+identity)' if has_id else ''} -> RepOpt 3x3 conv")
if not blocks:
    sys.exit("no RepConv blocks found")

final = [i for i in range(n) if i not in removed]
newidx = {old: k for k, old in enumerate(final)}


def remap(ref, old_i):
    tgt = absref(ref, old_i)
    if tgt not in newidx:
        sys.exit(f"reference to removed layer {tgt} from {old_i}")
    return newidx[tgt]


out = []
for i in final:
    t, o, w = newsec[i] if i in newsec else (L[i][0], dict(L[i][1]), W[i])
    o = dict(o)
    if t == "route":
        o["layers"] = ",".join(str(remap(x, i)) for x in ints(o["layers"]))
    elif t == "shortcut":
        o["from"] = ",".join(str(remap(x, i)) for x in ints(o["from"]))
    elif t == "scale_channels":
        o["from"] = str(remap(int(o["from"]), i))
    out.append((t, o, w))
for a3, b1, i, _ in blocks:   # the RepOpt conv must directly follow the RepConv input x = a3 - 1
    if newidx[i] - 1 != newidx.get(a3 - 1, -99):
        sys.exit(f"RepOpt conv for {a3}..{i} does not follow its input after renumbering")

with open(a.out_cfg, "w") as fo:
    fo.write(f"# RepOpt form of {os.path.basename(a.cfg)} (tools_upgrade/yolov7_repopt.py, alpha {a.alpha} beta {a.beta})\n[{net_sec[0]}]\n")
    fo.write("".join(f"{k}={v}\n" for k, v in net_sec[1].items()) + "\n")
    for t, o, _ in out:
        fo.write(f"[{t}]\n" + "".join(f"{k}={v}\n" for k, v in o.items()) + "\n")
with open(a.out_weights, "wb") as fo:
    fo.write(header)
    for t, o, w in out:
        if w is None:
            continue
        if t == "convolutional":
            fo.write(w["b"].astype(np.float32).tobytes())
            if int(o.get("batch_normalize", 0)):
                for key in ("s", "m", "v"):
                    fo.write(w[key].astype(np.float32).tobytes())
            fo.write(w["w"].astype(np.float32).tobytes())
        elif t == "batchnorm":
            for key in ("b", "s", "m", "v"):
                fo.write(w[key].astype(np.float32).tobytes())
        elif t == "implicit":
            fo.write(w["w"].astype(np.float32).tobytes())

if a.map:   # PyTorch keys of the CSLA counterpart (yolov7_compare_train.py --repopt replaces RepConv by CSLA)
    old = {e["layer"]: e for e in json.load(open(a.map))}
    m2 = []
    for i in final:
        if i in newsec:
            pre = old[[b for b in blocks if b[2] == i][0][0]]["weights"].rsplit(".rbr_dense", 1)[0]
            m2.append({"layer": newidx[i], "repopt": [pre + ".conv3.weight", pre + ".conv1.weight"],
                       "alpha": a.alpha, "beta": a.beta, "biases": pre + ".bn.bias", "scales": pre + ".bn.weight",
                       "rolling_mean": pre + ".bn.running_mean", "rolling_variance": pre + ".bn.running_var"})
        elif i in old:
            e = dict(old[i]); e["layer"] = newidx[i]; m2.append(e)
    json.dump(m2, open(a.out_cfg + ".map.json", "w"), indent=0)
print(f"{a.cfg}: {n} layers -> {len(out)} layers, {len(blocks)} RepOpt convs -> {a.out_cfg}")
