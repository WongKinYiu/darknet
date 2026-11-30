#!/usr/bin/env python3
"""Re-parameterise a darknet YOLOv7 training model (train form) into the deploy form (official reparameterization).

    yolov7_reparam.py <train.cfg> <train.weights> <deploy.cfg> <deploy.weights>

numpy only (no PyTorch). Train-form patterns written by tools_upgrade/yolov7_pt2darknet.py --form train:
  RepConv   [conv 3x3 BN linear] [route x] [conv 1x1 BN linear] ([route x] [batchnorm]) [shortcut from=.. act]
            -> one [convolutional] 3x3 with bias (BN folded, 1x1 padded to 3x3, identity BN as a 3x3 identity kernel)
  IDetect   [implicit a] [scale_channels op=add] [conv 1x1 linear] [implicit m] [scale_channels] [yolo loss=ota]
            -> [conv 1x1 logistic] with b' = (b + W a) * m, W' = W * m, then [yolo] (no loss options)
  Detect    [conv 1x1 linear] [yolo loss=ota] -> [conv 1x1 logistic] [yolo]
  IAuxDetect aux heads ([yolo] aux=1) and every layer that only feeds them are removed.
Layer references (route layers, shortcut / scale_channels from) are renumbered.
"""
import os
import struct
import sys

import numpy as np

if len(sys.argv) != 5 or sys.argv[1] in ("-h", "--help"):
    print(__doc__.strip())
    sys.exit(0 if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help") else 2)

OTA_KEYS = ("loss", "ota_box", "ota_cls", "ota_obj", "ota_balance", "ota_anchor_t", "ota_topk", "ota_aux_weight", "aux")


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


net_sec, L = read_cfg(sys.argv[1])
n = len(L)
# ---- shapes (channels) and inputs of every layer
cin, cout, inputs = [0] * n, [0] * n, [[] for _ in range(n)]
c_prev = int(net_sec[1].get("channels", 3))
for i, (t, o) in enumerate(L):
    c_in = cout[i - 1] if i else c_prev
    cin[i] = c_in
    if t == "convolutional":
        cout[i] = int(o["filters"]); inputs[i] = [i - 1]
    elif t == "route":
        src = [absref(x, i) for x in ints(o["layers"])]
        inputs[i] = src; cout[i] = sum(cout[s] for s in src) // int(o.get("groups", 1))
    elif t == "shortcut":
        src = [absref(x, i) for x in ints(o["from"])]
        inputs[i] = [i - 1] + src; cout[i] = c_in
    elif t == "scale_channels":
        f = absref(int(o["from"]), i)
        inputs[i] = [i - 1, f]; cout[i] = cout[f]
    elif t == "implicit":
        cout[i] = int(o["filters"]); inputs[i] = []
    elif t == "space_to_depth":
        cout[i] = c_in * 4; inputs[i] = [i - 1]
    else:   # maxpool, upsample, batchnorm, yolo, ...
        cout[i] = c_in; inputs[i] = [i - 1] if i else []

# ---- weights
raw = open(sys.argv[2], "rb").read()
major, minor, rev = struct.unpack_from("<iii", raw, 0)
off = 12 + (8 if major * 10 + minor >= 2 else 4)
header = raw[:off]
W = [None] * n


def take(k):
    global off
    a = np.frombuffer(raw, np.float32, k, off).astype(np.float64)
    off += 4 * k
    return a


for i, (t, o) in enumerate(L):
    if t == "convolutional":
        f, k, g = int(o["filters"]), int(o.get("size", 1)), int(o.get("groups", 1))
        bn = int(o.get("batch_normalize", 0))
        d = {"b": take(f)}
        if bn:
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
eps = float(net_sec[1].get("bn_eps", 1e-5))


def fold(d):   # BN -> (W, b)
    std = np.sqrt(d["v"] + eps)
    t = d["s"] / std
    return d["w"] * t[:, None, None, None], d["b"] - d["m"] * t


# ---- build the deploy graph: list of (type, opts, weights, old index providing the output)
keep = [True] * n
newsec = {}          # old index -> replacement (type, opts, weights) placed at that index
consumed = set()
for i, (t, o) in enumerate(L):
    if t == "shortcut" and i >= 3:
        src = [absref(x, i) for x in ints(o["from"])]
        a = src[0]
        b1 = i - 1
        if not (L[a][0] == "convolutional" and int(L[a][1].get("size", 1)) == 3 and L[a][1].get("activation") == "linear"
                and L[b1][0] == "convolutional" and int(L[b1][1].get("size", 1)) == 1 and L[b1][1].get("activation") == "linear"
                and L[b1 - 1][0] == "route" and int(L[a][1].get("batch_normalize", 0)) and int(L[b1][1].get("batch_normalize", 0))):
            continue
        x_in = absref(ints(L[b1 - 1][1]["layers"])[0], b1 - 1)
        if x_in != a - 1:
            continue
        w3, bb3 = fold(W[a])
        w1, bb1 = fold(W[b1])
        wf = w3.copy()
        wf[:, :, 1:2, 1:2] += w1
        bf = bb3 + bb1
        if len(src) == 2:        # identity branch: [route x] [batchnorm] at src[1]
            idb = W[src[1]]
            std = np.sqrt(idb["v"] + eps)
            t_ = idb["s"] / std
            c = wf.shape[0]
            for ch in range(c):
                wf[ch, ch % wf.shape[1], 1, 1] += t_[ch]
            bf = bf + idb["b"] - idb["m"] * t_
            keep[src[1]] = keep[src[1] - 1] = False
        opts = dict(batch_normalize=0, filters=wf.shape[0], size=3, stride=L[a][1].get("stride", 1), pad=1,
                    groups=L[a][1].get("groups", 1), activation=o.get("activation", "linear"))
        keep[a] = keep[b1 - 1] = keep[b1] = False
        newsec[i] = ("convolutional", opts, {"b": bf, "w": wf})
        print(f" RepConv at layers {a}..{i} -> fused 3x3 conv")
    elif t == "yolo" and int(o.get("aux", 0)):
        keep[i] = False
    elif t == "yolo":
        c = i - 1
        if L[c][0] == "scale_channels" and L[c - 1][0] == "implicit" and L[c - 2][0] == "convolutional" \
                and L[c - 3][0] == "scale_channels" and L[c - 4][0] == "implicit" and L[c - 3][1].get("op") == "add":
            conv = W[c - 2]
            a_ = W[c - 4]["w"]
            m_ = W[c - 1]["w"]
            w = conv["w"]
            b = conv["b"] + (w[:, :, 0, 0] @ a_)
            w2 = w * m_[:, None, None, None]
            b2 = b * m_
            opts = dict(L[c - 2][1]); opts["activation"] = "logistic"
            keep[c - 4] = keep[c - 3] = keep[c - 1] = keep[c] = False
            newsec[c - 2] = ("convolutional", opts, {"b": b2, "w": w2})
            print(f" IDetect head at layers {c - 4}..{i} -> conv with folded implicit")
        elif L[c][0] == "convolutional" and L[c][1].get("activation") == "linear":
            opts = dict(L[c][1]); opts["activation"] = "logistic"
            newsec[c] = ("convolutional", opts, W[c])
        yo = {k: v for k, v in o.items() if k not in OTA_KEYS}
        newsec[i] = ("yolo", yo, None)

# ---- prune layers that do not reach a kept (lead) [yolo]
need = [False] * n
stack = [i for i, (t, o) in enumerate(L) if t == "yolo" and keep[i]]


def deps(i):
    """inputs in the deploy graph (a fused RepConv shortcut depends on the RepConv input)"""
    if i in newsec and L[i][0] == "shortcut":
        a = absref(ints(L[i][1]["from"])[0], i)
        return [a - 1]
    return inputs[i]


while stack:
    i = stack.pop()
    if need[i]:
        continue
    need[i] = True
    for j in deps(i):
        if j >= 0:
            stack.append(j)
final = [i for i in range(n) if need[i] and (keep[i] or i in newsec)]

# after removal a head conv directly follows its feature route ([route feat] [implicit] [scale add] [conv]) and a
# fused RepConv directly follows its input layer (x = a-1, as written by the converter); checked below.
newidx = {old: k for k, old in enumerate(final)}


def remap(ref, old_i, new_i):
    tgt = absref(ref, old_i)
    while tgt not in newidx:            # referenced layer was folded away: follow its replacement
        if L[tgt][0] in ("scale_channels",) or L[tgt][0] == "implicit":
            tgt -= 1
        else:
            sys.exit(f"reference to removed layer {tgt} from {old_i}")
    return newidx[tgt]


out = []
wout = []
for k, i in enumerate(final):
    if i in newsec:
        t, o, w = newsec[i]
    else:
        t, o, w = L[i][0], dict(L[i][1]), W[i]
    o = dict(o)
    if t == "route":
        o["layers"] = ",".join(str(remap(x, i, k)) for x in ints(o["layers"]))
    elif t == "shortcut":
        o["from"] = ",".join(str(remap(x, i, k)) for x in ints(o["from"]))
    elif t == "scale_channels":
        o["from"] = str(remap(int(o["from"]), i, k))
    if t in ("convolutional",) and k > 0:
        prev_old = final[k - 1]
        expect = (absref(ints(L[i][1]["from"])[0], i) - 1) if (i in newsec and L[i][0] == "shortcut") else i - 1
        while expect not in newidx and expect >= 0 and L[expect][0] in ("scale_channels", "implicit"):
            expect -= 1
        if expect != prev_old:
            sys.exit(f"layer {i}: its input {expect} does not precede it after re-parameterisation (unsupported layout)")
    out.append((t, o))
    wout.append((t, o, w))

with open(sys.argv[3], "w") as fo:
    fo.write(f"# deploy form of {os.path.basename(sys.argv[1])} (tools_upgrade/yolov7_reparam.py)\n[{net_sec[0]}]\n")
    fo.write("".join(f"{k}={v}\n" for k, v in net_sec[1].items()) + "\n")
    for t, o in out:
        fo.write(f"[{t}]\n" + "".join(f"{k}={v}\n" for k, v in o.items()) + "\n")
with open(sys.argv[4], "wb") as fo:
    fo.write(header)
    for item in wout:
        if not item or item[2] is None:
            continue
        t, o, w = item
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
print(f"{sys.argv[1]}: {n} layers -> {len(out)} deploy layers -> {sys.argv[3]}")
