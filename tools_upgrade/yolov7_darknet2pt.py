#!/usr/bin/env python3
"""Load darknet YOLOv7 training-form weights into the official PyTorch model (inverse of yolov7_pt2darknet.py).

    from yolov7_darknet2pt import load_darknet
    model = load_darknet(repo, yaml, cfg_map_json, weights)          # models.yolo.Model with the darknet values

The <cfg>.map.json written by yolov7_pt2darknet.py lists, per darknet layer, the PyTorch tensors; the weights file is
[int32 major, minor, revision][uint64 seen] followed per layer by biases, (scales, rolling_mean, rolling_variance),
weights in float32.
"""
import json
import os
import sys

import numpy as np


def load_darknet(repo, yaml_path, map_json, weights, nc=80, variant=None, pb_struct=None):
    """variant / pb_struct: a RepConv-variant model (yolov7_pt2darknet.py --variant): bias=0 convs (nobias), PBConv
    masked 3x3 branches (kpad) and re-parameterised kernels (wgen tensors after the BN parameters)"""
    sys.path.insert(0, os.path.abspath(repo))
    import torch
    from models.yolo import Model
    model = Model(os.path.abspath(yaml_path), ch=3, nc=nc).float()
    if variant:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from yolov7_repvariants import apply_variant, parse_struct
        apply_variant(model, variant, pb_struct=parse_struct(pb_struct) if pb_struct else None)
    sd = model.state_dict()
    data = np.fromfile(weights, dtype=np.uint8)
    major, minor = np.frombuffer(data[:8], np.int32)
    off = 12 + (8 if major * 10 + minor >= 2 else 4)
    vals = np.frombuffer(data[off:].tobytes(), np.float32)
    o = 0
    new = {}
    for e in sorted(json.load(open(map_json)), key=lambda e: e["layer"]):
        if "nobias" in e:
            o += e["nobias"]          # zero biases of a bias=0 conv
        for key in ("biases", "scales", "rolling_mean", "rolling_variance", "weights"):
            if key not in e:
                continue
            t = sd[e[key]]
            if key == "weights" and "kpad" in e:     # PBConv branch: stored as a masked 3x3 kernel
                kh, kw, h0, w0 = e["kpad"]
                n = t.shape[0] * t.shape[1] * 9
                k3 = vals[o:o + n].reshape(t.shape[0], t.shape[1], 3, 3)
                new[e[key]] = torch.from_numpy(k3[:, :, h0:h0 + kh, w0:w0 + kw].copy())
            else:
                n = t.numel()
                new[e[key]] = torch.from_numpy(vals[o:o + n].copy()).reshape(t.shape)
            o += n
        for nm in e.get("wgen", []):  # re-parameterised kernel tensors
            t = sd[nm]
            new[nm] = torch.from_numpy(vals[o:o + t.numel()].copy()).reshape(t.shape)
            o += t.numel()
    if o != len(vals):
        raise ValueError(f"{weights}: read {o} of {len(vals)} floats")
    missing = [k for k in sd if k not in new and sd[k].dtype.is_floating_point and "anchor" not in k]
    model.load_state_dict(new, strict=False)
    return model, missing
