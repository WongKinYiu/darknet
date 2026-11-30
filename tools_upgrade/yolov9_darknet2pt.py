#!/usr/bin/env python3
"""Load darknet YOLOv9 training-form weights into the official PyTorch model (inverse of yolov9_pt2darknet.py) and
save an official-style checkpoint - the first step of the re-parameterisation of a darknet-trained model:

    yolov9_darknet2pt.py <yolov9 repo> <model.yaml> <train-form cfg> <darknet weights> <out.pt>
    yolov9_pt2darknet.py <yolov9 repo> <out.pt> <deploy.cfg> <deploy.weights> --form deploy

The second step drops the PGI auxiliary branch (Silence / CBLinear / CBFuse / the DualDDetect cv2 / cv3 set) and fuses
RepConvN (as the official tools/reparameterization.ipynb + the converted yaml). <cfg>.map.json (from yolov9_pt2darknet.py)
lists, per darknet layer, the PyTorch tensors; "out_slice" [a, b]: the layer holds output channels a:b of the tensor
(CBLinear is one darknet conv per split). Every floating tensor of the model must be covered (checked).
--check <model.pt>: compare the loaded tensors with that checkpoint (round trip of an official model).
"""
import argparse
import json
import os
import sys

import numpy as np


def load_darknet(repo, yaml_path, cfg, weights, nc=80):
    sys.path.insert(0, os.path.abspath(repo))
    import torch
    from models.yolo import Model
    model = Model(os.path.abspath(yaml_path), ch=3, nc=nc).float()
    sd = model.state_dict()
    data = np.fromfile(weights, dtype=np.uint8)
    major, minor = np.frombuffer(data[:8], np.int32)
    off = 12 + (8 if major * 10 + minor >= 2 else 4)
    vals = np.frombuffer(data[off:].tobytes(), np.float32)
    o = 0
    new, filled = {}, {}
    for e in sorted(json.load(open(cfg + ".map.json")), key=lambda e: e["layer"]):
        sl = e.get("out_slice")
        for key in ("biases", "scales", "rolling_mean", "rolling_variance", "weights"):
            if key not in e:
                continue
            name = e[key]
            t = sd[name]
            shape = list(t.shape)
            if sl:
                shape[0] = sl[1] - sl[0]
            n = int(np.prod(shape))
            v = torch.from_numpy(vals[o:o + n].copy()).reshape(shape)
            o += n
            if sl:
                if name not in new:
                    new[name] = torch.zeros_like(t)
                    filled[name] = 0
                new[name][sl[0]:sl[1]] = v
                filled[name] += sl[1] - sl[0]
            else:
                new[name] = v
                filled[name] = t.shape[0] if t.dim() else 1
    if o != len(vals):
        raise ValueError(f"{weights}: read {o} of {len(vals)} floats (cfg / weights mismatch)")
    part = [k for k in filled if sd[k].dim() and filled[k] != sd[k].shape[0]]
    # DFL: fixed arange(reg_max) projection (requires_grad False), the constructor value
    missing = [k for k in sd if k not in new and sd[k].dtype.is_floating_point and ".dfl" not in k]
    if part or missing:
        raise ValueError(f"tensors not covered by the map: partial {part[:5]}, missing {missing[:5]}")
    model.load_state_dict(new, strict=False)
    model.nc = nc                     # attributes of an official checkpoint's model (val.py / detect.py use them)
    model.names = [str(i) for i in range(nc)]
    return model


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("repo", "yaml", "cfg", "weights", "out"):
        ap.add_argument(k)
    ap.add_argument("--nc", type=int, default=80)
    ap.add_argument("--check", default=None)
    ap.add_argument("--data", default=None, help="dataset yaml with names (model.names)")
    a = ap.parse_args()
    import torch
    model = load_darknet(a.repo, a.yaml, a.cfg, a.weights, a.nc)
    if a.data:
        import yaml
        nm = yaml.safe_load(open(a.data))["names"]
        model.names = [nm[i] for i in range(a.nc)] if isinstance(nm, dict) else list(nm)
    if a.check:
        ck = torch.load(a.check, map_location="cpu", weights_only=False)
        ref = (ck.get("ema") or ck["model"]).float().state_dict()
        got = model.state_dict()
        err = max((got[k].double() - ref[k].double()).abs().max().item() for k in ref if ref[k].dtype.is_floating_point)
        print(f"check vs {a.check}: {len(ref)} tensors, max abs diff {err:.3e}")
        if err > 0:
            sys.exit(1)
    torch.save({"model": model, "epoch": -1, "source": f"darknet {os.path.basename(a.weights)}"}, a.out)
    print(f"{a.weights} -> {a.out}")
