#!/usr/bin/env python3
"""RT-DETRv3 (PaddleDetection, .pdparams) -> darknet: the inference graph of RT-DETRv3 is the RT-DETR (v1) one
(ResNet-vd, HybridEncoder, RTDETRTransformer; the o2m / aux branches and the extra query groups are training-only), so
the Paddle parameters are mapped onto lyuwenyu's PyTorch RT-DETR v1 model (rtdetrv2_pytorch, configs/rtdetr) and
converted by tools_xver/rtdetr2darknet.py.

    rtv32darknet.py <rtdetrv2_pytorch dir> <x.pdparams> <out.cfg> <out.weights> --config configs/rtdetr/<v1 cfg>.yml
                    [--size 640]

The PyTorch checkpoint is written next to the .pdparams (<x>.pth, {"model": state_dict}).
"""
import argparse
import os
import pickle
import re
import subprocess
import sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("repo"); ap.add_argument("pd"); ap.add_argument("cfg"); ap.add_argument("weights")
ap.add_argument("--config", required=True)
ap.add_argument("--size", type=int, default=640)
a = ap.parse_args()


def letter_idx(s):
    """ppdet ResNet block names: res2a, res2b, ... (or res4a, res4b1, res4b2, ... for the deep stages)"""
    if s == "a":
        return 0
    if s.startswith("b") and s[1:].isdigit():
        return int(s[1:])
    assert len(s) == 1, s
    return ord(s) - ord("a")


def map_key(k):
    """Paddle name -> PyTorch name (None: training-only / unused)"""
    if k.startswith(("aux_o2m_head.", "transformer.map_memory.", "transformer.denoising_class_embed")) or k == "StructuredToParameterName@@":
        return None
    m = re.match(r"transformer\.(enc_output|enc_score_head|enc_bbox_head)\.(\d+)\.(.*)", k)
    if m:                                         # query groups: group 0 is the inference one
        if m.group(2) != "0":
            return None
        k = f"transformer.{m.group(1)}.{m.group(3)}"
    m = re.match(r"backbone\.res(\d)\.res\d([a-z]\d*)\.(.*)", k)
    if m:
        k = f"backbone.res_layers.{int(m.group(1)) - 2}.blocks.{letter_idx(m.group(2))}.{m.group(3)}"
    k = re.sub(r"^transformer\.", "decoder.", k)
    k = re.sub(r"^neck\.", "encoder.", k)
    k = k.replace("._mean", ".running_mean").replace("._variance", ".running_var")
    if k.startswith("encoder."):
        k = re.sub(r"\.bn\.", ".norm.", k)
    return k


pd = pickle.load(open(a.pd, "rb"), encoding="latin1")
out = os.path.splitext(a.pd)[0] + ".pth"
sys.path.insert(0, os.path.abspath(a.repo))
os.chdir(os.path.abspath(a.repo))
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import torch  # noqa: E402
from src.core import YAMLConfig  # noqa: E402

model = YAMLConfig(a.config, PResNet={"pretrained": False}).model
ref = model.state_dict()
state, used = {}, set()
for k, v in pd.items():
    if not hasattr(v, "shape"):
        continue
    t = map_key(k)
    if t is None:
        continue
    v = np.asarray(v, np.float32)
    if t.endswith("weight") and v.ndim == 2 and "denoising_class_embed" not in t:
        v = v.T                                      # paddle Linear: (in, out)
    assert t in ref, f"{k} -> {t}: not in the PyTorch model"
    assert tuple(ref[t].shape) == v.shape, f"{k} -> {t}: {v.shape} vs {tuple(ref[t].shape)}"
    state[t] = torch.from_numpy(np.ascontiguousarray(v)); used.add(t)
missing = [k for k in ref if k not in used and not k.endswith("num_batches_tracked") and "denoising_class_embed" not in k]
assert not missing, f"PyTorch parameters without a Paddle source: {missing[:8]} ({len(missing)})"
model.load_state_dict(state, strict=False)
torch.save({"model": model.state_dict(), "converted_from": os.path.basename(a.pd)}, out)
print(f"{a.pd}: {len(state)} tensors -> {out}")
cmd = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "rtdetr2darknet.py"), a.repo, out, a.cfg,
       a.weights, "--config", a.config, "--size", str(a.size), "--interp", "cubic"]   # PaddleDetection EvalReader: cv2 INTER_CUBIC
sys.exit(subprocess.call(cmd))
