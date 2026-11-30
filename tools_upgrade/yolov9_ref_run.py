#!/usr/bin/env python3
"""Run a script of the official YOLOv9 repository unmodified, with environment adaptations only (as yolov7_ref_run.py):
  - numpy 2 aliases for names the 2024 code uses (np.trapz, np.int, np.float, np.bool)
  - torch.load(weights_only=False) default for the official checkpoints (torch >= 2.6 defaults to weights_only=True)
  - YOLOV9_WORKERS=N: N DataLoader workers (InfiniteDataLoader and, with --close-mosaic, DataLoader) whose batches are collated to numpy (sent through pipes, not shared memory,
    which is often small in containers) and turned back into tensors in the main process; default: the script's --workers
    is forced to 0 unless YOLOV9_WORKERS is set
  - --device ids are translated to the physical ids of the caller's CUDA_VISIBLE_DEVICES (select_device overwrites it)
usage: yolov9_ref_run.py <repo dir> <script.py> [script args...]
"""
import os
import runpy
import sys

repo, script = os.path.abspath(sys.argv[1]), sys.argv[2]
os.chdir(repo)
sys.path.insert(0, repo)
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
import numpy as np  # noqa: E402
for _old, _new in (("trapz", "trapezoid"), ("int", None), ("float", None), ("bool", None)):
    if not hasattr(np, _old):
        setattr(np, _old, getattr(np, _new) if _new else {"int": int, "float": float, "bool": bool}[_old])
import utils.dataloaders as dl  # noqa: E402

NW = int(os.environ.get("YOLOV9_WORKERS", "0"))
if NW:
    import torch  # noqa: E402
    _coll, _coll4 = dl.LoadImagesAndLabels.collate_fn, dl.LoadImagesAndLabels.collate_fn4

    def _np(fn):
        def f(batch):
            img, lab, paths, shapes = fn(batch)
            return img.numpy(), lab.numpy(), paths, shapes
        return staticmethod(f)
    dl.LoadImagesAndLabels.collate_fn, dl.LoadImagesAndLabels.collate_fn4 = _np(_coll), _np(_coll4)
    _it = dl.InfiniteDataLoader.__iter__

    def _iter(self):
        for img, lab, paths, shapes in _it(self):
            yield torch.from_numpy(img), torch.from_numpy(lab), paths, shapes
    dl.InfiniteDataLoader.__iter__ = _iter

    class _DataLoader(dl.DataLoader):   # --close-mosaic / --image-weights: create_dataloader uses a plain DataLoader
        def __iter__(self):
            for b in super().__iter__():
                if isinstance(b, (tuple, list)) and len(b) == 4 and isinstance(b[0], np.ndarray):   # pin_memory: list
                    img, lab, paths, shapes = b
                    yield torch.from_numpy(img), torch.from_numpy(lab), paths, shapes
                else:
                    yield b
    dl.DataLoader = _DataLoader

args = sys.argv[3:]
if "--workers" in args:
    k = args.index("--workers") + 1
    if k < len(args):
        args[k] = str(NW)
else:
    args += ["--workers", str(NW)]
vis = [v for v in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if v.strip()]
if vis and "--device" in args:
    k = args.index("--device") + 1
    if k < len(args) and args[k] not in ("cpu", ""):
        args[k] = ",".join(vis[int(x)] for x in args[k].split(","))
        print(f"yolov9_ref_run: --device -> physical {args[k]}")
sys.argv = [script] + args
runpy.run_path(os.path.join(repo, script), run_name="__main__")
