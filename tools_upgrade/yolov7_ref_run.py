#!/usr/bin/env python3
"""Run a script of the official YOLOv7 repository unmodified, with environment adaptations only:
  - DataLoader workers=0 (worker processes need shared memory, which is often small in containers), or
    YOLOV7_WORKERS=N: N workers whose batches are collated to numpy (sent through pipes, not shared memory) and turned
    back into tensors in the main process - the official training loop sees the same tensors
  - torch.load(weights_only=False) for the 2022 checkpoints (torch >= 2.6 defaults to weights_only=True)
  - YOLOV7_SQUARE=1: evaluate with square letterbox instead of rect batches (for darknet comparisons)
  - numpy 2 aliases for names the 2022 code uses (np.trapz, np.int, np.float, np.bool)
  - YOLOV7_SEED_OFFSET=k: init_seeds(2 + rank + k) (repeat runs with other seeds)
  - YOLOV7_SHUFFLE=1: single-GPU training loader reshuffles every epoch (as official DDP's DistributedSampler does;
    official single-GPU training iterates the dataset in the same order every epoch)
  - YOLOV7_DN_DATA="<v7aug_stream> <darknet image list> <threads> <tiny|p5>": the augmented training loader yields
    minibatches made by darknet's augmentation (tests/v7aug/v7aug_stream.c, one process = darknet's own shared-batch
    loader and epoch permutation) instead of the official dataset; same number of minibatches per epoch, same tensor
    formats (uint8 images, [image, class, x, y, w, h] targets). Diagnostic: official training on darknet's data.
  - --device ids are translated to the physical ids of the caller's CUDA_VISIBLE_DEVICES (select_device overwrites it)
usage: yolov7_ref_run.py <repo dir> <script.py> [script args...]
"""
import os
import runpy
import sys

repo, script = os.path.abspath(sys.argv[1]), sys.argv[2]
os.chdir(repo)
sys.path.insert(0, repo)
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
import numpy as np  # noqa: E402
for _old, _new in (("trapz", "trapezoid"), ("int", None), ("float", None), ("bool", None)):
    if not hasattr(np, _old):
        setattr(np, _old, getattr(np, _new) if _new else {"int": int, "float": float, "bool": bool}[_old])
import utils.datasets as ds  # noqa: E402

_orig = ds.create_dataloader


NW = int(os.environ.get("YOLOV7_WORKERS", "0"))
if NW:
    import torch  # noqa: E402
    _coll, _coll4 = ds.LoadImagesAndLabels.collate_fn, ds.LoadImagesAndLabels.collate_fn4

    def _np(fn):
        def f(batch):
            img, lab, paths, shapes = fn(batch)
            return img.numpy(), lab.numpy(), paths, shapes
        return staticmethod(f)
    ds.LoadImagesAndLabels.collate_fn, ds.LoadImagesAndLabels.collate_fn4 = _np(_coll), _np(_coll4)
    _it = ds.InfiniteDataLoader.__iter__

    def _iter(self):
        for img, lab, paths, shapes in _it(self):
            yield torch.from_numpy(img), torch.from_numpy(lab), paths, shapes
    ds.InfiniteDataLoader.__iter__ = _iter


class DarknetStreamLoader:
    """official training loop, darknet-made minibatches (see YOLOV7_DN_DATA above)"""
    def __init__(self, dl, spec, bs, size):
        self.dl, self.bs, self.size = dl, bs, size
        self.tool, self.lst, self.threads, self.preset = spec.split()
        self.proc, self.q = None, None
        self.dataset, self.sampler = dl.dataset, getattr(dl, "sampler", None)

    def __len__(self):
        return len(self.dl)

    def __getattr__(self, k):       # num_workers, batch_size, ... of the official loader
        return getattr(self.__dict__["dl"], k)

    def _start(self):
        import queue
        import subprocess
        import threading
        self.proc = subprocess.Popen([self.tool, self.lst, str(self.size), str(self.bs), self.threads, self.preset],
                                     stdout=subprocess.PIPE, bufsize=0)
        self.q = queue.Queue(maxsize=6)
        n = self.bs * 3 * self.size * self.size

        def rd(k):
            b = bytearray()
            while len(b) < k:
                c = self.proc.stdout.read(k - len(b))
                if not c:
                    raise EOFError("v7aug_stream ended")
                b += c
            return bytes(b)

        def reader():
            while True:
                nb = int(np.frombuffer(rd(4), np.int32)[0])
                img = np.frombuffer(rd(n), np.uint8).reshape(self.bs, 3, self.size, self.size)
                lab = np.frombuffer(rd(nb * 24), np.float32).reshape(-1, 6)
                self.q.put((img, lab))
        threading.Thread(target=reader, daemon=True).start()
        print(f"yolov7_ref_run: training minibatches from darknet's augmentation ({self.tool})")

    def __iter__(self):
        import torch
        if self.proc is None:
            self._start()
        for _ in range(len(self)):
            img, lab = self.q.get()
            yield torch.from_numpy(img.copy()), torch.from_numpy(lab.copy()), [""] * self.bs, None


def create_dataloader(*a, **kw):
    kw["workers"] = NW
    if os.environ.get("YOLOV7_DN_DATA") and kw.get("augment"):
        dl, dset = _orig(*a, **kw)
        return DarknetStreamLoader(dl, os.environ["YOLOV7_DN_DATA"], a[2], a[1]), dset
    if os.environ.get("YOLOV7_SQUARE"):      # square letterbox (no rect batches, no extra pad): darknet-comparable
        kw["rect"] = False
        kw["pad"] = 0.0
    if os.environ.get("YOLOV7_SHUFFLE") and kw.get("augment") and kw.get("rank", -1) == -1:
        init = ds.InfiniteDataLoader.__init__

        def shuffled(self, *a2, **kw2):
            if kw2.get("sampler") is None:
                kw2["shuffle"] = True
                print("yolov7_ref_run: training loader reshuffles every epoch")
            init(self, *a2, **kw2)
        ds.InfiniteDataLoader.__init__ = shuffled
        try:
            return _orig(*a, **kw)
        finally:
            ds.InfiniteDataLoader.__init__ = init
    return _orig(*a, **kw)


ds.create_dataloader = create_dataloader
SEED_OFF = int(os.environ.get("YOLOV7_SEED_OFFSET", "0"))
if SEED_OFF:     # repeat runs with other seeds: init_seeds(2 + rank) -> init_seeds(2 + rank + offset)
    import utils.general as ug  # noqa: E402
    _seed = ug.init_seeds
    ug.init_seeds = lambda seed=0: _seed(seed + SEED_OFF)
if script == "train_aux.py" or os.environ.get("YOLOV7_AUX_DEVICE_FIX"):
    # utils/loss.py ComputeLossAuxOTA builds from_which_layer on the CPU (ComputeLossOTA has .to(device)); torch >= 1.13
    # refuses indexing it with a CUDA mask ("indices should be either on cpu or on the same device"). Same values,
    # created on the device of the matched indices - the fix used by every train_aux.py user on current PyTorch.
    import utils.loss as _ul  # noqa: E402
    _src = open(_ul.__file__).read()
    _old = "from_which_layer.append(torch.ones(size=(len(b),)) * i)"
    if _old in _src:
        exec(compile(_src.replace(_old, "from_which_layer.append(torch.ones(size=(len(b),), device=b.device) * i)"),
                     _ul.__file__, "exec"), _ul.__dict__)
        print("yolov7_ref_run: ComputeLossAuxOTA from_which_layer on the target device")
DUMP = os.environ.get("YOLOV7_DUMP_STEPS")   # "<out prefix>:0,1,10,..": conv weights at these optimizer steps, then exit
if DUMP:
    import torch  # noqa: E402
    _pfx, _ks = DUMP.rsplit(":", 1)
    _ks = sorted(int(k) for k in _ks.split(","))
    _sgd_step, _cnt = torch.optim.SGD.step, [0]

    def _dump(opt):
        if os.environ.get("YOLOV7_DUMP_ALL"):   # every parameter, per optimizer group (train.py pg0 / pg1 / pg2 order)
            w = [[p.detach().float().cpu().clone() for p in g["params"]] for g in opt.param_groups]
        else:
            w = torch.cat([p.detach().double().flatten().cpu() for g in opt.param_groups for p in g["params"] if p.dim() == 4])
        torch.save(w, f"{_pfx}_{_cnt[0]}.pt")
        print(f"yolov7_ref_run: conv weights after {_cnt[0]} steps -> {_pfx}_{_cnt[0]}.pt", flush=True)

    def _step(self, *a2, **kw2):
        if _cnt[0] == 0 and 0 in _ks:
            _dump(self)
        r = _sgd_step(self, *a2, **kw2)
        _cnt[0] += 1
        if _cnt[0] in _ks:
            _dump(self)
            if _cnt[0] == _ks[-1]:
                os._exit(0)
        return r
    torch.optim.SGD.step = _step
args = sys.argv[3:]
# the official select_device() sets CUDA_VISIBLE_DEVICES = --device, which would ignore the caller's
# CUDA_VISIBLE_DEVICES (e.g. CUDA_VISIBLE_DEVICES=8 --device 0 runs on physical GPU 0): translate the logical
# --device ids into the physical ids of the caller's CUDA_VISIBLE_DEVICES
vis = [v for v in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if v.strip()]
if vis and "--device" in args:
    k = args.index("--device") + 1
    if k < len(args) and args[k] not in ("cpu", ""):
        args[k] = ",".join(vis[int(x)] for x in args[k].split(","))
        print(f"yolov7_ref_run: --device -> physical {args[k]}")
sys.argv = [script] + args
runpy.run_path(os.path.join(repo, script), run_name="__main__")
