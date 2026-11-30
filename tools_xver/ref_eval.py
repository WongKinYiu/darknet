#!/usr/bin/env python3
"""Official-code reference evaluation on COCO val2017 for the xver families: run the official val with its default
protocol, save the predictions JSON, and score it with pycocotools against instances_val2017.json (the same scoring
as tools_upgrade/coco_eval.py for darknet), so both sides are compared on one metric.

    ref_eval.py <ultra|v5> <repo> <model.pt> <out_dir> [--imgsz 640] [--batch 16] [--e2e] [--device 0]
Writes <out_dir>/predictions.json and <out_dir>/summary.json (AP, AP50, ...).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xv_paths import ASSETS, PY_PADDLE, REF  # noqa: E402

ANN = f"{ASSETS}/coco/annotations/instances_val2017.json"
YAML = f"{ASSETS}/coco.yaml"

ap = argparse.ArgumentParser()
ap.add_argument("family"); ap.add_argument("repo"); ap.add_argument("pt"); ap.add_argument("out")
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--e2e", action="store_true", help="ultralytics end-to-end models: the one2one head without NMS")
ap.add_argument("--device", default="0")
ap.add_argument("--config", default="", help="detr: the model config (relative to the repo)")
ap.add_argument("--post-deploy", dest="post_deploy", action="store_true")
ap.add_argument("--variant", default="", help="rfdetr: the rfdetr model class (RFDETRNano, ...)")
a = ap.parse_args()
a.out = os.path.abspath(a.out)
a.repo, a.pt = os.path.abspath(a.repo), os.path.abspath(a.pt)
os.makedirs(a.out, exist_ok=True)
sys.path.insert(0, os.path.abspath(a.repo))
sys.path.append(f"{REF}/ultralytics")   # yolov5 v7.0 imports the ultralytics package
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "shims"))   # mish_cuda (ScaledYOLOv4)
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")


COCO91 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36,
          37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 70,
          72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90]


def score(pred_json):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    gt = COCO(ANN)
    dets = json.load(open(pred_json))
    if dets and max(d["category_id"] for d in dets) <= 79 and 0 in {d["category_id"] for d in dets}:
        for d in dets:      # 80-class indices (the official code maps to COCO ids only for a path ending in coco/val2017.txt)
            d["category_id"] = COCO91[d["category_id"]]
        json.dump(dets, open(pred_json, "w"))
    dt = gt.loadRes(pred_json)
    e = COCOeval(gt, dt, "bbox")
    e.evaluate(); e.accumulate(); e.summarize()
    k = ["AP", "AP50", "AP75", "APs", "APm", "APl", "AR1", "AR10", "AR100", "ARs", "ARm", "ARl"]
    return {n: round(100 * float(v), 3) for n, v in zip(k, e.stats)}


import numpy as _np
if not hasattr(_np, "trapz"):       # numpy 2: the older forks (THU yolov10, yolov12 / 13) call np.trapz
    _np.trapz = _np.trapezoid
if a.family in ("ultra", "urtdetr"):
    import inspect
    from ultralytics import YOLO, RTDETR
    m = RTDETR(a.pt) if a.family == "urtdetr" else YOLO(a.pt)   # RTDETRValidator: stretch, top-300, conf 0.001
    if type(m.model.model[-1]).__name__ == "v10Detect":
        try:                    # THU-MIG/yolov10: its YOLOv10 class (one2one validator, no NMS)
            from ultralytics import YOLOv10
            m = YOLOv10(a.pt)
        except ImportError:
            pass
    kw = dict(data=YAML, imgsz=a.imgsz, batch=a.batch, conf=0.001, iou=0.7, save_json=True, project=a.out,
              name="val", exist_ok=True, device=a.device, workers=0, plots=False, verbose=False)
    if a.e2e:
        kw["nms"] = False      # upstream ultralytics: the one2one (NMS-free) branch
    r = m.val(**kw)
    pj = os.path.join(a.out, "val", "predictions.json")
elif a.family == "v5":            # ultralytics/yolov5 v7.0 and ultralytics/yolov3 v9.6.0 val.py (README: --iou 0.65)
    import glob
    os.chdir(os.path.abspath(a.repo))
    import val as v5val
    v5val.run(data=f"{ASSETS}/coco_v5.yaml", weights=a.pt, batch_size=32, imgsz=a.imgsz, conf_thres=0.001,
              iou_thres=0.65, max_det=300, save_json=True, project=a.out, name="val", exist_ok=True, workers=0,
              device=a.device, half=False, plots=False)
    pj = glob.glob(os.path.join(a.out, "val", "*_predictions.json"))[0]
elif a.family == "wk9":           # WongKinYiu/yolov9 val.py (README: --conf 0.001 --iou 0.7, batch 32) via yolov9_ref_run.py
    import glob
    import subprocess
    wt = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    subprocess.run([sys.executable, f"{wt}/tools_upgrade/yolov9_ref_run.py", os.path.abspath(a.repo), "val.py", "--data",
                    f"{ASSETS}/coco_wk9.yaml", "--weights", os.path.abspath(a.pt), "--batch-size", "32", "--img",
                    str(a.imgsz), "--conf-thres", "0.001", "--iou-thres", "0.7", "--save-json", "--project", a.out, "--name",
                    "val", "--exist-ok", "--device", a.device], check=True)
    pj = glob.glob(os.path.join(a.out, "val", "*_predictions.json"))[0]
elif a.family == "scaled":        # WongKinYiu/ScaledYOLOv4 (yolov4-large) test.py: --img S --conf 0.001 --batch 8 (README), iou 0.65
    import glob
    import subprocess
    os.makedirs(os.path.join(a.out, "val"), exist_ok=True)
    shims = os.path.join(os.path.dirname(os.path.abspath(__file__)), "shims")
    code = ("import os, sys, runpy, numpy as np\n"
            "hasattr(np, 'trapz') or setattr(np, 'trapz', np.trapezoid)\n"
            "for o, n in (('int', int), ('float', float), ('bool', bool)):\n"
            "    hasattr(np, o) or setattr(np, o, n)\n"
            f"sys.path[:0] = [{os.path.abspath(a.repo)!r}, {shims!r}]\n"
            "import torch\nos.cpu_count = lambda: 0   # create_dataloader: workers = min(cpu_count, ...) -> 0 (/dev/shm is 64 MB)\n"
            "import matplotlib\nfrom cycler import cycler   # plot_images: hex2rgb on the colour cycle (new matplotlib: not hex)\n"
            "matplotlib.rcParams['axes.prop_cycle'] = cycler(color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', "
            "'#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf'])\n"
            "import utils.general as _ug   # the test-batch plots only (output_to_target fails on CUDA tensors)\n"
            "_ug.plot_images = lambda *a, **k: None\n_ug.output_to_target = lambda *a, **k: None\n"
            f"os.chdir({os.path.join(a.out, 'val')!r})\n"
            f"sys.argv = ['test.py', '--img', '{a.imgsz}', '--conf', '0.001', '--iou', '0.65', '--batch', '8', '--data', "
            f"'{ASSETS}/coco_scaled_old.yaml', '--weights', {os.path.abspath(a.pt)!r}, '--save-json', '--device', '{a.device}']\n"
            f"runpy.run_path({os.path.join(os.path.abspath(a.repo), 'test.py')!r}, run_name='__main__')\n")
    subprocess.run([sys.executable, "-c", code], check=False, env=dict(os.environ, TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1"))
    pj = glob.glob(os.path.join(a.out, "val", "detections_val2017_*_results.json"))[0]
elif a.family == "v6":            # meituan/YOLOv6 tools/eval.py --reproduce_640_eval (conf 0.03, iou 0.65, per-model shrink)
    import subprocess
    code = ("import os, sys, runpy, numpy as np\n"
            "hasattr(np, 'trapz') or setattr(np, 'trapz', np.trapezoid)\n"
            f"sys.path.insert(0, {os.path.abspath(a.repo)!r})\nos.chdir({os.path.abspath(a.repo)!r})\n"
            "import torch\nimport yolov6.data.data_load as _dl   # DataLoader workers -> 0 (/dev/shm is 64 MB)\n"
            "_cd = _dl.create_dataloader\n_dl.create_dataloader = lambda *x, **k: _cd(*x, **dict(k, workers=0))\n"
            f"sys.argv = ['eval.py', '--data', '{ASSETS}/coco_v6_v6.yaml', '--weights', {os.path.abspath(a.pt)!r}, "
            f"'--batch-size', '32', '--img-size', '{a.imgsz}', '--reproduce_640_eval', '--device', '{a.device}', "
            f"'--save_dir', {a.out!r}, '--name', 'val']\n"
            "runpy.run_path('tools/eval.py', run_name='__main__')\n")
    subprocess.run([sys.executable, "-c", code], check=True, env=dict(os.environ, TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1"))
    import glob
    pj = max(glob.glob(os.path.join(a.out, "val*", "predictions.json")), key=os.path.getmtime)   # eval.py appends 1, 2 to an existing name
elif a.family == "detr":          # RT-DETR / D-FINE / DEIM code: the val transforms (PIL, Resize (S, S), ToTensor) and the
    import glob                     # config's postprocessor (top-300, COCO category ids), batches of 32
    from PIL import Image
    import torch
    import torchvision.transforms as TV
    os.chdir(os.path.abspath(a.repo))
    try:
        from src.core import YAMLConfig
    except ImportError:
        from engine.core import YAMLConfig
    cfgp = a.config if os.path.isabs(a.config) else os.path.join(os.path.abspath(a.repo), a.config)
    cfg = YAMLConfig(cfgp, HGNetv2={"pretrained": False}, PResNet={"pretrained": False},   # the checkpoint holds every weight
                     ViTAdapter={"skip_load_backbone": True})
    model = cfg.model
    ck = torch.load(a.pt, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["ema"]["module"] if "ema" in ck else ck["model"])
    model = (model.deploy() if hasattr(model, "deploy") else model).eval().cuda()
    for mod in model.modules():            # plain tensor attributes (RT-DETRv4 encoder pos_embed*) are not moved by .cuda()
        for k_, v_ in list(vars(mod).items()):
            if isinstance(v_, torch.Tensor) and not isinstance(v_, torch.nn.Parameter) and v_.device.type == "cpu":
                setattr(mod, k_, v_.cuda())
    post = cfg.postprocessor
    post = (post.deploy() if hasattr(post, "deploy") and a.post_deploy else post).eval()
    imgs = sorted(glob.glob(f"{ASSETS}/coco/images/val2017/*.jpg"))
    tf = TV.Compose([TV.Resize((a.imgsz, a.imgsz)), TV.ToTensor()])
    res = []
    with torch.no_grad():
        for i in range(0, len(imgs), 32):
            ims = [Image.open(f).convert("RGB") for f in imgs[i:i + 32]]
            x = torch.stack([tf(im) for im in ims]).cuda()
            sz = torch.tensor([[im.size[0], im.size[1]] for im in ims]).cuda()
            out = post(model(x), sz)
            for f, o in zip(imgs[i:i + 32], out):
                iid = int(os.path.splitext(os.path.basename(f))[0])
                b = o["boxes"].cpu().numpy(); sc = o["scores"].cpu().numpy(); lb = o["labels"].cpu().numpy()
                for (x1, y1, x2, y2), s_, l_ in zip(b, sc, lb):
                    res.append(dict(image_id=iid, category_id=int(l_), bbox=[float(x1), float(y1), float(x2 - x1), float(y2 - y1)], score=float(s_)))
    os.makedirs(os.path.join(a.out, "val"), exist_ok=True)
    pj = os.path.join(a.out, "val", "predictions.json")
    json.dump(res, open(pj, "w"))
elif a.family == "v7":            # WongKinYiu/yolov7 test.py (README: --conf 0.001 --iou 0.65, batch 32, rect)
    import glob
    import subprocess
    shim = "import os, sys, runpy, numpy as np; hasattr(np, 'trapz') or setattr(np, 'trapz', np.trapezoid); os.cpu_count = lambda: 0; sys.argv = sys.argv[1:]; sys.path.insert(0, '.'); runpy.run_path('test.py', run_name='__main__')"
    subprocess.run([sys.executable, "-c", shim, "test.py", "--data", f"{ASSETS}/coco_scaled_old.yaml",   # old-format yaml (val path, nc, names list)
                    "--img", str(a.imgsz), "--batch", "32",
                    "--conf", "0.001", "--iou", "0.65", "--weights", os.path.abspath(a.pt), "--save-json", "--project", a.out,
                    "--name", "val", "--exist-ok", "--device", a.device, "--task", "val"], cwd=os.path.abspath(a.repo), check=True,
                   env=dict(os.environ, TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1"))
    pj = glob.glob(os.path.join(a.out, "val", "*_predictions.json"))[0]
elif a.family == "rfdetr":        # roboflow/rf-detr: its val transform (PIL bilinear square resize, ImageNet normalize),
    import glob                     # the model, its PostProcess (top-300 (query, class), labels = COCO category ids)
    from PIL import Image
    import torch
    sys.path.insert(0, os.path.join(os.path.abspath(a.repo), "src"))
    import rfdetr
    from rfdetr.datasets.coco import make_coco_transforms_square_div_64
    from rfdetr.models.postprocess import PostProcess
    wrap = getattr(rfdetr, a.variant)(pretrain_weights=a.pt)
    model = wrap.model.model.eval().cuda()
    mc = wrap.model_config
    tf = make_coco_transforms_square_div_64("val", resolution=mc.resolution, patch_size=mc.patch_size, num_windows=mc.num_windows)
    post = PostProcess(num_select=300)
    imgs = sorted(glob.glob(f"{ASSETS}/coco/images/val2017/*.jpg"))
    res = []
    with torch.no_grad():
        for i in range(0, len(imgs), 16):
            ims = [Image.open(f).convert("RGB") for f in imgs[i:i + 16]]
            x = torch.stack([tf(im, None)[0] for im in ims]).cuda()
            sz = torch.tensor([[im.size[1], im.size[0]] for im in ims]).cuda()      # (h, w)
            out = post(model(x), sz)
            for f, o in zip(imgs[i:i + 16], out):
                iid = int(os.path.splitext(os.path.basename(f))[0])
                for (x1, y1, x2, y2), s_, l_ in zip(o["boxes"].cpu().numpy(), o["scores"].cpu().numpy(), o["labels"].cpu().numpy()):
                    res.append(dict(image_id=iid, category_id=int(l_), bbox=[float(x1), float(y1), float(x2 - x1), float(y2 - y1)], score=float(s_)))
    os.makedirs(os.path.join(a.out, "val"), exist_ok=True)
    pj = os.path.join(a.out, "val", "predictions.json")
    json.dump(res, open(pj, "w"))
elif a.family == "rtv3":          # RT-DETRv3: PaddleDetection tools/eval.py (XVER_PY_PADDLE) on the .pdparams, its bbox.json
    import subprocess
    vd = os.path.join(a.out, "val")
    os.makedirs(vd, exist_ok=True)
    shim = os.path.join(os.path.dirname(os.path.abspath(__file__)), "shims", "paddle_eval.py")
    cmd = [PY_PADDLE, shim, "tools/eval.py", "-c", a.config, "--output_eval", vd, "-o", f"weights={os.path.abspath(a.pt)}",
           f"EvalDataset.dataset_dir={ASSETS}/coco", "EvalDataset.image_dir=images/val2017",
           "EvalDataset.anno_path=annotations/instances_val2017.json", "use_gpu=True"]     # a PaddlePaddle 3 GPU environment (XVER_PY_PADDLE)
    rc = subprocess.call(cmd, cwd=f"{REF}/RT-DETRv3")      # repo = the PyTorch graph (conversion); eval: the Paddle code
    if rc:
        sys.exit(f"paddle eval failed rc={rc}")
    pj = os.path.join(vd, "bbox.json")
else:
    sys.exit(f"unknown family {a.family}")

s = score(pj)
s.update(model=os.path.basename(a.pt), family=a.family, imgsz=a.imgsz, batch=a.batch, e2e=a.e2e, predictions=pj)
json.dump(s, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
print(f"[ref] {os.path.basename(a.pt)}: AP={s['AP']:.2f} AP50={s['AP50']:.2f}")
