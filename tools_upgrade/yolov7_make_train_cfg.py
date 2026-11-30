#!/usr/bin/env python3
"""Make a darknet training cfg with the official YOLOv7 settings from a train-form cfg (yolov7_pt2darknet.py).

    yolov7_make_train_cfg.py <train-form.cfg> <out.cfg> --hyp data/hyp.scratch.{tiny,p5,p6}.yaml
                             [--batch 64] [--subdivisions 1] [--size 640] [--epochs 300] [--mixed-precision]
    yolov7_make_train_cfg.py <yolov9 train-form.cfg> <out.cfg> --style yolov9 --hyp data/hyps/hyp.scratch-high.yaml
                             [--epochs 500] [--close-mosaic 15] ...

--style yolov9 (the official YOLOv9 train.py / train_dual.py, cfg from yolov9_pt2darknet.py): aug_style=yolov9 (no
mosaic9 / paste_in, albumentations), v7_lr_schedule=linear, v7_accumulate=since, v7_clip_grad=10, v7_warmup_min=100,
v7_test_nms=0.7 (val.run default), close_mosaic, [yolo_af] tal_box / tal_cls / tal_dfl from the hyp box / cls / dfl.

[net]: v7_optimizer=1 (lr0 / lrf / momentum / weight_decay / warmup_* / epochs / nbs 64), yolov7_aug=1 (aug_* from the
hyp file), bn_eps / bn_momentum kept from the converter; [yolo]: max=1000 (mosaic9 + mixup + paste_in can exceed
darknet's default of 200 boxes per image; the official pipeline has no limit).
"""
import argparse
import re


def load_hyp(path):     # the official hyp files are flat "key: value  # comment" lists (no PyYAML needed)
    h = {}
    for ln in open(path).read().splitlines():
        ln = ln.split("#")[0].strip()
        if ":" in ln:
            k, v = ln.split(":", 1)
            v = v.strip()
            try:
                h[k.strip()] = int(v) if re.fullmatch(r"-?\d+", v) else float(v)
            except ValueError:
                h[k.strip()] = v
    return h


ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("out")
ap.add_argument("--hyp", required=True)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--subdivisions", type=int, default=1)
ap.add_argument("--size", type=int, default=640)
ap.add_argument("--epochs", type=int, default=300)
ap.add_argument("--mixed-precision", action="store_true")
ap.add_argument("--workers", type=int, default=32)
ap.add_argument("--style", default="yolov7", choices=("yolov7", "yolov9"))
ap.add_argument("--close-mosaic", type=int, default=15, help="yolov9: the official README trains with --close-mosaic 15")
a = ap.parse_args()
v9 = a.style == "yolov9"
h = load_hyp(a.hyp)
s = open(a.src).read()
net = {
    "batch": a.batch, "subdivisions": a.subdivisions, "width": a.size, "height": a.size,
    "learning_rate": h["lr0"], "momentum": h["momentum"], "decay": h["weight_decay"],
    "v7_optimizer": 1, "epochs": a.epochs, "nbs": 64, "lrf": h["lrf"], "warmup_epochs": h["warmup_epochs"],
    "warmup_momentum": h["warmup_momentum"], "warmup_bias_lr": h["warmup_bias_lr"],
    "yolov7_aug": 1, "aug_workers": a.workers, "aug_mosaic": h["mosaic"], "aug_mosaic9": 0.2, "aug_mixup": h["mixup"],
    "aug_paste_in": h.get("paste_in", 0.0), "aug_copy_paste": h["copy_paste"], "aug_degrees": h["degrees"],
    "aug_translate": h["translate"], "aug_scale": h["scale"], "aug_shear": h["shear"], "aug_perspective": h["perspective"],
    "aug_hsv_h": h["hsv_h"], "aug_hsv_s": h["hsv_s"], "aug_hsv_v": h["hsv_v"], "aug_flipud": h["flipud"],
    "aug_fliplr": h["fliplr"],
}
if v9:
    net["aug_style"] = "yolov9"
    net["aug_mosaic9"] = 0
    net["aug_paste_in"] = 0
    net["aug_albumentations"] = 1
    net["close_mosaic"] = a.close_mosaic
    net.update({"v7_lr_schedule": "linear", "v7_accumulate": "since", "v7_clip_grad": 10, "v7_warmup_min": 100,
                "v7_test_nms": 0.7})
if a.mixed_precision:
    net["mixed_precision"] = 1
head, rest = s.split("[net]\n", 1)
body_end = rest.index("\n\n")
old = dict(ln.split("=", 1) for ln in rest[:body_end].splitlines() if "=" in ln)
for k in ("bn_eps", "bn_momentum", "channels", "letter_box"):
    if k in old:
        net.setdefault(k, old[k])
for k in ("burn_in", "max_batches", "policy", "steps", "scales"):
    old.pop(k, None)
lines = "".join(f"{k}={v}\n" for k, v in net.items())
rest = rest[body_end:]
rest = re.sub(r"(\[yolo\]\n)", r"\1max=1000\n", rest)
if v9:
    def af(m):
        b = re.sub(r"(?m)^(tal_box|tal_cls|tal_dfl|max)=.*\n", "", m.group(2))
        return m.group(1) + f"max=1000\ntal_box={h['box']}\ntal_cls={h['cls']}\ntal_dfl={h['dfl']}\n" + b
    rest = re.sub(r"(\[yolo_af\]\n)((?:[^\[\n][^\n]*\n)*)", af, rest)
open(a.out, "w").write(head + f"# official {'YOLOv9' if v9 else 'YOLOv7'} settings from {a.hyp}\n[net]\n" + lines + rest)
print(f"{a.out}: {', '.join(f'{k}={v}' for k, v in net.items() if k in ('batch', 'width', 'epochs', 'learning_rate', 'lrf', 'aug_mixup', 'aug_paste_in'))}")
