"""xver model registry: every converted model with its source, converter and evaluation protocol.

Entry fields:
  name     unique model name (darknet files weights_xver/dn/<name>.cfg / .weights)
  family   converter / check family (ultra, v5, ...)
  repo     official clone under ref_xver/ (its package unpickles the checkpoint)
  url      checkpoint download URL (saved as weights_xver/<family dir>/<file>)
  size     network size (letterbox: the image size)
  conv     extra converter arguments
  ref      extra ref_eval.py arguments
  dn       darknet `detector valid` arguments (protocol)

Paths are relative to the work directory ROOT = $XVER_ROOT (default: the parent directory of the repository), which
holds weights_xver/, weights/, results/, ref_xver/ (official clones), xver_assets/ (COCO), trt/ and the environments
env*/. ROOT and the interpreter overrides (XVER_PY, XVER_PY_EVAL, ...) are defined in tools_xver/xv_paths.py.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xv_paths import ROOT, REPO, REF, ASSETS, PY, PY_EVAL, PY_PADDLE, LD_PATH, BASELINE_DARKNET, BASELINE_LD_PATH  # noqa: E402,F401

UA = "https://github.com/ultralytics/assets/releases/download/v8.4.0"
ULTRA = f"{REF}/ultralytics"
U_NMS = "-nms 0.7 -greedy_nms -max_det 300 -rect 16"     # ultralytics val: rect batch 16, NMS IoU 0.7, max_det 300
U_TOPK = "-max_det 300 -rect 16"                          # one2one heads (topk in the cfg), no NMS

MODELS = []


def add(name, family, repo, url, size=640, conv="", ref="", dn="", group="", env=None):
    if env is None and size >= 1280:
        env = "DARKNET_RECT_INFER_BATCH=1"     # 1280+ inputs: image by image (every layer keeps its output: memory)
    MODELS.append(dict(name=name, family=family, repo=repo, url=url, size=size, conv=conv, ref=ref, dn=dn, group=group, env=env or ""))


# ---- ultralytics package (upstream), CNN heads
for s in "nsmlx":
    add(f"yolov8{s}", "ultra", ULTRA, f"{UA}/yolov8{s}.pt", dn=U_NMS, group="YOLOv8")
for n in ("yolov3u", "yolov3-sppu", "yolov3-tinyu"):
    add(n, "ultra", ULTRA, f"{UA}/{n}.pt", dn=U_NMS, group="YOLOv3 (ultralytics u)")
for s in "nsmlx":
    add(f"yolov5{s}u", "ultra", ULTRA, f"{UA}/yolov5{s}u.pt", dn=U_NMS, group="YOLOv5 (ultralytics u)")
for s in "nsmlx":
    add(f"yolov5{s}6u", "ultra", ULTRA, f"{UA}/yolov5{s}6u.pt", size=1280, ref="--imgsz 1280", dn=U_NMS, group="YOLOv5 P6 (ultralytics u)")
for s in "tsmce":
    add(f"yolov9{s}", "ultra", ULTRA, f"{UA}/yolov9{s}.pt", dn=U_NMS, group="YOLOv9 (ultralytics)")


def get(name):
    for m in MODELS:
        if m["name"] == name:
            return m
    raise KeyError(name)

# ---- ultralytics package, attention heads; end-to-end models in both modes:
#      default = one2many + NMS (ultralytics val default), -e2e = one2one top-300 without NMS (val nms=False)
for s in "nsmlx":
    add(f"yolo11{s}", "ultra", ULTRA, f"{UA}/yolo11{s}.pt", dn=U_NMS, group="YOLO11")
for s in "nsmlx":
    add(f"yolo12{s}", "ultra", ULTRA, f"{UA}/yolo12{s}.pt", dn=U_NMS, group="YOLO12 (ultralytics)")
for s in "nsmlx":
    add(f"yolo26{s}", "ultra", ULTRA, f"{UA}/yolo26{s}.pt", conv="--head one2many", dn=U_NMS, group="YOLO26")
    add(f"yolo26{s}-e2e", "ultra", ULTRA, f"{UA}/yolo26{s}.pt", conv="--head one2one", ref="--e2e", dn=U_TOPK, group="YOLO26 e2e")
for s in "nsmblx":
    add(f"yolov10{s}u", "ultra", ULTRA, f"{UA}/yolov10{s}.pt", conv="--head one2many", dn=U_NMS, group="YOLOv10 (ultralytics)")
    add(f"yolov10{s}u-e2e", "ultra", ULTRA, f"{UA}/yolov10{s}.pt", conv="--head one2one", ref="--e2e", dn=U_TOPK, group="YOLOv10 e2e (ultralytics)")

# ---- anchor-based YOLOv5 family repos: ultralytics/yolov5 v7.0 (incl. P6 at 1280), ultralytics/yolov3 v9.6.0
V5 = f"{REF}/yolov5"
V3 = f"{REF}/yolov3"
V5_DN = "-nms 0.65 -greedy_nms -max_det 300 -rect 32"     # val.py --iou 0.65 (README), rect batch 32
for s in "nsmlx":
    add(f"yolov5{s}", "v5", V5, f"https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5{s}.pt", dn=V5_DN, group="YOLOv5 v7.0")
for s in "nsmlx":
    add(f"yolov5{s}6", "v5", V5, f"https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5{s}6.pt", size=1280,
        ref="--imgsz 1280", dn=V5_DN, group="YOLOv5 v7.0 P6")
for n in ("yolov3", "yolov3-spp", "yolov3-tiny"):
    add(f"{n}-pt", "v5", V3, f"https://github.com/ultralytics/yolov3/releases/download/v9.6.0/{n}.pt", dn=V5_DN, group="YOLOv3 (ultralytics/yolov3)")

# ---- WongKinYiu/yolov9: the deploy (converted) YOLOv9 models and GELAN (ultralytics-style graph, v5 loader)
WK9 = f"{ROOT}/ref_yolov9"
WK9_URL = "https://github.com/WongKinYiu/yolov9/releases/download/v0.1"
WK9_DN = "-nms 0.7 -greedy_nms -max_det 300 -rect 32"
for s in "tsmce":
    add(f"yolov9-{s}", "wk9", WK9, f"{WK9_URL}/yolov9-{s}-converted.pt", conv="--loader v5", dn=WK9_DN, group="YOLOv9 (official)")
for s in "smce":
    add(f"gelan-{s}", "wk9", WK9, f"{WK9_URL}/gelan-{s}.pt", conv="--loader v5", dn=WK9_DN, group="GELAN (official)")

# ---- WongKinYiu/ScaledYOLOv4 yolov4-large: P5 896, P6 1280, P7 1536; test.py --batch 8, iou 0.65, FP16
SC = f"{REF}/ScaledYOLOv4"
SC_URL = "https://github.com/WongKinYiu/ScaledYOLOv4/releases/download/weights"
for n, s_ in (("yolov4-p5", 896), ("yolov4-p5_", 896), ("yolov4-p6", 1280), ("yolov4-p6_", 1280), ("yolov4-p7", 1536)):
    add(f"{n}-pt", "scaled", SC, f"{SC_URL}/{n}.pt", size=s_, ref=f"--imgsz {s_}", dn="-nms 0.65 -greedy_nms -max_det 300 -rect 8",
        group="ScaledYOLOv4 (yolov4-large)")

# ---- darknet-native YOLOv3 / YOLOv4 (AlexeyAB cfg + weights): the reference is the original darknet (XVER_BASELINE_DARKNET),
#      both with `detector valid` at the cfg size and letter_box setting (the AlexeyAB evaluation)
for n in ("yolov3-tiny", "yolov3", "yolov3-spp", "yolov4-tiny", "yolov4", "yolov4-csp", "yolov4-csp-swish", "yolov4-csp-s-mish",
          "yolov4-csp-x-swish", "yolov4x-mish", "yolov4-p5", "yolov4-p6"):
    add(n, "native", f"{REPO}/cfg/{n}.cfg", f"{ROOT}/weights/{n}.weights", size=0, group="YOLOv3 / YOLOv4 (darknet)")

# ---- meituan/YOLOv6 0.4.0: tools/eval.py --reproduce_640_eval (square letterbox after a first resize to
#      size - shrink, conf 0.03, NMS 0.65); shrink sizes from configs/experiment/eval_640_repro.py
V6 = f"{REF}/YOLOv6"
V6_URL = "https://github.com/meituan/YOLOv6/releases/download/0.4.0"
V6_DN = "-thresh 0.03 -nms 0.65 -greedy_nms -max_det 300 -rect 32"
for n, sz, sh in (("yolov6n", 640, 4), ("yolov6s", 640, 6), ("yolov6m", 640, 4), ("yolov6l", 640, 4),
                  ("yolov6n6", 1280, 17), ("yolov6s6", 1280, 8), ("yolov6m6", 1280, 64), ("yolov6l6", 1280, 41),
                  ("yolov6s_mbla", 640, 7), ("yolov6m_mbla", 640, 7), ("yolov6l_mbla", 640, 7), ("yolov6x_mbla", 640, 3)):
    add(n, "v6", V6, f"{V6_URL}/{n}.pt", size=sz, conv=f"--shrink {sh}", ref=f"--imgsz {sz}", dn=V6_DN, group="YOLOv6 (meituan 0.4.0)")

# ---- ultralytics forks: THU-MIG yolov10 (one2one, no NMS: the paper protocol), yolov12 turbo and v1.0
Y10 = f"{REF}/yolov10"
for s in "nsmblx":
    add(f"yolov10{s}", "ultra", Y10, f"https://github.com/THU-MIG/yolov10/releases/download/v1.1/yolov10{s}.pt", conv="--head one2one",
        dn="-thresh 0 " + U_TOPK, group="YOLOv10 (THU-MIG)")      # v10postprocess: all max_det detections, no conf threshold
for s in "nsmlx":
    add(f"yolov12{s}-turbo", "ultra", f"{REF}/yolov12", f"https://github.com/sunsmarterjie/yolov12/releases/download/turbo/yolov12{s}.pt",
        dn=U_NMS, group="YOLOv12 turbo (sunsmarterjie)")
    add(f"yolov12{s}-v1", "ultra", f"{REF}/yolov12_v1", f"https://github.com/sunsmarterjie/yolov12/releases/download/v1.0/yolov12{s}.pt",
        dn=U_NMS, group="YOLOv12 v1.0 (sunsmarterjie)")
for s in "nslx":
    add(f"yolov13{s}", "ultra", f"{REF}/yolov13", f"https://github.com/iMoonLab/yolov13/releases/download/yolov13/yolov13{s}.pt",
        dn=U_NMS, group="YOLOv13 (iMoonLab)")
YM_URL = "https://github.com/Tencent/YOLO-Master/releases/download/YOLO-Master-v26.02"
for n in ("YOLO-Master-EsMoE-N", "YOLO-Master-EsMoE-S", "YOLO-Master-EsMoE-M", "YOLO-Master-v0.1-N", "YOLO-Master-v0.1-S",
          "YOLO-Master-v0.1-M", "YOLO-Master-v0.1-L"):
    add(n, "ultra", f"{REF}/YOLO-Master", f"{YM_URL}/{n}.pt", dn=U_NMS, group="YOLO-Master (Tencent)")

# ---- DETR family A: lyuwenyu/RT-DETR rtdetrv2_pytorch (RT-DETR v1 configs in configs/rtdetr, v2 in configs/rtdetrv2)
RTD = f"{REF}/RT-DETR/rtdetrv2_pytorch"
RTU = "https://github.com/lyuwenyu/storage/releases/download"
DETR_DN = "-thresh 0 -max_det 300 -rect 32"     # stretch to the network size, top-300 (query, class) pairs, every score


def add_detr(name, repo, url, config, group, family="detr"):
    add(name, family, repo, url, conv=f"--config {config}", ref=f"--config {config}", dn=DETR_DN, group=group)


for n, f, c in (("rtdetrv2-s", "v0.2/rtdetrv2_r18vd_120e_coco_rerun_48.1.pth", "rtdetrv2_r18vd_120e_coco"),
                ("rtdetrv2-m34", "v0.1/rtdetrv2_r34vd_120e_coco_ema.pth", "rtdetrv2_r34vd_120e_coco"),
                ("rtdetrv2-m", "v0.1/rtdetrv2_r50vd_m_7x_coco_ema.pth", "rtdetrv2_r50vd_m_7x_coco"),
                ("rtdetrv2-l", "v0.1/rtdetrv2_r50vd_6x_coco_ema.pth", "rtdetrv2_r50vd_6x_coco"),
                ("rtdetrv2-x", "v0.1/rtdetrv2_r101vd_6x_coco_from_paddle.pth", "rtdetrv2_r101vd_6x_coco"),
                ("rtdetrv2-s-dsp", "v0.1/rtdetrv2_r18vd_dsp_3x_coco.pth", "rtdetrv2_r18vd_dsp_3x_coco"),
                ("rtdetrv2-m34-dsp", "v0.1/rrtdetrv2_r34vd_dsp_1x_coco.pth", "rtdetrv2_r34vd_dsp_1x_coco"),
                ("rtdetrv2-m-dsp", "v0.1/rtdetrv2_r50vd_m_dsp_3x_coco.pth", "rtdetrv2_r50vd_m_dsp_3x_coco"),
                ("rtdetrv2-l-dsp", "v0.1/rtdetrv2_r50vd_dsp_1x_coco.pth", "rtdetrv2_r50vd_dsp_1x_coco"),
                ("rtdetrv2-s-sp1", "v0.1/rtdetrv2_r18vd_sp1_120e_coco.pth", "rtdetrv2_r18vd_sp1_120e_coco"),
                ("rtdetrv2-s-sp2", "v0.1/rtdetrv2_r18vd_sp2_120e_coco.pth", "rtdetrv2_r18vd_sp2_120e_coco"),
                ("rtdetrv2-s-sp3", "v0.1/rtdetrv2_r18vd_sp3_120e_coco.pth", "rtdetrv2_r18vd_sp3_120e_coco"),
                ("rtdetrv2-hgl", "v0.1/rtdetrv2_hgnetv2_l_6x_coco_from_paddle.pth", "rtdetrv2_hgnetv2_l_6x_coco"),
                ("rtdetrv2-hgx", "v0.1/rtdetrv2_hgnetv2_x_6x_coco_from_paddle.pth", "rtdetrv2_hgnetv2_x_6x_coco"),
                ("rtdetrv2-hgh", "v0.1/rtdetrv2_hgnetv2_h_6x_coco_from_paddle.pth", "rtdetrv2_hgnetv2_h_6x_coco"),
                ("rtdetrv2-s-o365", "v0.1/rtdetrv2_r18vd_5x_coco_objects365_from_paddle.pth", "rtdetrv2_r18vd_120e_coco"),
                ("rtdetrv2-l-o365", "v0.1/rtdetrv2_r50vd_2x_coco_objects365_from_paddle.pth", "rtdetrv2_r50vd_6x_coco"),
                ("rtdetrv2-x-o365", "v0.1/rtdetrv2_r101vd_2x_coco_objects365_from_paddle.pth", "rtdetrv2_r101vd_6x_coco")):
    add_detr(n, RTD, f"{RTU}/{f}", f"configs/rtdetrv2/{c}.yml", "RT-DETRv2 (lyuwenyu)")
for n, f, c in (("rtdetr-r18", "rtdetr_r18vd_dec3_6x_coco_from_paddle.pth", "rtdetr_r18vd_6x_coco"),
                ("rtdetr-r34", "rtdetr_r34vd_dec4_6x_coco_from_paddle.pth", "rtdetr_r34vd_6x_coco"),
                ("rtdetr-r50m", "rtdetr_r50vd_m_6x_coco_from_paddle.pth", "rtdetr_r50vd_m_6x_coco"),
                ("rtdetr-r50", "rtdetr_r50vd_6x_coco_from_paddle.pth", "rtdetr_r50vd_6x_coco"),
                ("rtdetr-r101", "rtdetr_r101vd_6x_coco_from_paddle.pth", "rtdetr_r101vd_6x_coco"),
                ("rtdetr-r18-o365", "rtdetr_r18vd_5x_coco_objects365_from_paddle.pth", "rtdetr_r18vd_6x_coco"),
                ("rtdetr-r50-o365", "rtdetr_r50vd_2x_coco_objects365_from_paddle.pth", "rtdetr_r50vd_6x_coco"),
                ("rtdetr-r101-o365", "rtdetr_r101vd_2x_coco_objects365_from_paddle.pth", "rtdetr_r101vd_6x_coco")):
    add_detr(n, RTD, f"{RTU}/v0.1/{f}", f"configs/rtdetr/{c}.yml", "RT-DETR v1 (lyuwenyu, from Paddle)")

# ---- DETR family B: D-FINE (Peterande), DEIM (D-FINE / RT-DETRv2 decoders), RT-DETRv4 (RT-DETRs)
DF = f"{REF}/D-FINE"
DFU = "https://github.com/Peterande/storage/releases/download/dfinev1.0"
for s in "nsmlx":
    add_detr(f"dfine-{s}", DF, f"{DFU}/dfine_{s}_coco.pth", f"configs/dfine/dfine_hgnetv2_{s}_coco.yml", "D-FINE (Peterande)")
for s, f in (("s", "dfine_s_obj2coco.pth"), ("m", "dfine_m_obj2coco.pth"), ("l", "dfine_l_obj2coco_e25.pth"), ("x", "dfine_x_obj2coco.pth")):
    add_detr(f"dfine-{s}-o365", DF, f"{DFU}/{f}", f"configs/dfine/objects365/dfine_hgnetv2_{s}_obj2coco.yml", "D-FINE Objects365 -> COCO (Peterande)")
DM = f"{REF}/DEIM"
for s, gid in (("n", "1ZPEhiU9nhW4M5jLnYOFwTSLQC1Ugf62e"), ("s", "1tB8gVJNrfb6dhFvoHJECKOF5VpkthhfC"), ("m", "18Lj2a6UN6k_n_UzqnJyiaiLGpDzQQit8"),
               ("l", "1PIRf02XkrA2xAD3wEiKE2FaamZgSGTAr"), ("x", "1dPtbgtGgq1Oa7k_LgH1GXPelg1IVeu0j")):
    add_detr(f"deim-dfine-{s}", DM, f"gdrive:{gid}", f"configs/deim_dfine/deim_hgnetv2_{s}_coco.yml", "DEIM D-FINE (ShihuaHuang95)")
add_detr("deim-dfine-x-o365", DM, "gdrive:1RMNrHh3bYN0FfT5ZlWhXtQxkG23xb2xj", "configs/deim_dfine/object365/deim_hgnetv2_x_obj2coco_24e.yml",
         "DEIM D-FINE (ShihuaHuang95)")
for s, c, gid in (("s", "deim_r18vd_120e_coco", "153_JKff6EpFgiLKaqkJsoDcLal_0ux_F"), ("m34", "deim_r34vd_120e_coco", "1O9RjZF6kdFWGv1Etn1Toml4r-YfdMDMM"),
                  ("m", "deim_r50vd_m_60e_coco", "10dLuqdBZ6H5ip9BbBiE6S7ZcmHkRbD0E"), ("l", "deim_r50vd_60e_coco", "1mWknAXD5JYknUQ94WCEvPfXz13jcNOTI"),
                  ("x", "deim_r101vd_60e_coco", "1BIevZijOcBO17llTyDX32F_pYppBfnzu")):
    add_detr(f"deim-rtv2-{s}", DM, f"gdrive:{gid}", f"configs/deim_rtdetrv2/{c}.yml", "DEIM RT-DETRv2 (ShihuaHuang95)")
RV4 = f"{REF}/RT-DETRv4"
for s, gid in (("s", "1jDAVxblqRPEWed7Hxm6GwcEl7zn72U6z"), ("m", "1O-YpP4X-quuOXbi96y2TKkztbjroP5mX"), ("l", "1shO9EzZvXZyKedE2urLsN4dwEv8Jqa_8"),
               ("x", "19gnkMTgFveJsrOvSmEPQXCTG6v9oQHN3")):
    add_detr(f"rtdetrv4-{s}", RV4, f"gdrive:{gid}", f"configs/rtv4/rtv4_hgnetv2_{s}_coco.yml", "RT-DETRv4 (RT-DETRs)")

# ---- ultralytics RT-DETR (HGNet-L / -X, converted from PaddleDetection): RTDETRValidator protocol
for s in "lx":
    add(f"rtdetr-{s}", "urtdetr", ULTRA, f"{UA}/rtdetr-{s}.pt", dn="-thresh 0.001 -max_det 300 -rect 32", group="RT-DETR (ultralytics, HGNet)")

# ---- RT-DETRv3 (PaddleDetection, .pdparams; R101 has no released checkpoint): mapped onto the RT-DETR v1 PyTorch graph
#      (tools_xver/rtv32darknet.py); the reference is PaddleDetection tools/eval.py (XVER_PY_PADDLE)
RV3 = f"{REF}/RT-DETRv3"
for s, gid in (("r18", "1zIDOjn1qDccC3TBsDlGQHOjVrehd26bk"), ("r34", "12-wqAF8i67eqbocaWPK33d4tFkN2wGi2"), ("r50", "1wfJE-QgdgqKE0IkiTuoD5HEbZwwZg3sQ")):
    add(f"rtdetrv3-{s}", "rtv3", RTD, f"gdrive:{gid}", conv=f"--config configs/rtdetr/rtdetr_{s}vd_6x_coco.yml",
        ref=f"--config configs/rtdetrv3/rtdetrv3_{s}vd_6x_coco.yml", dn=DETR_DN, group="RT-DETRv3 (PaddleDetection)")

# ---- DEIMv2 (Intellindust), HGNetv2 Atto / Femto / Pico (LiteEncoder) and N; eval at the config's eval_spatial_size
DM2 = f"{REF}/DEIMv2"
for s, sz, gid in (("atto", 320, "18sRJXX3FBUigmGJ1y5Oo_DPC5C3JCgYc"), ("femto", 416, "16hh6l9Oln9TJng4V0_HNf_Z7uYb7feds"),
                   ("pico", 640, "1PXpUxYSnQO-zJHtzrCPqQZ3KKatZwzFT"), ("n", 640, "1G_Q80EVO4T7LZVPfHwZ3sT65FX5egp9K")):
    c = f"configs/deimv2/deimv2_hgnetv2_{s}_coco.yml"
    add(f"deimv2-{s}", "detr", DM2, f"gdrive:{gid}", size=sz, conv=f"--config {c}", ref=f"--config {c} --imgsz {sz}", dn=DETR_DN,
        group="DEIMv2 HGNetv2 (Intellindust)")
# ---- DEIMv2 DINOv3: ViT-Tiny / ViT-Tiny+ (S / M, distilled) and DINOv3 ViT-S16 / S16+ (L / X) + STA, 640
for s, gid in (("s", "1MDOh8UXD39DNSew6rDzGFp1tAVpSGJdL"), ("m", "1nPKDHrotusQ748O1cQXJfi5wdShq6bKp"),
               ("l", "1dRJfVHr9HtpdvaHlnQP460yPVHynMray"), ("x", "1pTiQaBGt8hwtO0mbYlJ8nE-HGztGafS7")):
    c = f"configs/deimv2/deimv2_dinov3_{s}_coco.yml"
    add(f"deimv2-{s}", "detr", DM2, f"gdrive:{gid}", conv=f"--config {c}", ref=f"--config {c}", dn=DETR_DN, group="DEIMv2 DINOv3 (Intellindust)")

# ---- RF-DETR (Roboflow): windowed DINOv2 + LW-DETR; 91-way head (index = COCO category id)
RFD = f"{REF}/rf-detr"
RFU = "https://repo.roboflow.com/rfdetr"
for n, v_, sz, u in (("nano", "RFDETRNano", 384, "nano_coco/checkpoint_best_regular.pth"), ("small", "RFDETRSmall", 512, "small_coco/checkpoint_best_regular.pth"),
                     ("medium", "RFDETRMedium", 576, "medium_coco/checkpoint_best_regular.pth"), ("large", "RFDETRLarge", 704, "rf-detr-large-2026.pth"),
                     ("base", "RFDETRBase", 560, "rf-detr-base-coco.pth")):
    add(f"rfdetr-{n}", "rfdetr", RFD, f"{RFU}/{u}", size=sz, conv=f"--variant {v_}", ref=f"--variant {v_}", dn=DETR_DN, group="RF-DETR (Roboflow)")
# ---- EdgeCrafter ECDet: ECViT (conv-pyramid patch embedding, RoPE) + HybridEncoder + ECTransformer; COCO and
#      Objects365 -> COCO fine-tunes (the same configs)
ECR = f"{REF}/EdgeCrafter/ecdetseg"
ECU = "https://github.com/capsule2077/edgecrafter/releases/download"
for s in "smlx":
    c = f"configs/ecdet/ecdet_{s}.yml"
    add(f"ecdet-{s}", "detr", ECR, f"{ECU}/edgecrafterv1/ecdet_{s}.pth", conv=f"--config {c}", ref=f"--config {c}", dn=DETR_DN, group="EdgeCrafter ECDet")
    add(f"ecdet-{s}-o365", "detr", ECR, f"{ECU}/edgecrafterv1_o365/ecdet_{s}_o3652coco.pth", conv=f"--config {c}", ref=f"--config {c}", dn=DETR_DN,
        group="EdgeCrafter ECDet Objects365 -> COCO")
# rect batches of 32 at 640 keep every layer output: the -e models need smaller inference batches
for _m in MODELS:
    if _m["name"] in ("yolov9-e", "gelan-e"):
        _m["env"] = "DARKNET_RECT_INFER_BATCH=8"

# ---- WongKinYiu/yolov7 (tools_upgrade/yolov7_pt2darknet.py): deploy form of the official .pt, official test.py
V7 = f"{ROOT}/ref_yolov7"
V7_URL = "https://github.com/WongKinYiu/yolov7/releases/download/v0.1"
for n, sz in (("yolov7-tiny", 640), ("yolov7", 640), ("yolov7x", 640), ("yolov7-w6", 1280), ("yolov7-e6", 1280), ("yolov7-d6", 1280), ("yolov7-e6e", 1280)):
    add(f"{n}-pt", "v7", V7, f"{V7_URL}/{n}.pt", size=sz, ref=f"--imgsz {sz}", dn="-nms 0.65 -greedy_nms -max_det 300 -rect 32", group="YOLOv7 (WongKinYiu)")
