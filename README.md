# Darknet Object Detection Framework - YOLOv3 ... YOLO26, RT-DETR, D-FINE, DEIM, RF-DETR - with C++ TensorRT export

* Release **v1.0.0**: https://github.com/WongKinYiu/darknet/releases/tag/v1.0.0 (darknet weights and TensorRT engines of 222 models)
* Change log: [`UPDATE_LOG.md`](UPDATE_LOG.md), all results: [`docs/XVER_RESULTS.md`](docs/XVER_RESULTS.md), [`docs/XVER_TRT_RESULTS.md`](docs/XVER_TRT_RESULTS.md), [`docs/XVER_SPEED.md`](docs/XVER_SPEED.md)
* Based on [AlexeyAB/darknet](https://github.com/AlexeyAB/darknet)
* This version not yet tested Windows installation.

## (neural networks for object detection)

* Paper **YOLOv9**: https://arxiv.org/abs/2402.13616 - source code YOLOv9 - Pytorch: https://github.com/WongKinYiu/yolov9

* Paper **YOLOv7**: https://arxiv.org/abs/2207.02696 - source code YOLOv7 - Pytorch: https://github.com/WongKinYiu/yolov7

* Paper **Scaled-YOLOv4 (CVPR 2021)**: https://openaccess.thecvf.com/content/CVPR2021/html/Wang_Scaled-YOLOv4_Scaling_Cross_Stage_Partial_Network_CVPR_2021_paper.html - source code: https://github.com/WongKinYiu/ScaledYOLOv4

* Paper **YOLOv4**: https://arxiv.org/abs/2004.10934 - source code YOLOv4 - Darknet: https://github.com/AlexeyAB/darknet

----

* [What's new in v1.0.0](#whats-new-in-v100)
* [Pre-trained models](#pre-trained-models)
* [Requirements](#requirements)
* [How to compile on Linux (using `make`)](#how-to-compile-on-linux-using-make)
* [How to compile on Linux / Windows (using `CMake`)](#how-to-compile-on-linux--windows-using-cmake)
* [How to use on the command line](#how-to-use-on-the-command-line)
* [How to evaluate AP on MS COCO](#how-to-evaluate-ap-on-ms-coco)
* [TensorRT](#tensorrt)
* [Speed](#speed)
* [Flash attention backends](#flash-attention-backends)
* [How to convert official PyTorch / Paddle models](#how-to-convert-official-pytorch--paddle-models)
* [YOLOv7 training](#yolov7-training)
* [YOLOv9 training](#yolov9-training)
* [How to train (to detect your custom objects)](#how-to-train-to-detect-your-custom-objects)
* [Known limitations](#known-limitations)
* [Citation](#citation)

## What's new in v1.0.0

* **Cross-version inference: 216 official models of 22 detector families** run natively in darknet - YOLOv3 / v5 / v8 / v9 / v10 / 11 / 12 / 13 / 26 (ultralytics and forks), YOLOv6, YOLOv7, YOLOv9 / GELAN, Scaled-YOLOv4, YOLO-Master (MoE), RT-DETR v1 / v2 / v3 / v4, D-FINE, DEIM, DEIMv2 (DINOv3), RF-DETR, EdgeCrafter. Every model is compared layer by layer with the official PyTorch / Paddle code, and its COCO val2017 AP is within **±0.065** of the official evaluation (most families ±0.02).
* **C++ TensorRT export** (`darknet trt build`, TensorRT **10.x and 11.x**, **FP32 / TF32 / FP16 / INT8**): every model except P7 (215) builds; at inference batch 1 and 8 the FP32 / TF32 / FP16 AP is within 0.062 of darknet, INT8 is 0.3 - 0.5 AP lower on average. Median network time at batch 1: TensorRT FP16 is **2.4 - 2.5x** faster than darknet FP16 (1.7x at batch 8).
* **Official YOLOv7 and YOLOv9 training** in darknet (OTA / AuxOTA and TAL losses, official augmentation, optimizer and LR schedules, EMA, mixed precision, multi-GPU DDP + SyncBN). Models trained from scratch with this repository reach the official AP (yolov7-tiny 37.80, yolov7 50.95, yolov7x 52.88, yolov7-w6 54.72, gelan-c 52.55, yolov9-c 52.63 AP for the released deploy-form weights).
* **New layers**: `[attention]` (flash attention, per-GPU backend: own FA2 mma.sync kernel / cuDNN fused SDPA / generic), `[xv_matmul]` `[xv_softmax]` `[xv_reduce]` `[xv_norm]` `[xv_moe]` `[xv_const]` `[xv_pad]` `[xv_eltwise]` `[xv_flatcat]` `[xv_topk]` `[xv_gather]` `[xv_ctopk]` `[xv_msda]` `[xv_resize]` `[xv_slice]` `[xv_detr]`, anchor-free `[yolo_af]`, activations gelu_erf / hard_swish / hard_sigmoid, `[net] xv_*` preprocessing (letterbox / stretch, interpolation, mean / std, class map).
* **Toolchain upgrade**: CUDA 12.8+ (CUDA 13 ready), cuDNN 9, C23 / C++20, GCC 13+, OpenCV 4 / 5, CMake 3.19 - 4.x, Blackwell (SM100 / SM120); CPU and GPU give the same results; 46 bugs fixed (see [`UPDATE_LOG.md`](UPDATE_LOG.md)).

#### Pre-trained models

All weights, TensorRT engines and checksums: **[release v1.0.0](https://github.com/WongKinYiu/darknet/releases/tag/v1.0.0)**. AP = COCO val2017 AP@0.5:0.95 with the official evaluation protocol of each model (pycocotools); **official** = the official weights evaluated by the official repo. Times = network time per image (upload + forward + download) at batch 1 on an RTX PRO 6000 Blackwell (SM120), darknet FP16 build vs. TensorRT 10 FP16, pre- and post-processing excluded (all stages, batch 1 / 8 and every precision: [`docs/XVER_SPEED.md`](docs/XVER_SPEED.md)). TensorRT engines: one zip per model and TensorRT version with FP32 / TF32 / FP16 / INT8 engines, built for **SM120 + TensorRT 10.16 / 11.4** (other GPUs or versions: rebuild with `darknet trt build`, see [TensorRT](#tensorrt)).

##### Trained with this repository (COCO train2017, official training recipes)

- [yolov7-tiny_trained.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/darknet_trained/yolov7-tiny_trained.cfg) - 640x640 - **37.80% AP** (official weights 37.48%) - TensorRT FP16 37.78% / INT8 37.14% - 25.0 MB: [yolov7-tiny_trained.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov7-tiny_trained.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov7-tiny_trained.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov7-tiny_trained.trt11.sm120.zip)
- [yolov7_trained.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/darknet_trained/yolov7_trained.cfg) - 640x640 - **50.95% AP** (official weights 51.23%) - TensorRT FP16 50.94% / INT8 50.52% - 147.9 MB: [yolov7_trained.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov7_trained.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov7_trained.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov7_trained.trt11.sm120.zip)
- [yolov7x_trained.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/darknet_trained/yolov7x_trained.cfg) - 640x640 - **52.88% AP** (official weights 52.96%) - TensorRT FP16 52.84% / INT8 52.33% - 285.6 MB: [yolov7x_trained.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov7x_trained.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov7x_trained.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov7x_trained.trt11.sm120.zip)
- [yolov7-w6_trained.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/darknet_trained/yolov7-w6_trained.cfg) - 1280x1280 - **54.72% AP** (official weights 54.59%) - TensorRT FP16 54.71% / INT8 54.13% - 282.0 MB: [yolov7-w6_trained.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov7-w6_trained.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov7-w6_trained.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov7-w6_trained.trt11.sm120.zip)
- [gelan-c_trained.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/darknet_trained/gelan-c_trained.cfg) - 640x640 - **52.55% AP** (official weights 52.54%) - TensorRT FP16 52.54% / INT8 52.39% - 101.4 MB: [gelan-c_trained.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/gelan-c_trained.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/gelan-c_trained.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/gelan-c_trained.trt11.sm120.zip)
- [yolov9-c_trained.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/darknet_trained/yolov9-c_trained.cfg) - 640x640 - **52.63% AP** (official weights 52.99%) - TensorRT FP16 52.63% / INT8 52.39% - 101.4 MB: [yolov9-c_trained.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov9-c_trained.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov9-c_trained.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov9-c_trained.trt11.sm120.zip)

Deploy form (reparameterized, for inference). Training recipes: [YOLOv7 training](#yolov7-training), [YOLOv9 training](#yolov9-training).

##### Converted from the official weights (cross-version inference)

**YOLOv8**

- [yolov8n.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv8/yolov8n.cfg) - 640x640 - **37.39% AP** (official 37.39%) - TensorRT FP16 37.38% / INT8 36.79% - 4.45 ms darknet / 1.56 ms TensorRT - 12.6 MB: [yolov8n.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov8n.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov8n.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov8n.trt11.sm120.zip)
- [yolov8s.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv8/yolov8s.cfg) - 640x640 - **45.00% AP** (official 45.01%) - TensorRT FP16 45.00% / INT8 44.81% - 5.18 ms darknet / 2.44 ms TensorRT - 44.6 MB: [yolov8s.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov8s.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov8s.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov8s.trt11.sm120.zip)
- [yolov8m.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv8/yolov8m.cfg) - 640x640 - **50.37% AP** (official 50.36%) - TensorRT FP16 50.34% / INT8 50.26% - 6.63 ms darknet / 2.64 ms TensorRT - 103.5 MB: [yolov8m.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov8m.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov8m.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov8m.trt11.sm120.zip)
- [yolov8l.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv8/yolov8l.cfg) - 640x640 - **52.99% AP** (official 52.99%) - TensorRT FP16 52.99% / INT8 52.96% - 10.38 ms darknet / 3.34 ms TensorRT - 174.7 MB: [yolov8l.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov8l.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov8l.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov8l.trt11.sm120.zip)
- [yolov8x.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv8/yolov8x.cfg) - 640x640 - **54.04% AP** (official 54.04%) - TensorRT FP16 54.05% / INT8 53.75% - 8.31 ms darknet / 3.72 ms TensorRT - 272.8 MB: [yolov8x.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov8x.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov8x.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov8x.trt11.sm120.zip)

**YOLOv3 (ultralytics u)**

- [yolov3u.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv3_ultralytics_u/yolov3u.cfg) - 640x640 - **51.74% AP** (official 51.74%) - TensorRT FP16 51.75% / INT8 51.64% - 8.31 ms darknet / 3.95 ms TensorRT - 414.9 MB: [yolov3u.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov3u.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov3u.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov3u.trt11.sm120.zip)
- [yolov3-sppu.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv3_ultralytics_u/yolov3-sppu.cfg) - 640x640 - **51.97% AP** (official 51.98%) - TensorRT FP16 51.98% / INT8 51.82% - 9.04 ms darknet / 4.33 ms TensorRT - 419.1 MB: [yolov3-sppu.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov3-sppu.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov3-sppu.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov3-sppu.trt11.sm120.zip)
- [yolov3-tinyu.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv3_ultralytics_u/yolov3-tinyu.cfg) - 640x640 - **28.95% AP** (official 28.95%) - TensorRT FP16 28.95% / INT8 28.80% - 3.35 ms darknet / 1.53 ms TensorRT - 48.7 MB: [yolov3-tinyu.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov3-tinyu.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov3-tinyu.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov3-tinyu.trt11.sm120.zip)

**YOLOv5 (ultralytics u)**

- [yolov5nu.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv5_ultralytics_u/yolov5nu.cfg) - 640x640 - **34.34% AP** (official 34.34%) - TensorRT FP16 34.34% / INT8 33.87% - 5.24 ms darknet / 2.88 ms TensorRT - 10.6 MB: [yolov5nu.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5nu.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5nu.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5nu.trt11.sm120.zip)
- [yolov5su.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv5_ultralytics_u/yolov5su.cfg) - 640x640 - **43.09% AP** (official 43.09%) - TensorRT FP16 43.09% / INT8 42.89% - 7.24 ms darknet / 2.69 ms TensorRT - 36.6 MB: [yolov5su.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5su.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5su.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5su.trt11.sm120.zip)
- [yolov5mu.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv5_ultralytics_u/yolov5mu.cfg) - 640x640 - **49.13% AP** (official 49.13%) - TensorRT FP16 49.12% / INT8 49.01% - 6.83 ms darknet / 2.88 ms TensorRT - 100.4 MB: [yolov5mu.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5mu.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5mu.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5mu.trt11.sm120.zip)
- [yolov5lu.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv5_ultralytics_u/yolov5lu.cfg) - 640x640 - **52.39% AP** (official 52.39%) - TensorRT FP16 52.39% / INT8 52.32% - 8.09 ms darknet / 3.30 ms TensorRT - 212.8 MB: [yolov5lu.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5lu.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5lu.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5lu.trt11.sm120.zip)
- [yolov5xu.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv5_ultralytics_u/yolov5xu.cfg) - 640x640 - **53.37% AP** (official 53.36%) - TensorRT FP16 53.36% / INT8 53.18% - 8.52 ms darknet / 3.89 ms TensorRT - 388.9 MB: [yolov5xu.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5xu.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5xu.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5xu.trt11.sm120.zip)

**YOLOv5 P6 (ultralytics u)**

- [yolov5n6u.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv5_P6_ultralytics_u/yolov5n6u.cfg) - 1280x1280 - **42.12% AP** (official 42.12%) - TensorRT FP16 42.12% / INT8 41.71% - 8.63 ms darknet / 5.54 ms TensorRT - 17.3 MB: [yolov5n6u.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5n6u.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5n6u.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5n6u.trt11.sm120.zip)
- [yolov5s6u.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv5_P6_ultralytics_u/yolov5s6u.cfg) - 1280x1280 - **48.69% AP** (official 48.69%) - TensorRT FP16 48.68% / INT8 48.46% - 10.69 ms darknet / 5.66 ms TensorRT - 61.2 MB: [yolov5s6u.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5s6u.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5s6u.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5s6u.trt11.sm120.zip)
- [yolov5m6u.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv5_P6_ultralytics_u/yolov5m6u.cfg) - 1280x1280 - **53.68% AP** (official 53.67%) - TensorRT FP16 53.68% / INT8 53.61% - 11.67 ms darknet / 9.35 ms TensorRT - 164.8 MB: [yolov5m6u.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5m6u.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5m6u.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5m6u.trt11.sm120.zip)
- [yolov5l6u.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv5_P6_ultralytics_u/yolov5l6u.cfg) - 1280x1280 - **55.78% AP** (official 55.79%) - TensorRT FP16 55.78% / INT8 55.67% - 16.03 ms darknet / 11.50 ms TensorRT - 344.2 MB: [yolov5l6u.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5l6u.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5l6u.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5l6u.trt11.sm120.zip)
- [yolov5x6u.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv5_P6_ultralytics_u/yolov5x6u.cfg) - 1280x1280 - **56.90% AP** (official 56.90%) - TensorRT FP16 56.89% / INT8 56.73% - 14.63 ms darknet / 9.80 ms TensorRT - 621.9 MB: [yolov5x6u.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5x6u.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5x6u.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5x6u.trt11.sm120.zip)

**YOLOv9 (ultralytics)**

- [yolov9t.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv9_ultralytics/yolov9t.cfg) - 640x640 - **38.06% AP** (official 38.05%) - TensorRT FP16 38.07% / INT8 37.72% - 13.44 ms darknet / 3.00 ms TensorRT - 8.4 MB: [yolov9t.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov9t.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov9t.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov9t.trt11.sm120.zip)
- [yolov9s.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv9_ultralytics/yolov9s.cfg) - 640x640 - **46.56% AP** (official 46.56%) - TensorRT FP16 46.56% / INT8 46.53% - 14.03 ms darknet / 4.07 ms TensorRT - 28.8 MB: [yolov9s.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov9s.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov9s.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov9s.trt11.sm120.zip)
- [yolov9m.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv9_ultralytics/yolov9m.cfg) - 640x640 - **51.55% AP** (official 51.56%) - TensorRT FP16 51.55% / INT8 51.28% - 11.85 ms darknet / 4.12 ms TensorRT - 80.3 MB: [yolov9m.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov9m.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov9m.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov9m.trt11.sm120.zip)
- [yolov9c.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv9_ultralytics/yolov9c.cfg) - 640x640 - **52.91% AP** (official 52.91%) - TensorRT FP16 52.91% / INT8 52.82% - 13.67 ms darknet / 3.69 ms TensorRT - 101.5 MB: [yolov9c.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov9c.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov9c.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov9c.trt11.sm120.zip)
- [yolov9e.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv9_ultralytics/yolov9e.cfg) - 640x640 - **55.17% AP** (official 55.18%) - TensorRT FP16 55.17% / INT8 55.09% - 13.15 ms darknet / 5.31 ms TensorRT - 229.8 MB: [yolov9e.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov9e.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov9e.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov9e.trt11.sm120.zip)

**YOLO11**

- [yolo11n.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLO11/yolo11n.cfg) - 640x640 - **39.44% AP** (official 39.43%) - TensorRT FP16 39.44% / INT8 39.20% - 9.23 ms darknet / 2.70 ms TensorRT - 10.5 MB: [yolo11n.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo11n.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo11n.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo11n.trt11.sm120.zip)
- [yolo11s.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLO11/yolo11s.cfg) - 640x640 - **46.94% AP** (official 46.94%) - TensorRT FP16 46.94% / INT8 46.81% - 8.11 ms darknet / 2.58 ms TensorRT - 37.8 MB: [yolo11s.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo11s.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo11s.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo11s.trt11.sm120.zip)
- [yolo11m.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLO11/yolo11m.cfg) - 640x640 - **51.54% AP** (official 51.55%) - TensorRT FP16 51.55% / INT8 50.85% - 7.95 ms darknet / 3.12 ms TensorRT - 80.4 MB: [yolo11m.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo11m.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo11m.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo11m.trt11.sm120.zip)
- [yolo11l.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLO11/yolo11l.cfg) - 640x640 - **53.34% AP** (official 53.34%) - TensorRT FP16 53.33% / INT8 52.58% - 12.04 ms darknet / 6.13 ms TensorRT - 101.4 MB: [yolo11l.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo11l.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo11l.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo11l.trt11.sm120.zip)
- [yolo11x.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLO11/yolo11x.cfg) - 640x640 - **54.67% AP** (official 54.66%) - TensorRT FP16 54.67% / INT8 54.29% - 11.03 ms darknet / 3.97 ms TensorRT - 227.7 MB: [yolo11x.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo11x.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo11x.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo11x.trt11.sm120.zip)

**YOLO12 (ultralytics)**

- [yolo12n.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLO12_ultralytics/yolo12n.cfg) - 640x640 - **40.59% AP** (official 40.59%) - TensorRT FP16 40.60% / INT8 40.04% - 11.28 ms darknet / 3.40 ms TensorRT - 10.4 MB: [yolo12n.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo12n.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo12n.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo12n.trt11.sm120.zip)
- [yolo12s.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLO12_ultralytics/yolo12s.cfg) - 640x640 - **48.00% AP** (official 47.99%) - TensorRT FP16 48.01% / INT8 47.97% - 10.01 ms darknet / 4.27 ms TensorRT - 37.0 MB: [yolo12s.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo12s.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo12s.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo12s.trt11.sm120.zip)
- [yolo12m.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLO12_ultralytics/yolo12m.cfg) - 640x640 - **52.53% AP** (official 52.54%) - TensorRT FP16 52.53% / INT8 52.19% - 8.94 ms darknet / 3.87 ms TensorRT - 80.7 MB: [yolo12m.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo12m.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo12m.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo12m.trt11.sm120.zip)
- [yolo12l.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLO12_ultralytics/yolo12l.cfg) - 640x640 - **53.75% AP** (official 53.75%) - TensorRT FP16 53.76% / INT8 53.31% - 14.83 ms darknet / 5.60 ms TensorRT - 105.6 MB: [yolo12l.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo12l.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo12l.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo12l.trt11.sm120.zip)
- [yolo12x.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLO12_ultralytics/yolo12x.cfg) - 640x640 - **55.21% AP** (official 55.21%) - TensorRT FP16 55.20% / INT8 55.16% - 12.10 ms darknet / 6.49 ms TensorRT - 236.5 MB: [yolo12x.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo12x.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo12x.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo12x.trt11.sm120.zip)

**YOLO26**

- [yolo26n.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLO26/yolo26n.cfg) - 640x640 - **40.81% AP** (official 40.80%) - TensorRT FP16 40.83% / INT8 40.63% - 7.09 ms darknet / 2.52 ms TensorRT - 9.6 MB: [yolo26n.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo26n.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo26n.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo26n.trt11.sm120.zip)
- [yolo26s.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLO26/yolo26s.cfg) - 640x640 - **48.62% AP** (official 48.63%) - TensorRT FP16 48.61% / INT8 48.38% - 7.73 ms darknet / 2.74 ms TensorRT - 38.0 MB: [yolo26s.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo26s.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo26s.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo26s.trt11.sm120.zip)
- [yolo26m.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLO26/yolo26m.cfg) - 640x640 - **53.09% AP** (official 53.10%) - TensorRT FP16 53.10% / INT8 52.95% - 9.72 ms darknet / 3.66 ms TensorRT - 81.6 MB: [yolo26m.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo26m.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo26m.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo26m.trt11.sm120.zip)
- [yolo26l.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLO26/yolo26l.cfg) - 640x640 - **55.07% AP** (official 55.07%) - TensorRT FP16 55.08% / INT8 54.62% - 10.43 ms darknet / 3.49 ms TensorRT - 99.2 MB: [yolo26l.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo26l.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo26l.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo26l.trt11.sm120.zip)
- [yolo26x.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLO26/yolo26x.cfg) - 640x640 - **57.46% AP** (official 57.45%) - TensorRT FP16 57.45% / INT8 56.94% - 10.11 ms darknet / 4.27 ms TensorRT - 222.9 MB: [yolo26x.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo26x.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo26x.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo26x.trt11.sm120.zip)

**YOLO26 e2e**

- [yolo26n-e2e.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLO26_e2e/yolo26n-e2e.cfg) - 640x640 - **40.08% AP** (official 40.06%) - TensorRT FP16 40.06% / INT8 38.87% - 7.66 ms darknet / 2.89 ms TensorRT - 9.6 MB: [yolo26n-e2e.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo26n-e2e.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo26n-e2e.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo26n-e2e.trt11.sm120.zip)
- [yolo26s-e2e.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLO26_e2e/yolo26s-e2e.cfg) - 640x640 - **47.78% AP** (official 47.79%) - TensorRT FP16 47.78% / INT8 47.62% - 7.62 ms darknet / 3.08 ms TensorRT - 38.0 MB: [yolo26s-e2e.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo26s-e2e.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo26s-e2e.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo26s-e2e.trt11.sm120.zip)
- [yolo26m-e2e.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLO26_e2e/yolo26m-e2e.cfg) - 640x640 - **52.51% AP** (official 52.50%) - TensorRT FP16 52.52% / INT8 52.28% - 10.82 ms darknet / 3.12 ms TensorRT - 81.6 MB: [yolo26m-e2e.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo26m-e2e.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo26m-e2e.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo26m-e2e.trt11.sm120.zip)
- [yolo26l-e2e.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLO26_e2e/yolo26l-e2e.cfg) - 640x640 - **54.34% AP** (official 54.35%) - TensorRT FP16 54.34% / INT8 54.13% - 13.06 ms darknet / 4.37 ms TensorRT - 99.2 MB: [yolo26l-e2e.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo26l-e2e.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo26l-e2e.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo26l-e2e.trt11.sm120.zip)
- [yolo26x-e2e.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLO26_e2e/yolo26x-e2e.cfg) - 640x640 - **56.89% AP** (official 56.89%) - TensorRT FP16 56.87% / INT8 56.72% - 10.14 ms darknet / 4.02 ms TensorRT - 222.9 MB: [yolo26x-e2e.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo26x-e2e.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo26x-e2e.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolo26x-e2e.trt11.sm120.zip)

**YOLOv10 (ultralytics)**

- [yolov10nu.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv10_ultralytics/yolov10nu.cfg) - 640x640 - **39.47% AP** (official 39.47%) - TensorRT FP16 39.47% / INT8 38.87% - 5.71 ms darknet / 2.26 ms TensorRT - 9.2 MB: [yolov10nu.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10nu.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10nu.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10nu.trt11.sm120.zip)
- [yolov10su.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv10_ultralytics/yolov10su.cfg) - 640x640 - **46.77% AP** (official 46.78%) - TensorRT FP16 46.77% / INT8 46.31% - 8.26 ms darknet / 3.53 ms TensorRT - 29.0 MB: [yolov10su.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10su.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10su.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10su.trt11.sm120.zip)
- [yolov10mu.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv10_ultralytics/yolov10mu.cfg) - 640x640 - **51.43% AP** (official 51.42%) - TensorRT FP16 51.44% / INT8 50.82% - 8.92 ms darknet / 2.64 ms TensorRT - 61.4 MB: [yolov10mu.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10mu.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10mu.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10mu.trt11.sm120.zip)
- [yolov10bu.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv10_ultralytics/yolov10bu.cfg) - 640x640 - **52.74% AP** (official 52.74%) - TensorRT FP16 52.75% / INT8 52.34% - 8.35 ms darknet / 3.86 ms TensorRT - 76.3 MB: [yolov10bu.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10bu.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10bu.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10bu.trt11.sm120.zip)
- [yolov10lu.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv10_ultralytics/yolov10lu.cfg) - 640x640 - **53.42% AP** (official 53.41%) - TensorRT FP16 53.42% / INT8 52.98% - 8.86 ms darknet / 3.54 ms TensorRT - 97.5 MB: [yolov10lu.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10lu.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10lu.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10lu.trt11.sm120.zip)
- [yolov10xu.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv10_ultralytics/yolov10xu.cfg) - 640x640 - **54.49% AP** (official 54.49%) - TensorRT FP16 54.49% / INT8 54.24% - 10.79 ms darknet / 3.54 ms TensorRT - 117.9 MB: [yolov10xu.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10xu.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10xu.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10xu.trt11.sm120.zip)

**YOLOv10 e2e (ultralytics)**

- [yolov10nu-e2e.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv10_e2e_ultralytics/yolov10nu-e2e.cfg) - 640x640 - **38.49% AP** (official 38.50%) - TensorRT FP16 38.50% / INT8 36.39% - 7.91 ms darknet / 3.74 ms TensorRT - 9.2 MB: [yolov10nu-e2e.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10nu-e2e.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10nu-e2e.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10nu-e2e.trt11.sm120.zip)
- [yolov10su-e2e.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv10_e2e_ultralytics/yolov10su-e2e.cfg) - 640x640 - **46.18% AP** (official 46.19%) - TensorRT FP16 46.19% / INT8 44.21% - 8.35 ms darknet / 2.41 ms TensorRT - 29.0 MB: [yolov10su-e2e.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10su-e2e.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10su-e2e.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10su-e2e.trt11.sm120.zip)
- [yolov10mu-e2e.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv10_e2e_ultralytics/yolov10mu-e2e.cfg) - 640x640 - **51.05% AP** (official 51.03%) - TensorRT FP16 51.03% / INT8 50.86% - 7.78 ms darknet / 3.48 ms TensorRT - 61.4 MB: [yolov10mu-e2e.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10mu-e2e.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10mu-e2e.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10mu-e2e.trt11.sm120.zip)
- [yolov10bu-e2e.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv10_e2e_ultralytics/yolov10bu-e2e.cfg) - 640x640 - **52.40% AP** (official 52.39%) - TensorRT FP16 52.41% / INT8 52.26% - 9.98 ms darknet / 3.07 ms TensorRT - 76.3 MB: [yolov10bu-e2e.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10bu-e2e.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10bu-e2e.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10bu-e2e.trt11.sm120.zip)
- [yolov10lu-e2e.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv10_e2e_ultralytics/yolov10lu-e2e.cfg) - 640x640 - **53.03% AP** (official 53.03%) - TensorRT FP16 53.03% / INT8 52.88% - 9.15 ms darknet / 3.46 ms TensorRT - 97.5 MB: [yolov10lu-e2e.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10lu-e2e.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10lu-e2e.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10lu-e2e.trt11.sm120.zip)
- [yolov10xu-e2e.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv10_e2e_ultralytics/yolov10xu-e2e.cfg) - 640x640 - **54.35% AP** (official 54.35%) - TensorRT FP16 54.34% / INT8 54.27% - 9.70 ms darknet / 5.03 ms TensorRT - 117.9 MB: [yolov10xu-e2e.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10xu-e2e.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10xu-e2e.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10xu-e2e.trt11.sm120.zip)

**YOLOv5 v7.0**

- [yolov5n.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv5_v7_0/yolov5n.cfg) - 640x640 - **28.02% AP** (official 28.04%) - TensorRT FP16 28.00% / INT8 27.55% - 2.18 ms darknet / 2.28 ms TensorRT - 7.5 MB: [yolov5n.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5n.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5n.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5n.trt11.sm120.zip)
- [yolov5s.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv5_v7_0/yolov5s.cfg) - 640x640 - **37.44% AP** (official 37.44%) - TensorRT FP16 37.44% / INT8 36.87% - 2.22 ms darknet / 2.58 ms TensorRT - 28.9 MB: [yolov5s.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5s.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5s.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5s.trt11.sm120.zip)
- [yolov5m.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv5_v7_0/yolov5m.cfg) - 640x640 - **45.36% AP** (official 45.32%) - TensorRT FP16 45.36% / INT8 44.91% - 3.23 ms darknet / 2.48 ms TensorRT - 84.7 MB: [yolov5m.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5m.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5m.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5m.trt11.sm120.zip)
- [yolov5l.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv5_v7_0/yolov5l.cfg) - 640x640 - **49.00% AP** (official 48.99%) - TensorRT FP16 48.99% / INT8 48.32% - 3.75 ms darknet / 3.02 ms TensorRT - 186.1 MB: [yolov5l.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5l.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5l.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5l.trt11.sm120.zip)
- [yolov5x.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv5_v7_0/yolov5x.cfg) - 640x640 - **50.69% AP** (official 50.65%) - TensorRT FP16 50.67% / INT8 50.68% - 4.80 ms darknet / 3.53 ms TensorRT - 346.8 MB: [yolov5x.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5x.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5x.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5x.trt11.sm120.zip)

**YOLOv5 v7.0 P6**

- [yolov5n6.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv5_v7_0_P6/yolov5n6.cfg) - 1280x1280 - **36.03% AP** (official 36.04%) - TensorRT FP16 36.06% / INT8 35.24% - 5.06 ms darknet / 6.06 ms TensorRT - 13.0 MB: [yolov5n6.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5n6.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5n6.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5n6.trt11.sm120.zip)
- [yolov5s6.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv5_v7_0_P6/yolov5s6.cfg) - 1280x1280 - **44.87% AP** (official 44.85%) - TensorRT FP16 44.88% / INT8 44.27% - 5.32 ms darknet / 5.98 ms TensorRT - 50.5 MB: [yolov5s6.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5s6.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5s6.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5s6.trt11.sm120.zip)
- [yolov5m6.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv5_v7_0_P6/yolov5m6.cfg) - 1280x1280 - **51.29% AP** (official 51.26%) - TensorRT FP16 51.29% / INT8 50.88% - 7.81 ms darknet / 9.58 ms TensorRT - 142.8 MB: [yolov5m6.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5m6.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5m6.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5m6.trt11.sm120.zip)
- [yolov5l6.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv5_v7_0_P6/yolov5l6.cfg) - 1280x1280 - **53.71% AP** (official 53.69%) - TensorRT FP16 53.72% / INT8 53.05% - 9.20 ms darknet / 11.87 ms TensorRT - 306.9 MB: [yolov5l6.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5l6.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5l6.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5l6.trt11.sm120.zip)
- [yolov5x6.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv5_v7_0_P6/yolov5x6.cfg) - 1280x1280 - **55.04% AP** (official 55.04%) - TensorRT FP16 55.04% / INT8 54.60% - 12.86 ms darknet / 11.64 ms TensorRT - 562.9 MB: [yolov5x6.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5x6.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5x6.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov5x6.trt11.sm120.zip)

**YOLOv3 (ultralytics/yolov3)**

- [yolov3-pt.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv3_ultralytics_yolov3/yolov3-pt.cfg) - 640x640 - **46.74% AP** (official 46.68%) - TensorRT FP16 46.74% / INT8 46.66% - 3.60 ms darknet / 3.10 ms TensorRT - 247.7 MB: [yolov3-pt.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov3-pt.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov3-pt.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov3-pt.trt11.sm120.zip)
- [yolov3-spp-pt.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv3_ultralytics_yolov3/yolov3-spp-pt.cfg) - 640x640 - **47.74% AP** (official 47.68%) - TensorRT FP16 47.76% / INT8 47.65% - 4.38 ms darknet / 3.04 ms TensorRT - 251.9 MB: [yolov3-spp-pt.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov3-spp-pt.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov3-spp-pt.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov3-spp-pt.trt11.sm120.zip)
- [yolov3-tiny-pt.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv3_ultralytics_yolov3/yolov3-tiny-pt.cfg) - 640x640 - **18.90% AP** (official 18.88%) - TensorRT FP16 18.91% / INT8 18.57% - 2.30 ms darknet / 1.81 ms TensorRT - 35.4 MB: [yolov3-tiny-pt.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov3-tiny-pt.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov3-tiny-pt.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov3-tiny-pt.trt11.sm120.zip)

**YOLOv9 (official)**

- [yolov9-t.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv9_official/yolov9-t.cfg) - 640x640 - **38.25% AP** (official 38.25%) - TensorRT FP16 38.25% / INT8 37.57% - 10.11 ms darknet / 3.16 ms TensorRT - 8.0 MB: [yolov9-t.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov9-t.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov9-t.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov9-t.trt11.sm120.zip)
- [yolov9-s.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv9_official/yolov9-s.cfg) - 640x640 - **46.85% AP** (official 46.85%) - TensorRT FP16 46.85% / INT8 46.65% - 10.84 ms darknet / 2.93 ms TensorRT - 28.4 MB: [yolov9-s.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov9-s.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov9-s.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov9-s.trt11.sm120.zip)
- [yolov9-m.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv9_official/yolov9-m.cfg) - 640x640 - **51.43% AP** (official 51.43%) - TensorRT FP16 51.41% / INT8 51.18% - 8.74 ms darknet / 3.06 ms TensorRT - 79.9 MB: [yolov9-m.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov9-m.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov9-m.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov9-m.trt11.sm120.zip)
- [yolov9-c.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv9_official/yolov9-c.cfg) - 640x640 - **52.98% AP** (official 52.99%) - TensorRT FP16 52.99% / INT8 52.80% - 9.20 ms darknet / 3.28 ms TensorRT - 101.2 MB: [yolov9-c.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov9-c.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov9-c.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov9-c.trt11.sm120.zip)
- [yolov9-e.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv9_official/yolov9-e.cfg) - 640x640 - **55.59% AP** (official 55.59%) - TensorRT FP16 55.59% / INT8 55.39% - 16.00 ms darknet / 5.06 ms TensorRT - 229.4 MB: [yolov9-e.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov9-e.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov9-e.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov9-e.trt11.sm120.zip)

**GELAN (official)**

- [gelan-s.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/GELAN_official/gelan-s.cfg) - 640x640 - **46.66% AP** (official 46.66%) - TensorRT FP16 46.64% / INT8 46.39% - 10.89 ms darknet / 3.28 ms TensorRT - 28.4 MB: [gelan-s.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/gelan-s.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/gelan-s.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/gelan-s.trt11.sm120.zip)
- [gelan-m.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/GELAN_official/gelan-m.cfg) - 640x640 - **51.08% AP** (official 51.07%) - TensorRT FP16 51.08% / INT8 50.99% - 10.41 ms darknet / 2.98 ms TensorRT - 79.9 MB: [gelan-m.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/gelan-m.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/gelan-m.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/gelan-m.trt11.sm120.zip)
- [gelan-c.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/GELAN_official/gelan-c.cfg) - 640x640 - **52.55% AP** (official 52.55%) - TensorRT FP16 52.55% / INT8 52.19% - 9.02 ms darknet / 3.48 ms TensorRT - 101.2 MB: [gelan-c.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/gelan-c.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/gelan-c.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/gelan-c.trt11.sm120.zip)
- [gelan-e.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/GELAN_official/gelan-e.cfg) - 640x640 - **55.00% AP** (official 55.00%) - TensorRT FP16 55.00% / INT8 54.75% - 14.16 ms darknet / 4.68 ms TensorRT - 229.4 MB: [gelan-e.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/gelan-e.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/gelan-e.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/gelan-e.trt11.sm120.zip)

**ScaledYOLOv4 (yolov4-large)**

- [yolov4-p5-pt.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/ScaledYOLOv4_yolov4_large/yolov4-p5-pt.cfg) - 896x896 - **51.23% AP** (official 51.24%) - TensorRT FP16 51.26% / INT8 50.81% - 7.71 ms darknet / 7.82 ms TensorRT - 283.2 MB: [yolov4-p5-pt.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov4-p5-pt.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov4-p5-pt.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov4-p5-pt.trt11.sm120.zip)
- [yolov4-p5_-pt.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/ScaledYOLOv4_yolov4_large/yolov4-p5_-pt.cfg) - 896x896 - **51.70% AP** (official 51.66%) - TensorRT FP16 51.68% / INT8 51.26% - 8.92 ms darknet / 6.73 ms TensorRT - 283.2 MB: [yolov4-p5_-pt.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov4-p5_-pt.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov4-p5_-pt.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov4-p5_-pt.trt11.sm120.zip)
- [yolov4-p6-pt.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/ScaledYOLOv4_yolov4_large/yolov4-p6-pt.cfg) - 1280x1280 - **53.87% AP** (official 53.86%) - TensorRT FP16 53.88% / INT8 53.53% - 15.07 ms darknet / 10.59 ms TensorRT - 510.1 MB: [yolov4-p6-pt.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov4-p6-pt.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov4-p6-pt.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov4-p6-pt.trt11.sm120.zip)
- [yolov4-p6_-pt.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/ScaledYOLOv4_yolov4_large/yolov4-p6_-pt.cfg) - 1280x1280 - **54.41% AP** (official 54.40%) - TensorRT FP16 54.42% / INT8 54.03% - 17.14 ms darknet / 11.58 ms TensorRT - 510.1 MB: [yolov4-p6_-pt.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov4-p6_-pt.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov4-p6_-pt.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov4-p6_-pt.trt11.sm120.zip)
- [yolov4-p7-pt.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/ScaledYOLOv4_yolov4_large/yolov4-p7-pt.cfg) - 1536x1536 - **55.08% AP** (official 55.05%) - 32.74 ms darknet - 1149.9 MB: [yolov4-p7-pt.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov4-p7-pt.weights) (no TensorRT: P7)

**YOLOv3 / YOLOv4 (darknet)**

- [yolov3-tiny.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv3_YOLOv4_darknet/yolov3-tiny.cfg) - cfg - **17.12% AP** (official 17.12%) - TensorRT FP16 17.12% / INT8 17.06% - 1.31 ms darknet / 1.57 ms TensorRT - 35.4 MB: [yolov3-tiny.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov3-tiny.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov3-tiny.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov3-tiny.trt11.sm120.zip)
- [yolov3.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv3_YOLOv4_darknet/yolov3.cfg) - cfg - **38.42% AP** (official 38.42%) - TensorRT FP16 38.43% / INT8 38.71% - 2.82 ms darknet / 2.35 ms TensorRT - 248.0 MB: [yolov3.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov3.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov3.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov3.trt11.sm120.zip)
- [yolov3-spp.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv3_YOLOv4_darknet/yolov3-spp.cfg) - cfg - **43.23% AP** (official 43.23%) - TensorRT FP16 43.22% / INT8 43.07% - 3.74 ms darknet / 2.72 ms TensorRT - 252.2 MB: [yolov3-spp.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov3-spp.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov3-spp.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov3-spp.trt11.sm120.zip)
- [yolov4-tiny.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv3_YOLOv4_darknet/yolov4-tiny.cfg) - cfg - **22.12% AP** (official 22.12%) - TensorRT FP16 22.11% / INT8 21.64% - 1.39 ms darknet / 2.07 ms TensorRT - 24.3 MB: [yolov4-tiny.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov4-tiny.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov4-tiny.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov4-tiny.trt11.sm120.zip)
- [yolov4.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv3_YOLOv4_darknet/yolov4.cfg) - cfg - **51.30% AP** (official 51.30%) - TensorRT FP16 51.30% / INT8 51.17% - 5.26 ms darknet / 5.03 ms TensorRT - 257.7 MB: [yolov4.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov4.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov4.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov4.trt11.sm120.zip)
- [yolov4-csp.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv3_YOLOv4_darknet/yolov4-csp.cfg) - cfg - **47.08% AP** (official 47.08%) - TensorRT FP16 47.13% / INT8 46.98% - 4.27 ms darknet / 3.90 ms TensorRT - 211.9 MB: [yolov4-csp.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov4-csp.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov4-csp.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov4-csp.trt11.sm120.zip)
- [yolov4-csp-swish.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv3_YOLOv4_darknet/yolov4-csp-swish.cfg) - cfg - **49.52% AP** (official 49.52%) - TensorRT FP16 49.55% / INT8 49.21% - 5.07 ms darknet / 5.18 ms TensorRT - 211.9 MB: [yolov4-csp-swish.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov4-csp-swish.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov4-csp-swish.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov4-csp-swish.trt11.sm120.zip)
- [yolov4-csp-s-mish.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv3_YOLOv4_darknet/yolov4-csp-s-mish.cfg) - cfg - **40.58% AP** (official 40.58%) - TensorRT FP16 40.58% / INT8 40.18% - 3.51 ms darknet / 3.69 ms TensorRT - 33.2 MB: [yolov4-csp-s-mish.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov4-csp-s-mish.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov4-csp-s-mish.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov4-csp-s-mish.trt11.sm120.zip)
- [yolov4-csp-x-swish.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv3_YOLOv4_darknet/yolov4-csp-x-swish.cfg) - cfg - **51.12% AP** (official 51.12%) - TensorRT FP16 51.11% / INT8 51.12% - 6.49 ms darknet / 5.45 ms TensorRT - 399.4 MB: [yolov4-csp-x-swish.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov4-csp-x-swish.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov4-csp-x-swish.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov4-csp-x-swish.trt11.sm120.zip)
- [yolov4x-mish.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv3_YOLOv4_darknet/yolov4x-mish.cfg) - cfg - **50.30% AP** (official 50.29%) - TensorRT FP16 50.29% / INT8 49.95% - 6.51 ms darknet / 5.76 ms TensorRT - 399.4 MB: [yolov4x-mish.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov4x-mish.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov4x-mish.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov4x-mish.trt11.sm120.zip)
- [yolov4-p5.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv3_YOLOv4_darknet/yolov4-p5.cfg) - cfg - **51.40% AP** (official 51.40%) - TensorRT FP16 51.40% / INT8 51.03% - 10.48 ms darknet / 8.86 ms TensorRT - 283.7 MB: [yolov4-p5.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov4-p5.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov4-p5.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov4-p5.trt11.sm120.zip)
- [yolov4-p6.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv3_YOLOv4_darknet/yolov4-p6.cfg) - cfg - **53.81% AP** (official 53.82%) - TensorRT FP16 53.82% / INT8 53.64% - 21.03 ms darknet / 16.81 ms TensorRT - 510.9 MB: [yolov4-p6.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov4-p6.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov4-p6.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov4-p6.trt11.sm120.zip)

**YOLOv6 (meituan 0.4.0)**

- [yolov6n.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv6_meituan_0_4_0/yolov6n.cfg) - 640x640 - **37.51% AP** (official 37.51%) - TensorRT FP16 37.52% / INT8 36.75% - 6.47 ms darknet / 3.51 ms TensorRT - 18.6 MB: [yolov6n.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov6n.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov6n.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov6n.trt11.sm120.zip)
- [yolov6s.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv6_meituan_0_4_0/yolov6s.cfg) - 640x640 - **44.98% AP** (official 44.98%) - TensorRT FP16 44.99% / INT8 42.06% - 8.18 ms darknet / 2.22 ms TensorRT - 74.2 MB: [yolov6s.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov6s.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov6s.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov6s.trt11.sm120.zip)
- [yolov6m.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv6_meituan_0_4_0/yolov6m.cfg) - 640x640 - **49.99% AP** (official 49.99%) - TensorRT FP16 49.99% / INT8 49.54% - 8.82 ms darknet / 4.45 ms TensorRT - 139.5 MB: [yolov6m.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov6m.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov6m.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov6m.trt11.sm120.zip)
- [yolov6l.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv6_meituan_0_4_0/yolov6l.cfg) - 640x640 - **52.80% AP** (official 52.80%) - TensorRT FP16 52.79% / INT8 52.63% - 10.55 ms darknet / 5.15 ms TensorRT - 238.5 MB: [yolov6l.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov6l.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov6l.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov6l.trt11.sm120.zip)
- [yolov6n6.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv6_meituan_0_4_0/yolov6n6.cfg) - 1280x1280 - **44.90% AP** (official 44.90%) - TensorRT FP16 44.88% / INT8 41.82% - 9.32 ms darknet / 7.07 ms TensorRT - 41.5 MB: [yolov6n6.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov6n6.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov6n6.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov6n6.trt11.sm120.zip)
- [yolov6s6.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv6_meituan_0_4_0/yolov6s6.cfg) - 1280x1280 - **50.28% AP** (official 50.27%) - TensorRT FP16 50.26% / INT8 47.50% - 12.83 ms darknet / 7.16 ms TensorRT - 165.6 MB: [yolov6s6.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov6s6.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov6s6.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov6s6.trt11.sm120.zip)
- [yolov6m6.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv6_meituan_0_4_0/yolov6m6.cfg) - 1280x1280 - **55.15% AP** (official 55.15%) - TensorRT FP16 55.15% / INT8 54.94% - 13.01 ms darknet / 9.64 ms TensorRT - 318.6 MB: [yolov6m6.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov6m6.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov6m6.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov6m6.trt11.sm120.zip)
- [yolov6l6.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv6_meituan_0_4_0/yolov6l6.cfg) - 1280x1280 - **57.15% AP** (official 57.15%) - TensorRT FP16 57.14% / INT8 56.95% - 21.18 ms darknet / 12.11 ms TensorRT - 561.6 MB: [yolov6l6.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov6l6.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov6l6.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov6l6.trt11.sm120.zip)
- [yolov6s_mbla.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv6_meituan_0_4_0/yolov6s_mbla.cfg) - 640x640 - **47.00% AP** (official 47.00%) - TensorRT FP16 47.01% / INT8 46.68% - 12.04 ms darknet / 3.51 ms TensorRT - 46.5 MB: [yolov6s_mbla.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov6s_mbla.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov6s_mbla.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov6s_mbla.trt11.sm120.zip)
- [yolov6m_mbla.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv6_meituan_0_4_0/yolov6m_mbla.cfg) - 640x640 - **50.32% AP** (official 50.32%) - TensorRT FP16 50.34% / INT8 50.21% - 10.99 ms darknet / 4.72 ms TensorRT - 104.3 MB: [yolov6m_mbla.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov6m_mbla.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov6m_mbla.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov6m_mbla.trt11.sm120.zip)
- [yolov6l_mbla.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv6_meituan_0_4_0/yolov6l_mbla.cfg) - 640x640 - **51.99% AP** (official 51.98%) - TensorRT FP16 51.98% / INT8 51.75% - 11.62 ms darknet / 3.51 ms TensorRT - 185.1 MB: [yolov6l_mbla.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov6l_mbla.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov6l_mbla.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov6l_mbla.trt11.sm120.zip)
- [yolov6x_mbla.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv6_meituan_0_4_0/yolov6x_mbla.cfg) - 640x640 - **53.48% AP** (official 53.48%) - TensorRT FP16 53.47% / INT8 53.32% - 13.56 ms darknet / 5.81 ms TensorRT - 315.4 MB: [yolov6x_mbla.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov6x_mbla.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov6x_mbla.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov6x_mbla.trt11.sm120.zip)

**YOLOv10 (THU-MIG)**

- [yolov10n.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv10_THU_MIG/yolov10n.cfg) - 640x640 - **38.51% AP** (official 38.52%) - TensorRT FP16 38.52% / INT8 36.31% - 11.89 ms darknet / 4.71 ms TensorRT - 9.2 MB: [yolov10n.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10n.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10n.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10n.trt11.sm120.zip)
- [yolov10s.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv10_THU_MIG/yolov10s.cfg) - 640x640 - **46.22% AP** (official 46.24%) - TensorRT FP16 46.22% / INT8 44.26% - 11.09 ms darknet / 4.89 ms TensorRT - 29.0 MB: [yolov10s.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10s.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10s.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10s.trt11.sm120.zip)
- [yolov10m.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv10_THU_MIG/yolov10m.cfg) - 640x640 - **51.10% AP** (official 51.08%) - TensorRT FP16 51.09% / INT8 50.91% - 13.88 ms darknet / 5.10 ms TensorRT - 61.4 MB: [yolov10m.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10m.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10m.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10m.trt11.sm120.zip)
- [yolov10b.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv10_THU_MIG/yolov10b.cfg) - 640x640 - **52.45% AP** (official 52.45%) - TensorRT FP16 52.45% / INT8 52.31% - 13.64 ms darknet / 5.30 ms TensorRT - 76.3 MB: [yolov10b.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10b.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10b.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10b.trt11.sm120.zip)
- [yolov10l.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv10_THU_MIG/yolov10l.cfg) - 640x640 - **53.09% AP** (official 53.10%) - TensorRT FP16 53.10% / INT8 52.94% - 15.05 ms darknet / 5.89 ms TensorRT - 97.5 MB: [yolov10l.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10l.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10l.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10l.trt11.sm120.zip)
- [yolov10x.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv10_THU_MIG/yolov10x.cfg) - 640x640 - **54.42% AP** (official 54.43%) - TensorRT FP16 54.41% / INT8 54.33% - 14.92 ms darknet / 6.12 ms TensorRT - 117.9 MB: [yolov10x.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10x.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10x.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov10x.trt11.sm120.zip)

**YOLOv12 turbo (sunsmarterjie)**

- [yolov12n-turbo.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv12_turbo_sunsmarterjie/yolov12n-turbo.cfg) - 640x640 - **40.36% AP** (official 40.36%) - TensorRT FP16 40.36% / INT8 40.09% - 13.32 ms darknet / 4.65 ms TensorRT - 10.2 MB: [yolov12n-turbo.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov12n-turbo.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov12n-turbo.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov12n-turbo.trt11.sm120.zip)
- [yolov12s-turbo.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv12_turbo_sunsmarterjie/yolov12s-turbo.cfg) - 640x640 - **47.60% AP** (official 47.60%) - TensorRT FP16 47.60% / INT8 47.56% - 8.65 ms darknet / 3.71 ms TensorRT - 36.4 MB: [yolov12s-turbo.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov12s-turbo.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov12s-turbo.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov12s-turbo.trt11.sm120.zip)
- [yolov12m-turbo.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv12_turbo_sunsmarterjie/yolov12m-turbo.cfg) - 640x640 - **52.50% AP** (official 52.49%) - TensorRT FP16 52.50% / INT8 51.90% - 9.04 ms darknet / 4.48 ms TensorRT - 78.6 MB: [yolov12m-turbo.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov12m-turbo.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov12m-turbo.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov12m-turbo.trt11.sm120.zip)
- [yolov12l-turbo.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv12_turbo_sunsmarterjie/yolov12l-turbo.cfg) - 640x640 - **53.84% AP** (official 53.84%) - TensorRT FP16 53.86% / INT8 53.36% - 14.77 ms darknet / 6.09 ms TensorRT - 105.8 MB: [yolov12l-turbo.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov12l-turbo.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov12l-turbo.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov12l-turbo.trt11.sm120.zip)
- [yolov12x-turbo.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv12_turbo_sunsmarterjie/yolov12x-turbo.cfg) - 640x640 - **55.44% AP** (official 55.44%) - TensorRT FP16 55.43% / INT8 55.40% - 11.74 ms darknet / 6.04 ms TensorRT - 237.4 MB: [yolov12x-turbo.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov12x-turbo.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov12x-turbo.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov12x-turbo.trt11.sm120.zip)

**YOLOv12 v1.0 (sunsmarterjie)**

- [yolov12n-v1.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv12_v1_0_sunsmarterjie/yolov12n-v1.cfg) - 640x640 - **40.56% AP** (official 40.56%) - TensorRT FP16 40.56% / INT8 40.44% - 8.57 ms darknet / 3.07 ms TensorRT - 10.4 MB: [yolov12n-v1.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov12n-v1.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov12n-v1.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov12n-v1.trt11.sm120.zip)
- [yolov12s-v1.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv12_v1_0_sunsmarterjie/yolov12s-v1.cfg) - 640x640 - **47.97% AP** (official 47.96%) - TensorRT FP16 47.97% / INT8 47.94% - 8.85 ms darknet / 3.35 ms TensorRT - 37.0 MB: [yolov12s-v1.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov12s-v1.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov12s-v1.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov12s-v1.trt11.sm120.zip)
- [yolov12m-v1.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv12_v1_0_sunsmarterjie/yolov12m-v1.cfg) - 640x640 - **52.49% AP** (official 52.50%) - TensorRT FP16 52.49% / INT8 52.16% - 11.04 ms darknet / 4.74 ms TensorRT - 80.7 MB: [yolov12m-v1.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov12m-v1.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov12m-v1.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov12m-v1.trt11.sm120.zip)
- [yolov12l-v1.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv12_v1_0_sunsmarterjie/yolov12l-v1.cfg) - 640x640 - **53.72% AP** (official 53.73%) - TensorRT FP16 53.71% / INT8 53.28% - 15.17 ms darknet / 5.73 ms TensorRT - 105.6 MB: [yolov12l-v1.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov12l-v1.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov12l-v1.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov12l-v1.trt11.sm120.zip)
- [yolov12x-v1.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv12_v1_0_sunsmarterjie/yolov12x-v1.cfg) - 640x640 - **55.17% AP** (official 55.17%) - TensorRT FP16 55.17% / INT8 55.12% - 12.04 ms darknet / 6.97 ms TensorRT - 236.5 MB: [yolov12x-v1.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov12x-v1.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov12x-v1.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov12x-v1.trt11.sm120.zip)

**YOLOv13 (iMoonLab)**

- [yolov13n.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv13_iMoonLab/yolov13n.cfg) - 640x640 - **41.61% AP** (official 41.60%) - TensorRT FP16 41.61% / INT8 41.25% - 12.37 ms darknet / 3.05 ms TensorRT - 9.9 MB: [yolov13n.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov13n.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov13n.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov13n.trt11.sm120.zip)
- [yolov13s.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv13_iMoonLab/yolov13s.cfg) - 640x640 - **48.02% AP** (official 48.02%) - TensorRT FP16 48.01% / INT8 47.93% - 9.79 ms darknet / 3.63 ms TensorRT - 36.1 MB: [yolov13s.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov13s.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov13s.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov13s.trt11.sm120.zip)
- [yolov13l.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv13_iMoonLab/yolov13l.cfg) - 640x640 - **53.38% AP** (official 53.38%) - TensorRT FP16 53.38% / INT8 53.35% - 13.29 ms darknet / 6.19 ms TensorRT - 110.3 MB: [yolov13l.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov13l.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov13l.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov13l.trt11.sm120.zip)
- [yolov13x.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv13_iMoonLab/yolov13x.cfg) - 640x640 - **54.82% AP** (official 54.82%) - TensorRT FP16 54.82% / INT8 54.81% - 13.94 ms darknet / 7.61 ms TensorRT - 255.9 MB: [yolov13x.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov13x.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov13x.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov13x.trt11.sm120.zip)

**YOLO-Master (Tencent)**

- [YOLO-Master-EsMoE-N.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLO_Master_Tencent/YOLO-Master-EsMoE-N.cfg) - 640x640 - **42.84% AP** (official 42.84%) - TensorRT FP16 42.85% / INT8 42.72% - 11.84 ms darknet / 3.30 ms TensorRT - 10.7 MB: [YOLO-Master-EsMoE-N.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/YOLO-Master-EsMoE-N.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/YOLO-Master-EsMoE-N.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/YOLO-Master-EsMoE-N.trt11.sm120.zip)
- [YOLO-Master-EsMoE-S.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLO_Master_Tencent/YOLO-Master-EsMoE-S.cfg) - 640x640 - **49.06% AP** (official 49.05%) - TensorRT FP16 49.06% / INT8 49.02% - 14.38 ms darknet / 3.60 ms TensorRT - 38.7 MB: [YOLO-Master-EsMoE-S.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/YOLO-Master-EsMoE-S.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/YOLO-Master-EsMoE-S.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/YOLO-Master-EsMoE-S.trt11.sm120.zip)
- [YOLO-Master-EsMoE-M.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLO_Master_Tencent/YOLO-Master-EsMoE-M.cfg) - 640x640 - **53.05% AP** (official 53.05%) - TensorRT FP16 53.05% / INT8 53.07% - 14.29 ms darknet / 4.73 ms TensorRT - 95.5 MB: [YOLO-Master-EsMoE-M.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/YOLO-Master-EsMoE-M.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/YOLO-Master-EsMoE-M.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/YOLO-Master-EsMoE-M.trt11.sm120.zip)
- [YOLO-Master-v0.1-N.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLO_Master_Tencent/YOLO-Master-v0.1-N.cfg) - 640x640 - **43.06% AP** (official 43.06%) - TensorRT FP16 43.05% / INT8 42.86% - 11.14 ms darknet / 4.01 ms TensorRT - 30.1 MB: [YOLO-Master-v0.1-N.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/YOLO-Master-v0.1-N.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/YOLO-Master-v0.1-N.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/YOLO-Master-v0.1-N.trt11.sm120.zip)
- [YOLO-Master-v0.1-S.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLO_Master_Tencent/YOLO-Master-v0.1-S.cfg) - 640x640 - **49.11% AP** (official 49.11%) - TensorRT FP16 49.12% / INT8 49.06% - 12.43 ms darknet / 4.77 ms TensorRT - 116.5 MB: [YOLO-Master-v0.1-S.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/YOLO-Master-v0.1-S.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/YOLO-Master-v0.1-S.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/YOLO-Master-v0.1-S.trt11.sm120.zip)
- [YOLO-Master-v0.1-M.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLO_Master_Tencent/YOLO-Master-v0.1-M.cfg) - 640x640 - **52.72% AP** (official 52.72%) - TensorRT FP16 52.73% / INT8 52.19% - 13.82 ms darknet / 4.50 ms TensorRT - 208.5 MB: [YOLO-Master-v0.1-M.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/YOLO-Master-v0.1-M.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/YOLO-Master-v0.1-M.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/YOLO-Master-v0.1-M.trt11.sm120.zip)
- [YOLO-Master-v0.1-L.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLO_Master_Tencent/YOLO-Master-v0.1-L.cfg) - 640x640 - **54.07% AP** (official 54.08%) - TensorRT FP16 54.07% / INT8 53.60% - 15.09 ms darknet / 6.46 ms TensorRT - 233.5 MB: [YOLO-Master-v0.1-L.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/YOLO-Master-v0.1-L.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/YOLO-Master-v0.1-L.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/YOLO-Master-v0.1-L.trt11.sm120.zip)

**RT-DETRv2 (lyuwenyu)**

- [rtdetrv2-s.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/RT_DETRv2_lyuwenyu/rtdetrv2-s.cfg) - 640x640 - **48.11% AP** (official 48.10%) - TensorRT FP16 48.09% / INT8 47.86% - 9.53 ms darknet / 2.92 ms TensorRT - 81.3 MB: [rtdetrv2-s.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-s.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-s.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-s.trt11.sm120.zip)
- [rtdetrv2-m34.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/RT_DETRv2_lyuwenyu/rtdetrv2-m34.cfg) - 640x640 - **49.91% AP** (official 49.92%) - TensorRT FP16 49.89% / INT8 49.78% - 10.72 ms darknet / 3.54 ms TensorRT - 126.8 MB: [rtdetrv2-m34.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-m34.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-m34.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-m34.trt11.sm120.zip)
- [rtdetrv2-m.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/RT_DETRv2_lyuwenyu/rtdetrv2-m.cfg) - 640x640 - **51.95% AP** (official 51.94%) - TensorRT FP16 51.97% / INT8 50.62% - 10.82 ms darknet / 5.17 ms TensorRT - 133.3 MB: [rtdetrv2-m.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-m.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-m.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-m.trt11.sm120.zip)
- [rtdetrv2-l.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/RT_DETRv2_lyuwenyu/rtdetrv2-l.cfg) - 640x640 - **53.41% AP** (official 53.41%) - TensorRT FP16 53.38% / INT8 52.09% - 11.80 ms darknet / 3.69 ms TensorRT - 171.2 MB: [rtdetrv2-l.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-l.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-l.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-l.trt11.sm120.zip)
- [rtdetrv2-x.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/RT_DETRv2_lyuwenyu/rtdetrv2-x.cfg) - 640x640 - **54.33% AP** (official 54.31%) - TensorRT FP16 54.30% / INT8 54.10% - 14.79 ms darknet / 6.20 ms TensorRT - 302.2 MB: [rtdetrv2-x.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-x.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-x.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-x.trt11.sm120.zip)
- [rtdetrv2-s-dsp.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/RT_DETRv2_lyuwenyu/rtdetrv2-s-dsp.cfg) - 640x640 - **47.38% AP** (official 47.36%) - TensorRT FP16 47.37% / INT8 47.15% - 10.64 ms darknet / 4.05 ms TensorRT - 81.3 MB: [rtdetrv2-s-dsp.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-s-dsp.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-s-dsp.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-s-dsp.trt11.sm120.zip)
- [rtdetrv2-m34-dsp.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/RT_DETRv2_lyuwenyu/rtdetrv2-m34-dsp.cfg) - 640x640 - **49.23% AP** (official 49.19%) - TensorRT FP16 49.20% / INT8 49.12% - 12.28 ms darknet / 3.67 ms TensorRT - 126.8 MB: [rtdetrv2-m34-dsp.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-m34-dsp.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-m34-dsp.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-m34-dsp.trt11.sm120.zip)
- [rtdetrv2-m-dsp.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/RT_DETRv2_lyuwenyu/rtdetrv2-m-dsp.cfg) - 640x640 - **51.37% AP** (official 51.39%) - TensorRT FP16 51.39% / INT8 50.03% - 10.35 ms darknet / 3.65 ms TensorRT - 133.3 MB: [rtdetrv2-m-dsp.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-m-dsp.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-m-dsp.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-m-dsp.trt11.sm120.zip)
- [rtdetrv2-l-dsp.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/RT_DETRv2_lyuwenyu/rtdetrv2-l-dsp.cfg) - 640x640 - **52.88% AP** (official 52.87%) - TensorRT FP16 52.87% / INT8 51.67% - 15.28 ms darknet / 3.94 ms TensorRT - 171.2 MB: [rtdetrv2-l-dsp.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-l-dsp.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-l-dsp.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-l-dsp.trt11.sm120.zip)
- [rtdetrv2-s-sp1.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/RT_DETRv2_lyuwenyu/rtdetrv2-s-sp1.cfg) - 640x640 - **47.35% AP** (official 47.33%) - TensorRT FP16 47.36% / INT8 47.15% - 9.40 ms darknet / 2.57 ms TensorRT - 80.6 MB: [rtdetrv2-s-sp1.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-s-sp1.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-s-sp1.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-s-sp1.trt11.sm120.zip)
- [rtdetrv2-s-sp2.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/RT_DETRv2_lyuwenyu/rtdetrv2-s-sp2.cfg) - 640x640 - **47.70% AP** (official 47.70%) - TensorRT FP16 47.70% / INT8 47.48% - 9.63 ms darknet / 2.69 ms TensorRT - 80.9 MB: [rtdetrv2-s-sp2.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-s-sp2.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-s-sp2.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-s-sp2.trt11.sm120.zip)
- [rtdetrv2-s-sp3.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/RT_DETRv2_lyuwenyu/rtdetrv2-s-sp3.cfg) - 640x640 - **47.78% AP** (official 47.77%) - TensorRT FP16 47.75% / INT8 47.52% - 9.46 ms darknet / 4.36 ms TensorRT - 81.1 MB: [rtdetrv2-s-sp3.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-s-sp3.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-s-sp3.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-s-sp3.trt11.sm120.zip)
- [rtdetrv2-hgl.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/RT_DETRv2_lyuwenyu/rtdetrv2-hgl.cfg) - 640x640 - **52.86% AP** (official 52.85%) - TensorRT FP16 52.85% / INT8 52.87% - 11.31 ms darknet / 3.76 ms TensorRT - 131.4 MB: [rtdetrv2-hgl.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-hgl.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-hgl.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-hgl.trt11.sm120.zip)
- [rtdetrv2-hgx.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/RT_DETRv2_lyuwenyu/rtdetrv2-hgx.cfg) - 640x640 - **54.70% AP** (official 54.70%) - TensorRT FP16 54.67% / INT8 54.72% - 14.33 ms darknet / 5.84 ms TensorRT - 265.5 MB: [rtdetrv2-hgx.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-hgx.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-hgx.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-hgx.trt11.sm120.zip)
- [rtdetrv2-hgh.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/RT_DETRv2_lyuwenyu/rtdetrv2-hgh.cfg) - 640x640 - **56.33% AP** (official 56.33%) - TensorRT FP16 56.31% / INT8 56.36% - 19.87 ms darknet / 5.75 ms TensorRT - 493.2 MB: [rtdetrv2-hgh.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-hgh.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-hgh.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-hgh.trt11.sm120.zip)
- [rtdetrv2-s-o365.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/RT_DETRv2_lyuwenyu/rtdetrv2-s-o365.cfg) - 640x640 - **49.02% AP** (official 49.02%) - TensorRT FP16 49.02% / INT8 48.92% - 9.67 ms darknet / 3.08 ms TensorRT - 81.3 MB: [rtdetrv2-s-o365.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-s-o365.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-s-o365.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-s-o365.trt11.sm120.zip)
- [rtdetrv2-l-o365.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/RT_DETRv2_lyuwenyu/rtdetrv2-l-o365.cfg) - 640x640 - **55.25% AP** (official 55.25%) - TensorRT FP16 55.20% / INT8 55.10% - 13.36 ms darknet / 4.37 ms TensorRT - 171.2 MB: [rtdetrv2-l-o365.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-l-o365.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-l-o365.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-l-o365.trt11.sm120.zip)
- [rtdetrv2-x-o365.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/RT_DETRv2_lyuwenyu/rtdetrv2-x-o365.cfg) - 640x640 - **56.23% AP** (official 56.24%) - TensorRT FP16 56.23% / INT8 55.99% - 14.20 ms darknet / 5.53 ms TensorRT - 302.2 MB: [rtdetrv2-x-o365.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-x-o365.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-x-o365.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv2-x-o365.trt11.sm120.zip)

**RT-DETR v1 (lyuwenyu, from Paddle)**

- [rtdetr-r18.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/RT_DETR_v1_lyuwenyu_from_Paddle/rtdetr-r18.cfg) - 640x640 - **46.41% AP** (official 46.40%) - TensorRT FP16 46.40% / INT8 46.29% - 10.26 ms darknet / 2.61 ms TensorRT - 81.3 MB: [rtdetr-r18.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetr-r18.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetr-r18.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetr-r18.trt11.sm120.zip)
- [rtdetr-r34.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/RT_DETR_v1_lyuwenyu_from_Paddle/rtdetr-r34.cfg) - 640x640 - **48.88% AP** (official 48.85%) - TensorRT FP16 48.86% / INT8 48.66% - 10.56 ms darknet / 4.77 ms TensorRT - 126.8 MB: [rtdetr-r34.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetr-r34.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetr-r34.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetr-r34.trt11.sm120.zip)
- [rtdetr-r50m.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/RT_DETR_v1_lyuwenyu_from_Paddle/rtdetr-r50m.cfg) - 640x640 - **51.36% AP** (official 51.33%) - TensorRT FP16 51.33% / INT8 50.94% - 10.61 ms darknet / 2.94 ms TensorRT - 133.3 MB: [rtdetr-r50m.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetr-r50m.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetr-r50m.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetr-r50m.trt11.sm120.zip)
- [rtdetr-r50.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/RT_DETR_v1_lyuwenyu_from_Paddle/rtdetr-r50.cfg) - 640x640 - **53.07% AP** (official 53.06%) - TensorRT FP16 53.03% / INT8 52.61% - 15.69 ms darknet / 4.07 ms TensorRT - 171.2 MB: [rtdetr-r50.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetr-r50.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetr-r50.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetr-r50.trt11.sm120.zip)
- [rtdetr-r101.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/RT_DETR_v1_lyuwenyu_from_Paddle/rtdetr-r101.cfg) - 640x640 - **54.33% AP** (official 54.31%) - TensorRT FP16 54.32% / INT8 54.09% - 13.91 ms darknet / 4.41 ms TensorRT - 302.2 MB: [rtdetr-r101.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetr-r101.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetr-r101.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetr-r101.trt11.sm120.zip)
- [rtdetr-r18-o365.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/RT_DETR_v1_lyuwenyu_from_Paddle/rtdetr-r18-o365.cfg) - 640x640 - **49.02% AP** (official 49.02%) - TensorRT FP16 49.01% / INT8 48.79% - 9.65 ms darknet / 3.71 ms TensorRT - 81.3 MB: [rtdetr-r18-o365.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetr-r18-o365.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetr-r18-o365.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetr-r18-o365.trt11.sm120.zip)
- [rtdetr-r50-o365.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/RT_DETR_v1_lyuwenyu_from_Paddle/rtdetr-r50-o365.cfg) - 640x640 - **55.25% AP** (official 55.25%) - TensorRT FP16 55.19% / INT8 55.11% - 11.21 ms darknet / 3.47 ms TensorRT - 171.2 MB: [rtdetr-r50-o365.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetr-r50-o365.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetr-r50-o365.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetr-r50-o365.trt11.sm120.zip)
- [rtdetr-r101-o365.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/RT_DETR_v1_lyuwenyu_from_Paddle/rtdetr-r101-o365.cfg) - 640x640 - **56.22% AP** (official 56.24%) - TensorRT FP16 56.23% / INT8 55.99% - 17.54 ms darknet / 5.85 ms TensorRT - 302.2 MB: [rtdetr-r101-o365.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetr-r101-o365.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetr-r101-o365.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetr-r101-o365.trt11.sm120.zip)

**D-FINE (Peterande)**

- [dfine-n.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/D_FINE_Peterande/dfine-n.cfg) - 640x640 - **42.80% AP** (official 42.79%) - TensorRT FP16 42.78% / INT8 42.75% - 10.45 ms darknet / 2.46 ms TensorRT - 15.5 MB: [dfine-n.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/dfine-n.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/dfine-n.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/dfine-n.trt11.sm120.zip)
- [dfine-s.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/D_FINE_Peterande/dfine-s.cfg) - 640x640 - **48.51% AP** (official 48.54%) - TensorRT FP16 48.48% / INT8 48.55% - 11.44 ms darknet / 5.01 ms TensorRT - 42.6 MB: [dfine-s.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/dfine-s.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/dfine-s.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/dfine-s.trt11.sm120.zip)
- [dfine-m.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/D_FINE_Peterande/dfine-m.cfg) - 640x640 - **52.27% AP** (official 52.28%) - TensorRT FP16 52.27% / INT8 52.26% - 15.11 ms darknet / 4.38 ms TensorRT - 79.2 MB: [dfine-m.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/dfine-m.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/dfine-m.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/dfine-m.trt11.sm120.zip)
- [dfine-l.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/D_FINE_Peterande/dfine-l.cfg) - 640x640 - **53.98% AP** (official 53.98%) - TensorRT FP16 53.94% / INT8 53.90% - 14.05 ms darknet / 6.15 ms TensorRT - 126.2 MB: [dfine-l.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/dfine-l.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/dfine-l.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/dfine-l.trt11.sm120.zip)
- [dfine-x.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/D_FINE_Peterande/dfine-x.cfg) - 640x640 - **55.74% AP** (official 55.76%) - TensorRT FP16 55.72% / INT8 55.80% - 15.79 ms darknet / 5.53 ms TensorRT - 250.0 MB: [dfine-x.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/dfine-x.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/dfine-x.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/dfine-x.trt11.sm120.zip)

**D-FINE Objects365 -> COCO (Peterande)**

- [dfine-s-o365.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/D_FINE_Objects365_COCO_Peterande/dfine-s-o365.cfg) - 640x640 - **50.71% AP** (official 50.70%) - TensorRT FP16 50.69% / INT8 50.64% - 10.73 ms darknet / 5.54 ms TensorRT - 42.6 MB: [dfine-s-o365.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/dfine-s-o365.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/dfine-s-o365.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/dfine-s-o365.trt11.sm120.zip)
- [dfine-m-o365.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/D_FINE_Objects365_COCO_Peterande/dfine-m-o365.cfg) - 640x640 - **55.09% AP** (official 55.09%) - TensorRT FP16 55.02% / INT8 55.05% - 13.43 ms darknet / 4.76 ms TensorRT - 79.2 MB: [dfine-m-o365.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/dfine-m-o365.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/dfine-m-o365.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/dfine-m-o365.trt11.sm120.zip)
- [dfine-l-o365.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/D_FINE_Objects365_COCO_Peterande/dfine-l-o365.cfg) - 640x640 - **57.24% AP** (official 57.26%) - TensorRT FP16 57.22% / INT8 57.17% - 17.26 ms darknet / 4.62 ms TensorRT - 126.2 MB: [dfine-l-o365.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/dfine-l-o365.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/dfine-l-o365.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/dfine-l-o365.trt11.sm120.zip)
- [dfine-x-o365.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/D_FINE_Objects365_COCO_Peterande/dfine-x-o365.cfg) - 640x640 - **59.32% AP** (official 59.31%) - TensorRT FP16 59.29% / INT8 59.23% - 15.23 ms darknet / 5.79 ms TensorRT - 250.0 MB: [dfine-x-o365.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/dfine-x-o365.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/dfine-x-o365.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/dfine-x-o365.trt11.sm120.zip)

**DEIM D-FINE (ShihuaHuang95)**

- [deim-dfine-n.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/DEIM_D_FINE_ShihuaHuang95/deim-dfine-n.cfg) - 640x640 - **43.05% AP** (official 43.04%) - TensorRT FP16 43.01% / INT8 42.10% - 10.71 ms darknet / 2.99 ms TensorRT - 15.5 MB: [deim-dfine-n.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deim-dfine-n.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deim-dfine-n.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deim-dfine-n.trt11.sm120.zip)
- [deim-dfine-s.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/DEIM_D_FINE_ShihuaHuang95/deim-dfine-s.cfg) - 640x640 - **48.96% AP** (official 48.95%) - TensorRT FP16 48.93% / INT8 48.88% - 11.75 ms darknet / 2.87 ms TensorRT - 42.6 MB: [deim-dfine-s.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deim-dfine-s.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deim-dfine-s.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deim-dfine-s.trt11.sm120.zip)
- [deim-dfine-m.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/DEIM_D_FINE_ShihuaHuang95/deim-dfine-m.cfg) - 640x640 - **52.69% AP** (official 52.69%) - TensorRT FP16 52.67% / INT8 52.63% - 12.86 ms darknet / 4.92 ms TensorRT - 79.2 MB: [deim-dfine-m.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deim-dfine-m.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deim-dfine-m.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deim-dfine-m.trt11.sm120.zip)
- [deim-dfine-l.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/DEIM_D_FINE_ShihuaHuang95/deim-dfine-l.cfg) - 640x640 - **54.73% AP** (official 54.74%) - TensorRT FP16 54.73% / INT8 54.70% - 13.71 ms darknet / 5.27 ms TensorRT - 126.2 MB: [deim-dfine-l.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deim-dfine-l.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deim-dfine-l.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deim-dfine-l.trt11.sm120.zip)
- [deim-dfine-x.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/DEIM_D_FINE_ShihuaHuang95/deim-dfine-x.cfg) - 640x640 - **56.48% AP** (official 56.47%) - TensorRT FP16 56.47% / INT8 56.45% - 14.68 ms darknet / 6.66 ms TensorRT - 250.0 MB: [deim-dfine-x.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deim-dfine-x.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deim-dfine-x.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deim-dfine-x.trt11.sm120.zip)
- [deim-dfine-x-o365.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/DEIM_D_FINE_ShihuaHuang95/deim-dfine-x-o365.cfg) - 640x640 - **59.54% AP** (official 59.55%) - TensorRT FP16 59.53% / INT8 59.54% - 16.90 ms darknet / 5.08 ms TensorRT - 250.0 MB: [deim-dfine-x-o365.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deim-dfine-x-o365.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deim-dfine-x-o365.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deim-dfine-x-o365.trt11.sm120.zip)

**DEIM RT-DETRv2 (ShihuaHuang95)**

- [deim-rtv2-s.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/DEIM_RT_DETRv2_ShihuaHuang95/deim-rtv2-s.cfg) - 640x640 - **49.05% AP** (official 49.05%) - TensorRT FP16 49.02% / INT8 48.87% - 8.84 ms darknet / 2.93 ms TensorRT - 81.3 MB: [deim-rtv2-s.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deim-rtv2-s.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deim-rtv2-s.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deim-rtv2-s.trt11.sm120.zip)
- [deim-rtv2-m34.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/DEIM_RT_DETRv2_ShihuaHuang95/deim-rtv2-m34.cfg) - 640x640 - **50.93% AP** (official 50.94%) - TensorRT FP16 50.89% / INT8 50.86% - 10.84 ms darknet / 3.15 ms TensorRT - 126.7 MB: [deim-rtv2-m34.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deim-rtv2-m34.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deim-rtv2-m34.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deim-rtv2-m34.trt11.sm120.zip)
- [deim-rtv2-m.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/DEIM_RT_DETRv2_ShihuaHuang95/deim-rtv2-m.cfg) - 640x640 - **53.20% AP** (official 53.19%) - TensorRT FP16 53.17% / INT8 53.03% - 10.61 ms darknet / 3.20 ms TensorRT - 133.3 MB: [deim-rtv2-m.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deim-rtv2-m.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deim-rtv2-m.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deim-rtv2-m.trt11.sm120.zip)
- [deim-rtv2-l.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/DEIM_RT_DETRv2_ShihuaHuang95/deim-rtv2-l.cfg) - 640x640 - **54.30% AP** (official 54.29%) - TensorRT FP16 54.30% / INT8 54.13% - 14.75 ms darknet / 4.23 ms TensorRT - 171.2 MB: [deim-rtv2-l.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deim-rtv2-l.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deim-rtv2-l.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deim-rtv2-l.trt11.sm120.zip)
- [deim-rtv2-x.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/DEIM_RT_DETRv2_ShihuaHuang95/deim-rtv2-x.cfg) - 640x640 - **55.48% AP** (official 55.48%) - TensorRT FP16 55.47% / INT8 55.35% - 19.66 ms darknet / 4.49 ms TensorRT - 302.2 MB: [deim-rtv2-x.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deim-rtv2-x.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deim-rtv2-x.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deim-rtv2-x.trt11.sm120.zip)

**RT-DETRv4 (RT-DETRs)**

- [rtdetrv4-s.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/RT_DETRv4_RT_DETRs/rtdetrv4-s.cfg) - 640x640 - **49.83% AP** (official 49.81%) - TensorRT FP16 49.83% / INT8 49.75% - 14.52 ms darknet / 2.91 ms TensorRT - 42.6 MB: [rtdetrv4-s.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv4-s.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv4-s.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv4-s.trt11.sm120.zip)
- [rtdetrv4-m.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/RT_DETRv4_RT_DETRs/rtdetrv4-m.cfg) - 640x640 - **53.65% AP** (official 53.65%) - TensorRT FP16 53.65% / INT8 53.62% - 12.53 ms darknet / 5.99 ms TensorRT - 79.2 MB: [rtdetrv4-m.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv4-m.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv4-m.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv4-m.trt11.sm120.zip)
- [rtdetrv4-l.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/RT_DETRv4_RT_DETRs/rtdetrv4-l.cfg) - 640x640 - **55.43% AP** (official 55.42%) - TensorRT FP16 55.39% / INT8 55.40% - 14.00 ms darknet / 4.23 ms TensorRT - 126.2 MB: [rtdetrv4-l.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv4-l.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv4-l.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv4-l.trt11.sm120.zip)
- [rtdetrv4-x.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/RT_DETRv4_RT_DETRs/rtdetrv4-x.cfg) - 640x640 - **57.00% AP** (official 57.00%) - TensorRT FP16 56.99% / INT8 56.99% - 15.13 ms darknet / 6.32 ms TensorRT - 250.0 MB: [rtdetrv4-x.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv4-x.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv4-x.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv4-x.trt11.sm120.zip)

**RT-DETR (ultralytics, HGNet)**

- [rtdetr-l.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/RT_DETR_ultralytics_HGNet/rtdetr-l.cfg) - 640x640 - **52.78% AP** (official 52.78%) - TensorRT FP16 52.77% / INT8 52.38% - 17.47 ms darknet / 4.47 ms TensorRT - 134.5 MB: [rtdetr-l.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetr-l.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetr-l.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetr-l.trt11.sm120.zip)
- [rtdetr-x.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/RT_DETR_ultralytics_HGNet/rtdetr-x.cfg) - 640x640 - **54.42% AP** (official 54.44%) - TensorRT FP16 54.43% / INT8 54.16% - 17.31 ms darknet / 5.39 ms TensorRT - 272.6 MB: [rtdetr-x.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetr-x.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetr-x.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetr-x.trt11.sm120.zip)

**RT-DETRv3 (PaddleDetection)**

- [rtdetrv3-r18.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/RT_DETRv3_PaddleDetection/rtdetrv3-r18.cfg) - 640x640 - **48.06% AP** (official 48.05%) - TensorRT FP16 48.04% / INT8 47.93% - 9.45 ms darknet / 2.62 ms TensorRT - 81.3 MB: [rtdetrv3-r18.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv3-r18.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv3-r18.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv3-r18.trt11.sm120.zip)
- [rtdetrv3-r34.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/RT_DETRv3_PaddleDetection/rtdetrv3-r34.cfg) - 640x640 - **49.86% AP** (official 49.86%) - TensorRT FP16 49.86% / INT8 49.89% - 13.18 ms darknet / 5.21 ms TensorRT - 126.8 MB: [rtdetrv3-r34.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv3-r34.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv3-r34.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv3-r34.trt11.sm120.zip)
- [rtdetrv3-r50.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/RT_DETRv3_PaddleDetection/rtdetrv3-r50.cfg) - 640x640 - **52.81% AP** (official 52.79%) - TensorRT FP16 52.78% / INT8 52.50% - 12.09 ms darknet / 4.37 ms TensorRT - 171.2 MB: [rtdetrv3-r50.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv3-r50.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv3-r50.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rtdetrv3-r50.trt11.sm120.zip)

**DEIMv2 HGNetv2 (Intellindust)**

- [deimv2-atto.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/DEIMv2_HGNetv2_Intellindust/deimv2-atto.cfg) - 320x320 - **23.75% AP** (official 23.73%) - TensorRT FP16 23.75% / INT8 22.90% - 8.31 ms darknet / 2.96 ms TensorRT - 2.1 MB: [deimv2-atto.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deimv2-atto.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deimv2-atto.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deimv2-atto.trt11.sm120.zip)
- [deimv2-femto.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/DEIMv2_HGNetv2_Intellindust/deimv2-femto.cfg) - 416x416 - **30.98% AP** (official 30.98%) - TensorRT FP16 30.99% / INT8 30.86% - 8.34 ms darknet / 2.81 ms TensorRT - 4.1 MB: [deimv2-femto.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deimv2-femto.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deimv2-femto.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deimv2-femto.trt11.sm120.zip)
- [deimv2-pico.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/DEIMv2_HGNetv2_Intellindust/deimv2-pico.cfg) - 640x640 - **38.48% AP** (official 38.47%) - TensorRT FP16 38.46% / INT8 36.77% - 8.90 ms darknet / 4.80 ms TensorRT - 6.4 MB: [deimv2-pico.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deimv2-pico.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deimv2-pico.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deimv2-pico.trt11.sm120.zip)
- [deimv2-n.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/DEIMv2_HGNetv2_Intellindust/deimv2-n.cfg) - 640x640 - **42.97% AP** (official 42.98%) - TensorRT FP16 42.96% / INT8 41.12% - 10.21 ms darknet / 2.95 ms TensorRT - 14.5 MB: [deimv2-n.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deimv2-n.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deimv2-n.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deimv2-n.trt11.sm120.zip)

**DEIMv2 DINOv3 (Intellindust)**

- [deimv2-s.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/DEIMv2_DINOv3_Intellindust/deimv2-s.cfg) - 640x640 - **48.87% AP** (official 48.85%) - TensorRT FP16 48.88% / INT8 48.64% - 16.51 ms darknet / 4.40 ms TensorRT - 47.7 MB: [deimv2-s.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deimv2-s.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deimv2-s.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deimv2-s.trt11.sm120.zip)
- [deimv2-m.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/DEIMv2_DINOv3_Intellindust/deimv2-m.cfg) - 640x640 - **51.39% AP** (official 51.38%) - TensorRT FP16 51.38% / INT8 51.27% - 15.50 ms darknet / 5.35 ms TensorRT - 85.8 MB: [deimv2-m.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deimv2-m.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deimv2-m.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deimv2-m.trt11.sm120.zip)
- [deimv2-l.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/DEIMv2_DINOv3_Intellindust/deimv2-l.cfg) - 640x640 - **54.65% AP** (official 54.63%) - TensorRT FP16 54.64% / INT8 54.52% - 16.29 ms darknet / 6.98 ms TensorRT - 153.2 MB: [deimv2-l.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deimv2-l.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deimv2-l.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deimv2-l.trt11.sm120.zip)
- [deimv2-x.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/DEIMv2_DINOv3_Intellindust/deimv2-x.cfg) - 640x640 - **56.71% AP** (official 56.70%) - TensorRT FP16 56.70% / INT8 56.52% - 19.48 ms darknet / 7.41 ms TensorRT - 225.6 MB: [deimv2-x.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deimv2-x.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deimv2-x.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/deimv2-x.trt11.sm120.zip)

**RF-DETR (Roboflow)**

- [rfdetr-nano.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/RF_DETR_Roboflow/rfdetr-nano.cfg) - 384x384 - **48.42% AP** (official 48.42%) - TensorRT FP16 48.37% / INT8 48.36% - 11.10 ms darknet / 3.14 ms TensorRT - 107.5 MB: [rfdetr-nano.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rfdetr-nano.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rfdetr-nano.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rfdetr-nano.trt11.sm120.zip)
- [rfdetr-small.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/RF_DETR_Roboflow/rfdetr-small.cfg) - 512x512 - **52.95% AP** (official 52.93%) - TensorRT FP16 52.97% / INT8 52.89% - 10.27 ms darknet / 3.24 ms TensorRT - 114.0 MB: [rfdetr-small.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rfdetr-small.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rfdetr-small.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rfdetr-small.trt11.sm120.zip)
- [rfdetr-medium.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/RF_DETR_Roboflow/rfdetr-medium.cfg) - 576x576 - **54.76% AP** (official 54.74%) - TensorRT FP16 54.73% / INT8 54.68% - 11.08 ms darknet / 5.59 ms TensorRT - 120.4 MB: [rfdetr-medium.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rfdetr-medium.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rfdetr-medium.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rfdetr-medium.trt11.sm120.zip)
- [rfdetr-large.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/RF_DETR_Roboflow/rfdetr-large.cfg) - 704x704 - **56.55% AP** (official 56.54%) - TensorRT FP16 56.56% / INT8 56.53% - 11.53 ms darknet / 5.97 ms TensorRT - 121.4 MB: [rfdetr-large.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rfdetr-large.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rfdetr-large.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rfdetr-large.trt11.sm120.zip)
- [rfdetr-base.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/RF_DETR_Roboflow/rfdetr-base.cfg) - 560x560 - **53.31% AP** (official 53.31%) - TensorRT FP16 53.30% / INT8 53.20% - 10.31 ms darknet / 3.95 ms TensorRT - 107.6 MB: [rfdetr-base.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rfdetr-base.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rfdetr-base.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/rfdetr-base.trt11.sm120.zip)

**EdgeCrafter ECDet**

- [ecdet-s.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/EdgeCrafter_ECDet/ecdet-s.cfg) - 640x640 - **50.03% AP** (official 50.04%) - TensorRT FP16 50.02% / INT8 49.82% - 13.15 ms darknet / 4.49 ms TensorRT - 48.1 MB: [ecdet-s.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/ecdet-s.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/ecdet-s.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/ecdet-s.trt11.sm120.zip)
- [ecdet-m.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/EdgeCrafter_ECDet/ecdet-m.cfg) - 640x640 - **52.67% AP** (official 52.66%) - TensorRT FP16 52.66% / INT8 52.39% - 12.69 ms darknet / 6.24 ms TensorRT - 90.2 MB: [ecdet-m.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/ecdet-m.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/ecdet-m.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/ecdet-m.trt11.sm120.zip)
- [ecdet-l.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/EdgeCrafter_ECDet/ecdet-l.cfg) - 640x640 - **55.80% AP** (official 55.80%) - TensorRT FP16 55.77% / INT8 55.73% - 13.98 ms darknet / 6.98 ms TensorRT - 155.2 MB: [ecdet-l.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/ecdet-l.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/ecdet-l.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/ecdet-l.trt11.sm120.zip)
- [ecdet-x.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/EdgeCrafter_ECDet/ecdet-x.cfg) - 640x640 - **56.98% AP** (official 56.98%) - TensorRT FP16 56.95% / INT8 56.87% - 14.54 ms darknet / 7.12 ms TensorRT - 220.4 MB: [ecdet-x.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/ecdet-x.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/ecdet-x.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/ecdet-x.trt11.sm120.zip)

**EdgeCrafter ECDet Objects365 -> COCO**

- [ecdet-s-o365.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/EdgeCrafter_ECDet_Objects365_COCO/ecdet-s-o365.cfg) - 640x640 - **51.60% AP** (official 51.61%) - TensorRT FP16 51.60% / INT8 51.27% - 12.87 ms darknet / 5.07 ms TensorRT - 48.1 MB: [ecdet-s-o365.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/ecdet-s-o365.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/ecdet-s-o365.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/ecdet-s-o365.trt11.sm120.zip)
- [ecdet-m-o365.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/EdgeCrafter_ECDet_Objects365_COCO/ecdet-m-o365.cfg) - 640x640 - **55.05% AP** (official 55.06%) - TensorRT FP16 55.04% / INT8 55.01% - 12.47 ms darknet / 5.96 ms TensorRT - 90.2 MB: [ecdet-m-o365.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/ecdet-m-o365.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/ecdet-m-o365.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/ecdet-m-o365.trt11.sm120.zip)
- [ecdet-l-o365.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/EdgeCrafter_ECDet_Objects365_COCO/ecdet-l-o365.cfg) - 640x640 - **57.74% AP** (official 57.74%) - TensorRT FP16 57.74% / INT8 57.71% - 13.22 ms darknet / 6.71 ms TensorRT - 155.2 MB: [ecdet-l-o365.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/ecdet-l-o365.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/ecdet-l-o365.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/ecdet-l-o365.trt11.sm120.zip)
- [ecdet-x-o365.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/EdgeCrafter_ECDet_Objects365_COCO/ecdet-x-o365.cfg) - 640x640 - **58.81% AP** (official 58.82%) - TensorRT FP16 58.79% / INT8 58.79% - 14.68 ms darknet / 7.17 ms TensorRT - 220.4 MB: [ecdet-x-o365.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/ecdet-x-o365.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/ecdet-x-o365.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/ecdet-x-o365.trt11.sm120.zip)

**YOLOv7 (WongKinYiu)**

- [yolov7-tiny-pt.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv7_WongKinYiu/yolov7-tiny-pt.cfg) - 640x640 - **37.47% AP** (official 37.45%) - TensorRT FP16 37.48% / INT8 36.90% - 2.63 ms darknet / 2.58 ms TensorRT - 25.0 MB: [yolov7-tiny-pt.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov7-tiny-pt.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov7-tiny-pt.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov7-tiny-pt.trt11.sm120.zip)
- [yolov7-pt.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv7_WongKinYiu/yolov7-pt.cfg) - 640x640 - **51.23% AP** (official 51.19%) - TensorRT FP16 51.24% / INT8 51.12% - 4.00 ms darknet / 2.66 ms TensorRT - 147.9 MB: [yolov7-pt.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov7-pt.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov7-pt.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov7-pt.trt11.sm120.zip)
- [yolov7x-pt.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv7_WongKinYiu/yolov7x-pt.cfg) - 640x640 - **52.96% AP** (official 52.92%) - TensorRT FP16 52.97% / INT8 52.50% - 6.02 ms darknet / 3.90 ms TensorRT - 285.6 MB: [yolov7x-pt.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov7x-pt.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov7x-pt.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov7x-pt.trt11.sm120.zip)
- [yolov7-w6-pt.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv7_WongKinYiu/yolov7-w6-pt.cfg) - 1280x1280 - **54.59% AP** (official 54.59%) - TensorRT FP16 54.60% / INT8 54.13% - 8.41 ms darknet / 7.60 ms TensorRT - 282.0 MB: [yolov7-w6-pt.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov7-w6-pt.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov7-w6-pt.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov7-w6-pt.trt11.sm120.zip)
- [yolov7-e6-pt.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv7_WongKinYiu/yolov7-e6-pt.cfg) - 1280x1280 - **55.94% AP** (official 55.88%) - TensorRT FP16 55.94% / INT8 55.41% - 11.15 ms darknet / 9.04 ms TensorRT - 389.3 MB: [yolov7-e6-pt.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov7-e6-pt.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov7-e6-pt.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov7-e6-pt.trt11.sm120.zip)
- [yolov7-d6-pt.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv7_WongKinYiu/yolov7-d6-pt.cfg) - 1280x1280 - **56.32% AP** (official 56.30%) - TensorRT FP16 56.31% / INT8 55.69% - 12.70 ms darknet / 11.10 ms TensorRT - 535.7 MB: [yolov7-d6-pt.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov7-d6-pt.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov7-d6-pt.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov7-d6-pt.trt11.sm120.zip)
- [yolov7-e6e-pt.cfg](https://raw.githubusercontent.com/WongKinYiu/darknet/master/cfg/models/YOLOv7_WongKinYiu/yolov7-e6e-pt.cfg) - 1280x1280 - **56.81% AP** (official 56.76%) - TensorRT FP16 56.79% / INT8 56.40% - 15.71 ms darknet / 10.13 ms TensorRT - 607.6 MB: [yolov7-e6e-pt.weights](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov7-e6e-pt.weights) - TensorRT [10.16](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov7-e6e-pt.trt10.sm120.zip) / [11.4](https://github.com/WongKinYiu/darknet/releases/download/v1.0.0/yolov7-e6e-pt.trt11.sm120.zip)

## Requirements

* **Linux** (GCC 13+) or **Windows** (MSVC 2022), **CMake** >= 3.19 (for `CMake` builds), **OpenCV** 4.x / 5.x (optional, needed for the official rect evaluation and YOLOv7 / YOLOv9 augmentation)
* **CUDA** >= 12.8 and **cuDNN** >= 9 for GPU builds; GPU with compute capability >= 7.5 (Turing ... Blackwell)
* **TensorRT** 10.x or 11.x (optional, for `darknet trt build` / `-trt`): the C++ headers (`NvInfer.h`) and `libnvinfer` / `libnvinfer_plugin` (the `tensorrt-cu12` pip wheels contain the libraries)
* Python 3.10+ with `pycocotools` (COCO AP), PyTorch + the official repositories only for converting / comparing models

## How to compile on Linux (using `make`)

```bash
# GPU: cuDNN, Tensor Core FP16, OpenCV, AVX, OpenMP, shared library
make -j GPU=1 CUDNN=1 CUDNN_HALF=1 OPENCV=1 AVX=1 OPENMP=1 LIBSO=1 CUDA_PATH=/usr/local/cuda CUDNN_PATH=/usr/local/cuda
# GPU + TensorRT export (TRT=10 or TRT=11: the major version of the headers and libnvinfer)
make -j GPU=1 CUDNN=1 CUDNN_HALF=1 OPENCV=1 AVX=1 OPENMP=1 LIBSO=1 TRT=10 TRT_INC=/path/to/TensorRT/include TRT_LIBDIR=/path/to/TensorRT/lib
# CPU only
make -j AVX=1 OPENMP=1
```

* `ARCH=` selects the GPU architectures (default sm_75 ... sm_120 + compute_120 PTX; `ARCH=-arch=native` builds only for the local GPU).
* Toolchain variables can be overridden: `CC`, `CXX`, `NVCC`, `CUDA_PATH`, `CUDA_INC`, `CUDA_LIBDIR`, `CUDNN_PATH`, `CUDNN_LIBDIR`; `NVRTC_INC` = the directory of `nvrtc.h` if it is not in the CUDA include path (cuDNN SDPA attention backend).
* `NCCL=1` (with `NCCL_PATH`) is an optional DDP backend; the default P2P backend needs no NCCL.

## How to compile on Linux / Windows (using `CMake`)

```bash
cmake -S . -B build_release -DENABLE_CUDA=ON -DENABLE_CUDNN=ON -DENABLE_CUDNN_HALF=ON -DENABLE_OPENCV=ON
cmake --build build_release -j
# unit / differential tests: -DENABLE_TESTS=ON, then ctest
```

`-DNVRTC_INCLUDE_DIR=<dir>`: the directory of `nvrtc.h` if it is not in the CUDA toolkit include path (cuDNN SDPA attention backend). The TensorRT export is built with `make` (`TRT=10|11`).

#### How to use on the command line

If you use `build.ps1` script or the makefile (Linux only) you will find `darknet` in the root directory.

If you use the deprecated Visual Studio solutions, you will find `darknet` in the directory `\build\darknet\x64`.

If you customize build with CMake GUI, darknet executable will be installed in your preferred folder.

- Yolo v4 COCO - **image**: `./darknet detector test cfg/coco.data cfg/yolov4.cfg yolov4.weights -thresh 0.25`
- **Output coordinates** of objects: `./darknet detector test cfg/coco.data yolov4.cfg yolov4.weights -ext_output dog.jpg`
- Yolo v4 COCO - **video**: `./darknet detector demo cfg/coco.data cfg/yolov4.cfg yolov4.weights -ext_output test.mp4`
- Yolo v4 COCO - **WebCam 0**: `./darknet detector demo cfg/coco.data cfg/yolov4.cfg yolov4.weights -c 0`
- Yolo v4 COCO for **net-videocam** - Smart WebCam: `./darknet detector demo cfg/coco.data cfg/yolov4.cfg yolov4.weights http://192.168.0.80:8080/video?dummy=param.mjpg`
- Yolo v4 - **save result videofile res.avi**: `./darknet detector demo cfg/coco.data cfg/yolov4.cfg yolov4.weights test.mp4 -out_filename res.avi`
- Yolo v3 **Tiny** COCO - video: `./darknet detector demo cfg/coco.data cfg/yolov3-tiny.cfg yolov3-tiny.weights test.mp4`
- **JSON and MJPEG server** that allows multiple connections from your soft or Web-browser `ip-address:8070` and 8090: `./darknet detector demo ./cfg/coco.data ./cfg/yolov3.cfg ./yolov3.weights test50.mp4 -json_port 8070 -mjpeg_port 8090 -ext_output`
- Yolo v3 Tiny **on GPU #1**: `./darknet detector demo cfg/coco.data cfg/yolov3-tiny.cfg yolov3-tiny.weights -i 1 test.mp4`
- Alternative method Yolo v3 COCO - image: `./darknet detect cfg/yolov4.cfg yolov4.weights -i 0 -thresh 0.25`
- Train on **Amazon EC2**, to see mAP & Loss-chart using URL like: `http://ec2-35-160-228-91.us-west-2.compute.amazonaws.com:8090` in the Chrome/Firefox (**Darknet should be compiled with OpenCV**):
    `./darknet detector train cfg/coco.data yolov4.cfg yolov4.conv.137 -dont_show -mjpeg_port 8090 -map`
- 186 MB Yolo9000 - image: `./darknet detector test cfg/combine9k.data cfg/yolo9000.cfg yolo9000.weights`
- Remember to put data/9k.tree and data/coco9k.map under the same folder of your app if you use the cpp api to build an app
- To process a list of images `data/train.txt` and save results of detection to `result.json` file use:
    `./darknet detector test cfg/coco.data cfg/yolov4.cfg yolov4.weights -ext_output -dont_show -out result.json < data/train.txt`
- To process a list of images `data/train.txt` and save results of detection to `result.txt` use:
    `./darknet detector test cfg/coco.data cfg/yolov4.cfg yolov4.weights -dont_show -ext_output < data/train.txt > result.txt`
- To process a video and output results to a json file use: `darknet.exe detector demo cfg/coco.data cfg/yolov3.cfg yolov3.weights file.mp4 -dont_show -json_file_output results.json`
- Pseudo-labelling - to process a list of images `data/new_train.txt` and save results of detection in Yolo training format for each image as label `<image_name>.txt` (in this way you can increase the amount of training data) use:
    `./darknet detector test cfg/coco.data cfg/yolov4.cfg yolov4.weights -thresh 0.25 -dont_show -save_labels < data/new_train.txt`
- To calculate anchors: `./darknet detector calc_anchors data/obj.data -num_of_clusters 9 -width 416 -height 416`
- To check accuracy mAP@IoU=50: `./darknet detector map data/obj.data yolo-obj.cfg backup\yolo-obj_7000.weights`
- To check accuracy mAP@IoU=75: `./darknet detector map data/obj.data yolo-obj.cfg backup\yolo-obj_7000.weights -iou_thresh 0.75`

##### For using network video-camera mjpeg-stream with any Android smartphone

1. Download for Android phone mjpeg-stream soft: IP Webcam / Smart WebCam

    - Smart WebCam - preferably: https://play.google.com/store/apps/details?id=com.acontech.android.SmartWebCam2
    - IP Webcam: https://play.google.com/store/apps/details?id=com.pas.webcam

2. Connect your Android phone to the computer by WiFi (through a WiFi-router) or USB
3. Start Smart WebCam on your phone
4. Replace the address below, shown in the phone application (Smart WebCam) and launch:

- Yolo v4 COCO-model: `./darknet detector demo data/coco.data yolov4.cfg yolov4.weights http://192.168.0.80:8080/video?dummy=param.mjpg -i 0`

## How to evaluate AP on MS COCO

Every converted cfg starts with a comment that gives its official evaluation protocol (the `detector valid` arguments). `-rect N` = the official rectangular inference (images sorted by aspect ratio, N images per input shape):

| Family | `detector valid` arguments |
|---|---|
| ultralytics (NMS heads) | `-nms 0.7 -greedy_nms -max_det 300 -rect 16` |
| ultralytics / THU end-to-end (one2one) | `-max_det 300 -rect 16` (THU YOLOv10: `-thresh 0` too) |
| YOLOv5 / YOLOv3 repo, YOLOv7 | `-nms 0.65 -greedy_nms -max_det 300 -rect 32` |
| Scaled-YOLOv4 | `-nms 0.65 -greedy_nms -max_det 300 -rect 8` |
| YOLOv9 / GELAN | `-nms 0.7 -greedy_nms -max_det 300 -rect 32` |
| YOLOv6 | `-thresh 0.03 -nms 0.65 -greedy_nms -max_det 300 -rect 32` |
| DETR families | `-thresh 0 -max_det 300 -rect 32` (top-300 (query, class) pairs, no NMS) |
| RT-DETR (ultralytics) | `-thresh 0.001 -max_det 300 -rect 32` |
| AlexeyAB cfgs (YOLOv3 / YOLOv4) | stock `detector valid` |

```bash
# writes <results>/coco_results.json; tools_upgrade/coco_eval.py runs darknet and pycocotools in one step
./darknet detector valid cfg/coco.data cfg/models/YOLOv8/yolov8n.cfg yolov8n.weights -nms 0.7 -greedy_nms -max_det 300 -rect 16
python tools_upgrade/coco_eval.py --darknet ./darknet --model yolov8n --cfg cfg/models/YOLOv8/yolov8n.cfg --weights yolov8n.weights \
    --tag my_eval --coco-dir /path/to/coco --darknet-args "-nms 0.7 -greedy_nms -max_det 300 -rect 16"
```

* `DARKNET_RECT_INFER_BATCH=k` (or `-rect_infer_batch k`): infer in batches of k (less GPU memory; 1 = image by image). `DARKNET_VALID_BATCH=k`: batched inference for the stock (non-rect) protocol.
* `DARKNET_VALID_TIME=1`: per-stage times (pre-processing, inference, post-processing, total); `DARKNET_VALID_PIPELINE=0`: run the stages one after another (post-processing otherwise overlaps the next batch).
* `DARKNET_TF32=0`: exact FP32 (no TF32 tensor cores) in the FP32 build.

## TensorRT

`darknet trt build` builds a TensorRT engine from a darknet `.cfg` + `.weights` with the TensorRT C++ API (`src/xv_trt.cpp`). The network is built up to the detection layers; the detection layers, decoding, NMS and the COCO JSON are still done by darknet, so TensorRT and darknet use the same pre- and post-processing code. The same source builds against TensorRT 10.x and 11.x.

```bash
# INT8 calibration file (the cfg/models/*/<model>.amax.txt files in this repository were made this way: 512 random COCO train2017 images)
./darknet trt calib model.cfg model.weights calib_list.txt model.amax.txt -n 512
# engines: -precision fp32 | tf32 | fp16 | int8, -maxbatch N (default 32; use 8 for 1280 models)
./darknet trt build model.cfg model.weights model.fp16.engine -precision fp16
./darknet trt build model.cfg model.weights model.int8.engine -precision int8 -calib model.amax.txt
# inference / evaluation: the usual darknet command + -trt <engine>
./darknet detector test cfg/coco.data model.cfg model.weights data/dog.jpg -trt model.fp16.engine
./darknet detector valid cfg/coco.data model.cfg model.weights -trt model.fp16.engine <the model's evaluation arguments>
```

| Precision | |
|---|---|
| FP32 / TF32 | strongly typed FP32 network; TF32 enables `BuilderFlag::kTF32` (TF32 tensor cores for convolutions / GEMM) |
| FP16 | FP16 activations; attention logits / softmax and the q / k projections stay FP32 (no overflow), constants clamped to ±65504 |
| INT8 | explicit Q / DQ: CNN convolutions INT8 (per-channel weights, per-tensor activations from the calibration file); attention / token layers, prediction convolutions and per-channel 1x1 convolutions FP16. TensorRT 10: tactics timed at the max batch, implicit INT8 (dynamic ranges) when the explicit graph has no implementation |

The builder retries automatically when TensorRT has no implementation for a graph (strided convolutions as stride 1 + slice, smaller max batch, weakly typed network on TensorRT 10). Workspace limit 16 GB (`XV_TRT_WS_GB`). **The engines in the release are built for SM120 GPUs (RTX PRO 6000 Blackwell, RTX 50xx) with TensorRT 10.16 / 11.4**; a TensorRT engine only runs on the GPU architecture and TensorRT version it was built with, so rebuild it for other GPUs. The engine files have a small darknet header and are loaded with `-trt`. Results of all 215 models x 2 versions x 4 precisions x batch 1 / 8: [`docs/XVER_TRT_RESULTS.md`](docs/XVER_TRT_RESULTS.md).

## Speed

Median over the models, ms per image, RTX PRO 6000 Blackwell, sequential stages (pipeline off, first 500 val2017 images); per model: [`docs/XVER_SPEED.md`](docs/XVER_SPEED.md), all numbers: [`docs/xver_matrix.csv`](docs/xver_matrix.csv).

| Configuration | batch 1 inference | batch 1 total | batch 8 inference | batch 8 total |
|---|---|---|---|---|
| darknet FP32 | 17.46 | 43.63 | 5.95 | 15.95 |
| darknet FP16 | 10.80 | 31.67 | 3.80 | 11.94 |
| TensorRT 10 FP32 | 6.90 | 28.99 | 3.98 | 13.83 |
| TensorRT 10 FP16 | 4.23 | 23.35 | 2.13 | 11.70 |
| TensorRT 10 INT8 | 5.19 | 25.32 | 2.07 | 12.11 |
| TensorRT 11 FP16 | 4.17 | 25.34 | 2.09 | 11.74 |
| TensorRT 11 INT8 | 4.42 | 25.06 | 2.12 | 11.72 |

Total = pre-processing (image decode, resize / letterbox) + inference + post-processing (decode, NMS / top-k, COCO JSON). With 300 detections per image for the AP protocol, post-processing is a large part of the total; at batch 8 the boxes of the batch are decoded in parallel threads.

## Flash attention backends

`[attention]` has three GPU backends; the first forward times every layer (and token count) and picks the fastest: `fa2` (own FA2-class FP16 mma.sync m16n8k16 kernel, head_dim 16 - 128, SM80+), `cudnn` (cuDNN fused SDPA via cudnn-frontend, the default on SM90 / SM100), `generic` (FP32, any GPU). `DARKNET_ATTN_BACKEND=fa2|cudnn|generic` forces one, `DARKNET_ATTN_VERBOSE=1` prints the choices. Whole-model FP16 speed-up of the automatic choice over `generic`: ViT models (EdgeCrafter, large DEIMv2) 1.4 - 1.8x, RF-DETR 1.1 - 1.4x, families with little attention (RT-DETR, D-FINE, YOLO12 / 13) within about 10 %.

## How to convert official PyTorch / Paddle models

The converted models of the release were made with the tools in `tools_xver/` (they need the official repository of the model and PyTorch / PaddlePaddle):

| Family | Converter |
|---|---|
| ultralytics (YOLOv3u / v5u / v8 / v9u / v10u / 11 / 12 / 26) and forks (YOLOv10 THU, YOLOv12, YOLOv13, YOLO-Master), YOLOv9 / GELAN official (`--loader v5`) | `ultra2darknet.py <repo> yolo11n.pt out.cfg out.weights` |
| YOLOv5 v7.0, ultralytics/yolov3, Scaled-YOLOv4 | `v52darknet.py` |
| YOLOv6 (meituan) | `yolov62darknet.py --shrink N` |
| YOLOv7 (official) | `tools_upgrade/yolov7_pt2darknet.py --form deploy` |
| RT-DETR v1 / v2, D-FINE, DEIM, DEIMv2, RT-DETRv4, EdgeCrafter | `rtdetr2darknet.py --config <yml>` |
| RT-DETR (ultralytics) | `ultrartdetr2darknet.py` |
| RT-DETRv3 (PaddleDetection `.pdparams`) | `rtv32darknet.py --config <v1 PyTorch yml>` |
| RF-DETR | `rfdetr2darknet.py --variant RFDETRNano` |

**Security note**: the converters (and the YOLOv7 / YOLOv9 tools in `tools_upgrade/`) load the official PyTorch checkpoints with `torch.load(weights_only=False)` because these checkpoints contain pickled model objects; unpickling can run arbitrary code, so only convert checkpoints from sources you trust. The same holds for TensorRT engines: only load engine files you built yourself or downloaded from this release (verify them with `SHA256SUMS.txt`).

`tools_xver/models.py` lists every model (weights URL, converter arguments, evaluation protocol); `tools_xver/verify.py <model>` runs download -> conversion -> layer-by-layer comparison -> official AP -> darknet AP, and `verify.py <model> --stages trt` builds and evaluates the TensorRT engines. Details: [`docs/XVER_GUIDE.md`](docs/XVER_GUIDE.md).

## YOLOv7 training

**1. Data.** The official YOLOv7 COCO layout (`images/`, `labels/`):

```bash
# train / val lists filtered like the official loader (broken images, duplicate or out-of-range labels removed)
python tools_upgrade/yolov7_make_lists.py <yolov7 repo> /path/to/coco      # -> train2017_darknet.txt, val2017_darknet.txt
```

`coco.data`:

```
classes=80
train=/path/to/coco/train2017_darknet.txt
valid=/path/to/coco/val2017_darknet.txt
names=data/coco.names
backup=backup/yolov7
eval=coco
```

**2. Training cfg and initial weights.** The cfgs used for the release models are in `cfg/yolov7_official/train/` (tiny, yolov7, yolov7x, w6). Other models or custom yaml files:

```bash
# official yaml -> darknet train-form cfg + the official random initialization
python tools_upgrade/yolov7_pt2darknet.py <yolov7 repo> <yolov7 repo>/cfg/training/yolov7.yaml yolov7_train.cfg yolov7_init.weights
# training options from the official hyp (optimizer, warmup, augmentation, epochs)
python tools_upgrade/yolov7_make_train_cfg.py yolov7_train.cfg yolov7.cfg --hyp <yolov7 repo>/data/hyp.scratch.p5.yaml --batch 32 --size 640 --epochs 300 --mixed-precision
```

hyp: `hyp.scratch.tiny.yaml` (tiny), `hyp.scratch.p5.yaml` (P5), `hyp.scratch.p6.yaml` with `--size 1280` (P6).

**3. Training.** `batch` in the cfg is the batch **per GPU** (official total batch 128):

```bash
# 4 GPUs, DDP + SyncBN ([net] sync_bn=1), 32 per GPU
CUDA_VISIBLE_DEVICES=0,1,2,3 ./darknet detector train coco.data yolov7.cfg yolov7_init.weights -gpus 0,1,2,3 -dont_show
# resume (the optimizer state is in <name>_last.weights.v7state)
CUDA_VISIBLE_DEVICES=0,1,2,3 ./darknet detector train coco.data yolov7.cfg backup/yolov7/yolov7_last.weights -gpus 0,1,2,3 -dont_show
```

Outputs in `backup`: `<name>_last.weights` + `.v7state` (resume), `<name>_best.weights` (EMA with the best fitness 0.1 mAP@.5 + 0.9 mAP@.5:.95), `<name>_results.txt` (per-epoch lr, loss, P, R, mAP), `<name>_ema_final.weights`.

**4. Deploy form.**

```bash
# train form (RepConv branches, IDetect implicit, aux head) -> deploy form (official reparameterization)
python tools_upgrade/yolov7_reparam.py yolov7.cfg backup/yolov7/yolov7_best.weights yolov7_deploy.cfg yolov7_deploy.weights
./darknet detector valid coco.data yolov7_deploy.cfg yolov7_deploy.weights -nms 0.65 -greedy_nms -max_det 300 -rect 32
```

## YOLOv9 training

The official YOLOv9 repository and PyTorch generate the cfg and initial weights; data and `coco.data` as for YOLOv7.

```bash
python tools_upgrade/yolov9_pt2darknet.py <yolov9 repo> <yolov9 repo>/models/detect/yolov9-c.yaml yolov9-c_train.cfg yolov9-c_init.weights
python tools_upgrade/yolov7_make_train_cfg.py yolov9-c_train.cfg yolov9-c.cfg --style yolov9 --hyp <yolov9 repo>/data/hyps/hyp.scratch-high.yaml --batch 32 --epochs 500 --mixed-precision
CUDA_VISIBLE_DEVICES=0,1,2,3 ./darknet detector train coco.data yolov9-c.cfg yolov9-c_init.weights -gpus 0,1,2,3 -dont_show
# evaluation (official val.py protocol)
./darknet detector valid coco.data yolov9-c.cfg yolov9-c_best.weights -nms 0.7 -greedy_nms -max_det 300 -rect 32
# deploy form: darknet -> official PyTorch -> deploy (PGI auxiliary branch removed)
python tools_upgrade/yolov9_darknet2pt.py <yolov9 repo> <yolov9 repo>/models/detect/yolov9-c.yaml yolov9-c_train.cfg yolov9-c_best.weights yolov9-c_best.pt --data coco.yaml
python tools_upgrade/yolov9_pt2darknet.py <yolov9 repo> yolov9-c_best.pt yolov9-c_deploy.cfg yolov9-c_deploy.weights --form deploy
```

The cfgs of the release models: `cfg/yolov9_official/train/` (gelan-c 2 GPUs x 64, yolov9-c 4 GPUs x 32).

## How to train with multi-GPU

1. Train it first on 1 GPU for like 1000 iterations: `darknet.exe detector train cfg/coco.data cfg/yolov4.cfg yolov4.conv.137`

2. Then stop and by using partially-trained model `/backup/yolov4_1000.weights` run training with multigpu (up to 4 GPUs): `darknet.exe detector train cfg/coco.data cfg/yolov4.cfg /backup/yolov4_1000.weights -gpus 0,1,2,3`

If you get a Nan, then for some datasets better to decrease learning rate, for 4 GPUs set `learning_rate = 0,00065` (i.e. learning_rate = 0.00261 / GPUs). In this case also increase 4x times `burn_in =` in your cfg-file. I.e. use `burn_in = 4000` instead of `1000`.

https://groups.google.com/d/msg/darknet/NbJqonJBTSY/Te5PfIpuCAAJ

## How to train (to detect your custom objects)

(to train old Yolo v2 `yolov2-voc.cfg`, `yolov2-tiny-voc.cfg`, `yolo-voc.cfg`, `yolo-voc.2.0.cfg`, ... [click by the link](https://github.com/AlexeyAB/darknet/tree/47c7af1cea5bbdedf1184963355e6418cb8b1b4f#how-to-train-pascal-voc-data))

Training Yolo v4 (and v3):

0. For training `cfg/yolov4-custom.cfg` download the pre-trained weights-file (162 MB): [yolov4.conv.137](https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v3_optimal/yolov4.conv.137) (Google drive mirror [yolov4.conv.137](https://drive.google.com/open?id=1JKF-bdIklxOOVy-2Cr5qdvjgGpmGfcbp) )
1. Create file `yolo-obj.cfg` with the same content as in `yolov4-custom.cfg` (or copy `yolov4-custom.cfg` to `yolo-obj.cfg)` and:

- change line batch to [`batch=64`](https://github.com/AlexeyAB/darknet/blob/0039fd26786ab5f71d5af725fc18b3f521e7acfd/cfg/yolov3.cfg#L3)
- change line subdivisions to [`subdivisions=16`](https://github.com/AlexeyAB/darknet/blob/0039fd26786ab5f71d5af725fc18b3f521e7acfd/cfg/yolov3.cfg#L4)
- change line max_batches to (`classes*2000`, but not less than number of training images and not less than `6000`), f.e. [`max_batches=6000`](https://github.com/AlexeyAB/darknet/blob/0039fd26786ab5f71d5af725fc18b3f521e7acfd/cfg/yolov3.cfg#L20) if you train for 3 classes
- change line steps to 80% and 90% of max_batches, f.e. [`steps=4800,5400`](https://github.com/AlexeyAB/darknet/blob/0039fd26786ab5f71d5af725fc18b3f521e7acfd/cfg/yolov3.cfg#L22)
- set network size `width=416 height=416` or any value multiple of 32: https://github.com/AlexeyAB/darknet/blob/0039fd26786ab5f71d5af725fc18b3f521e7acfd/cfg/yolov3.cfg#L8-L9
- change line `classes=80` to your number of objects in each of 3 `[yolo]`-layers:
  - https://github.com/AlexeyAB/darknet/blob/0039fd26786ab5f71d5af725fc18b3f521e7acfd/cfg/yolov3.cfg#L610
  - https://github.com/AlexeyAB/darknet/blob/0039fd26786ab5f71d5af725fc18b3f521e7acfd/cfg/yolov3.cfg#L696
  - https://github.com/AlexeyAB/darknet/blob/0039fd26786ab5f71d5af725fc18b3f521e7acfd/cfg/yolov3.cfg#L783
- change [`filters=255`] to filters=(classes + 5)x3 in the 3 `[convolutional]` before each `[yolo]` layer, keep in mind that it only has to be the last `[convolutional]` before each of the `[yolo]` layers.
  - https://github.com/AlexeyAB/darknet/blob/0039fd26786ab5f71d5af725fc18b3f521e7acfd/cfg/yolov3.cfg#L603
  - https://github.com/AlexeyAB/darknet/blob/0039fd26786ab5f71d5af725fc18b3f521e7acfd/cfg/yolov3.cfg#L689
  - https://github.com/AlexeyAB/darknet/blob/0039fd26786ab5f71d5af725fc18b3f521e7acfd/cfg/yolov3.cfg#L776
- when using [`[Gaussian_yolo]`](https://github.com/AlexeyAB/darknet/blob/6e5bdf1282ad6b06ed0e962c3f5be67cf63d96dc/cfg/Gaussian_yolov3_BDD.cfg#L608)  layers, change [`filters=57`] filters=(classes + 9)x3 in the 3 `[convolutional]` before each `[Gaussian_yolo]` layer
  - https://github.com/AlexeyAB/darknet/blob/6e5bdf1282ad6b06ed0e962c3f5be67cf63d96dc/cfg/Gaussian_yolov3_BDD.cfg#L604
  - https://github.com/AlexeyAB/darknet/blob/6e5bdf1282ad6b06ed0e962c3f5be67cf63d96dc/cfg/Gaussian_yolov3_BDD.cfg#L696
  - https://github.com/AlexeyAB/darknet/blob/6e5bdf1282ad6b06ed0e962c3f5be67cf63d96dc/cfg/Gaussian_yolov3_BDD.cfg#L789

So if `classes=1` then should be `filters=18`. If `classes=2` then write `filters=21`.
**(Do not write in the cfg-file: filters=(classes + 5)x3)**

(Generally `filters` depends on the `classes`, `coords` and number of `mask`s, i.e. filters=`(classes + coords + 1)*<number of mask>`, where `mask` is indices of anchors. If `mask` is absence, then filters=`(classes + coords + 1)*num`)

So for example, for 2 objects, your file `yolo-obj.cfg` should differ from `yolov4-custom.cfg` in such lines in each of **3** [yolo]-layers:

```ini
[convolutional]
filters=21

[region]
classes=2
```

2. Create file `obj.names` in the directory `build\darknet\x64\data\`, with objects names - each in new line
3. Create file `obj.data` in the directory `build\darknet\x64\data\`, containing (where **classes = number of objects**):

  ```ini
  classes = 2
  train  = data/train.txt
  valid  = data/test.txt
  names = data/obj.names
  backup = backup/
  ```

4. Put image-files (.jpg) of your objects in the directory `build\darknet\x64\data\obj\`
5. You should label each object on images from your dataset. Use this visual GUI-software for marking bounded boxes of objects and generating annotation files for Yolo v2 & v3: https://github.com/AlexeyAB/Yolo_mark

It will create `.txt`-file for each `.jpg`-image-file - in the same directory and with the same name, but with `.txt`-extension, and put to file: object number and object coordinates on this image, for each object in new line:

`<object-class> <x_center> <y_center> <width> <height>`

  Where:

- `<object-class>` - integer object number from `0` to `(classes-1)`
- `<x_center> <y_center> <width> <height>` - float values **relative** to width and height of image, it can be equal from `(0.0 to 1.0]`
- for example: `<x> = <absolute_x> / <image_width>` or `<height> = <absolute_height> / <image_height>`
- attention: `<x_center> <y_center>` - are center of rectangle (are not top-left corner)

  For example for `img1.jpg` you will be created `img1.txt` containing:

  ```csv
  1 0.716797 0.395833 0.216406 0.147222
  0 0.687109 0.379167 0.255469 0.158333
  1 0.420312 0.395833 0.140625 0.166667
  ```

6. Create file `train.txt` in directory `build\darknet\x64\data\`, with filenames of your images, each filename in new line, with path relative to `darknet.exe`, for example containing:

  ```csv
  data/obj/img1.jpg
  data/obj/img2.jpg
  data/obj/img3.jpg
  ```

7. Download pre-trained weights for the convolutional layers and put to the directory `build\darknet\x64`
    - for `yolov4.cfg`, `yolov4-custom.cfg` (162 MB): [yolov4.conv.137](https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v3_optimal/yolov4.conv.137) (Google drive mirror [yolov4.conv.137](https://drive.google.com/open?id=1JKF-bdIklxOOVy-2Cr5qdvjgGpmGfcbp) )
    - for `yolov4-tiny.cfg`, `yolov4-tiny-3l.cfg`, `yolov4-tiny-custom.cfg` (19 MB): [yolov4-tiny.conv.29](https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v4_pre/yolov4-tiny.conv.29)  
    - for `csresnext50-panet-spp.cfg` (133 MB): [csresnext50-panet-spp.conv.112](https://drive.google.com/file/d/16yMYCLQTY_oDlCIZPfn_sab6KD3zgzGq/view?usp=sharing)
    - for `yolov3.cfg, yolov3-spp.cfg` (154 MB): [darknet53.conv.74](https://pjreddie.com/media/files/darknet53.conv.74)
    - for `yolov3-tiny-prn.cfg , yolov3-tiny.cfg` (6 MB): [yolov3-tiny.conv.11](https://drive.google.com/file/d/18v36esoXCh-PsOKwyP2GWrpYDptDY8Zf/view?usp=sharing)
    - for `enet-coco.cfg (EfficientNetB0-Yolov3)` (14 MB): [enetb0-coco.conv.132](https://drive.google.com/file/d/1uhh3D6RSn0ekgmsaTcl-ZW53WBaUDo6j/view?usp=sharing)

8. Start training by using the command line: `darknet.exe detector train data/obj.data yolo-obj.cfg yolov4.conv.137`

   To train on Linux use command: `./darknet detector train data/obj.data yolo-obj.cfg yolov4.conv.137` (just use `./darknet` instead of `darknet.exe`)

   - (file `yolo-obj_last.weights` will be saved to the `build\darknet\x64\backup\` for each 100 iterations)
   - (file `yolo-obj_xxxx.weights` will be saved to the `build\darknet\x64\backup\` for each 1000 iterations)
   - (to disable Loss-Window use `darknet.exe detector train data/obj.data yolo-obj.cfg yolov4.conv.137 -dont_show`, if you train on computer without monitor like a cloud Amazon EC2)
   - (to see the mAP & Loss-chart during training on remote server without GUI, use command `darknet.exe detector train data/obj.data yolo-obj.cfg yolov4.conv.137 -dont_show -mjpeg_port 8090 -map` then open URL `http://ip-address:8090` in Chrome/Firefox browser)

8.1. For training with mAP (mean average precisions) calculation for each 4 Epochs (set `valid=valid.txt` or `train.txt` in `obj.data` file) and run: `darknet.exe detector train data/obj.data yolo-obj.cfg yolov4.conv.137 -map`

8.2. One can also set the `-mAP_epochs` in the training command if less or more frequent mAP calculation is needed. For example in order to calculate mAP for each 2 Epochs run `darknet.exe detector train data/obj.data yolo-obj.cfg yolov4.conv.137 -map -mAP_epochs 2`

9. After training is complete - get result `yolo-obj_final.weights` from path `build\darknet\x64\backup\`

   - After each 100 iterations you can stop and later start training from this point. For example, after 2000 iterations you can stop training, and later just start training using: `darknet.exe detector train data/obj.data yolo-obj.cfg backup\yolo-obj_2000.weights`

    (in the original repository https://github.com/pjreddie/darknet the weights-file is saved only once every 10 000 iterations `if(iterations > 1000)`)

   - Also you can get result earlier than all 45000 iterations.

 **Note:** If during training you see `nan` values for `avg` (loss) field - then training goes wrong, but if `nan` is in some other lines - then training goes well.

 **Note:** If you changed width= or height= in your cfg-file, then new width and height must be divisible by 32.

 **Note:** After training use such command for detection: `darknet.exe detector test data/obj.data yolo-obj.cfg yolo-obj_8000.weights`

  **Note:** if error `Out of memory` occurs then in `.cfg`-file you should increase `subdivisions=16`, 32 or 64: [link](https://github.com/AlexeyAB/darknet/blob/0039fd26786ab5f71d5af725fc18b3f521e7acfd/cfg/yolov3.cfg#L4)

### How to train tiny-yolo (to detect your custom objects)

Do all the same steps as for the full yolo model as described above. With the exception of:

- Download file with the first 29-convolutional layers of yolov4-tiny: https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v4_pre/yolov4-tiny.conv.29
 (Or get this file from yolov4-tiny.weights file by using command: `darknet.exe partial cfg/yolov4-tiny-custom.cfg yolov4-tiny.weights yolov4-tiny.conv.29 29`
- Make your custom model `yolov4-tiny-obj.cfg` based on `cfg/yolov4-tiny-custom.cfg` instead of `yolov4.cfg`
- Start training: `darknet.exe detector train data/obj.data yolov4-tiny-obj.cfg yolov4-tiny.conv.29`

For training Yolo based on other models ([DenseNet201-Yolo](https://github.com/AlexeyAB/darknet/blob/master/build/darknet/x64/densenet201_yolo.cfg) or [ResNet50-Yolo](https://github.com/AlexeyAB/darknet/blob/master/build/darknet/x64/resnet50_yolo.cfg)), you can download and get pre-trained weights as showed in this file: https://github.com/AlexeyAB/darknet/blob/master/build/darknet/x64/partial.cmd
If you made you custom model that isn't based on other models, then you can train it without pre-trained weights, then will be used random initial weights.

## When should I stop training

Usually sufficient 2000 iterations for each class(object), but not less than number of training images and not less than 6000 iterations in total. But for a more precise definition of when you should stop training, use the following manual:

1. During training, you will see varying indicators of error, and you should stop when no longer decreases **0.XXXXXXX avg**:

  > Region Avg IOU: 0.798363, Class: 0.893232, Obj: 0.700808, No Obj: 0.004567, Avg Recall: 1.000000,  count: 8
  > Region Avg IOU: 0.800677, Class: 0.892181, Obj: 0.701590, No Obj: 0.004574, Avg Recall: 1.000000,  count: 8
  >
  > **9002**: 0.211667, **0.60730 avg**, 0.001000 rate, 3.868000 seconds, 576128 images
  > Loaded: 0.000000 seconds

- **9002** - iteration number (number of batch)
- **0.60730 avg** - average loss (error) - **the lower, the better**

  When you see that average loss **0.xxxxxx avg** no longer decreases at many iterations then you should stop training. The final average loss can be from `0.05` (for a small model and easy dataset) to `3.0` (for a big model and a difficult dataset).
  
  Or if you train with flag `-map` then you will see mAP indicator `Last accuracy mAP@0.5 = 18.50%` in the console - this indicator is better than Loss, so train while mAP increases.

2. Once training is stopped, you should take some of last `.weights`-files from `darknet\build\darknet\x64\backup` and choose the best of them:

For example, you stopped training after 9000 iterations, but the best result can give one of previous weights (7000, 8000, 9000). It can happen due to over-fitting. **Over-fitting** - is case when you can detect objects on images from training-dataset, but can't detect objects on any others images. You should get weights from **Early Stopping Point**:

![Over-fitting](https://hsto.org/files/5dc/7ae/7fa/5dc7ae7fad9d4e3eb3a484c58bfc1ff5.png)

To get weights from Early Stopping Point:

  2.1. At first, in your file `obj.data` you must specify the path to the validation dataset `valid = valid.txt` (format of `valid.txt` as in `train.txt`), and if you haven't validation images, just copy `data\train.txt` to `data\valid.txt`.

  2.2 If training is stopped after 9000 iterations, to validate some of previous weights use this commands:

(If you use another GitHub repository, then use `darknet.exe detector recall`... instead of `darknet.exe detector map`...)

- `darknet.exe detector map data/obj.data yolo-obj.cfg backup\yolo-obj_7000.weights`
- `darknet.exe detector map data/obj.data yolo-obj.cfg backup\yolo-obj_8000.weights`
- `darknet.exe detector map data/obj.data yolo-obj.cfg backup\yolo-obj_9000.weights`

And compare last output lines for each weights (7000, 8000, 9000):

Choose weights-file **with the highest mAP (mean average precision)** or IoU (intersect over union)

For example, **bigger mAP** gives weights `yolo-obj_8000.weights` - then **use this weights for detection**.

Or just train with `-map` flag:

`darknet.exe detector train data/obj.data yolo-obj.cfg yolov4.conv.137 -map`

So you will see mAP-chart (red-line) in the Loss-chart Window. mAP will be calculated for each 4 Epochs using `valid=valid.txt` file that is specified in `obj.data` file (`1 Epoch = images_in_train_txt / batch` iterations)

(to change the max x-axis value - change [`max_batches=`](https://github.com/AlexeyAB/darknet/blob/0039fd26786ab5f71d5af725fc18b3f521e7acfd/cfg/yolov3.cfg#L20) parameter to `2000*classes`, f.e. `max_batches=6000` for 3 classes)

![loss_chart_map_chart](https://hsto.org/webt/yd/vl/ag/ydvlagutof2zcnjodstgroen8ac.jpeg)

Example of custom object detection: `darknet.exe detector test data/obj.data yolo-obj.cfg yolo-obj_8000.weights`

- **IoU** (intersect over union) - average intersect over union of objects and detections for a certain threshold = 0.24

- **mAP** (mean average precision) - mean value of `average precisions` for each class, where `average precision` is average value of 11 points on PR-curve for each possible threshold (each probability of detection) for the same class (Precision-Recall in terms of PascalVOC, where Precision=TP/(TP+FP) and Recall=TP/(TP+FN) ), page-11: http://homepages.inf.ed.ac.uk/ckiw/postscript/ijcv_voc09.pdf

**mAP** is default metric of precision in the PascalVOC competition, **this is the same as AP50** metric in the MS COCO competition.
In terms of Wiki, indicators Precision and Recall have a slightly different meaning than in the PascalVOC competition, but **IoU always has the same meaning**.

![precision_recall_iou](https://hsto.org/files/ca8/866/d76/ca8866d76fb840228940dbf442a7f06a.jpg)

### Custom object detection

Example of custom object detection: `darknet.exe detector test data/obj.data yolo-obj.cfg yolo-obj_8000.weights`

| ![Yolo_v2_training](https://hsto.org/files/d12/1e7/515/d121e7515f6a4eb694913f10de5f2b61.jpg) | ![Yolo_v2_training](https://hsto.org/files/727/c7e/5e9/727c7e5e99bf4d4aa34027bb6a5e4bab.jpg) |
|---|---|

## How to improve object detection

1. Before training:

- set flag `random=1` in your `.cfg`-file - it will increase precision by training Yolo for different resolutions: [link](https://github.com/AlexeyAB/darknet/blob/0039fd26786ab5f71d5af725fc18b3f521e7acfd/cfg/yolov3.cfg#L788)

- increase network resolution in your `.cfg`-file (`height=608`, `width=608` or any value multiple of 32) - it will increase precision

- check that each object that you want to detect is mandatory labeled in your dataset - no one object in your data set should not be without label. In the most training issues - there are wrong labels in your dataset (got labels by using some conversion script, marked with a third-party tool, ...). Always check your dataset by using: https://github.com/AlexeyAB/Yolo_mark

- my Loss is very high and mAP is very low, is training wrong? Run training with `-show_imgs` flag at the end of training command, do you see correct bounded boxes of objects (in windows or in files `aug_...jpg`)? If no - your training dataset is wrong.

- for each object which you want to detect - there must be at least 1 similar object in the Training dataset with about the same: shape, side of object, relative size, angle of rotation, tilt, illumination. So desirable that your training dataset include images with objects at different: scales, rotations, lightings, from different sides, on different backgrounds - you should preferably have 2000 different images for each class or more, and you should train `2000*classes` iterations or more

- desirable that your training dataset include images with non-labeled objects that you do not want to detect - negative samples without bounded box (empty `.txt` files) - use as many images of negative samples as there are images with objects

- What is the best way to mark objects: label only the visible part of the object, or label the visible and overlapped part of the object, or label a little more than the entire object (with a little gap)? Mark as you like - how would you like it to be detected.

- for training with a large number of objects in each image, add the parameter `max=200` or higher value in the last `[yolo]`-layer or `[region]`-layer in your cfg-file (the global maximum number of objects that can be detected by YoloV3 is `0,0615234375*(width*height)` where are width and height are parameters from `[net]` section in cfg-file)
  
- for training for small objects (smaller than 16x16 after the image is resized to 416x416) - set `layers = 23` instead of https://github.com/AlexeyAB/darknet/blob/6f718c257815a984253346bba8fb7aa756c55090/cfg/yolov4.cfg#L895
  - set `stride=4` instead of https://github.com/AlexeyAB/darknet/blob/6f718c257815a984253346bba8fb7aa756c55090/cfg/yolov4.cfg#L892
  - set `stride=4` instead of https://github.com/AlexeyAB/darknet/blob/6f718c257815a984253346bba8fb7aa756c55090/cfg/yolov4.cfg#L989
  
- for training for both small and large objects use modified models:
  - Full-model: 5 yolo layers: https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov3_5l.cfg
  - Tiny-model: 3 yolo layers: https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov4-tiny-3l.cfg
  - YOLOv4: 3 yolo layers: https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov4-custom.cfg
  
- If you train the model to distinguish Left and Right objects as separate classes (left/right hand, left/right-turn on road signs, ...) then for disabling flip data augmentation - add `flip=0` here: https://github.com/AlexeyAB/darknet/blob/3d2d0a7c98dbc8923d9ff705b81ff4f7940ea6ff/cfg/yolov3.cfg#L17
  
- General rule - your training dataset should include such a set of relative sizes of objects that you want to detect:
  - `train_network_width * train_obj_width / train_image_width ~= detection_network_width * detection_obj_width / detection_image_width`
  - `train_network_height * train_obj_height / train_image_height ~= detection_network_height * detection_obj_height / detection_image_height`

  I.e. for each object from Test dataset there must be at least 1 object in the Training dataset with the same class_id and about the same relative size:

  `object width in percent from Training dataset` ~= `object width in percent from Test dataset`

  That is, if only objects that occupied 80-90% of the image were present in the training set, then the trained network will not be able to detect objects that occupy 1-10% of the image.

- to speedup training (with decreasing detection accuracy) set param `stopbackward=1` for layer-136 in cfg-file

- each: `model of object, side, illumination, scale, each 30 grad` of the turn and inclination angles - these are *different objects* from an internal perspective of the neural network. So the more *different objects* you want to detect, the more complex network model should be used.

- to make the detected bounded boxes more accurate, you can add 3 parameters `ignore_thresh = .9 iou_normalizer=0.5 iou_loss=giou` to each `[yolo]` layer and train, it will increase mAP@0.9, but decrease mAP@0.5.

- Only if you are an **expert** in neural detection networks - recalculate anchors for your dataset for `width` and `height` from cfg-file:
`darknet.exe detector calc_anchors data/obj.data -num_of_clusters 9 -width 416 -height 416`
then set the same 9 `anchors` in each of 3 `[yolo]`-layers in your cfg-file. But you should change indexes of anchors `masks=` for each [yolo]-layer, so for YOLOv4 the 1st-[yolo]-layer has anchors smaller than 30x30, 2nd smaller than 60x60, 3rd remaining, and vice versa for YOLOv3. Also you should change the `filters=(classes + 5)*<number of mask>` before each [yolo]-layer. If many of the calculated anchors do not fit under the appropriate layers - then just try using all the default anchors.

2. After training - for detection:

- Increase network-resolution by set in your `.cfg`-file (`height=608` and `width=608`) or (`height=832` and `width=832`) or (any value multiple of 32) - this increases the precision and makes it possible to detect small objects: [link](https://github.com/AlexeyAB/darknet/blob/0039fd26786ab5f71d5af725fc18b3f521e7acfd/cfg/yolov3.cfg#L8-L9)

- it is not necessary to train the network again, just use `.weights`-file already trained for 416x416 resolution

- to get even greater accuracy you should train with higher resolution 608x608 or 832x832, note: if error `Out of memory` occurs then in `.cfg`-file you should increase `subdivisions=16`, 32 or 64: [link](https://github.com/AlexeyAB/darknet/blob/0039fd26786ab5f71d5af725fc18b3f521e7acfd/cfg/yolov3.cfg#L4)

## How to mark bounded boxes of objects and create annotation files

Here you can find repository with GUI-software for marking bounded boxes of objects and generating annotation files for Yolo v2 - v4: https://github.com/AlexeyAB/Yolo_mark

With example of: `train.txt`, `obj.names`, `obj.data`, `yolo-obj.cfg`, `air`1-6`.txt`, `bird`1-4`.txt` for 2 classes of objects (air, bird) and `train_obj.cmd` with example how to train this image-set with Yolo v2 - v4

Different tools for marking objects in images:

1. in C++: https://github.com/AlexeyAB/Yolo_mark
2. in Python: https://github.com/tzutalin/labelImg
3. in Python: https://github.com/Cartucho/OpenLabeling
4. in C++: https://www.ccoderun.ca/darkmark/
5. in JavaScript: https://github.com/opencv/cvat
6. in C++: https://github.com/jveitchmichaelis/deeplabel
7. in C#: https://github.com/BMW-InnovationLab/BMW-Labeltool-Lite
8. DL-Annotator for Windows ($30): [url](https://www.microsoft.com/en-us/p/dlannotator/9nsx79m7t8fn?activetab=pivot:overviewtab)
9. v7labs - the greatest cloud labeling tool ($1.5 per hour): https://www.v7labs.com/

## How to use Yolo as DLL and SO libraries

- on Linux
  - using `build.sh` or
  - build `darknet` using `cmake` or
  - set `LIBSO=1` in the `Makefile` and do `make`
- on Windows
  - using `build.ps1` or
  - build `darknet` using `cmake` or
  - compile `build\darknet\yolo_cpp_dll.sln` solution or `build\darknet\yolo_cpp_dll_no_gpu.sln` solution

There are 2 APIs:

- C API: https://github.com/AlexeyAB/darknet/blob/master/include/darknet.h
  - Python examples using the C API:
    - https://github.com/AlexeyAB/darknet/blob/master/darknet.py
    - https://github.com/AlexeyAB/darknet/blob/master/darknet_video.py

- C++ API: https://github.com/AlexeyAB/darknet/blob/master/include/yolo_v2_class.hpp
  - C++ example that uses C++ API: https://github.com/AlexeyAB/darknet/blob/master/src/yolo_console_dll.cpp

----

1. To compile Yolo as C++ DLL-file `yolo_cpp_dll.dll` - open the solution `build\darknet\yolo_cpp_dll.sln`, set **x64** and **Release**, and do the: Build -> Build yolo_cpp_dll
    - You should have installed **CUDA 10.2**
    - To use cuDNN do: (right click on project) -> properties -> C/C++ -> Preprocessor -> Preprocessor Definitions, and add at the beginning of line: `CUDNN;`

2. To use Yolo as DLL-file in your C++ console application - open the solution `build\darknet\yolo_console_dll.sln`, set **x64** and **Release**, and do the: Build -> Build yolo_console_dll

    - you can run your console application from Windows Explorer `build\darknet\x64\yolo_console_dll.exe`
    **use this command**: `yolo_console_dll.exe data/coco.names yolov4.cfg yolov4.weights test.mp4`

    - after launching your console application and entering the image file name - you will see info for each object:
    `<obj_id> <left_x> <top_y> <width> <height> <probability>`
    - to use simple OpenCV-GUI you should uncomment line `//#define OPENCV` in `yolo_console_dll.cpp`-file: [link](https://github.com/AlexeyAB/darknet/blob/a6cbaeecde40f91ddc3ea09aa26a03ab5bbf8ba8/src/yolo_console_dll.cpp#L5)
    - you can see source code of simple example for detection on the video file: [link](https://github.com/AlexeyAB/darknet/blob/ab1c5f9e57b4175f29a6ef39e7e68987d3e98704/src/yolo_console_dll.cpp#L75)

`yolo_cpp_dll.dll`-API: [link](https://github.com/AlexeyAB/darknet/blob/master/src/yolo_v2_class.hpp#L42)

```cpp
struct bbox_t {
    unsigned int x, y, w, h;    // (x,y) - top-left corner, (w, h) - width & height of bounded box
    float prob;                    // confidence - probability that the object was found correctly
    unsigned int obj_id;        // class of object - from range [0, classes-1]
    unsigned int track_id;        // tracking id for video (0 - untracked, 1 - inf - tracked object)
    unsigned int frames_counter;// counter of frames on which the object was detected
};

class Detector {
public:
        Detector(std::string cfg_filename, std::string weight_filename, int gpu_id = 0);
        ~Detector();

        std::vector<bbox_t> detect(std::string image_filename, float thresh = 0.2, bool use_mean = false);
        std::vector<bbox_t> detect(image_t img, float thresh = 0.2, bool use_mean = false);
        static image_t load_image(std::string image_filename);
        static void free_image(image_t m);

#ifdef OPENCV
        std::vector<bbox_t> detect(cv::Mat mat, float thresh = 0.2, bool use_mean = false);
        std::shared_ptr<image_t> mat_to_image_resize(cv::Mat mat) const;
#endif
};
```

## Known limitations

* **TensorRT**: P7 (yolov4-p7, 1536 input) is not supported (no TensorRT 10 / 11 implementation of its 1280-channel stride-2 convolutions); yolov6n6 INT8 is about 3 AP lower (RepVGG is unfriendly to post-training quantization). Engines are tied to the GPU architecture and the TensorRT version.
* yolov4-p7 native inference at batch 8 needs more than 97 GB of GPU memory (batch 1 works).
* YOLOv14 is not included (no official COCO weights); RT-DETRv3-R101, RF-DETR XLarge / 2XLarge have no public weights or another license.
* yolov9-c trained with this repository: 52.63 AP (deploy form; 52.64 in train form) vs. 52.99 for the official weights. The official `val_dual.py` gives 52.63 on our weights, so the evaluation matches; the difference comes from the single training run.
* The converted weights keep the license of the original repositories (AGPL-3.0, GPL-3.0, Apache-2.0, ...); this repository only converts the format.

## Citation

```
@inproceedings{wang2024yolov9,
  title={{YOLOv9}: Learning What You Want to Learn Using Programmable Gradient Information},
  author={Wang, Chien-Yao and Yeh, I-Hau and Liao, Hong-Yuan Mark},
  booktitle={Proceedings of the European Conference on Computer Vision (ECCV)},
  year={2024}
}
```

```
@inproceedings{wang2023yolov7,
  title={{YOLOv7}: Trainable bag-of-freebies sets new state-of-the-art for real-time object detectors},
  author={Wang, Chien-Yao and Bochkovskiy, Alexey and Liao, Hong-Yuan Mark},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2023}
}
```

```
@InProceedings{Wang_2021_CVPR,
    author    = {Wang, Chien-Yao and Bochkovskiy, Alexey and Liao, Hong-Yuan Mark},
    title     = {{Scaled-YOLOv4}: Scaling Cross Stage Partial Network},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2021},
    pages     = {13029-13038}
}
```

```
@misc{bochkovskiy2020yolov4,
      title={YOLOv4: Optimal Speed and Accuracy of Object Detection},
      author={Alexey Bochkovskiy and Chien-Yao Wang and Hong-Yuan Mark Liao},
      year={2020},
      eprint={2004.10934},
      archivePrefix={arXiv},
      primaryClass={cs.CV}
}
```
