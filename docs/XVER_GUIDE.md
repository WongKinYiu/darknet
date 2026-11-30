# Cross-version inference and TensorRT export

The official PyTorch / Paddle weights of 22 detector families (YOLOv3 – YOLO26, the RT-DETR series, D-FINE / DEIM / DEIMv2, RF-DETR, EdgeCrafter, ...) are converted to darknet `.cfg` + `.weights` and run with darknet's own code; attention layers use the fastest flash attention backend of the GPU. Every model is verified twice: a layer-by-layer forward comparison with the official code on the same input, and the COCO val2017 AP compared with the official evaluation (the val / eval code of the official repository, scored with pycocotools). Results: [`XVER_RESULTS.md`](XVER_RESULTS.md), TensorRT: [`XVER_TRT_RESULTS.md`](XVER_TRT_RESULTS.md), speed: [`XVER_SPEED.md`](XVER_SPEED.md).

---

## 1. Conversion

The converters are in `tools_xver/`; they need the official repository of the model (to unpickle and build it) and PyTorch:

| Family | Converter | Example |
|---|---|---|
| ultralytics (YOLOv3u / v5u / v8 / v9u / v10u / 11 / 12 / 26) and forks (YOLOv10 THU, YOLOv12, YOLOv13, YOLO-Master) | `ultra2darknet.py` | `ultra2darknet.py <repo> yolo11n.pt out.cfg out.weights` |
| YOLOv9 / GELAN official (WongKinYiu) | `ultra2darknet.py --loader v5` | |
| YOLOv5 v7.0, ultralytics/yolov3, Scaled-YOLOv4 | `v52darknet.py` | |
| YOLOv6 (meituan) | `yolov62darknet.py --shrink N` | |
| RT-DETR v1 / v2, D-FINE, DEIM, DEIMv2, RT-DETRv4, EdgeCrafter | `rtdetr2darknet.py --config <yml>` | `rtdetr2darknet.py ref/DEIMv2 deimv2-s.pth out.cfg out.weights --config configs/deimv2/deimv2_dinov3_s_coco.yml` |
| RT-DETR (ultralytics, HGNet) | `ultrartdetr2darknet.py` | |
| RT-DETRv3 (PaddleDetection `.pdparams`) | `rtv32darknet.py --config <v1 PyTorch yml>` | the parameters are mapped onto the RT-DETR v1 PyTorch graph, then converted |
| RF-DETR | `rfdetr2darknet.py --variant RFDETRNano` | |
| YOLOv3 / YOLOv4 (AlexeyAB cfgs) | no conversion needed | |

`tools_xver/models.py` registers every model (weights URL, converter arguments, evaluation protocol); `tools_xver/verify.py <model or group>` runs download → conversion → forward comparison → official AP → darknet AP, `verify.py --table` prints the result table.

The header comment of a converted `.cfg` gives the `detector valid` arguments of its evaluation protocol; the preprocessing (letterbox / stretch, interpolation, mean / std, class ids) is in the `xv_*` options of `[net]` and is applied by `detector valid` / `detector test` automatically.

### Tool paths

The tools find their data through environment variables (defaults in `tools_xver/xv_paths.py`):

| Variable | Meaning | Default |
|---|---|---|
| `XVER_ROOT` | work directory with `weights_xver/` (converted models, engines), `weights/`, `results/`, `ref_xver/` (official repositories), `xver_assets/` (COCO), `trt/` | the parent directory of the repository |
| `XVER_PY` | Python with PyTorch (converters, forward / TensorRT checks, official evaluations) | `$XVER_ROOT/env_torch/bin/python` |
| `XVER_PY_EVAL` | Python with pycocotools for `tools_upgrade/coco_eval.py` | `$XVER_ROOT/env/bin/python` |
| `XVER_PY_PADDLE` | Python with PaddlePaddle (RT-DETRv3 reference evaluation) | `$XVER_ROOT/env_paddle3/bin/python` |
| `XVER_LD_PATH` | `LD_LIBRARY_PATH` for darknet (CUDA / cuDNN libraries) | `$XVER_ROOT/env/lib:$XVER_ROOT/env/opt/cudnn/lib` |
| `XVER_BASELINE_DARKNET`, `XVER_BASELINE_LD_PATH` | an AlexeyAB/darknet build (reference for the native YOLOv3 / YOLOv4 cfgs) | `$XVER_ROOT/baseline_src/darknet` |

`tools_xver/build.sh <gpu16|gpu32|cpu|devX|devX32>` (with `TRT=10|11`) wraps `make` with `XVER_ENV` (CUDA + cuDNN toolchain), `XVER_CUDA`, `XVER_CUDNN`, `XVER_NVRTC_INC`, `XVER_TRT_INC`, `XVER_TRT_LIBDIR`.

## 2. Evaluation protocols (`detector valid` arguments)

| Family | Arguments | Notes |
|---|---|---|
| ultralytics (NMS) | `-nms 0.7 -greedy_nms -max_det 300 -rect 16` | |
| ultralytics / THU end-to-end (one2one) | `-max_det 300 -rect 16` (THU: also `-thresh 0`) | `[yolo_af] topk=` in the cfg |
| YOLOv5 / v3 repositories | `-nms 0.65 -greedy_nms -max_det 300 -rect 32` | |
| Scaled-YOLOv4 | `-nms 0.65 -greedy_nms -max_det 300 -rect 8` | |
| YOLOv9 / GELAN official | `-nms 0.7 -greedy_nms -max_det 300 -rect 32` | |
| YOLOv6 | `-thresh 0.03 -nms 0.65 -greedy_nms -max_det 300 -rect 32` | |
| DETR families | `-thresh 0 -max_det 300 -rect 32` | top-300 (query, class) pairs, no NMS |
| RT-DETR (ultralytics) | `-thresh 0.001 -max_det 300 -rect 32` | |

`-rect N`: rect inference with images sorted by aspect ratio, N images per shape (as in the official val code); `DARKNET_RECT_INFER_BATCH=k` lowers the inference batch to save memory.

## 3. New darknet layers and options

| Layer / option | Purpose |
|---|---|
| `[attention]` | scaled dot-product attention; q / k / v can come from channel segments of different layers; `area=` splits the tokens into independent groups (YOLOv12 area attention, RF-DETR window attention) |
| `[xv_matmul]` `[xv_softmax]` `[xv_reduce]` `[xv_norm]` (layer / rms / group) `[xv_moe]` | general tensor ops, LayerNorm / RMSNorm, mixture of experts (YOLOv13, YOLO-Master) |
| `[xv_const]` `[xv_pad]` `[xv_eltwise]` (sigmoid / inv_sigmoid / exp / sin / clamp / add / sub / mul) `[xv_flatcat]` | DETR constants (anchors, position embeddings, queries) and element-wise ops |
| `[xv_topk]` `[xv_gather]` `[xv_ctopk]` | two-stage query selection, token reordering (windowing) |
| `[xv_msda]` | multi-scale deformable attention (bilinear / discrete) |
| `[xv_resize]` `[xv_slice]` | bilinear resize (align_corners=False), token ranges back to H×W |
| `[xv_detr]` | DETR output (top K (query, class) pairs) |
| `[yolo_af] reg_max= topk=` | anchor-free head (DFL), NMS-free head |
| activations `gelu_erf` `hard_swish` `hard_sigmoid`; `[maxpool] xv_zero_pad`; `[space_to_depth] reverse=1` | |
| `[net] xv_resize xv_interp xv_mean xv_std xv_class_map ...` | the preprocessing of each official evaluation |

`src/xv_api.c` provides a C API (`xv_load` / `xv_forward` / `xv_layer_output` ...) used by the comparison tools through ctypes.

## 4. Flash attention backends

`[attention]` has three GPU backends; the first forward times every layer (and token count) and picks the fastest:

| Backend | | Default use |
|---|---|---|
| `fa2` | FA2-class FP16 mma.sync (m16n8k16) kernel, head_dim 16 – 128 | SM80+ (Ampere, Ada, Blackwell SM120) |
| `cudnn` | cuDNN fused SDPA (cudnn-frontend, loaded at run time) | SM90 / SM100 |
| `generic` | FP32, any GPU | reference, debugging |

`DARKNET_ATTN_BACKEND=fa2|cudnn|generic` forces a backend, `DARKNET_ATTN_VERBOSE=1` prints the choice and time of every layer. On SM120, FA2 is fastest for the short sequences of detectors (head_dim 8 – 48, ≤ 400 tokens) and cuDNN for long ViT sequences (1 600 – 2 000 tokens, head_dim 64).

## 5. C++ TensorRT export

`src/xv_trt.cpp` builds a TensorRT engine from a darknet `.cfg` + `.weights` with the TensorRT C++ API. The network is built up to the detection layers; the detection layers, decoding, NMS and JSON output are still done by darknet, so the TensorRT AP uses the same pre- and post-processing as darknet. The same source supports TensorRT 10.x and 11.x:

```bash
# build with the TensorRT headers + libnvinfer: TRT=10 or TRT=11
make -j GPU=1 CUDNN=1 CUDNN_HALF=1 OPENCV=1 TRT=10 TRT_INC=/path/to/TensorRT/include TRT_LIBDIR=/path/to/TensorRT/lib
# INT8 calibration (512 random COCO train2017 images; writes the amax of every convolution input and the |max| of every layer)
./darknet trt calib model.cfg model.weights calib_list.txt model.amax.txt -n 512
# engine: -precision fp32 | tf32 | fp16 | int8, -maxbatch N (default 32; 8 for 1280 models)
./darknet trt build model.cfg model.weights model.fp16.engine -precision fp16 -maxbatch 32
./darknet trt build model.cfg model.weights model.int8.engine -precision int8 -calib model.amax.txt
# inference / evaluation: the darknet command + -trt
./darknet detector test cfg/coco.data model.cfg model.weights image.jpg -trt model.fp16.engine
./darknet detector valid coco.data model.cfg model.weights -trt model.fp16.engine <the model's evaluation arguments>
```

| Precision | |
|---|---|
| FP32 / TF32 | strongly typed FP32 network; TF32 enables `BuilderFlag::kTF32` (TF32 tensor cores for convolutions / GEMM) |
| FP16 | FP16 activations; attention logits / softmax and the q / k projections stay FP32 (no overflow), constants clamped to ±65504 |
| INT8 | explicit Q / DQ: CNN convolutions INT8 (per-channel weights, per-tensor activations, amax = the 99.99th percentile of the calibration data); attention / token layers, prediction convolutions and per-channel 1×1 convolutions stay FP16. TensorRT 10: implicit INT8 (dynamic ranges) when the Q / DQ graph has no implementation; tactics timed at the max batch |

Handled automatically while building: strided convolutions rewritten as stride 1 + slice when TensorRT has no implementation, the max batch halved, a weakly typed network on TensorRT 10; the inference batch is the smaller of `DARKNET_RECT_INFER_BATCH` and the engine's max batch. Workspace limit 16 GB (`XV_TRT_WS_GB`). `tools_xver/verify.py --stages trt` builds the engines of the 4 precisions, compares their outputs with darknet and measures the AP; for INT8 the quantization level is chosen by AP (a more conservative level when the AP collapses), and TensorRT 10 INT8 engines get a batch-consistency check.

## 6. Known limitations

- YOLOv14 is not included (no official COCO weights).
- RT-DETRv3-R101 has no official weights; the old RF-DETR Large (P3 / P5 projector) and XLarge / 2XLarge (separately licensed package) are not included.
- TensorRT: P7 (yolov4-p7, 1536 input) is not supported (no TensorRT 10 / 11 implementation of its convolutions); yolov6n6 INT8 is about 3 AP lower. Engines are tied to the GPU architecture and the TensorRT version; rebuild them on another machine.
- yolov4-p7 native inference at batch 8 needs more than 97 GB of GPU memory (batch 1 works).
- DETR forward comparison: queries with almost equal scores can swap places in the top-k (rounding differences between GPU FP32 and CPU PyTorch); such models are compared order-independently (boxes matched); the AP is not affected.
- The RT-DETRv2 `*_from_paddle` weights are numerically identical to the RT-DETR v1 Paddle weights, so both give the same results.
