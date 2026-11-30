# Change log

## v1.0.0

Based on [AlexeyAB/darknet](https://github.com/AlexeyAB/darknet). Usage: [`README.md`](README.md); results: [`docs/XVER_RESULTS.md`](docs/XVER_RESULTS.md), [`docs/XVER_TRT_RESULTS.md`](docs/XVER_TRT_RESULTS.md), [`docs/XVER_SPEED.md`](docs/XVER_SPEED.md).

---

## 1. Toolchain and portability

| Item | AlexeyAB/darknet | This repository |
|---|---|---|
| CUDA / cuDNN | 11.8 / 8.9 | 12.8 or newer (CUDA 13 compiles without deprecation warnings) / 9.x |
| Language standards | compiler default / C++11 | C23 (MSVC: C17) / C++20 / CUDA C++17 |
| Compiler | GCC 11 | GCC 13 or newer (tested up to GCC 16; nvcc host GCC 14) |
| OpenCV | leftovers of the OpenCV 2 / 3 C API | the C++ API common to 4.x and 5.x only |
| CMake | 3.x | 3.19 – 4.x |
| GPU architectures | — | sm_75 – sm_120 (Turing to Blackwell) |

- Every toolchain path in the Makefile can be overridden (`CC` / `CXX` / `NVCC` / `CUDA_PATH` / `CUDNN_PATH` ...); new options `COVERAGE=1`, `SANITIZE=1`, `NCCL=1`, `TRT=10|11`.
- CMake: AVX is now enabled (bug-26); `ENABLE_TESTS` builds the CTest suite (unit tests, differential harness, benchmarks).
- No shell calls (bug-24); the code builds on Linux and Windows.

## 2. Bug fixes

"(new code)" marks bugs in code added during the upgrade; the others exist in AlexeyAB/darknet. Every fix has a regression test or a verification.

| id | Location | Problem → fix |
|---|---|---|
| bug-1 | parser.c | `weights_normalization` checked the wrong variable: per_feature / per_channel without a normalization were rejected |
| bug-2 | parser.c | `strlen` before the NULL check: segfault when `from=` is missing |
| bug-3 | parser.c | integer division by zero (SIGFPE) for networks without convolutional layers |
| bug-4 | convolutional_layer.c | wrong size passed to `binarize_weights`: out-of-bounds access in CPU xnor |
| bug-5 | lstm / conv_lstm | `l.delta` never allocated: NULL dereference in CPU training |
| bug-6 | parser.c `[empty]` / `[silence]` | output / delta shared with the previous layer: double free at exit |
| bug-7 | parser.c / network.c | GPU workspace of size 0 allocated with `xcalloc` and freed with `cudaFree` |
| bug-8 | activations.c | RELU6 missing on the CPU (output 0) |
| bug-9 | gemm.c `forward_maxpool_layer_avx` | stride 1, size ≥ 3 checked only lane 0: **CPU SPP (maxpool 5 / 9 / 13) was wrong**, 6 of 9 YOLO models differed between CPU and GPU |
| bug-10 | reorg3d reverse | division by zero; now the exact inverse of the forward |
| bug-11 | region_layer.c | flatten / softmax chosen at compile time (`#ifndef GPU`): wrong when a GPU build runs on the CPU |
| bug-12 | — | withdrawn (an uninitialized test buffer, see bug-15) |
| bug-13 | col2im / im2col `_ext` kernels | launched without the stream: race with darknet's non-blocking stream |
| bug-14 | CPU OpenMP | data races in maxpool backward, scale_channels backward and weighted shortcut → parallelized over the reduction target (deterministic) |
| bug-15 | dark_cuda.c | `cuda_make_array(NULL)` returned uninitialized memory → zeroed |
| bug-16 | gru_layer.c | sub-layer cuDNN workspace size not reported: out-of-bounds writes with cuDNN 9 |
| bug-17 | CPU batch norm | bias gradients of layers with BN were never computed on the CPU |
| bug-18 | CPU conv backward | `col2im_cpu_ext` cleared `state.delta` first, **erasing the gradients accumulated by shortcut / route** (CPU training of every skip-connection network) |
| bug-19 | FP16 backward-data | `state.delta` overwritten instead of accumulated when `loss_scale ≠ 1` |
| bug-20 | CPU forward | delta cleared with `scal(0)` kept NaNs → `fill` |
| bug-21 | coord_conv_kernel | wrong GPU write position, no bounds check |
| bug-22 | CPU `fix_nan_and_inf` | 1/i is Inf for i = 0 |
| bug-23 | — | withdrawn (dead code) |
| bug-24 | data.c / detector.c / yolo_layer.c | bad labels logged with `system("echo ...")`: shell injection, not available on Windows → written to a file |
| bug-25 | maxpool_depth, `gemm_nn_fast` | loop variables declared outside `omp parallel for` (data race, ~80 % crashes at -O0) |
| bug-26 | CMakeLists.txt | `IS_X86` evaluated before `project()`: CMake builds on Linux never used AVX |
| bug-27 | `validate_detector` | `fprintf(NULL)` when `fopen` fails |
| bug-28 | gru_layer.c | empty CPU backward; update touched unallocated sub-layers |
| bug-29 | parser.c | `l.train` set only for some layers: connected / rnn / gru / lstm / local / implicit were never updated on the CPU |
| bug-30 | convolutional_layer.c | `binary=1` implemented on the GPU only |
| bug-31 | activations.h / compiler flags | vectorized `expf` overflows to NaN under `-ffast-math`: SiLU models (yolov7) lost 18 AP on the CPU |
| bug-32 | XNOR bit-packed inference | only the first image of the batch was computed |
| bug-33 | GPU XNOR bit path | results off by up to 7.6 from the exact reference (CPU 5.6e-7) |
| bug-34 | `copy_cudnn_descriptors` | the batch-1 network of the in-training mAP reused the training batch's cuDNN algorithms / workspace |
| bug-35 | `validate_detector_map` | out-of-bounds read without detections, AP = −nan |
| bug-36 | cost / detection / region / gaussian_yolo | only `[yolo]` applied loss_scale; the gradients of the other loss layers were loss_scale times too small |
| bug-37 | connected / shortcut / conv_lstm / conv | gradient clipping bounds not scaled by loss_scale |
| bug-38 | softmax_layer.c | loss_scale applied twice for softmax + cost |
| bug-39 | non-cuDNN GPU batch norm | biased variance used as the unbiased one |
| bug-40 | batch norm | batch mean / variance accumulated in float (N up to 10⁶) → double |
| bug-41 | (new code) | the bug-37 fix set loss_scale = 0 in rnn / lstm / gru sub-layers, clipping delta to 0 |
| bug-42 | `resize_yolo_layer` | `l->output` reallocated into `embedding_output`: dangling pointer |
| bug-43 | `resize_implicit_layer` | empty function: out-of-bounds access in batched rect inference |
| bug-44 | `resize_convolutional_layer` | a larger batch at the same size kept the small buffers: cuDNN out-of-bounds |
| bug-45 | `[activation]` layer | mish output 0, wrong swish gradient, no resize support |
| bug-46 | `space_to_depth_kernel` (P6 ReOrg) (new code) | ignored the 2D grid of `cuda_gridsize()`: at 1280 input with ≥ 7 images per forward most of the input was stale data |
| bug-47 | `[local_avgpool]` backward (GPU; CPU aligned to it) | not the adjoint of the forward; now the exact adjoint (needed by the YOLOv9 ADown). Training results of existing cfgs with `[local_avgpool]` change |
| bug-48 | `[yolo_af]` box extraction (new code) | the count used `z > logit(thresh)`, the extraction `sigmoid(z) > thresh`: near the threshold more boxes could be extracted than counted (out-of-bounds write) → both use the logit test |

Also fixed: `detector valid -thresh` was consumed by the generic argument parser and never applied (always 0.001); `DARKNET_RECT_INFER_BATCH` accepted only 1 (now any k).

## 3. CPU and GPU alignment

The GPU implementation is the reference; features that existed only on the GPU were added to the CPU and semantic differences removed: gru / lstm / crnn / conv_lstm, deformable conv, binary / xnor (including bit-packed inference), coordconv, antialiasing, activations, fix_nan. Result: for 156 layer cfgs the CPU equals the GPU in 309 / 312 cases (the remaining 3 are random numbers / ties); the per-layer outputs of 9 YOLO models match within 1e-3.

## 4. New features

### 4.1 Mixed precision training
`[net] mixed_precision=1`: FP16 Tensor Core training with a dynamic loss scale (halved and the update skipped on overflow, doubled when stable), `mixed_precision_start`, `loss_scale`, `loss_scale_growth_interval`. Loss scaling errors of AlexeyAB/darknet fixed (bug-36 – 38, 41).

### 4.2 Official YOLOv7 training
- **Tools** (`tools_upgrade/`): `yolov7_pt2darknet.py` (official `.pt` / yaml → cfg + weights, deploy or train form), `yolov7_make_train_cfg.py` (official hyp → `[net]`), `yolov7_reparam.py` (train → deploy), `yolov7_darknet2pt.py`, `yolov7_pt_state2darknet.py`, `yolov7_make_lists.py`.
- **Layers / options**: `[space_to_depth]` (ReOrg), `[scale_channels] op=add` (ImplicitA), `[yolo] aux=1` (IAuxDetect auxiliary head), swish / mish fixes in `[activation]`.
- **Official evaluation**: `detector valid -nms 0.65 -greedy_nms -max_det 300 -rect 32` (official load_image + letterbox, rect batches by aspect ratio).
- **OTA / AuxOTA loss** (`[yolo] loss=ota`, `src/yolo_ota.c`): find_3 / 5_positive, SimOTA dynamic k, CIoU, per-level balance, lead-guided aux; GPU implementation.
- **Official augmentation** (`[net] yolov7_aug=1`, `src/yolov7_data.cpp`): mosaic / mosaic9, mixup, paste_in, random perspective, HSV, flip; polygon labels use their bounding box; decoded-image cache (`aug_cache`), label cache, batches shared by all loader threads.
- **Official BN and optimizer**: `bn_eps` / `bn_momentum`, `v7_optimizer=1` (SGD nesterov, three parameter groups, accumulate and weight decay scaling with nbs 64, warmup, cosine), the official LR schedule lagging one epoch (`v7_lr_lag=1`), ModelEMA, `.v7state` with momentum / EMA / counters for resuming.
- **Per-epoch test** (`v7_test`): as in the official train.py (EMA, rect batch 2 × per-GPU batch, conf 0.001, NMS 0.6, `ap_per_class`, fitness); `<name>_results.txt`, `_best.weights` / `_best.txt` / `_best_epNNN.weights`; standalone `detector v7test`.

### 4.3 Multi-GPU DDP + SyncBN
One process with one thread per GPU; gradients are summed and every GPU applies the same update (official DDP semantics); `[net] sync_bn=1`. Backends (`DARKNET_DDP`): p2p (default, copy-engine ring all-reduce, no NCCL needed, deterministic and bitwise identical on every GPU), host, nccl.

### 4.4 Reparameterization (experimental)
- **RepOpt** (`yolov7_repopt.py`, `[convolutional] repopt=1`): a single 3×3 conv with gradient multipliers, equivalent to constant-scale multi-branch training.
- **RepConv alternatives** (`yolov7_pt2darknet.py --variant`): QARepVGG, OREPA, PBConv, RefConv; `[convolutional] wgen=orepa|refconv` (kernel generated from a parameter tensor before the forward, gradients mapped back), `kmask=`, `bias=0`.

### 4.5 Speed
- Evaluation: per-class NMS sorts only candidates of the same class, rect batches loaded in parallel and inferred as one batch, post-processing pipeline, fused epilogue, CUDA graphs (batch ≤ 2), no needless host uploads on resize (yolov7-tiny val2017: 41.7 → 251.8 img/s, same AP).
- Training: pinned double-buffered minibatches, sparse OTA gradient merging and scratch reuse, decoded-image cache.

### 4.6 Diagnostics
Environment variables: `DARKNET_VALID_TIME`, `DARKNET_STEP_TIME`, `DARKNET_OTA_TIME`, `DARKNET_LAYER_PROF`, `DARKNET_PROF`, `DARKNET_RESIZE_TIME`, `DARKNET_DUMP_TRAIN`, `DARKNET_TF32`, `V7AUG_SEED` / `V7AUG_PROF`. Step-by-step comparison with the official PyTorch code: `yolov7_compare_forward.py`, `yolov7_compare_loss.py` (loss and per-layer delta), `yolov7_compare_train.py` (multi-step training, parameters and EMA, with DDP / SyncBN / accumulate / mixed precision), `yolov7_aug_stats.py`, `yolov7_ref_run.py` (runs the unmodified official code, e.g. on batches produced by darknet).

### 4.7 Official YOLOv9 training
- **Layers**: `[yolo_af]` (one level of DDetect / DualDDetect: DFL reg_max 16, cell-center anchors, sigmoid classes, detection output, resize), `[silence]` as layer 0 copies the network input (PGI branch from the image); ADown = `[local_avgpool]` 2/1/0 + route groups, CBLinear = one 1×1 conv per segment, CBFuse = upsample + shortcut.
- **TAL loss** (`[yolo_af] loss=tal`, `src/yolo_tal.c`): TaskAlignedAssigner (topk 10, α 0.5, β 6), BCE / CIoU / DFL, separate assignment per branch of the dual head, auxiliary × 0.25.
- **Augmentation** (`[net] aug_style=yolov9`): the YOLOv9 dataloader differences (shuffled mosaic indices, Beta(32, 32) mixup, new copy_paste, scale U(1 ± s), ar_thr 100, duplicate labels removed, box clipping), `aug_albumentations` (Blur / MedianBlur / ToGray / CLAHE at 1 % each), `close_mosaic`.
- **Optimizer**: `v7_lr_schedule=linear`, `v7_accumulate=since`, `v7_clip_grad` (clip_grad_norm_).
- **Per-epoch test**: with `aug_style=yolov9` the YOLOv9 val.py metric (YOLOv5 process_batch matching, AP sentinel 1.0, smoothed-F1 P / R); `detector v7test -metric v9`.
- **Tools**: `yolov9_pt2darknet.py` (.pt / yaml → cfg + weights, train or deploy form), `yolov9_darknet2pt.py` (the reverse, for reparameterization), `yolov7_make_train_cfg.py --style yolov9`, `yolov9_compare_forward / loss / train.py`, `yolov9_aug_check.py`, `yolov9_ref_run.py`.

### 4.8 Cross-version inference (216 official models)
- **Converters** (`tools_xver/`): `ultra2darknet.py` (ultralytics and forks, official YOLOv9), `v52darknet.py` (YOLOv5 v7.0, ultralytics/yolov3, Scaled-YOLOv4), `yolov62darknet.py`, `rtdetr2darknet.py` (RT-DETR v1 / v2, D-FINE, DEIM, DEIMv2, RT-DETRv4, EdgeCrafter), `ultrartdetr2darknet.py`, `rtv32darknet.py` (Paddle `.pdparams`), `rfdetr2darknet.py`; shared `xv_emit.py` (BN fused in float64), `fx2darknet.py` (torch.fx graph → darknet layers), `xv_tfm.py` (transformer blocks), `xv_vit.py` (ViT: 2D RoPE, register / storage tokens, LayerScale, SwiGLU, window attention).
- **Layers**: `[attention]` (q / k / v channel segments, area / window groups, FA2 / cuDNN / generic backends chosen per layer), `[xv_matmul]` `[xv_softmax]` `[xv_reduce]` `[xv_norm]` `[xv_moe]` `[xv_const]` `[xv_pad]` `[xv_eltwise]` `[xv_flatcat]` `[xv_topk]` `[xv_gather]` `[xv_ctopk]` `[xv_msda]` `[xv_resize]` `[xv_slice]` `[xv_detr]`; `[yolo_af] reg_max= topk=`; activations gelu_erf / hard_swish / hard_sigmoid; `[net] xv_*` preprocessing (letterbox / stretch, cv2 / PIL / torch interpolation, shrink, mean / std, COCO class map).
- **Verification**: `tools_xver/verify.py` (download → conversion → layer-by-layer comparison → official AP → darknet AP), `check_forward.py`, `ref_eval.py` (the val / eval code of each official repository), `bench_attention.py`.

### 4.9 C++ TensorRT export
- **`src/xv_trt.cpp`**: darknet cfg → TensorRT C++ `INetworkDefinition` (convolution, route / shortcut including multi-input, pooling, upsample, space_to_depth, `[attention]`, every `xv_*` layer; `[xv_msda]` / `[xv_moe]` as IPluginV3 plugins); the detection layers are still run by darknet. The same source builds with `TRT=10` / `TRT=11`; `darknet trt build` / `trt calib`, `detector valid -trt <engine>`, `detector test -trt <engine>`.
- **Precisions**: FP32, TF32, FP16 (attention logits / softmax and q / k projections in FP32, constants clamped to ±65504), INT8 (explicit Q / DQ; implicit INT8 on TensorRT 10 when the explicit graph has no implementation; quantization level chosen by AP; TensorRT 10 INT8 tactics timed at the max batch and checked for batch consistency).
- **Automatic fallbacks**: strided convolutions as stride 1 + slice, smaller max batch, weakly typed network on TensorRT 10, 16 GB workspace.
- **Validation tools**: `verify.py --stages trt`, `bench_matrix.py` (AP at inference batch 1 / 8), `bench_times.py` (sequential pre-processing / inference / post-processing / total), `bench_models.py --batch 1,8` (attention backends).
- `DARKNET_VALID_BATCH`: batched inference for the stock (non-rect) evaluation protocol.

## 5. Verification

**Inference.** The forward of the 7 official YOLOv7 deploy weights and the 6 `*_training.pt` matches PyTorch within 5e-5 (FP32). val2017 AP / AP50 with the official protocol:

| Model | darknet | official |
|---|---|---|
| yolov7-tiny | 37.48 / 55.24 | 37.4 / 55.2 |
| yolov7 | 51.23 / 69.75 | 51.2 / 69.7 |
| yolov7x | 52.97 / 71.11 | 52.9 / 71.1 |
| yolov7-w6 | 54.59 / 72.30 | 54.6 / 72.3 |
| yolov7-e6 | 55.94 / 73.52 | 55.9 / 73.5 |
| yolov7-d6 | 56.31 / 73.83 | 56.3 / 73.8 |
| yolov7-e6e | 56.81 / 74.35 | 56.8 / 74.4 |

**Training equivalence.**
- Loss and per-layer gradients vs. the official ComputeLossOTA / ComputeLossAuxOTA: relative error ≤ 1e-6 (tiny / yolov7 / yolov7x / w6 / e6e, random and trained weights).
- Full training steps: P5 and w6 (1280, batch 2 / 8 / 16, with accumulate, 2-GPU DDP + SyncBN) give the same parameter updates as the official code (error ≤ 5e-5, update ratio 1.0000).

**Training from scratch** (COCO train2017, official hyp, total batch 128, val2017 official protocol, EMA):

| Model | Setup | darknet best / final | official weights (same protocol) |
|---|---|---|---|
| yolov7-tiny | 1 GPU × 128 | 37.80 / 37.78 | 37.48 |
| yolov7 | 4 GPUs × 32, SyncBN | 50.95 / 50.95 | 51.23 |
| yolov7x | 4 GPUs × 32, SyncBN | 52.88 / 52.83 | 52.96 |
| yolov7-w6 | 4 GPUs × 32 (subdivisions 4), SyncBN, 1280 | 54.72 / 54.72 | 54.59 |

**YOLOv9.**
- Inference: head outputs of gelan-c / yolov9-c / yolov9-c-converted match PyTorch within 2.7e-4; val2017 AP / AP50 gelan-c 52.54 / 69.53 (official 52.5 / 69.5), yolov9-c 52.99 / 70.32 (53.0 / 70.3).
- Loss: per-layer delta vs. the official loss_tal / loss_tal_dual within 2.3e-5; training steps: parameters within 3e-4 after 12 steps (1 GPU), 8.6e-6 / 4.8e-5 with 2-GPU DDP + SyncBN.
- Augmentation: copy_paste and albumentations pixel-identical to the official functions; matching statistics over 8000 samples. Reparameterization: the darknet → PyTorch round trip is exact; the deploy forward matches the official yolov9-c-converted.
- 500-epoch training (COCO train2017, hyp.scratch-high, total batch 128, SyncBN, EMA; official val.py protocol: rect batch 32, conf 0.001, NMS 0.7, max_det 300):

  | Model | Setup | darknet best / final | deploy form (best) | official |
  |---|---|---|---|---|
  | gelan-c | 2 GPUs × 64 | 52.55 (epoch 489) / 52.27 | 52.55 / 52.27 | 52.5 |
  | yolov9-c | 4 GPUs × 32 (subdivisions 2) | 52.64 (epoch 493) / 52.34 | 52.63 / 52.34 | 53.0 |

  The official `val_dual.py` gives 52.63 for our yolov9-c weights converted back to PyTorch (darknet: 52.64), so the evaluation matches; the difference to the official weights comes from the single training run.

**Cross-version inference and TensorRT.** All 216 converted models: COCO val2017 AP within ±0.065 of the official evaluation. TensorRT (215 models × TensorRT 10 / 11 × 4 precisions × inference batch 1 / 8): FP32 / TF32 / FP16 within 0.062 AP of darknet; INT8: 428 of 430 per batch size within 3 AP of darknet (yolov6n6 about −3.0); AP at batch 1 and batch 8 differs by at most 0.033.

## 6. Known limitations

- The YOLOv9 per-epoch test equals the official val.py, but `detector valid` + pycocotools gives the final AP (they differ by about 0.1 – 0.5).
- FP16 (`CUDNN_HALF`) training is not bitwise reproducible (cuDNN algorithms and atomics).
- Non-cuDNN GPU build: `t_isonb_conv_antialias` occasionally differs (also in AlexeyAB/darknet, about 1 in 7 runs).
- P6 at 1280 input runs out of memory with 32 images per batch; use `-rect_infer_batch 1` (or a small k) for the rect evaluation.
- When training fills the GPU memory (e.g. yolov7x with 32 images per GPU uses 86 GB), reduce `v7_test_infer_batch` for the per-epoch test.
- Mixed precision, YOLOv7 / YOLOv9 training, DDP and the TensorRT export are verified on Linux.
- TensorRT: P7 (yolov4-p7) is not supported; engines must be built for the target GPU and TensorRT version. yolov4-p7 native inference at batch 8 needs more than 97 GB of GPU memory.
- Not included: YOLOv14 (no official COCO weights), RT-DETRv3-R101 and RF-DETR XLarge / 2XLarge (no public weights or another license), the old RF-DETR Large (P3 / P5 projector).
