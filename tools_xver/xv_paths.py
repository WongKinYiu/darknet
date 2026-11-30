"""Locations used by the xver tools (no third-party imports, so any script can load it before an official repo is put
on sys.path; tools_xver/models.py re-exports these names).

XVER_ROOT is the work directory next to the repository. It holds:
  weights_xver/   downloaded checkpoints (<family dir>/), converted darknet files (dn/), TensorRT engines (trt/)
  weights/        the AlexeyAB darknet .weights of the native YOLOv3 / YOLOv4 models
  results/        evaluation output (results/xver/<model>/result.json, results/coco/<tag>/...)
  ref_xver/       clones of the official repositories (plus ref_yolov7/, ref_yolov9/)
  xver_assets/    COCO val2017 (images, instances_val2017.json) and the dataset yamls of the official evaluations
  trt/            TensorRT OSS headers, the pip TensorRT environments and the INT8 calibration image list
  env*/           the Python / toolchain environments (see the XVER_PY* variables below)
Default: the parent directory of the repository.

Environment overrides:
  XVER_ROOT              the work directory
  XVER_PY                PyTorch environment python (converters, forward / TensorRT checks, official evaluations)
  XVER_PY_EVAL           python that runs tools_upgrade/coco_eval.py (darknet evaluation with pycocotools)
  XVER_PY_PADDLE         PaddlePaddle environment python (RT-DETRv3 reference evaluation)
  XVER_LD_PATH           LD_LIBRARY_PATH for the darknet binaries (CUDA runtime and cuDNN libraries)
  XVER_BASELINE_DARKNET  the original AlexeyAB darknet binary (reference of the native YOLOv3 / YOLOv4 models)
  XVER_BASELINE_LD_PATH  LD_LIBRARY_PATH for that binary
"""
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # this repository
ROOT = os.environ.get("XVER_ROOT", os.path.dirname(REPO))
REF = f"{ROOT}/ref_xver"
ASSETS = f"{ROOT}/xver_assets"
PY = os.environ.get("XVER_PY", f"{ROOT}/env_torch/bin/python")
PY_EVAL = os.environ.get("XVER_PY_EVAL", f"{ROOT}/env/bin/python")
PY_PADDLE = os.environ.get("XVER_PY_PADDLE", f"{ROOT}/env_paddle3/bin/python")
LD_PATH = os.environ.get("XVER_LD_PATH", f"{ROOT}/env/lib:{ROOT}/env/opt/cudnn/lib")
BASELINE_DARKNET = os.environ.get("XVER_BASELINE_DARKNET", f"{ROOT}/baseline_src/darknet")
BASELINE_LD_PATH = os.environ.get("XVER_BASELINE_LD_PATH", f"{ROOT}/env_baseline/opt/cudnn/lib:{ROOT}/env_baseline/lib")
TEST_IMAGE = f"{ASSETS}/coco/images/val2017/000000000139.jpg"     # input of the forward checks
