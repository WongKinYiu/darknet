#!/usr/bin/env bash
# xver builds of this repository. usage: tools_xver/build.sh <gpu16|gpu32|cpu|dev<X>|dev<X>32> [jobs]
#   gpu16: GPU + cuDNN + FP16 inference + OpenCV (the release build), objects in ./obj, binaries in the repo root
#   gpu32: GPU + cuDNN without FP16 (forward checks), cpu: CPU only (AVX + OpenMP),
#   dev<X>: gpu16 in build_xver/dev<X>, dev<X>32: gpu32 in build_xver/dev<X>32 (development copies)
#   TRT=10 | 11 (environment): with the TensorRT export (darknet trt build, detector valid -trt)
# gpu32 / cpu build into build_xver/<kind>/ (objects and binaries).
#
# Toolchain locations (environment, defaults under the work directory XVER_ROOT = the parent of the repository):
#   XVER_ENV         CUDA toolkit + cuDNN environment ($XVER_ROOT/env: bin/nvcc, targets/x86_64-linux, opt/cudnn)
#   XVER_CUDA        CUDA_PATH ($XVER_ENV/targets/x86_64-linux)
#   XVER_CUDNN       cuDNN root ($XVER_ENV/opt/cudnn)
#   XVER_NVRTC_INC   NVRTC headers (those of the nvidia-cuda-nvrtc wheel in $XVER_ROOT/env_torch)
#   XVER_TRT_INC     TensorRT headers ($XVER_ROOT/trt/oss_<release>/include)
#   XVER_TRT_LIBDIR  TensorRT libraries (the tensorrt_libs of the pip environment $XVER_ROOT/trt/env_trt<TRT>)
set -e
K=${1:-gpu16}; J=${2:-32}
cd "$(dirname "$0")/.."
R=${XVER_ROOT:-$(dirname "$(pwd)")}
E=${XVER_ENV:-$R/env}
T=${XVER_CUDA:-$E/targets/x86_64-linux}
CUDNN=${XVER_CUDNN:-$E/opt/cudnn}
NVRTC_INC=${XVER_NVRTC_INC:-$R/env_torch/lib/python3.12/site-packages/nvidia/cuda_nvrtc/include}
export PATH=$E/bin:$PATH PKG_CONFIG_PATH=$E/lib/pkgconfig
TRTV=""
if [ -n "${TRT:-}" ]; then   # TRT=10 | 11: the TensorRT export (pip tensorrt-cu12 libraries + the OSS headers of that release)
  case $TRT in 10) TV=v10.16;; 11) TV=v11.4;; *) echo "TRT: 10 or 11"; exit 2;; esac
  TRTV="TRT=$TRT TRT_INC=${XVER_TRT_INC:-$R/trt/oss_$TV/include} TRT_LIBDIR=${XVER_TRT_LIBDIR:-$R/trt/env_trt$TRT/lib/python3.12/site-packages/tensorrt_libs}"
fi
COMMON="NVRTC_INC=$NVRTC_INC OPENCV=1 AVX=1 OPENMP=1 LIBSO=1 CUDA_PATH=$T CUDA_LIBDIR=$T/lib CUDNN_PATH=$CUDNN CUDNN_LIBDIR=$CUDNN/lib NVCC=$E/bin/nvcc"
case $K in
  gpu16) make -j$J GPU=1 CUDNN=1 CUDNN_HALF=1 $COMMON ;;
  gpu32|cpu|dev*)
    D=build_xver/$K; mkdir -p $D/obj
    case $K in gpu32|dev*32) F="GPU=1 CUDNN=1 CUDNN_HALF=0";; dev*) F="GPU=1 CUDNN=1 CUDNN_HALF=1";; *) F="GPU=0 CUDNN=0";; esac
    make -j$J $F $COMMON $TRTV OBJDIR=./$D/obj/ EXEC=$D/darknet LIBNAMESO=$D/libdarknet.so APPNAMESO=$D/uselib ;;
  *) echo "usage: $0 <gpu16|gpu32|cpu|dev<X>|dev<X>32>"; exit 2 ;;
esac
