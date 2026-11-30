#!/usr/bin/env bash
# Build dn_bench (or another benchmark source) against the object files of a Makefile-built darknet tree
# (upstream darknet or this fork).
# usage: build_bench_make.sh <darknet-src-dir> <gpu 0|1> <out-exe> [extra defines]
# (the CMake build with -DENABLE_TESTS=ON builds dn_bench itself; this script is for Makefile builds.)
# BENCH_SRC selects the source (default tests/bench/dn_bench.c, e.g. dn_layerbench.c / dn_microbench.c);
# extra compile / link flags: BENCH_CFLAGS (default -O3), BENCH_LDFLAGS.
# Environment (GPU builds only):
#   CUDA_PATH            CUDA toolkit prefix (default /usr/local/cuda)
#   CUDNN_PATH           cuDNN prefix with include/ and lib64/ or lib/ (default $CUDA_PATH)
#   NCCL_PATH            NCCL prefix; used when the tree was built with NCCL=1 (default: system libnccl)
#   CUDA_DRIVER_LIB_DIR  optional extra directory with libcuda.so (default: $CUDA_PATH/lib64/stubs)
# OpenCV flags come from pkg-config (OPENCV_PC, default opencv4, then opencv5; set PKG_CONFIG_PATH if needed).
set -euo pipefail
SRC=$1; GPU=$2; OUT=$3; shift 3; DEFS="$*"
HERE=$(cd "$(dirname "$0")" && pwd)
OBJS=$(ls "$SRC"/obj/*.o | grep -v '/darknet\.o$' | grep -v 'yolo_console_dll')
CV=$(pkg-config --cflags --libs "${OPENCV_PC:-opencv4}" 2>/dev/null || pkg-config --cflags --libs opencv5 2>/dev/null || true)
GPUL=""; GPUI=""; RPATH=""
if [ "$GPU" = 1 ]; then
  CUDA_PATH=${CUDA_PATH:-/usr/local/cuda}; CUDNN_PATH=${CUDNN_PATH:-$CUDA_PATH}
  GPUI="-DGPU -DCUDNN -I$CUDA_PATH/include -I$CUDA_PATH/targets/x86_64-linux/include -I$CUDNN_PATH/include"
  GPUL="-L$CUDA_PATH/lib64 -L$CUDA_PATH/lib -L$CUDNN_PATH/lib64 -L$CUDNN_PATH/lib"
  [ -n "${CUDA_DRIVER_LIB_DIR:-}" ] && GPUL="$GPUL -L$CUDA_DRIVER_LIB_DIR"
  GPUL="$GPUL -L$CUDA_PATH/lib64/stubs -lcuda -lcudart -lcublas -lcurand -lcudnn"
  RPATH="-Wl,-rpath,$CUDA_PATH/lib64 -Wl,-rpath,$CUDNN_PATH/lib64 -Wl,-rpath,$CUDNN_PATH/lib"
  # trees built with NCCL=1 (src/ddp.c calls NCCL) also need libnccl
  if [ -f "$SRC/obj/ddp.o" ] && nm -u "$SRC/obj/ddp.o" 2>/dev/null | grep -q nccl; then
    if [ -n "${NCCL_PATH:-}" ]; then GPUL="$GPUL -L$NCCL_PATH/lib -lnccl -Wl,-rpath,$NCCL_PATH/lib"; else GPUL="$GPUL -lnccl"; fi
  fi
fi
gcc ${BENCH_CFLAGS:--O3} -I"$SRC/include" -I"$SRC/src" $GPUI $DEFS -c "${BENCH_SRC:-$HERE/dn_bench.c}" -o "$OUT.o"
g++ ${BENCH_LDFLAGS:-} -o "$OUT" "$OUT.o" $OBJS $GPUL $CV -lgomp -lm -pthread $RPATH
rm -f "$OUT.o"
echo "built $OUT"
