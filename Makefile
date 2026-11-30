GPU=0
CUDNN=0
CUDNN_HALF=0
# NCCL=1 for multi-GPU DDP collectives (Linux; NCCL_PATH = prefix with include/nccl.h and lib/libnccl.so)
NCCL=0
OPENCV=0
AVX=0
OPENMP=0
LIBSO=0
ZED_CAMERA=0
ZED_CAMERA_v2_8=0

# set GPU=1 and CUDNN=1 to speedup on GPU
# set CUDNN_HALF=1 to further speedup 3 x times (Mixed-precision on Tensor Cores) GPU: Volta, Xavier, Turing, Ampere, Ada and higher
# set AVX=1 and OPENMP=1 to speedup on CPU (if error occurs then set AVX=0)
# set ZED_CAMERA=1 to enable ZED SDK 3.0 and above
# set ZED_CAMERA_v2_8=1 to enable ZED SDK 2.X

USE_CPP=0
DEBUG=0
# COVERAGE=1: gcov instrumentation (--coverage); SANITIZE=1: ASan+UBSan (CPU code)
COVERAGE=0
SANITIZE=0

# ---- toolchain (all overridable: make CC=... CXX=... NVCC=... CUDA_PATH=... CUDNN_PATH=...) ----
# Language standards: C23 / C++20 (GCC >= 13). Code is kept C17-compatible for MSVC.
C_STD ?= -std=gnu23
CXX_STD ?= -std=c++20
# CUDA: the code targets CUDA >= 13; CUDA 12.8/12.9 is also supported. nvcc host code is C++17.
CUDA_STD ?= -std=c++17
CUDA_PATH ?= /usr/local/cuda
# include/lib dirs (conda layouts use $(CUDA_PATH)/targets/x86_64-linux/include)
CUDA_INC ?= $(CUDA_PATH)/include
CUDA_LIBDIR ?= $(CUDA_PATH)/lib64
CUDNN_PATH ?= $(CUDA_PATH)
CUDNN_INC ?= $(CUDNN_PATH)/include
CUDNN_LIBDIR ?= $(CUDNN_PATH)/lib64
# host compiler used by nvcc (CUDA 12.9 supports GCC <= 14, CUDA 13.x GCC <= 15)
NVCC_CCBIN ?=

# GPU architectures. CUDA 13 dropped sm_50..sm_72, so sm_75 (Turing) is the minimum.
#   Turing 75, Ampere 80/86, Ada 89, Hopper 90, Blackwell 100 (B200) / 120 (RTX 50xx, RTX PRO 6000)
# + compute_120 PTX for forward compatibility. Use ARCH=-arch=native to build only for the local GPU.
ARCH ?= -gencode arch=compute_75,code=sm_75 \
        -gencode arch=compute_80,code=sm_80 \
        -gencode arch=compute_86,code=sm_86 \
        -gencode arch=compute_89,code=sm_89 \
        -gencode arch=compute_90,code=sm_90 \
        -gencode arch=compute_100,code=sm_100 \
        -gencode arch=compute_120,code=[sm_120,compute_120]

OS := $(shell uname)

VPATH=./src/
EXEC=darknet
OBJDIR=./obj/

ifeq ($(LIBSO), 1)
LIBNAMESO=libdarknet.so
APPNAMESO=uselib
endif

ifeq ($(USE_CPP), 1)
CC=$(CXX)
CC_STD=$(CXX_STD)
else
CC ?= gcc
CC_STD=$(C_STD) -Werror=implicit-function-declaration
endif
ifeq ($(origin CC),default)
CC=gcc
endif
ifeq ($(origin CXX),default)
CXX=g++
endif
CPP=$(CXX) $(CXX_STD)
NVCC ?= $(CUDA_PATH)/bin/nvcc
ifeq ($(origin NVCC),default)
NVCC=$(CUDA_PATH)/bin/nvcc
endif
NVCCFLAGS=$(CUDA_STD)
ifneq ($(NVCC_CCBIN),)
NVCCFLAGS+= -ccbin $(NVCC_CCBIN)
endif
# -Ofast == -O3 -ffast-math (spelled out: -Ofast is deprecated by newer compilers)
# NaN/Inf checks use the bit-pattern tests in src/dn_float.h and the activations clamp the exp
# argument, so finite-math-only is safe and keeps the vectorised expf
OPTS=-O3 -ffast-math
LDFLAGS= -lm -pthread
COMMON= -Iinclude/ -I3rdparty/stb/include -I3rdparty/cudnn_frontend/include
CFLAGS=-Wall -Wfatal-errors -Wno-unused-result -Wno-unknown-pragmas -fPIC -rdynamic

ifeq ($(DEBUG), 1)
OPTS= -O0 -g
COMMON+= -DDEBUG
CFLAGS+= -DDEBUG
else
ifeq ($(AVX), 1)
CFLAGS+= -ffp-contract=fast -mavx -mavx2 -msse3 -msse4.1 -msse4.2
endif
endif

ifeq ($(COVERAGE), 1)
OPTS= -O0 -g --coverage
LDFLAGS+= --coverage
endif
ifeq ($(SANITIZE), 1)
OPTS+= -g -fno-omit-frame-pointer -fsanitize=address,undefined
LDFLAGS+= -fsanitize=address,undefined
endif

CFLAGS+=$(OPTS)

ifneq (,$(findstring MSYS_NT,$(OS)))
LDFLAGS+=-lws2_32
endif

ifeq ($(OPENCV), 1)
COMMON+= -DOPENCV
CFLAGS+= -DOPENCV
OPENCV_PC := $(shell pkg-config --exists opencv5 && echo opencv5 || (pkg-config --exists opencv4 && echo opencv4 || echo opencv))
LDFLAGS+= `pkg-config --libs $(OPENCV_PC)`
# -isystem: do not report warnings from the OpenCV headers
COMMON+= `pkg-config --cflags $(OPENCV_PC) | sed 's/-I/-isystem /g'`
endif

ifeq ($(OPENMP), 1)
    ifeq ($(OS),Darwin) #MAC
	    CFLAGS+= -Xpreprocessor -fopenmp
	else
		CFLAGS+= -fopenmp
	endif
LDFLAGS+= -lgomp
endif

ifeq ($(GPU), 1)
COMMON+= -DGPU -I$(CUDA_INC)
CFLAGS+= -DGPU
LDFLAGS+= -L$(CUDA_LIBDIR) -L$(CUDA_PATH)/lib -L$(CUDA_LIBDIR)/stubs -lcuda -lcudart -lcublas -lcurand
endif

ifeq ($(CUDNN), 1)
COMMON+= -DCUDNN -I$(CUDNN_INC)
CFLAGS+= -DCUDNN
LDFLAGS+= -L$(CUDNN_LIBDIR) -L$(CUDNN_PATH)/lib -lcudnn
endif

ifeq ($(CUDNN_HALF), 1)
COMMON+= -DCUDNN_HALF
CFLAGS+= -DCUDNN_HALF
endif

ifeq ($(NCCL), 1)
COMMON+= -DNCCL -I$(NCCL_PATH)/include
CFLAGS+= -DNCCL
LDFLAGS+= -L$(NCCL_PATH)/lib -lnccl -Wl,-rpath,$(NCCL_PATH)/lib
endif

ifeq ($(ZED_CAMERA), 1)
CFLAGS+= -DZED_STEREO -I/usr/local/zed/include
ifeq ($(ZED_CAMERA_v2_8), 1)
LDFLAGS+= -L/usr/local/zed/lib -lsl_core -lsl_input -lsl_zed
#-lstdc++ -D_GLIBCXX_USE_CXX11_ABI=0
else
LDFLAGS+= -L/usr/local/zed/lib -lsl_zed
#-lstdc++ -D_GLIBCXX_USE_CXX11_ABI=0
endif
endif

OBJ=image_opencv.o http_stream.o gemm.o utils.o dark_cuda.o convolutional_layer.o list.o image.o activations.o im2col.o col2im.o blas.o crop_layer.o dropout_layer.o maxpool_layer.o softmax_layer.o data.o matrix.o network.o connected_layer.o cost_layer.o parser.o option_list.o darknet.o detection_layer.o captcha.o route_layer.o writing.o box.o nightmare.o normalization_layer.o avgpool_layer.o coco.o dice.o yolo.o detector.o layer.o compare.o classifier.o local_layer.o swag.o shortcut_layer.o representation_layer.o activation_layer.o rnn_layer.o gru_layer.o rnn.o rnn_vid.o crnn_layer.o demo.o tag.o cifar.o go.o batchnorm_layer.o art.o region_layer.o reorg_layer.o reorg_old_layer.o space_to_depth_layer.o yolo_ota.o yolo_af_layer.o yolo_tal.o yolov7_data.o yolov7_optim.o yolov7_test.o xv_preproc.o xv_api.o xv_attention_layer.o xv_ops_layer.o xv_ops_detr.o xv_attn_stubs.o xv_attn_cudnn.o conv_wgen.o ddp.o super.o voxel.o tree.o yolo_layer.o gaussian_yolo_layer.o upsample_layer.o lstm_layer.o conv_lstm_layer.o scale_channels_layer.o sam_layer.o blas_deform_cpu.o
ifeq ($(GPU), 1)
LDFLAGS+= -lstdc++
OBJ+=xv_attention_kernels.o xv_ops_kernels.o xv_flash_attn.o ddp_kernels.o conv_wgen_kernels.o infer_kernels.o syncbn_kernels.o yolo_ota_kernels.o yolov7_optim_kernels.o convolutional_kernels.o activation_kernels.o im2col_kernels.o col2im_kernels.o blas_kernels.o crop_layer_kernels.o dropout_layer_kernels.o maxpool_layer_kernels.o network_kernels.o avgpool_layer_kernels.o
endif

ifneq ($(TRT),)
ifneq ($(TRT),0)
OBJ+=xv_trt.o
COMMON+= -DXV_TRT -isystem $(TRT_INC)
LDFLAGS+= -L$(TRT_LIBDIR) -l:libnvinfer.so.$(TRT) -l:libnvinfer_plugin.so.$(TRT) -Wl,-rpath,$(TRT_LIBDIR)
endif
endif
OBJS = $(addprefix $(OBJDIR), $(OBJ))
DEPS = $(wildcard src/*.h) Makefile include/darknet.h

all: $(OBJDIR) backup results setchmod $(EXEC) $(LIBNAMESO) $(APPNAMESO)

ifeq ($(LIBSO), 1)
CFLAGS+= -fPIC

$(LIBNAMESO): $(OBJDIR) $(OBJS) include/yolo_v2_class.hpp src/yolo_v2_class.cpp
	$(CPP) -shared -fvisibility=hidden -DLIB_EXPORTS $(COMMON) $(CFLAGS) $(OBJS) src/yolo_v2_class.cpp -o $@ $(LDFLAGS)

$(APPNAMESO): $(LIBNAMESO) include/yolo_v2_class.hpp src/yolo_console_dll.cpp
	$(CPP) $(COMMON) $(CFLAGS) -o $@ src/yolo_console_dll.cpp $(LDFLAGS) -L ./ -l:$(LIBNAMESO)
endif

$(EXEC): $(OBJS)
	$(CPP) $(COMMON) $(CFLAGS) $^ -o $@ $(LDFLAGS)

$(OBJDIR)%.o: %.c $(DEPS)
	$(CC) $(CC_STD) $(COMMON) $(CFLAGS) -c $< -o $@

# the cuDNN SDPA backend (cudnn-frontend, header-only): cuDNN / NVRTC loaded at run time by the frontend;
# NVRTC_INC = the directory of nvrtc.h when it is not in the CUDA include path (CUDA toolkits ship it)
$(OBJDIR)xv_attn_cudnn.o: ./src/xv_attn_cudnn.cpp $(DEPS)
	$(CPP) $(COMMON) $(CFLAGS) $(if $(NVRTC_INC),-I$(NVRTC_INC)) -DNV_CUDNN_FRONTEND_USE_DYNAMIC_LOADING -Wno-unused-variable -Wno-unused-function -c $< -o $@

$(OBJDIR)%.o: %.cpp $(DEPS)
	$(CPP) $(COMMON) $(CFLAGS) -c $< -o $@

$(OBJDIR)%.o: %.cu $(DEPS)
	$(NVCC) $(NVCCFLAGS) $(ARCH) $(COMMON) --compiler-options "$(CFLAGS)" -c $< -o $@

$(OBJDIR):
	mkdir -p $(OBJDIR)
backup:
	mkdir -p backup
results:
	mkdir -p results
setchmod:
	-chmod +x *.sh 2>/dev/null || true

.PHONY: clean

clean:
	rm -rf $(OBJS) $(EXEC) $(LIBNAMESO) $(APPNAMESO)
