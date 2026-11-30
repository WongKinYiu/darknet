// kernels of the official YOLOv7 optimiser (src/yolov7_optim.c)
#include <cuda_runtime.h>
#include "dark_cuda.h"

// g = darknet update buffer (-grad * loss_scale): gr = grad + wd * p; buf = mom * buf + gr; p -= lr * (gr + mom * buf)
// (torch.optim.SGD, nesterov=True, dampening=0); the gradient buffer is cleared (zero_grad)
// RepOpt (k2 > 0): the gradient is multiplied by a2 (+ b2 at the kernel centre), see v7_sgd_cpu
__global__ void v7_sgd_kernel(size_t n, float *p, float *g, float *buf, float lr, float mom, float wd, float inv_scale, float a2, float b2, int k2)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float m = k2 ? a2 + ((int)(i % k2) == k2 / 2 ? b2 : 0.f) : 1.f;
    const float gr = -g[i] * inv_scale * m + wd * p[i];
    const float b = mom * buf[i] + gr;
    buf[i] = b;
    p[i] -= lr * (gr + mom * b);
    g[i] = 0;
}

__global__ void v7_ema_kernel(size_t n, float *ema, const float *p, float d)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) ema[i] = d * ema[i] + (1 - d) * p[i];
}

extern "C" void v7_sgd_gpu(size_t n, float *p, float *g, float *buf, float lr, float mom, float wd, float inv_scale, float a2, float b2, int k2)
{
    v7_sgd_kernel <<<(unsigned)((n + BLOCK - 1) / BLOCK), BLOCK, 0, get_cuda_stream() >>>(n, p, g, buf, lr, mom, wd, inv_scale, a2, b2, k2);
    CHECK_CUDA(cudaPeekAtLastError());
}

// sum of squares (clip_grad_norm_), accumulated in double
__global__ void v7_sumsq_kernel(size_t n, const float *g, float scale, double *acc)
{
    __shared__ double sh[BLOCK];
    double v = 0;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t step = (size_t)gridDim.x * blockDim.x;
    for (; i < n; i += step) { const double x = (double)g[i] * scale; v += x * x; }
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(acc, sh[0]);
}

extern "C" void v7_sumsq_gpu(size_t n, const float *g, float scale, double *acc_dev)
{
    size_t blocks = (n + BLOCK - 1) / BLOCK;
    if (blocks > 1024) blocks = 1024;
    v7_sumsq_kernel <<<(unsigned)blocks, BLOCK, 0, get_cuda_stream() >>>(n, g, scale, acc_dev);
    CHECK_CUDA(cudaPeekAtLastError());
}

extern "C" void v7_ema_gpu(size_t n, float *ema, const float *p, float d)
{
    v7_ema_kernel <<<(unsigned)((n + BLOCK - 1) / BLOCK), BLOCK, 0, get_cuda_stream() >>>(n, ema, p, d);
    CHECK_CUDA(cudaPeekAtLastError());
}
