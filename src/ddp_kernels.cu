// kernels of the P2P (copy-engine) all-reduce in src/ddp.c
#include <cuda_runtime.h>
#include "dark_cuda.h"

// out[i] = sum_q src[q][i] in rank order (deterministic); src: device array of W device pointers
template <typename T>
__global__ void ddp_sum_kernel(size_t n, int W, const T *const *src, T *out)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    T s = 0;
    for (int q = 0; q < W; ++q) s += src[q][i];
    out[i] = s;
}

// pack / unpack of grouped tensors: flat[off[t] + i] <-> ptr[t][i]
__global__ void ddp_pack_kernel(int nt, const unsigned long long *ptr, const size_t *off, const size_t *len, float *flat, int unpack)
{
    const int t = blockIdx.y;
    if (t >= nt) return;
    float *p = (float *)(size_t)ptr[t];
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < len[t]; i += (size_t)gridDim.x * blockDim.x) {
        if (unpack) p[i] = flat[off[t] + i];
        else flat[off[t] + i] = p[i];
    }
}

extern "C" void ddp_sum_f32(size_t n, int W, const float *const *src_dev, float *out)
{
    if (!n) return;
    ddp_sum_kernel<float> <<<(unsigned)((n + BLOCK - 1) / BLOCK), BLOCK, 0, get_cuda_stream() >>>(n, W, src_dev, out);
    CHECK_CUDA(cudaPeekAtLastError());
}

extern "C" void ddp_sum_f64(size_t n, int W, const double *const *src_dev, double *out)
{
    if (!n) return;
    ddp_sum_kernel<double> <<<(unsigned)((n + BLOCK - 1) / BLOCK), BLOCK, 0, get_cuda_stream() >>>(n, W, src_dev, out);
    CHECK_CUDA(cudaPeekAtLastError());
}

extern "C" void ddp_pack_gpu(int nt, const unsigned long long *ptr_dev, const size_t *off_dev, const size_t *len_dev, float *flat, int unpack)
{
    if (!nt) return;
    dim3 grid(64, nt);
    ddp_pack_kernel <<<grid, BLOCK, 0, get_cuda_stream() >>>(nt, ptr_dev, off_dev, len_dev, flat, unpack);
    CHECK_CUDA(cudaPeekAtLastError());
}

template <typename T>
__global__ void ddp_acc_kernel(size_t n, const T *src, T *dst)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

extern "C" void ddp_acc_f32(size_t n, const float *src, float *dst)
{
    ddp_acc_kernel<float> <<<(unsigned)((n + BLOCK - 1) / BLOCK), BLOCK, 0, get_cuda_stream() >>>(n, src, dst);
    CHECK_CUDA(cudaPeekAtLastError());
}

extern "C" void ddp_acc_f64(size_t n, const double *src, double *dst)
{
    ddp_acc_kernel<double> <<<(unsigned)((n + BLOCK - 1) / BLOCK), BLOCK, 0, get_cuda_stream() >>>(n, src, dst);
    CHECK_CUDA(cudaPeekAtLastError());
}

// out[i] = sum_q rows[q * n + i] in rank order (small all-reduce: gathered rows are contiguous)
__global__ void ddp_sum_rows_kernel(size_t n, int W, const double *rows, double *out)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double s = 0;
    for (int q = 0; q < W; ++q) s += rows[(size_t)q * n + i];
    out[i] = s;
}

extern "C" void ddp_sum_rows_f64(size_t n, int W, const double *rows, double *out)
{
    if (!n) return;
    ddp_sum_rows_kernel <<<(unsigned)((n + 255) / 256), 256, 0, get_cuda_stream() >>>(n, W, rows, out);
    CHECK_CUDA(cudaPeekAtLastError());
}
