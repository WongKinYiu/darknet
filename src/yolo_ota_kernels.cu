// GPU parts of the YOLOv7 OTA loss (src/yolo_ota.c)
#include <cuda_runtime.h>
#include "dark_cuda.h"
#include <stdio.h>
#include <stdlib.h>

// out[r * no + k] = src[r][off[r] + k * stride[r]]
__global__ void ota_gather_kernel(int rows, int no, const unsigned long long *src, const long long *off, const int *stride, float *out)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)rows * no) return;
    const int r = (int)(i / no), k = (int)(i % no);
    const float *s = (const float *)(size_t)src[r];
    out[i] = s[off[r] + (long long)k * stride[r]];
}

extern "C" void ota_gather_gpu(int rows, int no, const unsigned long long *src, const long long *off, const int *stride, float *out)
{
    const long long n = (long long)rows * no;
    ota_gather_kernel <<<(unsigned)((n + BLOCK - 1) / BLOCK), BLOCK, 0, get_cuda_stream() >>>(rows, no, src, off, stride, out);
    CHECK_CUDA(cudaPeekAtLastError());
}

// objectness with target 0 for every cell: delta = k * (0 - s); per-block BCE partial sums (deterministic reduce on the host)
__global__ void ota_dense_obj_kernel(const float *out, float *delta, int batch, int na, int no, int hw, float k, double *part)
{
    __shared__ double sh[BLOCK];
    const long long cells = (long long)batch * na * hw;
    const long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    double v = 0;
    if (c < cells) {
        const long long b = c / ((long long)na * hw), r = c % ((long long)na * hw), a = r / hw, p = r % hw;
        const long long ix = b * (long long)na * no * hw + (a * no + 4) * hw + p;
        const float s = out[ix];
        delta[ix] = k * (0.f - s);
        v = -log(fmax(1.0 - (double)s, 1e-30));
    }
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) {
        if (threadIdx.x < st) sh[threadIdx.x] += sh[threadIdx.x + st];
        __syncthreads();
    }
    if (threadIdx.x == 0) part[blockIdx.x] = sh[0];
}

extern "C" double ota_dense_obj_gpu(const float *out, float *delta, int batch, int na, int no, int hw, float k)
{
    const long long cells = (long long)batch * na * hw;
    const int blocks = (int)((cells + BLOCK - 1) / BLOCK);
    static double *part_dv[64];   /* grow-only per device (DDP: new rank threads every iteration) */
    static int part_cap[64];
    int dev = 0;
    CHECK_CUDA(cudaGetDevice(&dev));
    if (dev < 0 || dev >= 64) { fprintf(stderr, "OTA: device index %d out of range\n", dev); exit(EXIT_FAILURE); }
    if (blocks > part_cap[dev]) {
        if (part_dv[dev]) CHECK_CUDA(cudaFree(part_dv[dev]));
        part_cap[dev] = blocks + blocks / 2 + 64;
        CHECK_CUDA(cudaMalloc((void **)&part_dv[dev], part_cap[dev] * sizeof(double)));
    }
    double *part_d = part_dv[dev];
    double *part_h = (double *)calloc(blocks, sizeof(double));
    ota_dense_obj_kernel <<<blocks, BLOCK, 0, get_cuda_stream() >>>(out, delta, batch, na, no, hw, k, part_d);
    CHECK_CUDA(cudaPeekAtLastError());
    CHECK_CUDA(cudaMemcpyAsync(part_h, part_d, blocks * sizeof(double), cudaMemcpyDeviceToHost, get_cuda_stream()));
    CHECK_CUDA(cudaStreamSynchronize(get_cuda_stream()));
    double s = 0;
    for (int i = 0; i < blocks; ++i) s += part_h[i];
    free(part_h);
    return s;
}

// delta[idx[i]] += val[i] (indices are unique: duplicates are merged on the host)
__global__ void ota_scatter_kernel(float *delta, const long long *idx, const float *val, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) delta[idx[i]] += val[i];
}

extern "C" void ota_scatter_gpu(float *delta, const long long *idx, const float *val, int n)
{
    ota_scatter_kernel <<<(n + BLOCK - 1) / BLOCK, BLOCK, 0, get_cuda_stream() >>>(delta, idx, val, n);
    CHECK_CUDA(cudaPeekAtLastError());
}
