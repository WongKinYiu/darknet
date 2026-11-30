// synchronised batch normalisation over the DDP ranks ([net] sync_bn=1), like torch.nn.SyncBatchNorm.
// forward: per-channel sums of (x - K) and (x - K)^2 (K = running mean, identical on every rank; the shift keeps the
// single-pass variance well conditioned), all-reduced -> global mean / biased variance, running stats with the
// unbiased global variance; y = (x - mean) * gamma / sqrt(var + eps) + beta.
// backward: local sum(dy), sum(dy * (x - mean)) give the bias / scale gradients (summed later by the gradient
// all-reduce); their all-reduced values give dx = k1 dy + k2 (x - mean) + k3 with the global count.
// Performance: partial sums per (channel, chunk) block (FP32 inside short runs, double across them, deterministic
// order), per-element math in FP32 with per-channel coefficients (consumer GPUs have slow FP64), the statistics
// all-reduce through dn_ddp_allreduce_small_f64 (no host stream synchronisation), and FP16 input / x / dx in the
// mixed-precision convolution path.
// Layer scratch l->syncbn_gpu (doubles): [0,2C) forward sums, [2C,4C) backward local sums, [4C,6C) backward global
// sums, [6C,9C) 6C floats of per-channel coefficients, [9C, 9C + 2 C SBN_GMAX) partial sums.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "dark_cuda.h"
#include "ddp.h"

#define SBN_GMAX 64
#define SBN_THREADS 256
#define SBN_RUN 16   // FP32 accumulation run length before the double accumulator

__device__ __forceinline__ float sbn_ld(const float *p, size_t i) { return p[i]; }
__device__ __forceinline__ float sbn_ld(const __half *p, size_t i) { return __half2float(p[i]); }

__device__ __forceinline__ void sbn_block_sum2(double a, double b, double *out)
{
    __shared__ double s0[SBN_THREADS], s1[SBN_THREADS];
    s0[threadIdx.x] = a; s1[threadIdx.x] = b;
    __syncthreads();
    for (int st = SBN_THREADS / 2; st > 0; st >>= 1) {
        if (threadIdx.x < st) { s0[threadIdx.x] += s0[threadIdx.x + st]; s1[threadIdx.x] += s1[threadIdx.x + st]; }
        __syncthreads();
    }
    if (threadIdx.x == 0) { out[0] = s0[0]; out[1] = s1[0]; }
}

// forward partial sums of (x - K), (x - K)^2 over chunk blockIdx.y of channel blockIdx.x; optional copy src -> xcopy
template <typename T>
__global__ void sbn_fwd_partial(const T *src, T *xcopy, int C, int sp, size_t N, int G, const float *shift, double *part)
{
    const int c = blockIdx.x, g = blockIdx.y;
    const size_t lo = N * g / G, hi = N * (g + 1) / G;
    const float K = shift[c];
    double da = 0, db = 0;
    float fa = 0, fb = 0;
    int run = 0;
    for (size_t j = lo + threadIdx.x; j < hi; j += SBN_THREADS) {
        const size_t bi = j / sp, i = j - bi * sp, idx = (bi * C + c) * sp + i;
        const T raw = src[idx];
        if (xcopy) xcopy[idx] = raw;
        const float d = sbn_ld(&raw, 0) - K;
        fa += d; fb += d * d;
        if (++run == SBN_RUN) { da += fa; db += fb; fa = fb = 0; run = 0; }
    }
    sbn_block_sum2(da + fa, db + fb, part + ((size_t)c * G + g) * 2);
}

// backward partial sums of dy, dy * (x - mean)
template <typename T>
__global__ void sbn_bwd_partial(const T *x, const float *dy, int C, int sp, size_t N, int G, const float *mean_f, double *part)
{
    const int c = blockIdx.x, g = blockIdx.y;
    const size_t lo = N * g / G, hi = N * (g + 1) / G;
    const float m = mean_f[c];
    double da = 0, db = 0;
    float fa = 0, fb = 0;
    int run = 0;
    for (size_t j = lo + threadIdx.x; j < hi; j += SBN_THREADS) {
        const size_t bi = j / sp, i = j - bi * sp, idx = (bi * C + c) * sp + i;
        const float g_ = dy[idx];
        fa += g_; fb += g_ * (sbn_ld(x, idx) - m);
        if (++run == SBN_RUN) { da += fa; db += fb; fa = fb = 0; run = 0; }
    }
    sbn_block_sum2(da + fa, db + fb, part + ((size_t)c * G + g) * 2);
}

// sum the G partials of every channel in order -> out[c], out[C + c] (and a copy to out2 when given)
__global__ void sbn_collect(int C, int G, const double *part, double *out, double *out2)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    double a = 0, b = 0;
    for (int g = 0; g < G; ++g) { a += part[((size_t)c * G + g) * 2]; b += part[((size_t)c * G + g) * 2 + 1]; }
    out[c] = a; out[C + c] = b;
    if (out2) { out2[c] = a; out2[C + c] = b; }
}

// global statistics -> coefficients cf = [mean | gamma * inv | inv | k2 | k3 | -], running statistics
__global__ void sbn_fwd_finish(int C, const double *st, double nt, const float *gamma, float *cf, float *rmean, float *rvar,
                               float momentum, float eps)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const double K = rmean[c], m1 = st[c] / nt, var = fmax(st[C + c] / nt - m1 * m1, 0.0), mean = K + m1;
    const double inv = 1.0 / sqrt(var + eps);
    cf[c] = (float)mean;
    cf[C + c] = (float)(gamma[c] * inv);
    cf[2 * C + c] = (float)inv;
    rmean[c] = (1 - momentum) * rmean[c] + momentum * (float)mean;
    rvar[c] = (1 - momentum) * rvar[c] + momentum * (float)(var * (nt > 1 ? nt / (nt - 1) : 1.0));
}

template <typename T>
__global__ void sbn_normalize(size_t n, const T *x, float *y, const float *cf, const float *beta, int C, int sp)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int c = (int)((i / sp) % C);
    y[i] = (sbn_ld(x, i) - cf[c]) * cf[C + c] + beta[c];
}

// local sums -> scale / bias gradients (local; the optimiser all-reduce sums them)
__global__ void sbn_param_grads(int C, const double *loc, const float *cf, float *bias_upd, float *scale_upd)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < C) { bias_upd[c] += (float)loc[c]; scale_upd[c] += (float)(loc[C + c] * cf[2 * C + c]); }
}

// global sums -> dx coefficients k2 = -gamma inv^3 G2 / N, k3 = -gamma inv G1 / N
__global__ void sbn_bwd_coef(int C, const double *glob, const float *gamma, float *cf, double nt)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const double inv = cf[2 * C + c], gi = gamma[c] * inv;
    cf[3 * C + c] = (float)(-gi * inv * inv * glob[C + c] / nt);
    cf[4 * C + c] = (float)(-gi * glob[c] / nt);
}

template <typename T, typename O>
__global__ void sbn_dx(size_t n, const float *dy, const T *x, const float *cf, int C, int sp, O *out)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int c = (int)((i / sp) % C);
    const float v = cf[C + c] * dy[i] + cf[3 * C + c] * (sbn_ld(x, i) - cf[c]) + cf[4 * C + c];
    out[i] = (O)v;
}
template <>
__global__ void sbn_dx<__half, __half>(size_t n, const float *dy, const __half *x, const float *cf, int C, int sp, __half *out)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int c = (int)((i / sp) % C);
    out[i] = __float2half(cf[C + c] * dy[i] + cf[3 * C + c] * (__half2float(x[i]) - cf[c]) + cf[4 * C + c]);
}

static int sbn_chunks(int C, size_t N)
{   // enough blocks for the whole GPU, >= 2048 elements per block
    int g = (int)((N + 2047) / 2048);
    int want = (2048 + C - 1) / C;
    if (g > want) g = want;
    if (g > SBN_GMAX) g = SBN_GMAX;
    return g < 1 ? 1 : g;
}

extern "C" size_t syncbn_scratch_doubles(int C) { return (size_t)9 * C + (size_t)2 * C * SBN_GMAX; }

// src: pre-BN values (FP16 when src_half), copied to l->x_gpu in the same type; output: l->output_gpu (FP32)
extern "C" void syncbn_forward_gpu(layer *l, const network *net, const void *src, int src_half)
{
    const int C = l->out_c, sp = l->out_w * l->out_h, B = l->batch;
    const size_t N = (size_t)B * sp, n = N * C;
    const double nt = (double)N * dn_ddp_world(net);
    double *st = l->syncbn_gpu, *part = st + 9 * C;
    float *cf = (float *)(st + 6 * C);
    const int G = sbn_chunks(C, N);
    const dim3 grid(C, G);
    cudaStream_t s = get_cuda_stream();
    if (src_half) sbn_fwd_partial<__half> <<<grid, SBN_THREADS, 0, s >>>((const __half *)src, (__half *)l->x_gpu, C, sp, N, G, l->rolling_mean_gpu, part);
    else sbn_fwd_partial<float> <<<grid, SBN_THREADS, 0, s >>>((const float *)src, src == l->x_gpu ? NULL : l->x_gpu, C, sp, N, G, l->rolling_mean_gpu, part);
    sbn_collect <<<(C + 255) / 256, 256, 0, s >>>(C, G, part, st, NULL);
    dn_ddp_allreduce_small_f64(net, st, 2 * C);
    sbn_fwd_finish <<<(C + 255) / 256, 256, 0, s >>>(C, st, nt, l->scales_gpu, cf, l->rolling_mean_gpu, l->rolling_variance_gpu,
        dn_bn_momentum(l), dn_bn_eps(l));
    if (src_half) sbn_normalize<__half> <<<(unsigned)((n + BLOCK - 1) / BLOCK), BLOCK, 0, s >>>(n, (const __half *)l->x_gpu, l->output_gpu, cf, l->biases_gpu, C, sp);
    else sbn_normalize<float> <<<(unsigned)((n + BLOCK - 1) / BLOCK), BLOCK, 0, s >>>(n, l->x_gpu, l->output_gpu, cf, l->biases_gpu, C, sp);
    CHECK_CUDA(cudaPeekAtLastError());
}

// dy: l->delta_gpu (FP32); x: l->x_gpu (FP16 when x_half); dx -> dx_half (FP16) when given, else in place (FP32)
extern "C" void syncbn_backward_gpu(layer *l, const network *net, int x_half, void *dx_half)
{
    const int C = l->out_c, sp = l->out_w * l->out_h, B = l->batch;
    const size_t N = (size_t)B * sp, n = N * C;
    const double nt = (double)N * dn_ddp_world(net);
    double *st = l->syncbn_gpu, *loc = st + 2 * C, *glob = st + 4 * C, *part = st + 9 * C;
    float *cf = (float *)(st + 6 * C);
    const int G = sbn_chunks(C, N);
    const dim3 grid(C, G);
    const unsigned nb = (unsigned)((n + BLOCK - 1) / BLOCK);
    cudaStream_t s = get_cuda_stream();
    if (x_half) sbn_bwd_partial<__half> <<<grid, SBN_THREADS, 0, s >>>((const __half *)l->x_gpu, l->delta_gpu, C, sp, N, G, cf, part);
    else sbn_bwd_partial<float> <<<grid, SBN_THREADS, 0, s >>>(l->x_gpu, l->delta_gpu, C, sp, N, G, cf, part);
    sbn_collect <<<(C + 255) / 256, 256, 0, s >>>(C, G, part, loc, glob);
    sbn_param_grads <<<(C + 255) / 256, 256, 0, s >>>(C, loc, cf, l->bias_updates_gpu, l->scale_updates_gpu);
    dn_ddp_allreduce_small_f64(net, glob, 2 * C);
    sbn_bwd_coef <<<(C + 255) / 256, 256, 0, s >>>(C, glob, l->scales_gpu, cf, nt);
    if (x_half && dx_half) sbn_dx<__half, __half> <<<nb, BLOCK, 0, s >>>(n, l->delta_gpu, (const __half *)l->x_gpu, cf, C, sp, (__half *)dx_half);
    else if (x_half) sbn_dx<__half, float> <<<nb, BLOCK, 0, s >>>(n, l->delta_gpu, (const __half *)l->x_gpu, cf, C, sp, l->delta_gpu);
    else if (dx_half) sbn_dx<float, __half> <<<nb, BLOCK, 0, s >>>(n, l->delta_gpu, l->x_gpu, cf, C, sp, (__half *)dx_half);
    else sbn_dx<float, float> <<<nb, BLOCK, 0, s >>>(n, l->delta_gpu, l->x_gpu, cf, C, sp, l->delta_gpu);
    CHECK_CUDA(cudaPeekAtLastError());
}
