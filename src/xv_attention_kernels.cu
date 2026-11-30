// [attention] GPU backends (src/xv_attention_layer.h).
//   generic: FP32, one thread per query, key / value tiles in shared memory, online softmax (exp2); any head_dim <= 128
//   fa2:     FA2-class FP16 mma.sync kernel (src/xv_flash_attn.cu), SM80+ (A100, Ada, RTX 50 / PRO 6000 SM120)
//   cudnn:   cuDNN fused SDPA (src/xv_attn_cudnn.cpp), the default on SM90 / SM100 (FA3 / FA4-class kernels)
// auto: per layer at the first forward - the candidates valid for the GPU and shape, each timed on the real inputs;
// DARKNET_ATTN_BACKEND / [attention] backend= forces one. DARKNET_ATTN_VERBOSE=1 prints the choice.
#include <cuda_runtime.h>
#include <float.h>
#include <stdio.h>
#include "dark_cuda.h"

extern "C" {
#include "xv_attention_layer.h"
#include "utils.h"
}

#define XV_BQ 64
#define XV_BK 32

template <int DM>
__global__ void xv_attn_generic_kernel(const float *__restrict__ q, const float *__restrict__ k, const float *__restrict__ v,
                                       float *__restrict__ out, int n_tok, int na, int area, long qsb, long ksb, long vsb, long osb,
                                       int qoff, int qhs, int koff, int khs, int voff, int vhs, int D, int Dv, float scale_log2)
{
    __shared__ float Ks[XV_BK][DM], Vs[XV_BK][DM];
    const int b = blockIdx.z, h = blockIdx.y / area, ar = blockIdx.y % area;
    const int t0 = ar * na, qi = blockIdx.x * XV_BQ + threadIdx.x, t = t0 + qi;
    const bool valid = qi < na;
    q += b * qsb + (long)(qoff + h * qhs) * n_tok;
    k += b * ksb + (long)(koff + h * khs) * n_tok;
    v += b * vsb + (long)(voff + h * vhs) * n_tok;
    float qr[DM], o[DM];
#pragma unroll
    for (int d = 0; d < DM; ++d) { qr[d] = (valid && d < D) ? q[(long)d * n_tok + t] * scale_log2 : 0.f; o[d] = 0.f; }
    float m = -FLT_MAX, l = 0.f;
    for (int kt = 0; kt < na; kt += XV_BK) {
        const int nk = min(XV_BK, na - kt);
        for (int idx = threadIdx.x; idx < XV_BK * DM; idx += XV_BQ) {
            const int d = idx / XV_BK, j = idx % XV_BK;
            const bool in = j < nk;
            Ks[j][d] = (in && d < D) ? k[(long)d * n_tok + t0 + kt + j] : 0.f;
            Vs[j][d] = (in && d < Dv) ? v[(long)d * n_tok + t0 + kt + j] : 0.f;
        }
        __syncthreads();
        for (int j = 0; j < nk; ++j) {
            float s = 0.f;
#pragma unroll
            for (int d = 0; d < DM; ++d) s += qr[d] * Ks[j][d];
            const float mn = fmaxf(m, s), corr = exp2f(m - mn), p = exp2f(s - mn);
            l = l * corr + p;
#pragma unroll
            for (int d = 0; d < DM; ++d) o[d] = o[d] * corr + p * Vs[j][d];
            m = mn;
        }
        __syncthreads();
    }
    if (!valid) return;
    out += b * osb + (long)h * Dv * n_tok;
    const float il = 1.f / l;
#pragma unroll
    for (int d = 0; d < DM; ++d) if (d < Dv) out[(long)d * n_tok + t] = o[d] * il;
}

struct xv_attn_args {
    const float *q, *k, *v; float *out; int batch, n_tok; long qsb, ksb, vsb, osb;
};

static void xv_attn_generic(const xv_attn *a, const xv_attn_args &g, cudaStream_t st)
{
    const int na = g.n_tok / a->area, dm = a->head_dim > a->v_dim ? a->head_dim : a->v_dim;
    dim3 grid((na + XV_BQ - 1) / XV_BQ, a->heads * a->area, g.batch);
    const float sl = a->scale * 1.4426950408889634f;
#define XV_LAUNCH(DMV) xv_attn_generic_kernel<DMV><<<grid, XV_BQ, 0, st>>>(g.q, g.k, g.v, g.out, g.n_tok, na, a->area, g.qsb, g.ksb, g.vsb, g.osb, \
        a->off[0], a->hs[0], a->off[1], a->hs[1], a->off[2], a->hs[2], a->head_dim, a->v_dim, sl)
    if (dm <= 16) XV_LAUNCH(16);
    else if (dm <= 32) XV_LAUNCH(32);
    else if (dm <= 64) XV_LAUNCH(64);
    else if (dm <= 128) XV_LAUNCH(128);
    else error("[attention] generic: head_dim <= 128", DARKNET_LOC);
#undef XV_LAUNCH
    CHECK_CUDA(cudaPeekAtLastError());
}

// ---- optional fast backends (defined in their own files; return 0 when the shape / GPU is not supported)
extern "C" int xv_attn_fa2_supported(const xv_attn *a, int sm);
extern "C" int xv_attn_fa2_run(const xv_attn *a, const float *q, const float *k, const float *v, float *out, int batch, int n_tok,
                               long qsb, long ksb, long vsb, long osb, cudaStream_t st);
extern "C" int xv_attn_cudnn_supported(const xv_attn *a, int sm);
extern "C" int xv_attn_cudnn_run(const xv_attn *a, const float *q, const float *k, const float *v, float *out, int batch, int n_tok,
                                 long qsb, long ksb, long vsb, long osb, cudaStream_t st);

static int xv_sm(void)
{
    int dev = 0, mj = 0, mn = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&mj, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&mn, cudaDevAttrComputeCapabilityMinor, dev);
    return mj * 10 + mn;
}

static int xv_attn_run(int be, const xv_attn *a, const xv_attn_args &g, cudaStream_t st)
{
    if (be == XV_ATTN_FA2) return xv_attn_fa2_run(a, g.q, g.k, g.v, g.out, g.batch, g.n_tok, g.qsb, g.ksb, g.vsb, g.osb, st);
    if (be == XV_ATTN_CUDNN) return xv_attn_cudnn_run(a, g.q, g.k, g.v, g.out, g.batch, g.n_tok, g.qsb, g.ksb, g.vsb, g.osb, st);
    xv_attn_generic(a, g, st);
    return 1;
}

// auto choice: the supported candidates, each timed (median of 5 after a warm-up) on this layer's real inputs
static int xv_attn_choose(xv_attn *a, const xv_attn_args &g, cudaStream_t st)
{
    const int sm = xv_sm();
    const int verbose = getenv("DARKNET_ATTN_VERBOSE") ? 1 : 0;
    if (a->force >= 0) {
        int ok = a->force == XV_ATTN_GENERIC || (a->force == XV_ATTN_FA2 && xv_attn_fa2_supported(a, sm)) ||
                 (a->force == XV_ATTN_CUDNN && xv_attn_cudnn_supported(a, sm));
        if (!ok) {
            fprintf(stderr, "[attention] backend %s not supported for SM%d, head_dim %d / %d: generic\n", xv_attn_backend_name(a->force), sm, a->head_dim, a->v_dim);
            return XV_ATTN_GENERIC;
        }
        return a->force;
    }
    int cand[3], nc = 0;
    cand[nc++] = XV_ATTN_GENERIC;
    if (xv_attn_fa2_supported(a, sm)) cand[nc++] = XV_ATTN_FA2;
    if (xv_attn_cudnn_supported(a, sm)) cand[nc++] = XV_ATTN_CUDNN;
    if (nc == 1) return XV_ATTN_GENERIC;
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    int best = XV_ATTN_GENERIC; float bt = FLT_MAX;
    for (int c = 0; c < nc; ++c) {
        if (!xv_attn_run(cand[c], a, g, st)) continue;       // warm-up (and plan building for cuDNN)
        float ts[5];
        for (int r = 0; r < 5; ++r) {
            cudaEventRecord(e0, st);
            xv_attn_run(cand[c], a, g, st);
            cudaEventRecord(e1, st);
            cudaEventSynchronize(e1);
            cudaEventElapsedTime(&ts[r], e0, e1);
        }
        for (int i = 0; i < 5; ++i) for (int j = i + 1; j < 5; ++j) if (ts[j] < ts[i]) { float t = ts[i]; ts[i] = ts[j]; ts[j] = t; }
        if (verbose) fprintf(stderr, "[attention] SM%d heads %d d %d/%d tokens %d area %d: %s %.3f ms\n", sm, a->heads, a->head_dim, a->v_dim,
                             g.n_tok, a->area, xv_attn_backend_name(cand[c]), ts[2]);
        if (ts[2] < bt) { bt = ts[2]; best = cand[c]; }
    }
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    if (verbose) fprintf(stderr, "[attention] -> %s\n", xv_attn_backend_name(best));
    return best;
}

extern "C" void forward_xv_attention_layer_gpu(const layer l, network_state state)
{
    xv_attn *a = (xv_attn *)l.xv_ext;
    const layer *L = state.net.layers;
    xv_attn_args g;
    g.q = L[a->src[0]].output_gpu; g.k = L[a->src[1]].output_gpu; g.v = L[a->src[2]].output_gpu; g.out = l.output_gpu;
    g.batch = l.batch; g.n_tok = l.w * l.h;
    g.qsb = L[a->src[0]].outputs; g.ksb = L[a->src[1]].outputs; g.vsb = L[a->src[2]].outputs; g.osb = l.outputs;
    cudaStream_t st = get_cuda_stream();
    if (a->backend < 0 || a->backend_tok != g.n_tok) {      // first forward / new input size (rect batches)
        a->backend = xv_attn_choose(a, g, st);
        a->backend_tok = g.n_tok;
    }
    if (!xv_attn_run(a->backend, a, g, st)) xv_attn_generic(a, g, st);
}

// ---- layout conversion for the cuDNN SDPA backend (src/xv_attn_cudnn.cpp): darknet channel-major FP32
//      (dim d, token t at d * n_tok + t) <-> FP16 [batch * area][heads][na][dp] with zero-padded dims
#include <cuda_fp16.h>
__global__ void xv_attn_pack_kernel(const float *__restrict__ src, __half *__restrict__ dst, int n_tok, int na, int area, int heads,
                                    long sb, int off, int hs, int d, int dp, long total)
{
    const long id = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= total) return;
    const int dd = id % dp; long r = id / dp;
    const int i = r % na; r /= na;
    const int h = r % heads; r /= heads;
    const int ar = r % area; const int b = r / area;
    float x = 0.f;
    if (dd < d) x = src[b * sb + (long)(off + h * hs + dd) * n_tok + ar * na + i];
    dst[id] = __float2half_rn(x);
}

__global__ void xv_attn_unpack_kernel(const __half *__restrict__ src, float *__restrict__ out, int n_tok, int na, int area, int heads,
                                      long ob, int dv, int dvp, long total)
{
    const long id = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= total) return;
    const int dd = id % dv; long r = id / dv;
    const int i = r % na; r /= na;
    const int h = r % heads; r /= heads;
    const int ar = r % area; const int b = r / area;
    const long si = ((((long)b * area + ar) * heads + h) * na + i) * dvp + dd;
    out[b * ob + (long)(h * dv + dd) * n_tok + ar * na + i] = __half2float(src[si]);
}

extern "C" void xv_attn_pack(const float *src, void *dst, int batch, int n_tok, int area, int heads, long sb, int off, int hs, int d,
                             int dp, cudaStream_t st)
{
    const int na = n_tok / area;
    const long total = (long)batch * area * heads * na * dp;
    xv_attn_pack_kernel<<<(unsigned)((total + 255) / 256), 256, 0, st>>>(src, (__half *)dst, n_tok, na, area, heads, sb, off, hs, d, dp, total);
    CHECK_CUDA(cudaPeekAtLastError());
}

extern "C" void xv_attn_unpack(const void *src, float *out, int batch, int n_tok, int area, int heads, long ob, int dv, int dvp,
                               cudaStream_t st)
{
    const int na = n_tok / area;
    const long total = (long)batch * area * heads * na * dv;
    xv_attn_unpack_kernel<<<(unsigned)((total + 255) / 256), 256, 0, st>>>((const __half *)src, out, n_tok, na, area, heads, ob, dv, dvp, total);
    CHECK_CUDA(cudaPeekAtLastError());
}
