// FA2-class flash attention for [attention] (src/xv_attention_kernels.cu dispatch), SM80+ (A100, A10 / RTX 30,
// Ada / RTX 40, Hopper without TMA / WGMMA, Blackwell consumer / RTX PRO SM120).
// FP16 tensor-core mma.sync.m16n8k16 with FP32 accumulation and an online (exp2) softmax, as FlashAttention-2:
//   block = 4 warps x 16 query rows (BR 64), key / value tiles of BC 64 in shared memory;
//   S = Q K^T per warp in registers, row max / sum over the 4 lanes of a quad, P reused in registers as the A operand
//   of P V (the m16n8 accumulator layout equals the m16n8k16 A layout of two adjacent n-tiles);
//   K stored [key][dim] (the B operand of Q K^T, contiguous half2), V stored transposed [dim][key] (B of P V).
// Inputs are darknet's FP32 channel-major maps (element (dim d, token t) at d * n_tok + t): converted to FP16 when the
// tiles are loaded, which keeps every global read coalesced along the tokens. head_dim / v_dim are padded with zeros
// to the template bucket (16, 32, 48, 64, 80, 96, 128): zero dims do not change Q K^T, padded V dims are not written.
// Split-KV (flash-decoding style) when the query tiles alone fill the GPU poorly (batch 1 ViTs: few heads, ~1600 tokens):
// grid.z = batch x splits, each split takes a slice of the key tiles and writes its normalized partial output and its
// log-sum-exp (log2 domain) to a workspace; xv_fa2_combine merges them (weights exp2(lse_s - max lse)).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <float.h>
#include <stdint.h>
#include <stdlib.h>
#include "dark_cuda.h"

extern "C" {
#include "xv_attention_layer.h"
#include "utils.h"
}

#define FA_BR 64
#define FA_BC 64

__device__ __forceinline__ void fa_mma(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1)
{
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ uint32_t fa_pack(float x, float y)
{
    __half2 h = __floats2half2_rn(x, y);
    return *reinterpret_cast<uint32_t *>(&h);
}

template <int D, int DV>
__global__ void __launch_bounds__(128) xv_fa2_kernel(const float *__restrict__ q, const float *__restrict__ k, const float *__restrict__ v,
                                                     float *__restrict__ out, int n_tok, int na, int area, long qsb, long ksb, long vsb, long osb,
                                                     int qoff, int qhs, int koff, int khs, int voff, int vhs, int d, int dv, float sl,
                                                     int nsplit, int batch, float *__restrict__ po, float *__restrict__ plse)
{
#if __CUDA_ARCH__ >= 800
    constexpr int DP = D + 8, BCP = FA_BC + 8;
    extern __shared__ __align__(16) unsigned char fa_smem[];
    half *Qs = reinterpret_cast<half *>(fa_smem);   // BR x DP
    half *Ks = Qs + FA_BR * DP;                      // BC x DP
    half *Vt = Ks + FA_BC * DP;                      // DV x BCP
    const int split = blockIdx.z % nsplit, b = blockIdx.z / nsplit, h = blockIdx.y / area, ar = blockIdx.y % area, t0 = ar * na, q0 = blockIdx.x * FA_BR;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, row0 = w * 16;
    q += b * qsb + (long)(qoff + h * qhs) * n_tok + t0;
    k += b * ksb + (long)(koff + h * khs) * n_tok + t0;
    v += b * vsb + (long)(voff + h * vhs) * n_tok + t0;
    for (int idx = tid; idx < FA_BR * D; idx += 128) {
        const int dd = idx / FA_BR, r = idx % FA_BR;
        const float x = (q0 + r < na && dd < d) ? q[(long)dd * n_tok + q0 + r] * sl : 0.f;
        Qs[r * DP + dd] = __float2half_rn(x);
    }
    __syncthreads();
    uint32_t qa[D / 16][4];
#pragma unroll
    for (int kk = 0; kk < D / 16; ++kk) {
        qa[kk][0] = *reinterpret_cast<const uint32_t *>(&Qs[(row0 + g) * DP + kk * 16 + t * 2]);
        qa[kk][1] = *reinterpret_cast<const uint32_t *>(&Qs[(row0 + g + 8) * DP + kk * 16 + t * 2]);
        qa[kk][2] = *reinterpret_cast<const uint32_t *>(&Qs[(row0 + g) * DP + kk * 16 + 8 + t * 2]);
        qa[kk][3] = *reinterpret_cast<const uint32_t *>(&Qs[(row0 + g + 8) * DP + kk * 16 + 8 + t * 2]);
    }
    float o[DV / 8][4];
#pragma unroll
    for (int nt = 0; nt < DV / 8; ++nt) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.f;
    float m0 = -FLT_MAX, m1 = -FLT_MAX, l0 = 0.f, l1 = 0.f;
    const int tiles = (na + FA_BC - 1) / FA_BC, per = (tiles + nsplit - 1) / nsplit;
    const int kbeg = split * per * FA_BC, kend = min(na, (split + 1) * per * FA_BC);
    for (int kt = kbeg; kt < kend; kt += FA_BC) {
        const int nk = min(FA_BC, kend - kt);
        __syncthreads();                               // the previous tile is consumed
        for (int idx = tid; idx < FA_BC * D; idx += 128) {
            const int dd = idx / FA_BC, j = idx % FA_BC;
            const float x = (j < nk && dd < d) ? k[(long)dd * n_tok + kt + j] : 0.f;
            Ks[j * DP + dd] = __float2half_rn(x);
        }
        for (int idx = tid; idx < FA_BC * DV; idx += 128) {
            const int dd = idx / FA_BC, j = idx % FA_BC;
            const float x = (j < nk && dd < dv) ? v[(long)dd * n_tok + kt + j] : 0.f;
            Vt[dd * BCP + j] = __float2half_rn(x);
        }
        __syncthreads();
        float s[FA_BC / 8][4];
#pragma unroll
        for (int nt = 0; nt < FA_BC / 8; ++nt) {
            s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
            for (int kk = 0; kk < D / 16; ++kk) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t *>(&Ks[(nt * 8 + g) * DP + kk * 16 + t * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t *>(&Ks[(nt * 8 + g) * DP + kk * 16 + 8 + t * 2]);
                fa_mma(s[nt], qa[kk], b0, b1);
            }
        }
        float mx0 = -FLT_MAX, mx1 = -FLT_MAX;
#pragma unroll
        for (int nt = 0; nt < FA_BC / 8; ++nt) {
            const int c = nt * 8 + t * 2;
            if (c >= nk) { s[nt][0] = s[nt][2] = -FLT_MAX; }
            if (c + 1 >= nk) { s[nt][1] = s[nt][3] = -FLT_MAX; }
            mx0 = fmaxf(mx0, fmaxf(s[nt][0], s[nt][1]));
            mx1 = fmaxf(mx1, fmaxf(s[nt][2], s[nt][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float c0 = exp2f(m0 - mn0), c1 = exp2f(m1 - mn1);
        float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
        for (int nt = 0; nt < FA_BC / 8; ++nt) {
            s[nt][0] = exp2f(s[nt][0] - mn0); s[nt][1] = exp2f(s[nt][1] - mn0);
            s[nt][2] = exp2f(s[nt][2] - mn1); s[nt][3] = exp2f(s[nt][3] - mn1);
            sum0 += s[nt][0] + s[nt][1]; sum1 += s[nt][2] + s[nt][3];
        }
        l0 = l0 * c0 + sum0; l1 = l1 * c1 + sum1;
#pragma unroll
        for (int nt = 0; nt < DV / 8; ++nt) { o[nt][0] *= c0; o[nt][1] *= c0; o[nt][2] *= c1; o[nt][3] *= c1; }
#pragma unroll
        for (int j = 0; j < FA_BC / 16; ++j) {
            uint32_t pa[4];
            pa[0] = fa_pack(s[2 * j][0], s[2 * j][1]);
            pa[1] = fa_pack(s[2 * j][2], s[2 * j][3]);
            pa[2] = fa_pack(s[2 * j + 1][0], s[2 * j + 1][1]);
            pa[3] = fa_pack(s[2 * j + 1][2], s[2 * j + 1][3]);
#pragma unroll
            for (int nt = 0; nt < DV / 8; ++nt) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t *>(&Vt[(nt * 8 + g) * BCP + j * 16 + t * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t *>(&Vt[(nt * 8 + g) * BCP + j * 16 + 8 + t * 2]);
                fa_mma(o[nt], pa, b0, b1);
            }
        }
        m0 = mn0; m1 = mn1;
    }
    l0 += __shfl_xor_sync(0xffffffff, l0, 1); l0 += __shfl_xor_sync(0xffffffff, l0, 2);
    l1 += __shfl_xor_sync(0xffffffff, l1, 1); l1 += __shfl_xor_sync(0xffffffff, l1, 2);
    const float i0 = 1.f / l0, i1 = 1.f / l1;
    const int r0 = q0 + row0 + g, r1 = r0 + 8;
    if (nsplit > 1) {                                  // partial result of this key slice
        const long base = ((long)split * batch + b) * gridDim.y + blockIdx.y;
        float *pob = po + base * dv * na;
        if (t == 0) {
            if (r0 < na) plse[base * na + r0] = m0 + log2f(l0);
            if (r1 < na) plse[base * na + r1] = m1 + log2f(l1);
        }
#pragma unroll
        for (int nt = 0; nt < DV / 8; ++nt) {
            const int dd = nt * 8 + t * 2;
            if (r0 < na) {
                if (dd < dv) pob[(long)dd * na + r0] = o[nt][0] * i0;
                if (dd + 1 < dv) pob[(long)(dd + 1) * na + r0] = o[nt][1] * i0;
            }
            if (r1 < na) {
                if (dd < dv) pob[(long)dd * na + r1] = o[nt][2] * i1;
                if (dd + 1 < dv) pob[(long)(dd + 1) * na + r1] = o[nt][3] * i1;
            }
        }
        return;
    }
    out += b * osb + (long)h * dv * n_tok + t0;
#pragma unroll
    for (int nt = 0; nt < DV / 8; ++nt) {
        const int dd = nt * 8 + t * 2;
        if (r0 < na) {
            if (dd < dv) out[(long)dd * n_tok + r0] = o[nt][0] * i0;
            if (dd + 1 < dv) out[(long)(dd + 1) * n_tok + r0] = o[nt][1] * i0;
        }
        if (r1 < na) {
            if (dd < dv) out[(long)dd * n_tok + r1] = o[nt][2] * i1;
            if (dd + 1 < dv) out[(long)(dd + 1) * n_tok + r1] = o[nt][3] * i1;
        }
    }
#endif
}

// merge of the split-KV partials: element (b, y = head * area + group, dim, query row)
__global__ void xv_fa2_combine(const float *__restrict__ po, const float *__restrict__ plse, float *__restrict__ out, int nsplit,
                               int batch, int hy, int area, int na, int dv, int n_tok, long osb)
{
    const long id = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (long)batch * hy * dv * na) return;
    const int r = id % na, dd = (id / na) % dv, y = (id / ((long)na * dv)) % hy, b = id / ((long)na * dv * hy);
    float mx = -FLT_MAX;
    for (int s_ = 0; s_ < nsplit; ++s_) mx = fmaxf(mx, plse[(((long)s_ * batch + b) * hy + y) * na + r]);
    float ws = 0.f, acc = 0.f;
    for (int s_ = 0; s_ < nsplit; ++s_) {
        const long base = ((long)s_ * batch + b) * hy + y;
        const float w_ = exp2f(plse[base * na + r] - mx);
        ws += w_; acc += w_ * po[(base * dv + dd) * na + r];
    }
    const int h = y / area, ar = y % area;
    out[b * osb + (long)(h * dv + dd) * n_tok + ar * na + r] = acc / ws;
}

static int fa_bucket(int x)
{
    static const int B[] = { 16, 32, 48, 64, 80, 96, 128 };
    for (int i = 0; i < 7; ++i) if (x <= B[i]) return B[i];
    return 0;
}

template <int D, int DV>
static void fa_launch(const xv_attn *a, const float *q, const float *k, const float *v, float *out, int batch, int n_tok,
                      long qsb, long ksb, long vsb, long osb, cudaStream_t st)
{
    const int na = n_tok / a->area;
    const size_t smem = (size_t)(FA_BR + FA_BC) * (D + 8) * sizeof(half) + (size_t)DV * (FA_BC + 8) * sizeof(half);
    static int attr_done = 0;
    if (!attr_done) {
        CHECK_CUDA(cudaFuncSetAttribute(xv_fa2_kernel<D, DV>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        attr_done = 1;
    }
    // split-KV: when the query tiles give fewer than 2 waves (2 blocks per SM) and there are >= 4 key tiles per split
    static int n_sm = 0;
    if (!n_sm) { int dev = 0; cudaGetDevice(&dev); cudaDeviceGetAttribute(&n_sm, cudaDevAttrMultiProcessorCount, dev); }
    const int hy = a->heads * a->area, blocks = (na + FA_BR - 1) / FA_BR * hy * batch, tiles = (na + FA_BC - 1) / FA_BC;
    int nsplit = 1;
    const char *env = getenv("DARKNET_FA2_SPLIT");            /* override: 1 = off, k = k splits */
    if (env) nsplit = atoi(env) > 0 ? atoi(env) : 1;
    else if (blocks < 2 * n_sm) { nsplit = (2 * n_sm + blocks - 1) / blocks; if (nsplit > tiles / 4) nsplit = tiles / 4; if (nsplit > 16) nsplit = 16; }
    if (nsplit > tiles) nsplit = tiles;
    if (nsplit < 1) nsplit = 1;
    nsplit = (tiles + (tiles + nsplit - 1) / nsplit - 1) / ((tiles + nsplit - 1) / nsplit);   /* no empty split (per = ceil(tiles / nsplit)) */
    static float *ws = NULL; static size_t ws_n = 0;
    if (nsplit > 1) {
        const size_t need = (size_t)nsplit * batch * hy * na * (DV + 1);
        if (need > ws_n) { if (ws) CHECK_CUDA(cudaFree(ws)); CHECK_CUDA(cudaMalloc((void **)&ws, need * sizeof(float))); ws_n = need; }
    }
    float *po = ws, *plse = ws ? ws + (size_t)nsplit * batch * hy * na * DV : NULL;
    dim3 grid((na + FA_BR - 1) / FA_BR, hy, batch * nsplit);
    xv_fa2_kernel<D, DV><<<grid, 128, smem, st>>>(q, k, v, out, n_tok, na, a->area, qsb, ksb, vsb, osb, a->off[0], a->hs[0], a->off[1],
                                                  a->hs[1], a->off[2], a->hs[2], a->head_dim, a->v_dim, a->scale * 1.4426950408889634f,
                                                  nsplit, batch, po, plse);
    CHECK_CUDA(cudaPeekAtLastError());
    if (nsplit > 1) {
        const long n = (long)batch * hy * a->v_dim * na;
        xv_fa2_combine<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(po, plse, out, nsplit, batch, hy, a->area, na, a->v_dim, n_tok, osb);
        CHECK_CUDA(cudaPeekAtLastError());
    }
}

// instantiated (head_dim, v_dim) buckets: v_dim == head_dim, or 2 x head_dim (PSA: key_dim = head_dim / 2)
#define FA_CASES(X) X(16, 16) X(16, 32) X(32, 32) X(32, 64) X(48, 48) X(48, 96) X(64, 64) X(64, 128) X(80, 80) X(96, 96) X(128, 128)

extern "C" int xv_attn_fa2_supported(const xv_attn *a, int sm)
{
    if (sm < 80) return 0;
    const int D = fa_bucket(a->head_dim), DV = fa_bucket(a->v_dim);
#define FA_HAS(x, y) if (D == x && DV == y) return 1;
    FA_CASES(FA_HAS)
#undef FA_HAS
    return 0;
}

extern "C" int xv_attn_fa2_run(const xv_attn *a, const float *q, const float *k, const float *v, float *out, int batch, int n_tok,
                               long qsb, long ksb, long vsb, long osb, cudaStream_t st)
{
    const int D = fa_bucket(a->head_dim), DV = fa_bucket(a->v_dim);
#define FA_RUN(x, y) if (D == x && DV == y) { fa_launch<x, y>(a, q, k, v, out, batch, n_tok, qsb, ksb, vsb, osb, st); return 1; }
    FA_CASES(FA_RUN)
#undef FA_RUN
    return 0;
}
