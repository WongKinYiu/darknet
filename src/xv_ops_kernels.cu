// GPU forward of the general tensor operations (src/xv_ops_layer.h)
#include <cuda_runtime.h>
#include <float.h>
#include "dark_cuda.h"

extern "C" {
#include "xv_ops_layer.h"
#include "gemm.h"
#include "utils.h"
}

#define XB 256

__device__ __forceinline__ float blk_reduce(float v, bool mx, float *sh)
{
    for (int o = 16; o > 0; o >>= 1) { const float t = __shfl_xor_sync(0xffffffff, v, o); v = mx ? fmaxf(v, t) : v + t; }
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    v = threadIdx.x < (blockDim.x >> 5) ? sh[threadIdx.x] : (mx ? -FLT_MAX : 0.f);
    if (w == 0) for (int o = 16; o > 0; o >>= 1) { const float t = __shfl_xor_sync(0xffffffff, v, o); v = mx ? fmaxf(v, t) : v + t; }
    if (threadIdx.x == 0) sh[0] = v;
    __syncthreads();
    return sh[0];
}

// one block per (b, c) row of S contiguous values: softmax over the positions, or mean / max
__global__ void xv_rows_kernel(const float *x, float *out, int S, long in_b, long out_b, int C, int mode, float clamp)
{
    __shared__ float sh[32];
    const int b = blockIdx.y, c = blockIdx.x;
    const float *r = x + b * in_b + (long)c * S;
    if (mode == 0) {           // softmax over S
        float *w = out + b * out_b + (long)c * S, m = -FLT_MAX, s = 0;
        for (int i = threadIdx.x; i < S; i += blockDim.x) { float v = r[i]; if (clamp > 0) v = fminf(fmaxf(v, -clamp), clamp); m = fmaxf(m, v); }
        m = blk_reduce(m, true, sh);
        for (int i = threadIdx.x; i < S; i += blockDim.x) { float v = r[i]; if (clamp > 0) v = fminf(fmaxf(v, -clamp), clamp); s += __expf(v - m); }
        s = blk_reduce(s, false, sh);
        const float is = 1.f / s;
        for (int i = threadIdx.x; i < S; i += blockDim.x) { float v = r[i]; if (clamp > 0) v = fminf(fmaxf(v, -clamp), clamp); w[i] = __expf(v - m) * is; }
    } else {                    // 1 mean, 2 max
        float a = mode == 2 ? -FLT_MAX : 0.f;
        for (int i = threadIdx.x; i < S; i += blockDim.x) a = mode == 2 ? fmaxf(a, r[i]) : a + r[i];
        a = blk_reduce(a, mode == 2, sh);
        if (threadIdx.x == 0) out[b * out_b + c] = mode == 2 ? a : a / S;
    }
}

// one thread per (b, position, group): grouped channel softmax (groups G of C channels)
__global__ void xv_gsoftmax_kernel(const float *x, float *out, int C, int S, int G, long in_b, long out_b, float clamp, int batch)
{
    const long id = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (long)batch * S * G) return;
    const int g = id % G, i = (id / G) % S, b = id / ((long)G * S), cg = C / G;
    const float *r = x + b * in_b + (long)g * cg * S + i;
    float *w = out + b * out_b + (long)g * cg * S + i, m = -FLT_MAX, s = 0;
    for (int c = 0; c < cg; ++c) { float v = r[(long)c * S]; if (clamp > 0) v = fminf(fmaxf(v, -clamp), clamp); m = fmaxf(m, v); }
    for (int c = 0; c < cg; ++c) { float v = r[(long)c * S]; if (clamp > 0) v = fminf(fmaxf(v, -clamp), clamp); s += __expf(v - m); }
    const float is = 1.f / s;
    for (int c = 0; c < cg; ++c) { float v = r[(long)c * S]; if (clamp > 0) v = fminf(fmaxf(v, -clamp), clamp); w[(long)c * S] = __expf(v - m) * is; }
}

// one thread per (b, position, group): the K largest of the group's channels, descending
__global__ void xv_ctopk_kernel(const float *x, float *out, int C, int S, int G, int K, long in_b, long out_b, int batch)
{
    const long id = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (long)batch * S * G) return;
    const int g = id % G, i = (id / G) % S, b = id / ((long)G * S), cg = C / G;
    const float *r = x + b * in_b + (long)g * cg * S + i;
    float v[32];
    int nv = 0;
    for (int c = 0; c < cg; ++c) {
        const float z = r[(long)c * S];
        if (nv < K) v[nv++] = z; else if (z <= v[K - 1]) continue; else v[K - 1] = z;
        for (int t = nv - 1; t > 0 && v[t] > v[t - 1]; --t) { const float q = v[t]; v[t] = v[t - 1]; v[t - 1] = q; }
    }
    for (int t = 0; t < K; ++t) out[b * out_b + (long)(g * K + t) * S + i] = v[t];
}

// one thread per (b, position): softmax / layer / rms norm over the C channels (stride S)
__global__ void xv_cols_kernel(const float *x, float *out, int C, int S, long in_b, long out_b, int mode, float clamp, float eps, int batch)
{
    const long id = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (long)batch * S) return;
    const int b = id / S, i = id % S;
    const float *r = x + b * in_b + i;
    float *w = out + b * out_b + i;
    if (mode == 0) {            // softmax
        float m = -FLT_MAX, s = 0;
        for (int c = 0; c < C; ++c) { float v = r[(long)c * S]; if (clamp > 0) v = fminf(fmaxf(v, -clamp), clamp); m = fmaxf(m, v); }
        for (int c = 0; c < C; ++c) { float v = r[(long)c * S]; if (clamp > 0) v = fminf(fmaxf(v, -clamp), clamp); s += __expf(v - m); }
        const float is = 1.f / s;
        for (int c = 0; c < C; ++c) { float v = r[(long)c * S]; if (clamp > 0) v = fminf(fmaxf(v, -clamp), clamp); w[(long)c * S] = __expf(v - m) * is; }
    } else {                    // 1 layer norm, 2 rms norm (two-pass in float)
        float m = 0, v = 0;
        if (mode == 1) { for (int c = 0; c < C; ++c) m += r[(long)c * S]; m /= C; }
        for (int c = 0; c < C; ++c) { const float d = r[(long)c * S] - m; v += d * d; }
        const float is = rsqrtf(v / C + eps);
        for (int c = 0; c < C; ++c) w[(long)c * S] = (r[(long)c * S] - m) * is;
    }
}

// group norm: one block per (b, group) of n = C / G x S contiguous values
__global__ void xv_group_norm_kernel(const float *x, float *out, long n, long in_b, long out_b, int G, float eps)
{
    __shared__ float sh[32];
    const int b = blockIdx.y, g = blockIdx.x;
    const float *r = x + b * in_b + g * n;
    float *w = out + b * out_b + g * n, m = 0, v = 0;
    for (long i = threadIdx.x; i < n; i += blockDim.x) m += r[i];
    m = blk_reduce(m, false, sh) / n;
    for (long i = threadIdx.x; i < n; i += blockDim.x) { const float d = r[i] - m; v += d * d; }
    v = blk_reduce(v, false, sh) / n;
    const float is = rsqrtf(v + eps);
    for (long i = threadIdx.x; i < n; i += blockDim.x) w[i] = (r[i] - m) * is;
}

struct xv_ptrs { const float *p[XV_OP_MAXSRC]; };

__global__ void xv_moe_combine_kernel(xv_ptrs ex, const float *w, float *out, int E, long n, long ex_b, int batch)
{
    const long id = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (long)batch * n) return;
    const int b = id / n; const long i = id % n;
    float a = 0;
    for (int e = 0; e < E; ++e) { const float we = w[b * E + e]; if (we != 0.f) a += we * ex.p[e][b * ex_b + i]; }
    out[id] = a;
}

extern "C" void xv_moe_weights(const float *logits, int E, float clamp, int topk, float thr, float *w);
extern "C" void xv_topk_host(const float *score, int n, int k, float *out);

// ---- DETR ops
__global__ void xv_pad_kernel(const float *x, float *out, int C, int H, int W, int OH, int OW, int l, int t, long ib, long ob, int batch)
{
    const long id = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (long)batch * C * OH * OW) return;
    const int ox = id % OW, oy = (id / OW) % OH, c = (id / ((long)OW * OH)) % C, b = id / ((long)OW * OH * C);
    const int ix = ox - l, iy = oy - t;
    out[b * ob + ((long)c * OH + oy) * OW + ox] = (ix >= 0 && ix < W && iy >= 0 && iy < H) ? x[b * ib + ((long)c * H + iy) * W + ix] : 0.f;
}

__global__ void xv_eltwise_kernel(const float *a, const float *bb, float *out, long n, int op, float mn, float mx, int bmode, int S, long ab, long bbs, int batch)
{
    const long id = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (long)batch * n) return;
    const int b = id / n; const long i = id % n;
    const float x = a[b * ab + i];
    float r;
    if (op >= 5 && op <= 7) {   // add / sub / mul; bmode 0 same size, 1 per channel (1 position), 2 per position (1 channel)
        const float y = bb[b * bbs + (bmode == 0 ? i : bmode == 1 ? i / S : i % S)];
        r = op == 5 ? x + y : op == 6 ? x - y : x * y;
    } else if (op == 1) r = 1.f / (1.f + __expf(-x));
    else if (op == 2) { const float c = fminf(fmaxf(x, 0.f), 1.f); r = __logf(fmaxf(c, mn) / fmaxf(1.f - c, mn)); }
    else if (op == 3) r = __expf(x);
    else if (op == 8) r = sinf(x);
    else r = fminf(fmaxf(x, mn), mx);
    out[id] = r;
}

__global__ void xv_colmax_kernel(const float *x, float *out, int C, int S, long ib, int batch)
{
    const long id = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (long)batch * S) return;
    const int b = id / S, i = id % S;
    float m = -FLT_MAX;
    for (int c = 0; c < C; ++c) m = fmaxf(m, x[b * ib + (long)c * S + i]);
    out[id] = m;
}

__global__ void xv_gather_kernel(const float *x, const float *idx, float *out, int C, int S, int K, long ib, long xb, long ob, int batch)
{
    const long id = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (long)batch * C * K) return;
    const int k = id % K, c = (id / K) % C, b = id / ((long)K * C);
    out[b * ob + (long)c * K + k] = x[b * xb + (long)c * S + (int)idx[b * ib + k]];
}

// bilinear resize (align_corners=False, no antialias: F.interpolate)
__global__ void xv_resize_kernel(const float *x, float *out, int C, int H, int W, int OH, int OW, long ib, long ob, int batch)
{
    const long id = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (long)batch * C * OH * OW) return;
    const int ox = id % OW, oy = (id / OW) % OH, c = (id / ((long)OW * OH)) % C, b = id / ((long)OW * OH * C);
    float fy = (oy + 0.5f) * ((float)H / OH) - 0.5f, fx = (ox + 0.5f) * ((float)W / OW) - 0.5f;
    if (fy < 0) fy = 0;
    if (fx < 0) fx = 0;
    const int y0 = (int)fy, x0 = (int)fx, y1 = y0 + (y0 < H - 1), x1 = x0 + (x0 < W - 1);
    const float ly = fy - y0, lx = fx - x0;
    const float *p = x + b * ib + (long)c * H * W;
    out[b * ob + ((long)c * OH + oy) * OW + ox] = (1 - ly) * ((1 - lx) * p[y0 * W + x0] + lx * p[y0 * W + x1]) + ly * ((1 - lx) * p[y1 * W + x0] + lx * p[y1 * W + x1]);
}

__global__ void xv_slice_kernel(const float *x, float *out, int C, int HW, int n, int start, long ib, long ob, int batch)
{
    const long id = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (long)batch * C * n) return;
    const int i = id % n, c = (id / n) % C, b = id / ((long)n * C);
    out[b * ob + (long)c * n + i] = x[b * ib + (long)c * HW + start + i];
}

struct xv_msda_p { int nlev, npts[8], lh[8], lw[8], start[8]; };

// one thread per (b, q, head, dim): the head's softmax over all its points, bilinear / discrete samples summed
__global__ void xv_msda_kernel(const float *val, const float *off, const float *att, const float *ref, float *out, xv_msda_p lp,
                               int heads, int hd, int P, int L, int Q, int ref_dims, float osc, int discrete,
                               long vb, long ofb, long ab, long rb, long ob, int batch)
{
    const long id = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (long)batch * Q * heads * hd) return;
    const int q = id % Q, d = (id / Q) % hd, h = (id / ((long)Q * hd)) % heads, b = id / ((long)Q * hd * heads);
    const float *of = off + b * ofb, *at = att + b * ab, *rf = ref + b * rb, *v0 = val + b * vb + (long)(h * hd + d) * L;
    float m = -FLT_MAX;
    for (int p = 0; p < P; ++p) m = fmaxf(m, at[(long)(h * P + p) * Q + q]);
    float s = 0;
    for (int p = 0; p < P; ++p) s += __expf(at[(long)(h * P + p) * Q + q] - m);
    const float is = 1.f / s, rx = rf[q], ry = rf[Q + q], rw = ref_dims == 4 ? rf[2 * Q + q] : 0.f, rh = ref_dims == 4 ? rf[3 * Q + q] : 0.f;
    float acc = 0;
    int pi = 0;
    for (int lv = 0; lv < lp.nlev; ++lv) {
        const int H = lp.lh[lv], W = lp.lw[lv];
        const float *v = v0 + lp.start[lv];
        for (int p = 0; p < lp.npts[lv]; ++p, ++pi) {
            const float w = __expf(at[(long)(h * P + pi) * Q + q] - m) * is;
            const float ox = of[(long)((h * P + pi) * 2) * Q + q], oy = of[(long)((h * P + pi) * 2 + 1) * Q + q];
            float lx, ly;
            if (ref_dims == 4) { const float sc = osc / lp.npts[lv]; lx = rx + ox * sc * rw; ly = ry + oy * sc * rh; }
            else { lx = rx + ox / W; ly = ry + oy / H; }
            float smp;
            if (discrete) {
                int ix = (int)(lx * W + 0.5f), iy = (int)(ly * H + 0.5f);
                ix = min(max(ix, 0), H - 1); iy = min(max(iy, 0), H - 1); ix = min(ix, W - 1);
                smp = v[iy * W + ix];
            } else {
                const float px = lx * W - 0.5f, py = ly * H - 0.5f;
                const int x0 = (int)floorf(px), y0 = (int)floorf(py);
                const float ax = px - x0, ay = py - y0;
                smp = 0;
                if (y0 >= 0 && y0 < H) { if (x0 >= 0 && x0 < W) smp += (1 - ax) * (1 - ay) * v[y0 * W + x0]; if (x0 + 1 >= 0 && x0 + 1 < W) smp += ax * (1 - ay) * v[y0 * W + x0 + 1]; }
                if (y0 + 1 >= 0 && y0 + 1 < H) { if (x0 >= 0 && x0 < W) smp += (1 - ax) * ay * v[(y0 + 1) * W + x0]; if (x0 + 1 >= 0 && x0 + 1 < W) smp += ax * ay * v[(y0 + 1) * W + x0 + 1]; }
            }
            acc += w * smp;
        }
    }
    out[b * ob + (long)(h * hd + d) * Q + q] = acc;
}

/* TensorRT plugins (src/xv_trt.cpp): the [xv_msda] kernel on contiguous (batch, C, len) buffers, and the
   [xv_moe] routing weights (xv_moe_weights) on the GPU */
extern "C" void xv_msda_launch(const float *val, const float *off, const float *att, const float *ref, float *out, int C, int L, int Q,
                               int heads, int nlev, const int *npts, const int *lh, const int *lw, int ref_dims, float osc,
                               int discrete, int batch, cudaStream_t st)
{
    xv_msda_p lp; int P = 0, st0 = 0;
    lp.nlev = nlev;
    for (int i = 0; i < nlev; ++i) { lp.npts[i] = npts[i]; lp.lh[i] = lh[i]; lp.lw[i] = lw[i]; lp.start[i] = st0; st0 += lh[i] * lw[i]; P += npts[i]; }
    const int hd = C / heads;
    const long n = (long)batch * Q * heads * hd;
    xv_msda_kernel<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(val, off, att, ref, out, lp, heads, hd, P, L, Q, ref_dims, osc, discrete,
        (long)C * L, (long)heads * P * 2 * Q, (long)heads * P * Q, (long)ref_dims * Q, (long)C * Q, batch);
}

__global__ void xv_moe_weights_kernel(const float *logits, int E, float clamp, int topk, float thr, float *w, int batch)
{
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch) return;
    const float *lg = logits + (long)b * E; float *wb = w + (long)b * E;
    float p[64], m = -FLT_MAX, s = 0; int idx[64], keep[64], i, j;
    for (i = 0; i < E; ++i) { p[i] = clamp > 0 ? fminf(fmaxf(lg[i], -clamp), clamp) : lg[i]; if (p[i] > m) m = p[i]; }
    for (i = 0; i < E; ++i) { p[i] = expf(p[i] - m); s += p[i]; }
    for (i = 0; i < E; ++i) { p[i] /= s; idx[i] = i; }
    for (i = 0; i < E; ++i) for (j = i + 1; j < E; ++j) if (p[idx[j]] > p[idx[i]]) { const int t = idx[i]; idx[i] = idx[j]; idx[j] = t; }
    if (topk > E) topk = E;
    s = 0;
    for (i = 0; i < topk; ++i) s += p[idx[i]];
    for (i = 0; i < E; ++i) wb[i] = 0;
    for (i = 0; i < topk; ++i) wb[idx[i]] = p[idx[i]] / s;
    if (thr > 0) {
        s = 0;
        for (i = 0; i < topk; ++i) { keep[i] = i == 0 || wb[idx[i]] >= thr; if (keep[i]) s += wb[idx[i]]; }
        for (i = 0; i < topk; ++i) wb[idx[i]] = keep[i] ? wb[idx[i]] / (s > 1.1920929e-07f ? s : 1.1920929e-07f) : 0;
    }
}

extern "C" void xv_moe_weights_launch(const float *logits, int E, float clamp, int topk, float thr, float *w, int batch, cudaStream_t st)
{
    xv_moe_weights_kernel<<<(batch + 63) / 64, 64, 0, st>>>(logits, E, clamp, topk, thr, w, batch);
}


static float *g_xv_scratch = NULL; static size_t g_xv_scratch_n = 0;
static float *xv_scratch(size_t n)
{
    if (n > g_xv_scratch_n) { if (g_xv_scratch) cuda_free(g_xv_scratch); g_xv_scratch = cuda_make_array(NULL, n); g_xv_scratch_n = n; }
    return g_xv_scratch;
}

static int xv_detr_gpu(const layer &l, network_state state, xv_op *o, cudaStream_t st)
{
    const layer *L = state.net.layers;
    const long nb = l.batch;
    switch (o->kind) {
    case XV_K_CONST: return 1;
    case XV_K_PAD: { const layer *s = &L[o->src[0]]; const long n = nb * l.outputs;
        xv_pad_kernel<<<(unsigned)((n + XB - 1) / XB), XB, 0, st>>>(s->output_gpu, l.output_gpu, s->out_c, s->out_h, s->out_w, l.out_h, l.out_w, o->pad[0], o->pad[2], s->outputs, l.outputs, l.batch);
        return 1; }
    case XV_K_ELTWISE: { const layer *s = &L[o->src[0]], *B = o->nsrc == 2 ? &L[o->src[1]] : NULL;
        const int S = s->out_w * s->out_h, bmode = !B ? 0 : B->outputs == s->outputs ? 0 : B->out_c == 1 ? 2 : 1;
        xv_eltwise_kernel<<<(unsigned)((nb * l.outputs + XB - 1) / XB), XB, 0, st>>>(s->output_gpu, B ? B->output_gpu : NULL, l.output_gpu, l.outputs,
            o->eop, o->emin, o->emax, bmode, S, s->outputs, B ? B->outputs : 0, l.batch);
        return 1; }
    case XV_K_FLATCAT: { size_t at = 0;
        for (int i = 0; i < o->nsrc; ++i) { const layer *s = &L[o->src[i]]; const int S = s->out_w * s->out_h;
            for (int b = 0; b < l.batch; ++b)
                CHECK_CUDA(cudaMemcpy2DAsync(l.output_gpu + (size_t)b * l.outputs + at, (size_t)l.out_w * sizeof(float), s->output_gpu + (size_t)b * s->outputs,
                                             (size_t)S * sizeof(float), (size_t)S * sizeof(float), l.out_c, cudaMemcpyDeviceToDevice, st));
            at += S; }
        return 1; }
    case XV_K_TOPK: { const layer *s = &L[o->src[0]]; const int S = s->out_w * s->out_h;
        float *mx = xv_scratch((size_t)l.batch * S);
        xv_colmax_kernel<<<(unsigned)((nb * S + XB - 1) / XB), XB, 0, st>>>(s->output_gpu, mx, s->out_c, S, s->outputs, l.batch);
        float *h = (float *)xcalloc((size_t)l.batch * S, sizeof(float));
        cuda_pull_array(mx, h, (size_t)l.batch * S);
        for (int b = 0; b < l.batch; ++b) xv_topk_host(h + (size_t)b * S, S, o->k, l.output + (size_t)b * l.outputs);
        free(h);
        cuda_push_array(l.output_gpu, l.output, (size_t)l.batch * l.outputs);
        return 1; }
    case XV_K_SLICE: { const layer *s = &L[o->src[0]]; const long n = nb * l.outputs;
        xv_slice_kernel<<<(unsigned)((n + XB - 1) / XB), XB, 0, st>>>(s->output_gpu, l.output_gpu, l.out_c, s->out_h * s->out_w, l.out_h * l.out_w, o->k, s->outputs, l.outputs, l.batch);
        return 1; }
    case XV_K_RESIZE: { const layer *s = &L[o->src[0]]; const long n = nb * l.outputs;
        xv_resize_kernel<<<(unsigned)((n + XB - 1) / XB), XB, 0, st>>>(s->output_gpu, l.output_gpu, s->out_c, s->out_h, s->out_w, l.out_h, l.out_w, s->outputs, l.outputs, l.batch);
        return 1; }
    case XV_K_GATHER: { const layer *s = &L[o->src[0]], *ix = &L[o->src[1]]; const long n = nb * s->out_c * o->k;
        xv_gather_kernel<<<(unsigned)((n + XB - 1) / XB), XB, 0, st>>>(s->output_gpu, ix->output_gpu, l.output_gpu, s->out_c, s->out_w * s->out_h, o->k,
            ix->outputs, s->outputs, l.outputs, l.batch);
        return 1; }
    case XV_K_MSDA: { const layer *v = &L[o->src[0]], *of = &L[o->src[1]], *a = &L[o->src[2]], *rf = &L[o->src[3]];
        xv_msda_p lp; int P = 0, st0 = 0;
        lp.nlev = o->nlev;
        for (int i = 0; i < o->nlev; ++i) { lp.npts[i] = o->npts[i]; lp.lh[i] = o->lev_h[i]; lp.lw[i] = o->lev_w[i]; lp.start[i] = st0; st0 += o->lev_h[i] * o->lev_w[i]; P += o->npts[i]; }
        const int Q = of->out_w * of->out_h, hd = v->out_c / o->heads;
        const long n = nb * Q * o->heads * hd;
        xv_msda_kernel<<<(unsigned)((n + XB - 1) / XB), XB, 0, st>>>(v->output_gpu, of->output_gpu, a->output_gpu, rf->output_gpu, l.output_gpu, lp,
            o->heads, hd, P, v->out_w * v->out_h, Q, o->ref_dims, o->off_scale, o->discrete, v->outputs, of->outputs, a->outputs, rf->outputs, l.outputs, l.batch);
        return 1; }
    case XV_K_DETR: { const layer *g = &L[o->src[0]], *bx = &L[o->src[1]]; const int Q = l.out_w;
        for (int b = 0; b < l.batch; ++b) {
            CHECK_CUDA(cudaMemcpyAsync(l.output_gpu + (size_t)b * l.outputs, bx->output_gpu + (size_t)b * bx->outputs, (size_t)4 * Q * sizeof(float), cudaMemcpyDeviceToDevice, st));
            CHECK_CUDA(cudaMemcpyAsync(l.output_gpu + (size_t)b * l.outputs + 4 * Q, g->output_gpu + (size_t)b * g->outputs, (size_t)g->out_c * Q * sizeof(float), cudaMemcpyDeviceToDevice, st));
        }
        cuda_pull_array(l.output_gpu, l.output, (size_t)l.batch * l.outputs);   // the detections are read on the host
        return 1; }
    }
    return 0;
}

extern "C" void forward_xv_op_layer_gpu(const layer l, network_state state)
{
    xv_op *o = (xv_op *)l.xv_ext;
    cudaStream_t st = get_cuda_stream();
    if (xv_detr_gpu(l, state, o, st)) { CHECK_CUDA(cudaPeekAtLastError()); return; }
    const layer *L = state.net.layers, *s0 = &L[o->src[0]];
    const int C = s0->out_c, S = s0->out_w * s0->out_h;
    switch (o->kind) {
    case XV_K_MATMUL: {
        const layer *B = &L[o->src[1]];
        const int lda = o->ta ? o->M : o->K, ldb = o->tb ? o->K : o->N;
        for (int b = 0; b < l.batch; ++b)
            gemm_ongpu(o->ta, o->tb, o->M, o->N, o->K, o->alpha, s0->output_gpu + (size_t)b * s0->outputs, lda,
                       B->output_gpu + (size_t)b * B->outputs, ldb, 0, l.output_gpu + (size_t)b * l.outputs, o->N);
        break;
    }
    case XV_K_SOFTMAX:
        if (o->axis) xv_rows_kernel<<<dim3(C, l.batch), XB, 0, st>>>(s0->output_gpu, l.output_gpu, S, s0->outputs, l.outputs, C, 0, o->clamp);
        else if (o->groups > 1) xv_gsoftmax_kernel<<<(unsigned)((l.batch * (long)S * o->groups + XB - 1) / XB), XB, 0, st>>>(s0->output_gpu, l.output_gpu, C, S, o->groups, s0->outputs, l.outputs, o->clamp, l.batch);
        else xv_cols_kernel<<<(unsigned)((l.batch * (long)S + XB - 1) / XB), XB, 0, st>>>(s0->output_gpu, l.output_gpu, C, S, s0->outputs, l.outputs, 0, o->clamp, 0, l.batch);
        break;
    case XV_K_CTOPK:
        if (o->k > 32) error("[xv_ctopk]: k <= 32", DARKNET_LOC);
        xv_ctopk_kernel<<<(unsigned)((l.batch * (long)S * o->groups + XB - 1) / XB), XB, 0, st>>>(s0->output_gpu, l.output_gpu, C, S, o->groups, o->k, s0->outputs, l.outputs, l.batch);
        break;
    case XV_K_REDUCE:
        xv_rows_kernel<<<dim3(C, l.batch), XB, 0, st>>>(s0->output_gpu, l.output_gpu, S, s0->outputs, l.outputs, C, o->op ? 2 : 1, 0);
        break;
    case XV_K_NORM:
        if (o->norm == 2) xv_group_norm_kernel<<<dim3(o->groups, l.batch), XB, 0, st>>>(s0->output_gpu, l.output_gpu, (long)(C / o->groups) * S, s0->outputs, l.outputs, o->groups, o->eps);
        else xv_cols_kernel<<<(unsigned)((l.batch * (long)S + XB - 1) / XB), XB, 0, st>>>(s0->output_gpu, l.output_gpu, C, S, s0->outputs, l.outputs, o->norm == 0 ? 1 : 2, 0, o->eps, l.batch);
        break;
    case XV_K_MOE: {           // routing on the host (E <= 15 values per image), the weighted sum on the GPU
        const int E = o->nsrc - 1;
        float *lg = (float *)xcalloc((size_t)l.batch * s0->outputs, sizeof(float));
        cuda_pull_array(s0->output_gpu, lg, (size_t)l.batch * s0->outputs);
        for (int b = 0; b < l.batch; ++b) {
            float m[XV_OP_MAXSRC];
            for (int c = 0; c < E; ++c) { double a = 0; for (int i = 0; i < S; ++i) a += lg[(size_t)b * s0->outputs + (size_t)c * S + i]; m[c] = (float)(a / S); }
            xv_moe_weights(m, E, o->clamp, o->topk, o->threshold, o->w + (size_t)b * E);
        }
        free(lg);
        cuda_push_array(o->w_gpu, o->w, (size_t)l.batch * E);
        xv_ptrs ex;
        for (int e = 0; e < E; ++e) ex.p[e] = L[o->src[1 + e]].output_gpu;
        const long n = l.outputs;
        xv_moe_combine_kernel<<<(unsigned)((l.batch * n + XB - 1) / XB), XB, 0, st>>>(ex, o->w_gpu, l.output_gpu, E, n, L[o->src[1]].outputs, l.batch);
        break;
    }
    }
    CHECK_CUDA(cudaPeekAtLastError());
}
