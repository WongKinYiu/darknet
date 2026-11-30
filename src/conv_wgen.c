/* re-parameterised convolution kernels ([convolutional] wgen=orepa|refconv).
 *
 * The conv kernel W (l->weights, O x I x 3 x 3) is not a parameter: it is generated from parameter tensors before
 * every forward pass, and the accumulated dL/dW (l->weight_updates) is mapped back to the tensors before every
 * optimizer step (src/yolov7_optim.c). Both maps are (multi)linear, so everything downstream (accumulation, DDP
 * all-reduce of the tensor gradients, loss scaling, SGD / nesterov / weight decay, EMA) acts on the tensors exactly
 * as PyTorch autograd + train.py does. The weights file stores the tensors instead of W.
 *
 * wgen=orepa: YOLOv7 models/common.py OREPA_3x3_RepConv (Hu et al., "Online Convolutional Re-parameterization",
 *   CVPR 2022), groups 1, internal channels = I, expand ratio 8, no identity branch:
 *     W[o,i,hw] = v0[o] origin[o,i,hw] + v1[o] avg[o,i] / 9 + v2[o] pfir[o,i] prior[o,hw]
 *               + v3[o] sum_t conv2[o,t,hw] (idconv1[t,i] + delta_ti) + v4[o] sum_e dw[8i+e,hw] pw[o,8i+e]
 *   tensors: 0 origin O.I.9, 1 avg_conv O.I, 2 pfir_conv O.I, 3 idconv1 I.I, 4 conv2 O.I.9, 5 gconv_dw 8I.9,
 *            6 gconv_pw O.8I, 7 vector 5.O; constant: prior O.9 (frequency prior, OREPA_3x3_RepConv.fre_init).
 *   All tensors are in pg0 (no weight decay), as YOLOv7 train.py puts every rbr_dense.weight_rbr_* / vector there.
 * wgen=refconv: RefConv (Cai et al., "RefConv: Re-parameterized Refocusing Convolution for Powerful ConvNets",
 *   ICLR 2024, github.com/Aiolus-X/RefConv): W = Wb + Wb (*) Wr, a 3x3 depth-wise convolution (padding 1) over the
 *   O.I kernel slices of the frozen basis Wb; tensors: 0 basis O.I.9 (frozen), 1 convmap O.I.9 (pg1, decay - an
 *   nn.Conv2d weight in train.py's parameter groups).
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "conv_wgen.h"
#include "utils.h"
#ifdef GPU
#include "dark_cuda.h"
#endif
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define OREPA_E 8

int conv_wgen_type(const char *s)
{
    if (!s || !*s || !strcmp(s, "0") || !strcmp(s, "none")) return 0;
    if (!strcmp(s, "orepa")) return DN_WGEN_OREPA;
    if (!strcmp(s, "refconv")) return DN_WGEN_REFCONV;
    error("[convolutional] wgen: expected orepa or refconv", DARKNET_LOC);
    return 0;
}

static float uniform_pm(float b) { return b * (2.f * rand_uniform(0, 1) - 1.f); }

void conv_wgen_setup(layer *l, int type)
{
    const size_t O = l->n, I = l->c, K2 = 9;
    int k;
    if (!type) return;
    if (l->size != 3 || l->groups != 1 || l->dilation != 1)
        error("[convolutional] wgen= needs size=3, groups=1, dilation=1", DARKNET_LOC);
    if (l->binary || l->xnor || l->share_layer || l->repopt || l->kmask)
        error("[convolutional] wgen= cannot be combined with binary / xnor / share_index / repopt / kmask", DARKNET_LOC);
    l->wgen = type;
    if (type == DN_WGEN_OREPA) {
        const size_t n[8] = { O * I * K2, O * I, O * I, I * I, O * I * K2, OREPA_E * I * K2, O * OREPA_E * I, 5 * O };
        l->wgen_nt = 8;
        for (k = 0; k < 8; ++k) l->wgen_n[k] = n[k];
    } else {
        l->wgen_nt = 2;
        l->wgen_n[0] = l->wgen_n[1] = O * I * K2;
    }
    for (k = 0; k < l->wgen_nt; ++k) {
        l->wgen_p[k] = (float *)xcalloc(l->wgen_n[k], sizeof(float));
        l->wgen_g[k] = (float *)xcalloc(l->wgen_n[k], sizeof(float));
    }
    l->wgen_valid = (int *)xcalloc(1, sizeof(int));
    if (type == DN_WGEN_OREPA) {   /* defaults (a weights file overrides them): OREPA_3x3_RepConv initialisation */
        size_t i;
        const float b3 = sqrtf(3.f / (I * K2)), b1 = sqrtf(3.f / I), bdw = sqrtf(3.f / K2), bpw = sqrtf(3.f / (OREPA_E * I));
        for (i = 0; i < l->wgen_n[0]; ++i) l->wgen_p[0][i] = uniform_pm(b3), l->wgen_p[4][i] = uniform_pm(b3);
        for (i = 0; i < O * I; ++i) l->wgen_p[1][i] = uniform_pm(b1), l->wgen_p[2][i] = uniform_pm(b1);
        for (i = 0; i < l->wgen_n[5]; ++i) l->wgen_p[5][i] = uniform_pm(bdw);
        for (i = 0; i < l->wgen_n[6]; ++i) l->wgen_p[6][i] = uniform_pm(bpw);
        const float v0[5] = { 0.25f, 0.25f, 0.f, 0.5f, 0.5f };
        for (k = 0; k < 5; ++k) for (i = 0; i < O; ++i) l->wgen_p[7][k * O + i] = v0[k];
        l->wgen_c = (float *)xcalloc(O * K2, sizeof(float));
        const double half = O / 2.0;
        size_t o; int h, w;
        for (o = 0; o < O; ++o) for (h = 0; h < 3; ++h) for (w = 0; w < 3; ++w)
            l->wgen_c[o * K2 + h * 3 + w] = (float)((double)o < half ? cos(M_PI * (h + 0.5) * (o + 1) / 3)
                                                                     : cos(M_PI * (w + 0.5) * (o + 1 - half) / 3));
    }
#ifdef GPU
    if (gpu_index >= 0) {
        for (k = 0; k < l->wgen_nt; ++k) {
            l->wgen_p_gpu[k] = cuda_make_array(l->wgen_p[k], l->wgen_n[k]);
            l->wgen_g_gpu[k] = cuda_make_array(NULL, l->wgen_n[k]);
        }
        if (l->wgen_c) l->wgen_c_gpu = cuda_make_array(l->wgen_c, O * K2);
        l->wgen_s_n = type == DN_WGEN_OREPA ? 4 * O * I * K2 + I * I : 0;   /* K13, G', P, Q, then A (I x I) */
        if (l->wgen_s_n) l->wgen_s_gpu = cuda_make_array(NULL, l->wgen_s_n);
    }
#endif
}

void conv_wgen_free(layer *l)
{
    int k;
    for (k = 0; k < l->wgen_nt; ++k) {
        free(l->wgen_p[k]); free(l->wgen_g[k]);
        l->wgen_p[k] = l->wgen_g[k] = NULL;
#ifdef GPU
        if (l->wgen_p_gpu[k]) cuda_free(l->wgen_p_gpu[k]);
        if (l->wgen_g_gpu[k]) cuda_free(l->wgen_g_gpu[k]);
        l->wgen_p_gpu[k] = l->wgen_g_gpu[k] = NULL;
#endif
    }
    free(l->wgen_c); l->wgen_c = NULL;
    free(l->wgen_valid); l->wgen_valid = NULL;
#ifdef GPU
    if (l->wgen_c_gpu) cuda_free(l->wgen_c_gpu);
    if (l->wgen_s_gpu) cuda_free(l->wgen_s_gpu);
    l->wgen_c_gpu = l->wgen_s_gpu = NULL;
#endif
    l->wgen_nt = 0;
}

int conv_wgen_group(const layer *l, int k)
{
    if (l->wgen == DN_WGEN_OREPA) return 0;
    return k == 0 ? -2 : 1;
}

void conv_wgen_invalidate(layer *l) { if (l->wgen_valid) *l->wgen_valid = 0; }

static void orepa_A(const layer *l, float *A)   /* idconv1 + identity, T x I (T = I) */
{
    const size_t I = l->c;
    size_t t, i;
    for (t = 0; t < I; ++t) for (i = 0; i < I; ++i) A[t * I + i] = l->wgen_p[3][t * I + i] + (t == i ? 1.f : 0.f);
}

void conv_wgen_generate(layer *l)
{
    const int O = l->n, I = l->c, K2 = 9;
    if (!l->wgen || (l->wgen_valid && *l->wgen_valid)) return;
    if (l->wgen == DN_WGEN_REFCONV) {
        const float *Wb = l->wgen_p[0], *Wr = l->wgen_p[1];
        int c;
        #pragma omp parallel for
        for (c = 0; c < O * I; ++c) {
            int y, x, ky, kx;
            for (y = 0; y < 3; ++y) for (x = 0; x < 3; ++x) {
                float s = Wb[c * K2 + y * 3 + x];
                for (ky = 0; ky < 3; ++ky) for (kx = 0; kx < 3; ++kx) {
                    const int yy = y + ky - 1, xx = x + kx - 1;
                    if (yy >= 0 && yy < 3 && xx >= 0 && xx < 3) s += Wr[c * K2 + ky * 3 + kx] * Wb[c * K2 + yy * 3 + xx];
                }
                l->weights[c * K2 + y * 3 + x] = s;
            }
        }
    } else {
        float *A = (float *)xcalloc((size_t)I * I, sizeof(float));
        const float *org = l->wgen_p[0], *avg = l->wgen_p[1], *pf = l->wgen_p[2], *c2 = l->wgen_p[4];
        const float *dw = l->wgen_p[5], *pw = l->wgen_p[6], *v = l->wgen_p[7], *pr = l->wgen_c;
        const float inv9 = (float)(1.0 / 9);
        int o;
        orepa_A(l, A);
        #pragma omp parallel for
        for (o = 0; o < O; ++o) {
            int i, t, e, hw;
            for (i = 0; i < I; ++i) for (hw = 0; hw < K2; ++hw) {
                float k13 = 0, kdw = 0;
                for (t = 0; t < I; ++t) k13 += c2[((size_t)o * I + t) * K2 + hw] * A[(size_t)t * I + i];
                for (e = 0; e < OREPA_E; ++e) kdw += dw[((size_t)i * OREPA_E + e) * K2 + hw] * pw[(size_t)o * OREPA_E * I + i * OREPA_E + e];
                const size_t j = ((size_t)o * I + i) * K2 + hw;
                l->weights[j] = v[o] * org[j] + v[O + o] * (avg[(size_t)o * I + i] * inv9) + v[2 * O + o] * (pf[(size_t)o * I + i] * pr[o * K2 + hw])
                              + v[3 * O + o] * k13 + v[4 * O + o] * kdw;
            }
        }
        free(A);
    }
    if (l->wgen_valid) *l->wgen_valid = 1;
}

void conv_wgen_map_grads(layer *l)
{
    const int O = l->n, I = l->c, K2 = 9;
    const float *G = l->weight_updates;
    if (!l->wgen) return;
    if (l->wgen == DN_WGEN_REFCONV) {
        const float *Wb = l->wgen_p[0];
        float *gr = l->wgen_g[1];
        int c;
        #pragma omp parallel for
        for (c = 0; c < O * I; ++c) {
            int y, x, ky, kx;
            for (ky = 0; ky < 3; ++ky) for (kx = 0; kx < 3; ++kx) {
                float s = 0;
                for (y = 0; y < 3; ++y) for (x = 0; x < 3; ++x) {
                    const int yy = y + ky - 1, xx = x + kx - 1;
                    if (yy >= 0 && yy < 3 && xx >= 0 && xx < 3) s += G[c * K2 + y * 3 + x] * Wb[c * K2 + yy * 3 + xx];
                }
                gr[c * K2 + ky * 3 + kx] += s;
            }
        }
    } else {
        float *A = (float *)xcalloc((size_t)I * I, sizeof(float));
        const float *org = l->wgen_p[0], *avg = l->wgen_p[1], *pf = l->wgen_p[2], *c2 = l->wgen_p[4];
        const float *dw = l->wgen_p[5], *pw = l->wgen_p[6], *v = l->wgen_p[7], *pr = l->wgen_c;
        float *g0 = l->wgen_g[0], *g1 = l->wgen_g[1], *g2 = l->wgen_g[2], *g3 = l->wgen_g[3], *g4 = l->wgen_g[4];
        float *g5 = l->wgen_g[5], *g6 = l->wgen_g[6], *g7 = l->wgen_g[7];
        const float inv9 = (float)(1.0 / 9);
        int o, t;
        orepa_A(l, A);
        #pragma omp parallel for
        for (o = 0; o < O; ++o) {     /* per output channel: origin, avg, pfir, conv2, pw, vector */
            int i, tt, e, hw;
            double sv[5] = { 0, 0, 0, 0, 0 };
            for (i = 0; i < I; ++i) {
                float sg = 0, sp = 0;
                for (hw = 0; hw < K2; ++hw) {
                    const size_t j = ((size_t)o * I + i) * K2 + hw;
                    float k13 = 0, kdw = 0;
                    for (tt = 0; tt < I; ++tt) k13 += c2[((size_t)o * I + tt) * K2 + hw] * A[(size_t)tt * I + i];
                    for (e = 0; e < OREPA_E; ++e) kdw += dw[((size_t)i * OREPA_E + e) * K2 + hw] * pw[(size_t)o * OREPA_E * I + i * OREPA_E + e];
                    g0[j] += v[o] * G[j];
                    sg += G[j];
                    sp += G[j] * pr[o * K2 + hw];
                    sv[0] += (double)G[j] * org[j];
                    sv[2] += (double)G[j] * pf[(size_t)o * I + i] * pr[o * K2 + hw];
                    sv[3] += (double)G[j] * k13;
                    sv[4] += (double)G[j] * kdw;
                }
                g1[(size_t)o * I + i] += v[O + o] * inv9 * sg;
                g2[(size_t)o * I + i] += v[2 * O + o] * sp;
                sv[1] += (double)sg * avg[(size_t)o * I + i] * inv9;
                for (e = 0; e < OREPA_E; ++e) {
                    float s = 0;
                    for (hw = 0; hw < K2; ++hw) s += G[((size_t)o * I + i) * K2 + hw] * dw[((size_t)i * OREPA_E + e) * K2 + hw];
                    g6[(size_t)o * OREPA_E * I + i * OREPA_E + e] += v[4 * O + o] * s;
                }
            }
            for (tt = 0; tt < I; ++tt) for (hw = 0; hw < K2; ++hw) {
                float s = 0;
                for (i = 0; i < I; ++i) s += G[((size_t)o * I + i) * K2 + hw] * A[(size_t)tt * I + i];
                g4[((size_t)o * I + tt) * K2 + hw] += v[3 * O + o] * s;
            }
            for (e = 0; e < 5; ++e) g7[e * O + o] += (float)sv[e];
        }
        #pragma omp parallel for
        for (t = 0; t < I; ++t) {     /* idconv1[t,i] = sum_o v3[o] sum_hw G[o,i,hw] conv2[o,t,hw]; gconv_dw */
            int i, oo, hw, e;
            for (i = 0; i < I; ++i) {
                float s = 0;
                for (oo = 0; oo < O; ++oo) for (hw = 0; hw < K2; ++hw)
                    s += v[3 * O + oo] * G[((size_t)oo * I + i) * K2 + hw] * c2[((size_t)oo * I + t) * K2 + hw];
                g3[(size_t)t * I + i] += s;
            }
            i = t;    /* gconv_dw rows 8i .. 8i+7 */
            for (e = 0; e < OREPA_E; ++e) for (hw = 0; hw < K2; ++hw) {
                float s = 0;
                for (oo = 0; oo < O; ++oo) s += v[4 * O + oo] * G[((size_t)oo * I + i) * K2 + hw] * pw[(size_t)oo * OREPA_E * I + i * OREPA_E + e];
                g5[((size_t)i * OREPA_E + e) * K2 + hw] += s;
            }
        }
        free(A);
    }
    memset(l->weight_updates, 0, (size_t)l->nweights * sizeof(float));
}

void conv_wgen_save(layer *l, FILE *fp)
{
    int k;
#ifdef GPU
    if (gpu_index >= 0) conv_wgen_pull(l);
#endif
    for (k = 0; k < l->wgen_nt; ++k) fwrite(l->wgen_p[k], sizeof(float), l->wgen_n[k], fp);
}

void conv_wgen_load(layer *l, FILE *fp)
{
    int k;
    for (k = 0; k < l->wgen_nt; ++k)
        if (fread(l->wgen_p[k], sizeof(float), l->wgen_n[k], fp) != l->wgen_n[k])
            printf("\n Warning: Unexpected end of weights-file! wgen tensor %d - l.index = %d \n", k, l->index);
    conv_wgen_invalidate(l);
#ifdef GPU
    if (gpu_index >= 0) conv_wgen_push(l);
#endif
    conv_wgen_generate(l);       /* l->weights (host) - also what a CPU-side consumer of the weights expects */
}

void conv_kmask_apply(float *w, size_t n, int k2, int mask)
{
    size_t i;
    if (!mask) return;
    for (i = 0; i < n; ++i) if (!((mask >> (int)(i % (size_t)k2)) & 1)) w[i] = 0;
}
