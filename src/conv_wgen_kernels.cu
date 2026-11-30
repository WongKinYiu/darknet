// GPU side of src/conv_wgen.c (re-parameterised conv kernels). Same formulas as the CPU reference; the
// OREPA 1x1-kxk products (K13 = conv2 x (idconv1 + I) and its gradients) are cuBLAS GEMMs.
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include "dark_cuda.h"
#include "conv_wgen.h"
#include "convolutional_layer.h"

#define WG_BLOCK 256
#define OREPA_E 8

static unsigned wg_blocks(size_t n) { return (unsigned)((n + WG_BLOCK - 1) / WG_BLOCK); }

__global__ void wg_orepa_A_kernel(int I, const float *idc1, float *A)
{
    const size_t j = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= (size_t)I * I) return;
    A[j] = idc1[j] + ((int)(j / I) == (int)(j % I) ? 1.f : 0.f);
}

__global__ void wg_orepa_gen_kernel(int O, int I, const float *org, const float *avg, const float *pf, const float *k13,
                                    const float *dw, const float *pw, const float *v, const float *pr, float *W)
{
    const size_t j = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= (size_t)O * I * 9) return;
    const int hw = (int)(j % 9), i = (int)((j / 9) % I), o = (int)(j / ((size_t)9 * I));
    float kdw = 0;
    for (int e = 0; e < OREPA_E; ++e) kdw += dw[((size_t)i * OREPA_E + e) * 9 + hw] * pw[(size_t)o * OREPA_E * I + i * OREPA_E + e];
    const size_t oi = (size_t)o * I + i;
    W[j] = v[o] * org[j] + v[O + o] * (avg[oi] * (float)(1.0 / 9)) + v[2 * O + o] * (pf[oi] * pr[o * 9 + hw])
         + v[3 * O + o] * k13[j] + v[4 * O + o] * kdw;
}

__global__ void wg_scale_rows_kernel(int O, size_t per, const float *v3, const float *G, float *out)
{
    const size_t j = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= (size_t)O * per) return;
    out[j] = v3[j / per] * G[j];
}

// [a][b][9] -> [b][a][9]
__global__ void wg_permute_kernel(int A_, int B_, const float *x, float *y)
{
    const size_t j = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= (size_t)A_ * B_ * 9) return;
    const int hw = (int)(j % 9), b = (int)((j / 9) % B_), a = (int)(j / ((size_t)9 * B_));
    y[((size_t)b * A_ + a) * 9 + hw] = x[j];
}

// per (o, i): origin, avg, pfir, gconv_pw gradients
__global__ void wg_orepa_oi_kernel(int O, int I, const float *G, const float *dw, const float *v, const float *pr,
                                   float *g0, float *g1, float *g2, float *g6)
{
    const size_t oi = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (oi >= (size_t)O * I) return;
    const int o = (int)(oi / I), i = (int)(oi % I);
    const float *Gp = G + oi * 9;
    float sg = 0, sp = 0;
    for (int hw = 0; hw < 9; ++hw) {
        g0[oi * 9 + hw] += v[o] * Gp[hw];
        sg += Gp[hw];
        sp += Gp[hw] * pr[o * 9 + hw];
    }
    g1[oi] += v[O + o] * (float)(1.0 / 9) * sg;
    g2[oi] += v[2 * O + o] * sp;
    for (int e = 0; e < OREPA_E; ++e) {
        float s = 0;
        for (int hw = 0; hw < 9; ++hw) s += Gp[hw] * dw[((size_t)i * OREPA_E + e) * 9 + hw];
        g6[(size_t)o * OREPA_E * I + i * OREPA_E + e] += v[4 * O + o] * s;
    }
}

// per (i, e, hw): gconv_dw gradient = sum_o v4[o] G[o,i,hw] pw[o, 8i+e]
__global__ void wg_orepa_dw_kernel(int O, int I, const float *G, const float *pw, const float *v, float *g5)
{
    const size_t j = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= (size_t)I * OREPA_E * 9) return;
    const int hw = (int)(j % 9), ie = (int)(j / 9), i = ie / OREPA_E;
    float s = 0;
    for (int o = 0; o < O; ++o) s += v[4 * O + o] * G[((size_t)o * I + i) * 9 + hw] * pw[(size_t)o * OREPA_E * I + ie];
    g5[j] += s;
}

// one block per o: vector gradients sum_{i,hw} G * branch kernel
__global__ void wg_orepa_vec_kernel(int O, int I, const float *G, const float *org, const float *avg, const float *pf,
                                    const float *pr, const float *k13, const float *dw, const float *pw, float *g7)
{
    __shared__ float sh[5][WG_BLOCK];
    const int o = blockIdx.x;
    float s[5] = { 0, 0, 0, 0, 0 };
    for (int q = threadIdx.x; q < I * 9; q += blockDim.x) {
        const int i = q / 9, hw = q % 9;
        const size_t j = ((size_t)o * I + i) * 9 + hw, oi = (size_t)o * I + i;
        const float g = G[j];
        float kdw = 0;
        for (int e = 0; e < OREPA_E; ++e) kdw += dw[((size_t)i * OREPA_E + e) * 9 + hw] * pw[(size_t)o * OREPA_E * I + i * OREPA_E + e];
        s[0] += g * org[j];
        s[1] += g * (avg[oi] * (float)(1.0 / 9));
        s[2] += g * (pf[oi] * pr[o * 9 + hw]);
        s[3] += g * k13[j];
        s[4] += g * kdw;
    }
    for (int k = 0; k < 5; ++k) sh[k][threadIdx.x] = s[k];
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) {
        if (threadIdx.x < st) for (int k = 0; k < 5; ++k) sh[k][threadIdx.x] += sh[k][threadIdx.x + st];
        __syncthreads();
    }
    if (threadIdx.x == 0) for (int k = 0; k < 5; ++k) g7[k * O + o] += sh[k][0];
}

__global__ void wg_refconv_gen_kernel(size_t C, const float *Wb, const float *Wr, float *W)
{
    const size_t j = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= C * 9) return;
    const size_t c = j / 9;
    const int y = (int)(j % 9) / 3, x = (int)(j % 9) % 3;
    float s = Wb[j];
    for (int ky = 0; ky < 3; ++ky) for (int kx = 0; kx < 3; ++kx) {
        const int yy = y + ky - 1, xx = x + kx - 1;
        if (yy >= 0 && yy < 3 && xx >= 0 && xx < 3) s += Wr[c * 9 + ky * 3 + kx] * Wb[c * 9 + yy * 3 + xx];
    }
    W[j] = s;
}

__global__ void wg_refconv_grad_kernel(size_t C, const float *G, const float *Wb, float *gr)
{
    const size_t j = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= C * 9) return;
    const size_t c = j / 9;
    const int ky = (int)(j % 9) / 3, kx = (int)(j % 9) % 3;
    float s = 0;
    for (int y = 0; y < 3; ++y) for (int x = 0; x < 3; ++x) {
        const int yy = y + ky - 1, xx = x + kx - 1;
        if (yy >= 0 && yy < 3 && xx >= 0 && xx < 3) s += G[c * 9 + y * 3 + x] * Wb[c * 9 + yy * 3 + xx];
    }
    gr[j] += s;
}

__global__ void wg_kmask_kernel(float *w, size_t n, int k2, int mask)
{
    const size_t j = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n && !((mask >> (int)(j % (size_t)k2)) & 1)) w[j] = 0;
}

static void wg_check_cublas(cublasStatus_t st)
{
    if (st != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "conv_wgen: cuBLAS error %d\n", (int)st); exit(EXIT_FAILURE); }
}

// scratch layout (OREPA): [K13 | G' | P | Q] each O.I.9, then A (I.I)
static void orepa_k13(layer *l, float *A, float *K13)
{
    const int O = l->n, I = l->c;
    const float one = 1.f, zero = 0.f;
    cublasHandle_t h = blas_handle();
    wg_orepa_A_kernel<<<wg_blocks((size_t)I * I), WG_BLOCK, 0, get_cuda_stream()>>>(I, l->wgen_p_gpu[3], A);
    CHECK_CUDA(cudaPeekAtLastError());
    // K13_o (9 x I, col-major) = conv2_o (9 x T) . A^T-as-(I x T)^T  (see conv_wgen.c)
    wg_check_cublas(cublasSgemmStridedBatched(h, CUBLAS_OP_N, CUBLAS_OP_T, 9, I, I, &one, l->wgen_p_gpu[4], 9, (long long)I * 9,
                                              A, I, 0, &zero, K13, 9, (long long)I * 9, O));
}

extern "C" void conv_wgen_generate_gpu(layer *l, int force)
{
    const int O = l->n, I = l->c;
    if (!l->wgen) return;
    if (!force && l->wgen_valid && *l->wgen_valid) return;
    if (l->wgen == DN_WGEN_REFCONV) {
        const size_t C = (size_t)O * I;
        wg_refconv_gen_kernel<<<wg_blocks(C * 9), WG_BLOCK, 0, get_cuda_stream()>>>(C, l->wgen_p_gpu[0], l->wgen_p_gpu[1], l->weights_gpu);
    } else {
        const size_t n = (size_t)O * I * 9;
        float *K13 = l->wgen_s_gpu, *A = l->wgen_s_gpu + 4 * n;
        orepa_k13(l, A, K13);
        wg_orepa_gen_kernel<<<wg_blocks(n), WG_BLOCK, 0, get_cuda_stream()>>>(O, I, l->wgen_p_gpu[0], l->wgen_p_gpu[1], l->wgen_p_gpu[2],
            K13, l->wgen_p_gpu[5], l->wgen_p_gpu[6], l->wgen_p_gpu[7], l->wgen_c_gpu, l->weights_gpu);
    }
    CHECK_CUDA(cudaPeekAtLastError());
#ifdef CUDNN_HALF
    if (l->weights_gpu16) cuda_convert_f32_to_f16(l->weights_gpu, l->nweights, l->weights_gpu16);
#endif
    if (getenv("DN_WGEN_DEBUG")) {
        float w[2] = { 0, 0 };
        cuda_pull_array(l->weights_gpu, w, 2);
        fprintf(stderr, "wgen L%d force %d w16 %p: W[0..1] %.7g %.7g\n", l->index, force, (void *)l->weights_gpu16, w[0], w[1]);
    }
    if (l->wgen_valid) *l->wgen_valid = 1;
}

extern "C" void conv_wgen_map_grads_gpu(layer *l)
{
    const int O = l->n, I = l->c;
    const size_t n = (size_t)O * I * 9;
    float *G = l->weight_updates_gpu;
    if (!l->wgen) return;
    if (l->wgen == DN_WGEN_REFCONV) {
        wg_refconv_grad_kernel<<<wg_blocks(n), WG_BLOCK, 0, get_cuda_stream()>>>((size_t)O * I, G, l->wgen_p_gpu[0], l->wgen_g_gpu[1]);
    } else {
        const float one = 1.f;
        cublasHandle_t h = blas_handle();
        float *K13 = l->wgen_s_gpu, *Gp = K13 + n, *P = Gp + n, *Q = P + n, *A = Q + n;
        const float *v = l->wgen_p_gpu[7];
        orepa_k13(l, A, K13);
        wg_scale_rows_kernel<<<wg_blocks(n), WG_BLOCK, 0, get_cuda_stream()>>>(O, (size_t)I * 9, v + 3 * O, G, Gp);
        // g_conv2_o (9 x T) += G'_o (9 x I) . A'(I x T), A' = A^T viewed col-major
        wg_check_cublas(cublasSgemmStridedBatched(h, CUBLAS_OP_N, CUBLAS_OP_N, 9, I, I, &one, Gp, 9, (long long)I * 9,
                                                  A, I, 0, &one, l->wgen_g_gpu[4], 9, (long long)I * 9, O));
        // g_idconv1 (T x I) += P (T x K) . Q^T (K x I), P[t][o][hw] = conv2, Q[i][o][hw] = G', K = 9 O
        wg_permute_kernel<<<wg_blocks(n), WG_BLOCK, 0, get_cuda_stream()>>>(O, I, l->wgen_p_gpu[4], P);
        wg_permute_kernel<<<wg_blocks(n), WG_BLOCK, 0, get_cuda_stream()>>>(O, I, Gp, Q);
        wg_check_cublas(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, I, I, 9 * O, &one, Q, 9 * O, P, 9 * O, &one, l->wgen_g_gpu[3], I));
        wg_orepa_oi_kernel<<<wg_blocks((size_t)O * I), WG_BLOCK, 0, get_cuda_stream()>>>(O, I, G, l->wgen_p_gpu[5], v, l->wgen_c_gpu,
            l->wgen_g_gpu[0], l->wgen_g_gpu[1], l->wgen_g_gpu[2], l->wgen_g_gpu[6]);
        wg_orepa_dw_kernel<<<wg_blocks((size_t)I * OREPA_E * 9), WG_BLOCK, 0, get_cuda_stream()>>>(O, I, G, l->wgen_p_gpu[6], v, l->wgen_g_gpu[5]);
        wg_orepa_vec_kernel<<<O, WG_BLOCK, 0, get_cuda_stream()>>>(O, I, G, l->wgen_p_gpu[0], l->wgen_p_gpu[1], l->wgen_p_gpu[2],
            l->wgen_c_gpu, K13, l->wgen_p_gpu[5], l->wgen_p_gpu[6], l->wgen_g_gpu[7]);
    }
    CHECK_CUDA(cudaPeekAtLastError());
    CHECK_CUDA(cudaMemsetAsync(G, 0, n * sizeof(float), get_cuda_stream()));
}

extern "C" void conv_wgen_push(layer *l)
{
    for (int k = 0; k < l->wgen_nt; ++k) cuda_push_array(l->wgen_p_gpu[k], l->wgen_p[k], l->wgen_n[k]);
    if (l->wgen_valid) *l->wgen_valid = 0;
}

extern "C" void conv_wgen_pull(layer *l)
{
    for (int k = 0; k < l->wgen_nt; ++k) cuda_pull_array(l->wgen_p_gpu[k], l->wgen_p[k], l->wgen_n[k]);
}

extern "C" void conv_kmask_apply_gpu(float *w, size_t n, int k2, int mask)
{
    if (!mask) return;
    wg_kmask_kernel<<<wg_blocks(n), WG_BLOCK, 0, get_cuda_stream()>>>(w, n, k2, mask);
    CHECK_CUDA(cudaPeekAtLastError());
}
