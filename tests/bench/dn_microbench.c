/* Micro-benchmarks: gemm sizes, im2col, activations, NMS, single conv layer.
 * Builds against both upstream darknet and this fork (only APIs present in both).
 *
 *   dn_microbench [--gpu] [--iters N] [--json out.json]
 *
 * Prints one line per case:  MICRO name=<case> median_ms=<t> [gflops=<g>]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "darknet.h"
#include "gemm.h"
#include "im2col.h"
#include "activations.h"
#include "box.h"
#include "utils.h"
#include "blas.h"
#include "convolutional_layer.h"
#include "dark_cuda.h"

static int cmp_d(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static FILE *g_json;
static int g_first = 1;

static void report(const char *name, double *t, int n, double flops)
{
    qsort(t, n, sizeof(double), cmp_d);
    double med = t[n / 2];
    printf("MICRO name=%s median_ms=%.4f", name, med);
    if (flops > 0) printf(" gflops=%.1f", flops / (med * 1e6));
    printf("\n");
    fflush(stdout);
    if (g_json) { fprintf(g_json, "%s\"%s\": %.6f", g_first ? "" : ",\n", name, med); g_first = 0; }
}

static float *rnd(size_t n) { float *p = (float *)malloc(n * sizeof(float)); size_t i; for (i = 0; i < n; ++i) p[i] = rand_uniform(-1, 1); return p; }

#define TIME_LOOP(iters, stmt, sync) do { int it_; for (it_ = 0; it_ < 3; ++it_) { stmt; } sync; \
    for (it_ = 0; it_ < (iters); ++it_) { double t0_ = get_time_point(); stmt; sync; t[it_] = (get_time_point() - t0_) / 1000.0; } } while (0)

int main(int argc, char **argv)
{
    int i, gpu = 0, iters = 20;
    double t[1000];
    char name[128];
    for (i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--gpu")) gpu = 1;
        else if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--json") && i + 1 < argc) g_json = fopen(argv[++i], "w");
    }
    if (iters > 1000) iters = 1000;
    srand(1);
    if (g_json) fprintf(g_json, "{\n");
#ifndef GPU
    if (gpu) { fprintf(stderr, "CPU build: --gpu ignored\n"); gpu = 0; }
#else
    if (gpu) cuda_set_device(0); else gpu_index = -1;
#endif
    /* ---- gemm (square and conv-shaped) ---- */
    {
        static const int S[][3] = { {256, 256, 256}, {1024, 1024, 1024}, {64, 43264, 288}, {256, 2704, 2304}, {512, 676, 4608} };
        int s;
        for (s = 0; s < 5; ++s) {
            int M = S[s][0], N = S[s][1], K = S[s][2];
            float *A = rnd((size_t)M * K), *B = rnd((size_t)K * N), *C = rnd((size_t)M * N);
            snprintf(name, sizeof(name), "%sgemm_%dx%dx%d", gpu ? "gpu_" : "cpu_", M, N, K);
#ifdef GPU
            if (gpu) {
                float *a = cuda_make_array(A, (size_t)M * K), *b = cuda_make_array(B, (size_t)K * N), *c = cuda_make_array(C, (size_t)M * N);
                TIME_LOOP(iters, gemm_ongpu(0, 0, M, N, K, 1, a, K, b, N, 0, c, N), cudaDeviceSynchronize());
                cuda_free(a); cuda_free(b); cuda_free(c);
            } else
#endif
            {
                int it2 = (M * (double)N * K > 2e8) ? (iters < 5 ? iters : 5) : iters;
                TIME_LOOP(it2, gemm(0, 0, M, N, K, 1, A, K, B, N, 0, C, N), (void)0);
                report(name, t, it2, 2.0 * M * N * K); free(A); free(B); free(C); continue;
            }
            report(name, t, iters, 2.0 * M * N * K);
            free(A); free(B); free(C);
        }
    }
    /* ---- im2col (3x3, pad 1) ---- */
    {
        const int c = 64, h = 104, w = 104;
        float *im = rnd((size_t)c * h * w), *col = (float *)calloc((size_t)c * 9 * h * w, sizeof(float));
        snprintf(name, sizeof(name), "%sim2col_64x104x104_k3", gpu ? "gpu_" : "cpu_");
#ifdef GPU
        if (gpu) {
            float *a = cuda_make_array(im, (size_t)c * h * w), *b = cuda_make_array(col, (size_t)c * 9 * h * w);
            TIME_LOOP(iters, im2col_gpu_ext(a, c, h, w, 3, 3, 1, 1, 1, 1, 1, 1, b), cudaDeviceSynchronize());
            cuda_free(a); cuda_free(b);
        } else
#endif
        { TIME_LOOP(iters, im2col_cpu_ext(im, c, h, w, 3, 3, 1, 1, 1, 1, 1, 1, col), (void)0); }
        report(name, t, iters, 0);
        free(im); free(col);
    }
    /* ---- activations (1M elements) ---- */
    {
        const int n = 1 << 20;
        static const ACTIVATION acts[] = { LEAKY, LOGISTIC, MISH, SWISH };
        static const char *an[] = { "leaky", "logistic", "mish", "swish" };
        int k;
        float *x = rnd(n), *y = (float *)calloc(n, sizeof(float)), *s = (float *)calloc(n, sizeof(float));
        for (k = 0; k < 4; ++k) {
            snprintf(name, sizeof(name), "%sactivate_%s_1M", gpu ? "gpu_" : "cpu_", an[k]);
#ifdef GPU
            if (gpu) {
                float *a = cuda_make_array(x, n), *b = cuda_make_array(y, n), *c = cuda_make_array(s, n);
                if (acts[k] == MISH) { TIME_LOOP(iters, activate_array_mish_ongpu(a, n, c, b), cudaDeviceSynchronize()); }
                else if (acts[k] == SWISH) { TIME_LOOP(iters, activate_array_swish_ongpu(a, n, c, b), cudaDeviceSynchronize()); }
                else { TIME_LOOP(iters, (cuda_push_array(b, x, 0), activate_array_ongpu(b, n, acts[k])), cudaDeviceSynchronize()); }
                cuda_free(a); cuda_free(b); cuda_free(c);
            } else
#endif
            {
                if (acts[k] == MISH) { TIME_LOOP(iters, activate_array_mish(x, n, s, y), (void)0); }
                else if (acts[k] == SWISH) { TIME_LOOP(iters, activate_array_swish(x, n, s, y), (void)0); }
                else { TIME_LOOP(iters, (memcpy(y, x, n * sizeof(float)), activate_array(y, n, acts[k])), (void)0); }
            }
            report(name, t, iters, 0);
        }
        free(x); free(y); free(s);
    }
    /* ---- NMS: 2000 detections, 80 classes ---- */
    if (!gpu) {
        const int nd = 2000, cls = 80;
        detection *d = (detection *)calloc(nd, sizeof(detection));
        float *probs = (float *)calloc((size_t)nd * cls, sizeof(float)), *orig = (float *)calloc((size_t)nd * cls, sizeof(float));
        int j;
        for (j = 0; j < nd; ++j) {
            d[j].bbox.x = rand_uniform(0, 1); d[j].bbox.y = rand_uniform(0, 1);
            d[j].bbox.w = rand_uniform(.02f, .3f); d[j].bbox.h = rand_uniform(.02f, .3f);
            d[j].classes = cls; d[j].objectness = rand_uniform(.3f, 1); d[j].prob = probs + (size_t)j * cls;
            orig[(size_t)j * cls + rand() % cls] = rand_uniform(.2f, 1);
        }
        TIME_LOOP(iters, (memcpy(probs, orig, (size_t)nd * cls * sizeof(float)), do_nms_sort(d, nd, cls, .45f)), (void)0);
        report("cpu_nms_sort_2000x80", t, iters, 0);
        free(d); free(probs); free(orig);
    }
    /* ---- single conv layer forward (batch 1, 128->256, 3x3, 52x52) - CPU only: on the GPU the layer needs
       the network-level cuDNN workspace setup, which the whole-network benchmark (dn_bench) covers ---- */
    if (!gpu) {
        network_state st = { 0 };
        convolutional_layer l = make_convolutional_layer(1, 1, 52, 52, 128, 256, 1, 3, 1, 1, 1, 1, LEAKY, 0, 0, 0, 0, 0, 0, 0, NULL, 0, 0, 0);
        float *x = rnd(128 * 52 * 52);
        size_t ws = get_convolutional_workspace_size(l);
        for (i = 0; i < l.nweights; ++i) l.weights[i] = rand_uniform(-.1f, .1f);
        snprintf(name, sizeof(name), "%sconv_128to256_k3_52x52_b1", gpu ? "gpu_" : "cpu_");
#ifdef GPU
        if (gpu) {
            network net = { 0 };
            push_convolutional_layer(l);
            st.input = cuda_make_array(x, 128 * 52 * 52);
            st.workspace = cuda_make_array(0, ws / sizeof(float) + 1);
            st.net = net;
            TIME_LOOP(iters, forward_convolutional_layer_gpu(l, st), cudaDeviceSynchronize());
        } else
#endif
        {
            st.input = x;
            st.workspace = (float *)calloc(ws / sizeof(float) + 1, sizeof(float));
            TIME_LOOP(iters, forward_convolutional_layer(l, st), (void)0);
        }
        report(name, t, iters, 2.0 * 256 * 52 * 52 * 128 * 9);
    }
    if (g_json) { fprintf(g_json, "\n}\n"); fclose(g_json); }
    return 0;
}
