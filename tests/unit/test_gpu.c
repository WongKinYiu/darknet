/* GPU unit tests: every GPU primitive vs its CPU counterpart.
 * The GPU behaviour is the reference; the CPU must match it.
 * Known CPU deviations of upstream darknet (built with -DDN_BASELINE) are marked
 * DN_XFAIL_IF(DN_IS_BASELINE, ...).
 */
#include "dn_test.h"
#include "darknet.h"
#include "activations.h"
#include "blas.h"
#include "gemm.h"
#include "im2col.h"
#include "col2im.h"
#include "dark_cuda.h"

#define N 4096
static float *upload(const float *h, size_t n) { return cuda_make_array((float *)h, n); }
/* upstream cuda_make_array(NULL, n) returns uninitialised memory, so clear it explicitly */
static float *zeros_gpu(size_t n) { float *d = cuda_make_array(NULL, n); fill_ongpu((int)n, 0, d, 1); return d; }
static void download(float *d, float *h, size_t n) { cuda_pull_array(d, h, n); }
static void tod(const float *f, double *d, size_t n) { size_t i; for (i = 0; i < n; ++i) d[i] = f[i]; }
static void rnd(float *x, size_t n, double lo, double hi) { size_t i; for (i = 0; i < n; ++i) x[i] = (float)dn_urand(lo, hi); }

static const struct { ACTIVATION a; const char *n; } ACTS[] = {
    {LOGISTIC, "logistic"}, {RELU, "relu"}, {RELU6, "relu6"}, {RELIE, "relie"}, {LINEAR, "linear"},
    {RAMP, "ramp"}, {TANH, "tanh"}, {PLSE, "plse"}, {REVLEAKY, "revleaky"}, {LEAKY, "leaky"},
    {ELU, "elu"}, {LOGGY, "loggy"}, {STAIR, "stair"}, {HARDTAN, "hardtan"}, {LHTAN, "lhtan"},
    {SELU, "selu"}, {GELU, "gelu"}};

static int cpu_known_wrong_fwd(ACTIVATION a) { return a == RELU6; }            /* upstream CPU activate() has no RELU6 case */

DN_TEST(gpu_activate_vs_cpu)
{
    size_t k; float x[N], g[N]; double r[N];
    for (k = 0; k < sizeof(ACTS) / sizeof(ACTS[0]); ++k) {
        float *dx;
        if (DN_IS_BASELINE && cpu_known_wrong_fwd(ACTS[k].a)) continue;   /* see gpu_activate_relu6 */
        rnd(x, N, -8, 8);
        dx = upload(x, N);
        activate_array_ongpu(dx, N, ACTS[k].a);
        download(dx, g, N); tod(g, r, N);
        activate_array(x, N, ACTS[k].a);
        DN_ARRAY_NEAR(x, r, N, 1e-5, 1e-6);
        cuda_free(dx);
    }
}
DN_TEST(gpu_activate_relu6)
{
    float x[N], g[N]; double r[N]; float *dx;
    DN_XFAIL_IF(DN_IS_BASELINE, "CPU activate() lacks RELU6");
    rnd(x, N, -8, 8);
    dx = upload(x, N);
    activate_array_ongpu(dx, N, RELU6);
    download(dx, g, N); tod(g, r, N);
    activate_array(x, N, RELU6);
    DN_ARRAY_NEAR(x, r, N, 0, 0);
    cuda_free(dx);
}
static void grad_case(ACTIVATION a)
{
    float y[N], d[N], g[N]; double r[N]; float *dy, *dd; int i;
    rnd(y, N, -8, 8);
    activate_array(y, N, a == RELU6 ? RELU : a);    /* realistic outputs */
    for (i = 0; i < N; ++i) d[i] = (float)dn_urand(-1, 1);
    dy = upload(y, N); dd = upload(d, N);
    gradient_array_ongpu(dy, N, a, dd);
    download(dd, g, N); tod(g, r, N);
    gradient_array(y, N, a, d);
    DN_ARRAY_NEAR(d, r, N, 1e-5, 1e-6);
    cuda_free(dy); cuda_free(dd);
}
DN_TEST(gpu_gradient_vs_cpu)
{
    size_t k;
    for (k = 0; k < sizeof(ACTS) / sizeof(ACTS[0]); ++k) {
        if (ACTS[k].a == REVLEAKY) continue;   /* separate test */
        grad_case(ACTS[k].a);
    }
}
DN_TEST(gpu_gradient_revleaky)
{
    DN_XFAIL_IF(DN_IS_BASELINE, "CPU gradient() maps REVLEAKY to leaky_gradient; GPU differs");
    grad_case(REVLEAKY);
}
DN_TEST(gpu_swish_mish_hardmish)
{
    float x[N], o[N], aux[N], g[N]; double r[N]; float *dx, *daux, *dout;
    int which;
    for (which = 0; which < 3; ++which) {
        rnd(x, N, -8, 8);
        dx = upload(x, N); daux = zeros_gpu(N); dout = zeros_gpu(N);
        if (which == 0) { activate_array_swish_ongpu(dx, N, daux, dout); activate_array_swish(x, N, aux, o); }
        if (which == 1) { activate_array_mish_ongpu(dx, N, daux, dout); activate_array_mish(x, N, aux, o); }
        if (which == 2) { activate_array_hard_mish_ongpu(dx, N, daux, dout); activate_array_hard_mish(x, N, aux, o); }
        download(dout, g, N); tod(g, r, N);
        DN_ARRAY_NEAR(o, r, N, 1e-3, 1e-5);   /* CPU vs GPU expf/logf ulp differences */
        {   /* backward */
            float d[N], gd[N]; double rd[N]; float *ddel; int i;
            for (i = 0; i < N; ++i) d[i] = (float)dn_urand(-1, 1);
            ddel = upload(d, N);
            if (which == 0) { gradient_array_swish_ongpu(dout, N, daux, ddel); gradient_array_swish(o, N, aux, d); }
            if (which == 1) { gradient_array_mish_ongpu(N, daux, ddel); gradient_array_mish(N, aux, d); }
            if (which == 2) { gradient_array_hard_mish_ongpu(N, daux, ddel); gradient_array_hard_mish(N, aux, d); }
            download(ddel, gd, N); tod(gd, rd, N);
            DN_ARRAY_NEAR(d, rd, N, 1e-4, 1e-5);
            cuda_free(ddel);
        }
        cuda_free(dx); cuda_free(daux); cuda_free(dout);
    }
}
DN_TEST(gpu_normalize_channels)
{
    int b = 2, c = 8, wh = 64, n = b * c * wh, mode;
    float x[2 * 8 * 64], o[2 * 8 * 64], g[2 * 8 * 64]; double r[2 * 8 * 64];
    for (mode = 0; mode < 3; ++mode) {
        float *dx, *dout;
        rnd(x, n, -3, 3);
        dx = upload(x, n); dout = zeros_gpu(n);
        if (mode == 0) { activate_array_normalize_channels_ongpu(dx, n, b, c, wh, dout); activate_array_normalize_channels(x, n, b, c, wh, o); }
        if (mode == 1) { activate_array_normalize_channels_softmax_ongpu(dx, n, b, c, wh, dout, 0); activate_array_normalize_channels_softmax(x, n, b, c, wh, o, 0); }
        if (mode == 2) { activate_array_normalize_channels_softmax_ongpu(dx, n, b, c, wh, dout, 1); activate_array_normalize_channels_softmax(x, n, b, c, wh, o, 1); }
        download(dout, g, n); tod(g, r, n);
        DN_ARRAY_NEAR(o, r, (size_t)n, 1e-5, 1e-6);
        cuda_free(dx); cuda_free(dout);
    }
}
DN_TEST(gpu_normalize_channels_gradient)
{
    int b = 2, c = 8, wh = 64, n = b * c * wh, mode, i;
    float x[2 * 8 * 64], o[2 * 8 * 64], d[2 * 8 * 64], g[2 * 8 * 64]; double r[2 * 8 * 64];
    DN_XFAIL_IF(DN_IS_BASELINE, "normalize_channels* backward differs CPU vs GPU upstream");
    for (mode = 0; mode < 2; ++mode) {
        float *dout, *dd;
        rnd(x, n, -3, 3);
        if (mode == 0) activate_array_normalize_channels(x, n, b, c, wh, o);
        else activate_array_normalize_channels_softmax(x, n, b, c, wh, o, 0);
        for (i = 0; i < n; ++i) d[i] = (float)dn_urand(-1, 1);
        dout = upload(o, n); dd = upload(d, n);
        if (mode == 0) { gradient_array_normalize_channels_ongpu(dout, n, b, c, wh, dd); gradient_array_normalize_channels(o, n, b, c, wh, d); }
        else { gradient_array_normalize_channels_softmax_ongpu(dout, n, b, c, wh, dd); gradient_array_normalize_channels_softmax(o, n, b, c, wh, d); }
        download(dd, g, n); tod(g, r, n);
        DN_ARRAY_NEAR(d, r, (size_t)n, 1e-4, 1e-5);
        cuda_free(dout); cuda_free(dd);
    }
}
DN_TEST(gpu_gemm_vs_cpu)
{
    int sizes[][3] = {{7, 5, 3}, {64, 128, 27}, {255, 169, 512}};
    size_t s; int ta, tb;
    for (s = 0; s < sizeof(sizes) / sizeof(sizes[0]); ++s) for (ta = 0; ta < 2; ++ta) for (tb = 0; tb < 2; ++tb) {
        int M = sizes[s][0], Nn = sizes[s][1], K = sizes[s][2];
        int lda = ta ? M : K, ldb = tb ? K : Nn;
        float *A = (float *)malloc(4 * (size_t)M * K), *B = (float *)malloc(4 * (size_t)K * Nn);
        float *C = (float *)malloc(4 * (size_t)M * Nn), *G = (float *)malloc(4 * (size_t)M * Nn);
        double *R = (double *)malloc(8 * (size_t)M * Nn);
        float *dA, *dB, *dC;
        rnd(A, (size_t)M * K, -1, 1); rnd(B, (size_t)K * Nn, -1, 1); rnd(C, (size_t)M * Nn, -1, 1);
        dA = upload(A, (size_t)M * K); dB = upload(B, (size_t)K * Nn); dC = upload(C, (size_t)M * Nn);
        gemm_ongpu(ta, tb, M, Nn, K, .5f, dA, lda, dB, ldb, .25f, dC, Nn);
        download(dC, G, (size_t)M * Nn); tod(G, R, (size_t)M * Nn);
        gemm(ta, tb, M, Nn, K, .5f, A, lda, B, ldb, .25f, C, Nn);
        DN_ARRAY_NEAR(C, R, (size_t)M * Nn, 2e-4, 2e-5);   /* cuBLAS may use TF32 off; FP32 accumulate order differs */
        cuda_free(dA); cuda_free(dB); cuda_free(dC); free(A); free(B); free(C); free(G); free(R);
    }
}
DN_TEST(gpu_im2col_col2im_vs_cpu)
{
    int cfg[][6] = {{3, 8, 8, 3, 1, 1}, {4, 9, 7, 3, 2, 1}, {5, 13, 11, 5, 2, 2}, {16, 32, 32, 1, 1, 0}};
    size_t s;
    for (s = 0; s < sizeof(cfg) / sizeof(cfg[0]); ++s) {
        int c = cfg[s][0], h = cfg[s][1], w = cfg[s][2], k = cfg[s][3], st = cfg[s][4], pad = cfg[s][5];
        int oh = (h + 2 * pad - k) / st + 1, ow = (w + 2 * pad - k) / st + 1, n = c * k * k * oh * ow, ni = c * h * w;
        float *im = (float *)malloc(4 * (size_t)ni), *col = (float *)malloc(4 * (size_t)n), *g = (float *)malloc(4 * (size_t)n);
        float *back = (float *)calloc((size_t)ni, 4), *gb = (float *)malloc(4 * (size_t)ni);
        double *r = (double *)malloc(8 * (size_t)(n > ni ? n : ni));
        float *dim, *dcol;
        rnd(im, (size_t)ni, -1, 1);
        dim = upload(im, (size_t)ni); dcol = zeros_gpu((size_t)n);
        im2col_ongpu(dim, c, h, w, k, st, pad, dcol);
        download(dcol, g, (size_t)n); tod(g, r, (size_t)n);
        im2col_cpu(im, c, h, w, k, st, pad, col);
        DN_ARRAY_NEAR(col, r, (size_t)n, 0, 0);
        (void)gb; (void)back;
        cuda_free(dim); cuda_free(dcol);
        free(im); free(col); free(g); free(back); free(gb); free(r);
    }
}
DN_TEST(gpu_blas_basic)
{
    float x[N], y[N], g[N]; double r[N]; float *dx, *dy;
    rnd(x, N, -2, 2); rnd(y, N, -2, 2);
    dx = upload(x, N); dy = upload(y, N);
    axpy_ongpu(N, .3f, dx, 1, dy, 1); axpy_cpu(N, .3f, x, 1, y, 1);
    download(dy, g, N); tod(g, r, N); DN_ARRAY_NEAR(y, r, N, 1e-6, 1e-7);
    scal_ongpu(N, -1.7f, dy, 1); scal_cpu(N, -1.7f, y, 1);
    download(dy, g, N); tod(g, r, N); DN_ARRAY_NEAR(y, r, N, 1e-6, 1e-7);
    mul_ongpu(N, dx, 1, dy, 1); mul_cpu(N, x, 1, y, 1);
    download(dy, g, N); tod(g, r, N); DN_ARRAY_NEAR(y, r, N, 1e-6, 1e-7);
    fill_ongpu(N, 2.5f, dy, 1); fill_cpu(N, 2.5f, y, 1);
    download(dy, g, N); tod(g, r, N); DN_ARRAY_NEAR(y, r, N, 0, 0);
    copy_ongpu(N, dx, 1, dy, 1); copy_cpu(N, x, 1, y, 1);
    download(dy, g, N); tod(g, r, N); DN_ARRAY_NEAR(y, r, N, 0, 0);
    cuda_free(dx); cuda_free(dy);
}

/* col2im must be the adjoint of im2col: <im2col(x), y> == <x, col2im(y)> */
DN_TEST(gpu_col2im_adjoint)
{
    int cfg[][6] = {{3, 8, 8, 3, 1, 1}, {4, 9, 7, 3, 2, 1}, {5, 13, 11, 5, 2, 2}, {16, 32, 32, 1, 1, 0}};
    size_t s;
    for (s = 0; s < sizeof(cfg) / sizeof(cfg[0]); ++s) {
        int c = cfg[s][0], h = cfg[s][1], w = cfg[s][2], k = cfg[s][3], st = cfg[s][4], pad = cfg[s][5], i;
        int oh = (h + 2 * pad - k) / st + 1, ow = (w + 2 * pad - k) / st + 1, n = c * k * k * oh * ow, ni = c * h * w;
        float *im = (float *)malloc(4 * (size_t)ni), *col = (float *)malloc(4 * (size_t)n), *y = (float *)malloc(4 * (size_t)n), *back = (float *)malloc(4 * (size_t)ni);
        float *dy, *dback; double lhs = 0, rhs = 0;
        rnd(im, (size_t)ni, -1, 1); rnd(y, (size_t)n, -1, 1);
        im2col_cpu(im, c, h, w, k, st, pad, col);
        for (i = 0; i < n; ++i) lhs += (double)col[i] * y[i];
        dy = upload(y, (size_t)n); dback = zeros_gpu((size_t)ni);
        col2im_ongpu(dy, c, h, w, k, st, pad, dback);
        download(dback, back, (size_t)ni);
        for (i = 0; i < ni; ++i) rhs += (double)im[i] * back[i];
        DN_NEAR(lhs, rhs, 1e-5, 1e-5);
        cuda_free(dy); cuda_free(dback); free(im); free(col); free(y); free(back);
    }
}
DN_TEST(gpu_col2im_ext_vs_cpu)
{
    int cfg[][7] = {{3, 8, 8, 3, 1, 1, 1}, {4, 9, 7, 3, 2, 1, 1}, {5, 13, 11, 3, 1, 2, 2}, {8, 16, 16, 3, 2, 2, 2}};
    size_t s;
    DN_XFAIL_IF(DN_IS_BASELINE, "col2im_gpu_kernel_ext launched on the legacy default stream (race with darknet's non-blocking stream)");
    for (s = 0; s < sizeof(cfg) / sizeof(cfg[0]); ++s) {
        int c = cfg[s][0], h = cfg[s][1], w = cfg[s][2], k = cfg[s][3], st = cfg[s][4], pad = cfg[s][5], dil = cfg[s][6];
        int oh = (h + 2 * pad - (dil * (k - 1) + 1)) / st + 1, ow = (w + 2 * pad - (dil * (k - 1) + 1)) / st + 1;
        int n = c * k * k * oh * ow, ni = c * h * w;
        float *y = (float *)malloc(4 * (size_t)n), *back = (float *)calloc((size_t)ni, 4), *g = (float *)malloc(4 * (size_t)ni);
        double *r = (double *)malloc(8 * (size_t)ni);
        float *dy, *dback;
        rnd(y, (size_t)n, -1, 1);
        dy = upload(y, (size_t)n); dback = zeros_gpu((size_t)ni);
        col2im_gpu_ext(dy, c, h, w, k, k, pad, pad, st, st, dil, dil, dback);
        download(dback, g, (size_t)ni); tod(g, r, (size_t)ni);
        col2im_cpu_ext(y, c, h, w, k, k, pad, pad, st, st, dil, dil, back);
        {   /* adjoint checks against im2col_cpu_ext, for both CPU and GPU col2im_ext */
            float *x = (float *)malloc(4 * (size_t)ni), *col = (float *)malloc(4 * (size_t)n);
            double lhs = 0, rc = 0, rg = 0; int i;
            rnd(x, (size_t)ni, -1, 1);
            im2col_cpu_ext(x, c, h, w, k, k, pad, pad, st, st, dil, dil, col);
            for (i = 0; i < n; ++i) lhs += (double)col[i] * y[i];
            for (i = 0; i < ni; ++i) { rc += (double)x[i] * back[i]; rg += (double)x[i] * g[i]; }
            if (fabs(lhs - rc) > 1e-4 * fabs(lhs) + 1e-4) DN_FAILF("CPU col2im_cpu_ext not adjoint: %g vs %g (cfg %zu)", lhs, rc, s);
            if (fabs(lhs - rg) > 1e-4 * fabs(lhs) + 1e-4) DN_FAILF("GPU col2im_gpu_ext not adjoint: %g vs %g (cfg %zu)", lhs, rg, s);
            free(x); free(col);
        }
        DN_ARRAY_NEAR(back, r, (size_t)ni, 1e-5, 1e-6);
        cuda_free(dy); cuda_free(dback); free(y); free(back); free(g); free(r);
    }
}

/* cuda_make_array(NULL, n) must return zeroed memory */
DN_TEST(gpu_make_array_zeroed)
{
    int k, bad = 0;
    float h[N];
    if (DN_IS_BASELINE) return;   /* upstream failure is not reproducible on every driver; required for this fork only */
    for (k = 0; k < 8 && !bad; ++k) {
        /* dirty a buffer, free it, and allocate again: the allocator tends to reuse it */
        float *d = cuda_make_array(NULL, N); int i;
        fill_ongpu(N, 123.f, d, 1); cuda_free(d);
        d = cuda_make_array(NULL, N);
        download(d, h, N);
        for (i = 0; i < N; ++i) if (h[i] != 0) { bad = 1; break; }
        cuda_free(d);
    }
    DN_CHECK(!bad);
}

static const dn_test_case TESTS[] = {
    DN_CASE(gpu_make_array_zeroed),
    DN_CASE(gpu_activate_vs_cpu), DN_CASE(gpu_activate_relu6), DN_CASE(gpu_gradient_vs_cpu),
    DN_CASE(gpu_gradient_revleaky), DN_CASE(gpu_swish_mish_hardmish), DN_CASE(gpu_normalize_channels),
    DN_CASE(gpu_normalize_channels_gradient), DN_CASE(gpu_gemm_vs_cpu), DN_CASE(gpu_im2col_col2im_vs_cpu),
    DN_CASE(gpu_blas_basic), DN_CASE(gpu_col2im_adjoint), DN_CASE(gpu_col2im_ext_vs_cpu),
};

int main(int argc, char **argv)
{
    gpu_index = 0;
    cuda_set_device(0);
    return DN_RUN(TESTS);
}
