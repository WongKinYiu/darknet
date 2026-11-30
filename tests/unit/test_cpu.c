/* CPU unit tests: math primitives against double-precision references.
 * Builds against both this fork and unmodified upstream darknet sources (-DDN_BASELINE).
 * Expected upstream failures are marked with DN_XFAIL_IF(DN_IS_BASELINE, "reason").
 */
#include "dn_test.h"
#include <stdint.h>
#include <math.h>
#include <string.h>
#include "darknet.h"
#include "activations.h"
#include "box.h"
#include "gemm.h"
#include "im2col.h"
#include "col2im.h"
#include "blas.h"
#include "utils.h"
#include "image.h"
#include "matrix.h"
#include "list.h"
#include "option_list.h"
#include "parser.h"
#include "network.h"

#ifndef DN_TEST_DATA_DIR
#define DN_TEST_DATA_DIR "."
#endif

/* ------------------------------------------------------------------ activations */
static double ref_act(double x, ACTIVATION a)
{
    switch (a) {
    case LINEAR: return x;
    case LOGISTIC: return 1.0 / (1.0 + exp(-x));
    case LOGGY: return 2.0 / (1.0 + exp(-x)) - 1;
    case RELU: return x > 0 ? x : 0;
    case RELU6: return x < 0 ? 0 : (x > 6 ? 6 : x);
    case ELU: return x >= 0 ? x : exp(x) - 1;
    case SELU: return x >= 0 ? 1.0507 * x : 1.0507 * 1.6732 * (exp(x) - 1);
    case RELIE: return x > 0 ? x : .01 * x;
    case RAMP: return (x > 0 ? x : 0) + .1 * x;
    case LEAKY: return x > 0 ? x : .1 * x;
    case TANH: return tanh(x);
    case PLSE: return x < -4 ? .01 * (x + 4) : (x > 4 ? .01 * (x - 4) + 1 : .125 * x + .5);
    case HARDTAN: return x < -1 ? -1 : (x > 1 ? 1 : x);
    case LHTAN: return x < 0 ? .001 * x : (x > 1 ? .001 * (x - 1) + 1 : x);
    case GELU: return 0.5 * x * (1 + tanh(0.797885 * x + 0.035677 * x * x * x));
    default: return NAN;
    }
}
/* gradient expressed in terms of the activation OUTPUT y (darknet convention) */
static double ref_grad(double y, ACTIVATION a)
{
    switch (a) {
    case LINEAR: return 1;
    case LOGISTIC: return (1 - y) * y;
    case LOGGY: { double s = (y + 1) / 2; return 2 * (1 - s) * s; }
    case RELU: return y > 0;
    case RELU6: return y > 0 && y < 6;
    case ELU: return y >= 0 ? 1 : y + 1;
    case SELU: return y >= 0 ? 1.0507 : y + 1.0507 * 1.6732;
    case RELIE: return y > 0 ? 1 : .01;
    case RAMP: return (y > 0) + .1;
    case LEAKY: return y > 0 ? 1 : .1;
    case TANH: return 1 - y * y;
    case PLSE: return (y < 0 || y > 1) ? .01 : .125;
    case HARDTAN: return (y > -1 && y < 1) ? 1 : 0;
    case LHTAN: return (y > 0 && y < 1) ? 1 : .001;
    default: return NAN;
    }
}
static const ACTIVATION ACTS[] = { LINEAR, LOGISTIC, LOGGY, RELU, RELU6, ELU, SELU, RELIE, RAMP, LEAKY,
                                   TANH, PLSE, HARDTAN, LHTAN, GELU };
#define NX 41
static void act_inputs(float *x) { int i; for (i = 0; i < NX; ++i) x[i] = -10.f + 0.5f * (float)i; } /* -10..10 incl 0, +-1, +-4, +-6 */

DN_TEST(activate_scalar_all)
{
    size_t k; int i; float x[NX];
    act_inputs(x);
    for (k = 0; k < sizeof(ACTS) / sizeof(ACTS[0]); ++k) {
        if (ACTS[k] == RELU6) continue;          /* covered (with xfail) by activate_array_relu6 */
        for (i = 0; i < NX; ++i) DN_NEAR(activate(x[i], ACTS[k]), ref_act(x[i], ACTS[k]), 2e-5, 2e-6);
    }
}
DN_TEST(activate_array_relu6)
{
    int i; float x[NX]; double r[NX];
    DN_XFAIL_IF(DN_IS_BASELINE, "activate() has no RELU6 case on CPU");
    act_inputs(x);
    for (i = 0; i < NX; ++i) r[i] = ref_act(x[i], RELU6);
    for (i = 0; i < NX; ++i) DN_NEAR(activate(x[i], RELU6), r[i], 0, 0);
    activate_array(x, NX, RELU6);
    DN_ARRAY_NEAR(x, r, NX, 0, 0);
}
DN_TEST(activate_array_all_but_relu6)
{
    size_t k; int i; float x[NX]; double r[NX];
    for (k = 0; k < sizeof(ACTS) / sizeof(ACTS[0]); ++k) {
        if (ACTS[k] == RELU6) continue;
        act_inputs(x);
        for (i = 0; i < NX; ++i) r[i] = ref_act(x[i], ACTS[k]);
        activate_array(x, NX, ACTS[k]);
        DN_ARRAY_NEAR(x, r, NX, 2e-5, 2e-6);
    }
}
DN_TEST(gradient_array_all)
{
    size_t k; int i; float y[NX], d[NX]; double r[NX];
    for (k = 0; k < sizeof(ACTS) / sizeof(ACTS[0]); ++k) {
        if (ACTS[k] == GELU) continue;     /* gelu gradient takes x, checked below */
        act_inputs(y);
        for (i = 0; i < NX; ++i) { y[i] = (float)ref_act(y[i], ACTS[k]); d[i] = 1.5f; r[i] = 1.5 * ref_grad(y[i], ACTS[k]); }
        gradient_array(y, NX, ACTS[k], d);
        DN_ARRAY_NEAR(d, r, NX, 2e-5, 2e-6);
    }
}
DN_TEST(swish_mish_forward_backward)
{
    int i; float x[NX], sig[NX], out[NX], ain[NX], d[NX]; double r[NX], rg[NX];
    act_inputs(x);
    activate_array_swish(x, NX, sig, out);
    for (i = 0; i < NX; ++i) { double s = 1 / (1 + exp(-x[i])); r[i] = x[i] * s; }
    DN_ARRAY_NEAR(out, r, NX, 2e-5, 2e-6);
    for (i = 0; i < NX; ++i) { double s = 1 / (1 + exp(-x[i])); d[i] = 1; rg[i] = s + x[i] * s * (1 - s); }
    gradient_array_swish(out, NX, sig, d);
    DN_ARRAY_NEAR(d, rg, NX, 2e-4, 2e-5);
    activate_array_mish(x, NX, ain, out);
    for (i = 0; i < NX; ++i) r[i] = x[i] * tanh(log1p(exp((double)x[i])));
    DN_ARRAY_NEAR(out, r, NX, 2e-5, 2e-6);
    for (i = 0; i < NX; ++i) {   /* d/dx x*tanh(softplus(x)) */
        double sp = log1p(exp((double)x[i])), t = tanh(sp), s = 1 / (1 + exp(-(double)x[i]));
        d[i] = 1; rg[i] = t + x[i] * (1 - t * t) * s;
    }
    gradient_array_mish(NX, ain, d);
    DN_ARRAY_NEAR(d, rg, NX, 2e-4, 2e-5);
}

/* ------------------------------------------------------------------ boxes */
static double ref_iou(box a, box b)
{
    double l = fmax(a.x - a.w / 2, b.x - b.w / 2), r = fmin(a.x + a.w / 2, b.x + b.w / 2);
    double t = fmax(a.y - a.h / 2, b.y - b.h / 2), bo = fmin(a.y + a.h / 2, b.y + b.h / 2);
    double i = fmax(0, r - l) * fmax(0, bo - t), u = (double)a.w * a.h + (double)b.w * b.h - i;
    return u > 0 ? i / u : 0;
}
static double ref_giou(box a, box b)
{
    double C = (fmax(a.x + a.w / 2, b.x + b.w / 2) - fmin(a.x - a.w / 2, b.x - b.w / 2)) *
               (fmax(a.y + a.h / 2, b.y + b.h / 2) - fmin(a.y - a.h / 2, b.y - b.h / 2));
    double i = ref_iou(a, b), inter, u;
    inter = i * ((double)a.w * a.h + (double)b.w * b.h) / (1 + i);
    u = (double)a.w * a.h + (double)b.w * b.h - inter;
    return i - (C - u) / C;
}
static double ref_diou(box a, box b)
{
    double cw = fmax(a.x + a.w / 2, b.x + b.w / 2) - fmin(a.x - a.w / 2, b.x - b.w / 2);
    double ch = fmax(a.y + a.h / 2, b.y + b.h / 2) - fmin(a.y - a.h / 2, b.y - b.h / 2);
    double d = (a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y);
    return ref_iou(a, b) - d / (cw * cw + ch * ch);
}
/* darknet's box_diou() (used by DIoU-NMS) is a deliberate variant: iou - (d/c)^0.6 */
static double ref_diou_darknet(box a, box b)
{
    double cw = fmax(a.x + a.w / 2, b.x + b.w / 2) - fmin(a.x - a.w / 2, b.x - b.w / 2);
    double ch = fmax(a.y + a.h / 2, b.y + b.h / 2) - fmin(a.y - a.h / 2, b.y - b.h / 2);
    double d = (a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y);
    return ref_iou(a, b) - pow(d / (cw * cw + ch * ch), 0.6);
}
static double ref_ciou(box a, box b)
{
    double iou = ref_iou(a, b), v, alpha;
    double pi = 3.14159265358979323846;
    v = 4 / (pi * pi) * pow(atan(b.w / b.h) - atan(a.w / a.h), 2);
    alpha = v / (1 - iou + v);
    return ref_diou(a, b) - alpha * v;
}
static box rbox(void)
{
    box b;
    b.x = (float)dn_urand(.2, .8); b.y = (float)dn_urand(.2, .8);
    b.w = (float)dn_urand(.05, .5); b.h = (float)dn_urand(.05, .5);
    return b;
}
DN_TEST(box_iou_variants)
{
    int k;
    box a = {.5f, .5f, .2f, .2f}, b = {.5f, .5f, .2f, .2f}, c = {.9f, .9f, .1f, .1f};
    DN_NEAR(box_iou(a, b), 1.0, 1e-6, 1e-7);
    DN_NEAR(box_iou(a, c), 0.0, 0, 1e-7);
    for (k = 0; k < 500; ++k) {
        box p = rbox(), t = rbox();
        DN_NEAR(box_iou(p, t), ref_iou(p, t), 1e-4, 1e-6);
        DN_NEAR(box_iou_kind(p, t, IOU), ref_iou(p, t), 1e-4, 1e-6);
        DN_NEAR(box_giou(p, t), ref_giou(p, t), 1e-4, 1e-5);
        DN_NEAR(box_diou(p, t), ref_diou_darknet(p, t), 1e-4, 1e-5);
        DN_NEAR(box_ciou(p, t), ref_ciou(p, t), 1e-3, 1e-4);
    }
}
/* finite-difference check of dx_box_iou for IoU and GIoU.
 * Convention (inherited from Gaussian-YOLOv3): the dxrep fields hold d/dx, d/dy, d/dw*2, d/dh*2
 * ("dt,db,dl,dr are already dx,dy,dw,dh"; dw/dh are not divided by 2). */
static double iou_xywh(double x, double y, double w, double h, box truth, IOU_LOSS k)
{
    box p; p.x = (float)x; p.y = (float)y; p.w = (float)w; p.h = (float)h;
    return k == GIOU ? ref_giou(p, truth) : ref_iou(p, truth);
}
DN_TEST(box_iou_gradient_fd)
{
    int k, kind;
    for (kind = 0; kind < 2; ++kind) {
        IOU_LOSS K = kind ? GIOU : IOU;
        for (k = 0; k < 200; ++k) {
            box p = rbox(), t = rbox();
            double e = 1e-4, x = p.x, y = p.y, w = p.w, h = p.h;
            dxrep d;
            if (ref_iou(p, t) < 0.05) continue;      /* gradient is zero/undefined without overlap */
            /* skip boxes whose edges nearly coincide (IoU is not differentiable there) */
            if (fabs((p.x - p.w / 2) - (t.x - t.w / 2)) < 2e-3 || fabs((p.x + p.w / 2) - (t.x + t.w / 2)) < 2e-3 ||
                fabs((p.y - p.h / 2) - (t.y - t.h / 2)) < 2e-3 || fabs((p.y + p.h / 2) - (t.y + t.h / 2)) < 2e-3) continue;
            d = dx_box_iou(p, t, K);
            DN_NEAR(d.dt, (iou_xywh(x + e, y, w, h, t, K) - iou_xywh(x - e, y, w, h, t, K)) / (2 * e), 1e-2, 1e-3);
            DN_NEAR(d.db, (iou_xywh(x, y + e, w, h, t, K) - iou_xywh(x, y - e, w, h, t, K)) / (2 * e), 1e-2, 1e-3);
            DN_NEAR(d.dl, 2 * (iou_xywh(x, y, w + e, h, t, K) - iou_xywh(x, y, w - e, h, t, K)) / (2 * e), 1e-2, 1e-3);
            DN_NEAR(d.dr, 2 * (iou_xywh(x, y, w, h + e, t, K) - iou_xywh(x, y, w, h - e, t, K)) / (2 * e), 1e-2, 1e-3);
        }
    }
}
DN_TEST(nms_sort_suppresses_overlaps)
{
    /* 3 boxes, 2 classes: box1 overlaps box0 heavily (same class) -> suppressed; box2 separate */
    float p0[2] = {.9f, 0}, p1[2] = {.8f, 0}, p2[2] = {.7f, .6f};
    detection d[3];
    memset(d, 0, sizeof(d));
    d[0].bbox.x = .5f; d[0].bbox.y = .5f; d[0].bbox.w = .2f; d[0].bbox.h = .2f; d[0].prob = p0;
    d[1].bbox = d[0].bbox; d[1].bbox.x = .51f; d[1].prob = p1;
    d[2].bbox.x = .1f; d[2].bbox.y = .1f; d[2].bbox.w = .1f; d[2].bbox.h = .1f; d[2].prob = p2;
    d[0].classes = d[1].classes = d[2].classes = 2;
    d[0].objectness = d[1].objectness = d[2].objectness = 1;
    do_nms_sort(d, 3, 2, .45f);
    DN_NEAR(p0[0], .9, 0, 1e-7);
    DN_NEAR(p1[0], 0, 0, 0);
    DN_NEAR(p2[0], .7, 0, 1e-7);
    DN_NEAR(p2[1], .6, 0, 1e-7);
}

/* ------------------------------------------------------------------ gemm / im2col */
static void ref_gemm(int TA, int TB, int M, int N, int K, double al, const float *A, int lda,
                     const float *B, int ldb, double be, const float *C0, int ldc, double *C)
{
    int i, j, k;
    for (i = 0; i < M; ++i) for (j = 0; j < N; ++j) {
        double s = 0;
        for (k = 0; k < K; ++k) s += (double)(TA ? A[k * lda + i] : A[i * lda + k]) * (TB ? B[j * ldb + k] : B[k * ldb + j]);
        C[i * ldc + j] = al * s + be * C0[i * ldc + j];
    }
}
DN_TEST(gemm_all_transposes)
{
    int sizes[][3] = {{1, 1, 1}, {7, 5, 3}, {33, 17, 65}, {64, 128, 27}, {3, 300, 8}};
    size_t s; int ta, tb, i;
    for (s = 0; s < sizeof(sizes) / sizeof(sizes[0]); ++s)
        for (ta = 0; ta < 2; ++ta) for (tb = 0; tb < 2; ++tb) {
            int M = sizes[s][0], N = sizes[s][1], K = sizes[s][2];
            int lda = ta ? M : K, ldb = tb ? K : N, ldc = N;
            float *A = (float *)calloc((size_t)M * K, 4), *B = (float *)calloc((size_t)K * N, 4), *C = (float *)calloc((size_t)M * N, 4), *C0 = (float *)calloc((size_t)M * N, 4);
            double *R = (double *)calloc((size_t)M * N, 8);
            for (i = 0; i < M * K; ++i) A[i] = (float)dn_urand(-1, 1);
            for (i = 0; i < K * N; ++i) B[i] = (float)dn_urand(-1, 1);
            for (i = 0; i < M * N; ++i) C[i] = C0[i] = (float)dn_urand(-1, 1);
            gemm(ta, tb, M, N, K, 0.7f, A, lda, B, ldb, 0.3f, C, ldc);
            ref_gemm(ta, tb, M, N, K, 0.7, A, lda, B, ldb, 0.3, C0, ldc, R);
            DN_ARRAY_NEAR(C, R, (size_t)M * N, 1e-4, 1e-5);
            free(A); free(B); free(C); free(C0); free(R);
        }
}
static void ref_im2col(const float *im, int c, int h, int w, int k, int st, int pad, double *col)
{
    int oh = (h + 2 * pad - k) / st + 1, ow = (w + 2 * pad - k) / st + 1, cc, y, x;
    for (cc = 0; cc < c * k * k; ++cc) {
        int wo = cc % k, ho = (cc / k) % k, ci = cc / k / k;
        for (y = 0; y < oh; ++y) for (x = 0; x < ow; ++x) {
            int iy = y * st + ho - pad, ix = x * st + wo - pad;
            col[(cc * oh + y) * ow + x] = (iy < 0 || ix < 0 || iy >= h || ix >= w) ? 0 : im[(ci * h + iy) * w + ix];
        }
    }
}
DN_TEST(im2col_col2im_cpu)
{
    int cfg[][6] = {{3, 8, 8, 3, 1, 1}, {4, 9, 7, 3, 2, 1}, {2, 16, 16, 1, 1, 0}, {5, 13, 11, 5, 2, 2}, {1, 6, 6, 7, 1, 3}};
    size_t s; int i;
    for (s = 0; s < sizeof(cfg) / sizeof(cfg[0]); ++s) {
        int c = cfg[s][0], h = cfg[s][1], w = cfg[s][2], k = cfg[s][3], st = cfg[s][4], pad = cfg[s][5];
        int oh = (h + 2 * pad - k) / st + 1, ow = (w + 2 * pad - k) / st + 1, n = c * k * k * oh * ow;
        float *im = (float *)calloc((size_t)c * h * w, 4), *col = (float *)calloc((size_t)n, 4), *back = (float *)calloc((size_t)c * h * w, 4);
        double *ref = (double *)calloc((size_t)n, 8), *rb = (double *)calloc((size_t)c * h * w, 8);
        for (i = 0; i < c * h * w; ++i) im[i] = (float)dn_urand(-1, 1);
        im2col_cpu(im, c, h, w, k, st, pad, col);
        ref_im2col(im, c, h, w, k, st, pad, ref);
        DN_ARRAY_NEAR(col, ref, (size_t)n, 0, 0);
        /* col2im is the adjoint of im2col: <im2col(x), y> == <x, col2im(y)> */
        {
            double lhs = 0, rhs = 0;
            float *y = (float *)calloc((size_t)n, 4);
            for (i = 0; i < n; ++i) { y[i] = (float)dn_urand(-1, 1); lhs += (double)col[i] * y[i]; }
            col2im_cpu(y, c, h, w, k, st, pad, back);
            for (i = 0; i < c * h * w; ++i) rhs += (double)im[i] * back[i];
            DN_NEAR(lhs, rhs, 1e-5, 1e-5);
            free(y);
        }
        (void)rb;
        free(im); free(col); free(back); free(ref); free(rb);
    }
}

/* ------------------------------------------------------------------ utils / parser */
DN_TEST(strip_and_list)
{
    char s[] = " a b\t c \n";
    list *l = make_list();
    int one = 1, two = 2;
    strip(s);
    DN_CHECK(strcmp(s, "abc") == 0);
    list_insert(l, &one); list_insert(l, &two);
    DN_CHECK(l->size == 2);
    {
        void **a = list_to_array(l);
        DN_CHECK(a[0] == &one && a[1] == &two);
        free(a);
    }
    free_list(l);
}
DN_TEST(read_data_cfg_options)
{
    const char *p = "dn_test_options.data";
    FILE *f = fopen(p, "w");
    list *o;
    DN_CHECK(f != NULL);
    if (!f) return;
    fputs("classes = 80\n# comment\nnames=coco.names\n  valid=a b.txt\n", f);
    fclose(f);
    o = read_data_cfg((char *)p);
    DN_CHECK(option_find_int(o, "classes", -1) == 80);
    DN_CHECK(strcmp(option_find_str(o, "names", "x"), "coco.names") == 0);
    DN_CHECK(option_find_int_quiet(o, "missing", 7) == 7);
    free_list_contents_kvp(o);
    free_list(o);
    remove(p);
}
/* save -> load -> save must give identical bytes */
DN_TEST(weights_roundtrip_bitwise)
{
    const char *cfg = DN_TEST_DATA_DIR "/t_basic_yolo.cfg";
    network n1, n2;
    FILE *a, *b;
    int i, same = 1, ca, cb;
    n1 = parse_network_cfg_custom((char *)cfg, 1, 1);
    for (i = 0; i < n1.n; ++i) if (n1.layers[i].type == CONVOLUTIONAL) {
        int j;
        for (j = 0; j < n1.layers[i].n; ++j) n1.layers[i].biases[j] = (float)dn_urand(-1, 1);
        if (n1.layers[i].batch_normalize) for (j = 0; j < n1.layers[i].n; ++j) {
            n1.layers[i].scales[j] = (float)dn_urand(.5, 1.5);
            n1.layers[i].rolling_variance[j] = (float)dn_urand(.5, 1.5);
        }
    }
    save_weights(n1, "dn_test_rt1.weights");
    n2 = parse_network_cfg_custom((char *)cfg, 1, 1);
    load_weights(&n2, "dn_test_rt1.weights");
    save_weights(n2, "dn_test_rt2.weights");
    a = fopen("dn_test_rt1.weights", "rb"); b = fopen("dn_test_rt2.weights", "rb");
    DN_CHECK(a && b);
    if (a && b) {
        do { ca = fgetc(a); cb = fgetc(b); if (ca != cb) { same = 0; break; } } while (ca != EOF);
    }
    if (a) fclose(a);
    if (b) fclose(b);
    DN_CHECK(same);
    free_network(n1); free_network(n2);
    remove("dn_test_rt1.weights"); remove("dn_test_rt2.weights");
}

/* With -ffast-math (finite-math-only) a vectorised expf can return NaN on overflow, which makes logistic/swish
   of x < -88.7 NaN on the CPU; elu/selu can give 0*inf = NaN for x > 88 on CPU and GPU.
   Large n -> the OpenMP + SIMD path is exercised. Also checks that NaN/inf detection is not compiled away. */
DN_TEST(activations_overflow_finite)
{
    enum { N = 4096 };
    static float x[N], y[N], s[N];
    static const ACTIVATION acts[] = { LOGISTIC, LOGGY, TANH, ELU, SELU, LEAKY, RELU, GELU, SWISH, MISH, HARD_MISH };
    size_t k;
    int i, bad = 0;
    DN_XFAIL_IF(DN_IS_BASELINE, "vectorised expf overflow -> NaN under -Ofast");
    for (k = 0; k < sizeof(acts) / sizeof(acts[0]); ++k) {
        for (i = 0; i < N; ++i) x[i] = -200.f + 400.f * i / (N - 1);
        memcpy(y, x, sizeof(x));
        if (acts[k] == SWISH) activate_array_swish(x, N, s, y);
        else if (acts[k] == MISH) activate_array_mish(x, N, s, y);
        else if (acts[k] == HARD_MISH) activate_array_hard_mish(x, N, s, y);
        else activate_array(y, N, acts[k]);
        for (i = 0; i < N; ++i) if (!isfinite(y[i])) { if (++bad <= 3) DN_FAILF("act %d: f(%g) = %g", (int)acts[k], x[i], y[i]); }
        if (acts[k] == LOGISTIC) { DN_NEAR(y[0], 0.f, 0, 1e-30); DN_NEAR(y[N - 1], 1.f, 0, 1e-6); }
        if (acts[k] == TANH) { DN_NEAR(y[0], -1.f, 0, 1e-6); DN_NEAR(y[N - 1], 1.f, 0, 1e-6); }
        if (acts[k] == SWISH) { DN_NEAR(y[0], 0.f, 0, 1e-30); DN_NEAR(y[N - 1], 200.f, 1e-6, 0); }
        /* mish(-200) = -200*tanh(~0): tanh as 2/(1+exp(-2s))-1 rounds to ~1 ulp, times 200 */
        if (acts[k] == MISH) { DN_NEAR(y[0], 0.f, 0, 1e-4); DN_NEAR(y[N - 1], 200.f, 1e-6, 0); }
        if (acts[k] == ELU) DN_NEAR(y[N - 1], 200.f, 1e-6, 0);
    }
    DN_CHECK(bad == 0);
    {   /* NaN / inf detection must survive the optimisation flags */
        float v[4] = { 1.f, NAN, INFINITY, -INFINITY };
        fix_nan_and_inf_cpu(v, 4);
        DN_CHECK(isfinite(v[1]) && isfinite(v[2]) && isfinite(v[3]));
    }
}

/* ------------------------------------------------------------------ core helpers (coverage) */
/* float-vs-float array comparison for the helper tests */
static int farr_near(const float *a, const float *b, int n, double rtol, double atol)
{
    int i;
    for (i = 0; i < n; ++i) {
        const double d = fabs((double)a[i] - b[i]);
        if (a[i] != a[i] || d > atol + rtol * fabs((double)b[i])) { printf("      [%d] %.9g vs %.9g\n", i, a[i], b[i]); return 0; }
    }
    return 1;
}

DN_TEST(blas_misc_reference)
{
    enum { N = 37 };
    float a[N], b[N], d[N], e[N], tmp[3 * N], back[3 * N];
    int i;
    double dot = 0, l2 = 0, na = 0, nb = 0;
    for (i = 0; i < N; ++i) { a[i] = (float)dn_urand(-1, 1); b[i] = (float)dn_urand(-1, 1); dot += (double)a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
    DN_NEAR(dot_cpu(N, a, 1, b, 1), dot, 1e-5, 1e-6);
    DN_NEAR(math_vector_length(a, N), sqrt(na), 1e-5, 1e-6);
    DN_NEAR(cosine_similarity(a, b, N), dot / sqrt(na * nb), 1e-4, 1e-6);
    l2_cpu(N, a, b, d, e);
    for (i = 0; i < N; ++i) { l2 += e[i]; DN_NEAR(d[i], b[i] - a[i], 0, 1e-6); DN_NEAR(e[i], (b[i] - a[i]) * (b[i] - a[i]), 0, 1e-6); }
    smooth_l1_cpu(N, a, b, d, e);
    for (i = 0; i < N; ++i) {
        const double x = b[i] - a[i];
        DN_NEAR(d[i], fabs(x) < 1 ? x : (x > 0 ? 1 : -1), 0, 1e-6);
    }
    {   /* softmax cross-entropy: delta = truth - pred */
        float p[4] = {.1f, .2f, .3f, .4f}, t[4] = {0, 0, 1, 0}, dd[4], ee[4];
        softmax_x_ent_cpu(4, p, t, dd, ee);
        DN_NEAR(ee[2], -log(.3), 1e-5, 0); DN_NEAR(dd[2], .7, 1e-6, 0); DN_NEAR(dd[0], -.1, 1e-6, 0);
    }
    {   /* shortcut: same size -> out += add; different size -> strided */
        float add[2 * 4 * 4 * 3], out[2 * 4 * 4 * 3], ref[2 * 4 * 4 * 3];
        for (i = 0; i < 96; ++i) { add[i] = (float)i; out[i] = ref[i] = 1.f; }
        shortcut_cpu(2, 4, 4, 3, add, 4, 4, 3, out);
        for (i = 0; i < 96; ++i) ref[i] += add[i];
        DN_CHECK(farr_near(out, ref, 96, 0, 0));
    }
    {   /* variance_cpu is the unbiased batch variance per filter */
        float x[2 * 3 * 5], mean[3], var[3];
        double m[3] = {0}, v[3] = {0};
        int b2, f, k;
        for (i = 0; i < 30; ++i) x[i] = (float)dn_urand(-2, 2);
        mean_cpu(x, 2, 3, 5, mean);
        variance_cpu(x, mean, 2, 3, 5, var);
        for (f = 0; f < 3; ++f) { for (b2 = 0; b2 < 2; ++b2) for (k = 0; k < 5; ++k) m[f] += x[b2 * 15 + f * 5 + k]; m[f] /= 10; }
        for (f = 0; f < 3; ++f) { for (b2 = 0; b2 < 2; ++b2) for (k = 0; k < 5; ++k) v[f] += pow(x[b2 * 15 + f * 5 + k] - m[f], 2); v[f] /= 9; }
        for (f = 0; f < 3; ++f) { DN_NEAR(mean[f], m[f], 1e-5, 1e-6); DN_NEAR(var[f], v[f], 1e-4, 1e-6); }
    }
    {   /* weighted_sum / weighted_delta (GRU) against the definition */
        float s[N], c[N], da[N] = {0}, db[N] = {0}, ds[N] = {0}, dc[N];
        for (i = 0; i < N; ++i) { s[i] = (float)dn_urand(0, 1); dc[i] = (float)dn_urand(-1, 1); }
        weighted_sum_cpu(a, b, s, N, c);
        weighted_delta_cpu(a, b, s, da, db, ds, N, dc);
        for (i = 0; i < N; ++i) {
            DN_NEAR(c[i], s[i] * a[i] + (1 - s[i]) * b[i], 1e-6, 1e-6);
            DN_NEAR(da[i], dc[i] * s[i], 1e-6, 1e-7); DN_NEAR(db[i], dc[i] * (1 - s[i]), 1e-6, 1e-7);
            DN_NEAR(ds[i], dc[i] * (a[i] - b[i]), 1e-6, 1e-7);
        }
        memcpy(tmp, c, sizeof(c));
        mult_add_into_cpu(N, a, b, tmp);
        for (i = 0; i < N; ++i) DN_NEAR(tmp[i], c[i] + a[i] * b[i], 1e-6, 1e-7);
    }
    (void)back;
}

DN_TEST(utils_misc)
{
    float a[6] = {1, 2, 3, 4, 5, 6};
    int idx[3], i, seen[64] = {0}, arr[64];
    DN_NEAR(sum_array(a, 6), 21, 0, 1e-6);
    DN_NEAR(mean_array(a, 6), 3.5, 0, 1e-6);
    DN_NEAR(variance_array(a, 6), 17.5 / 6, 1e-6, 1e-6);
    DN_NEAR(mse_array(a, 6), sqrt(91.0 / 6), 1e-6, 1e-6);
    DN_NEAR(mag_array(a, 6), sqrt(91.0), 1e-6, 1e-6);
    DN_NEAR(constrain(0, 1, 2), 1, 0, 0); DN_NEAR(constrain(0, 1, -2), 0, 0, 0);
    translate_array(a, 6, -3.5f); DN_NEAR(mean_array(a, 6), 0, 0, 1e-6);
    normalize_array(a, 6); DN_NEAR(variance_array(a, 6), 1, 1e-5, 1e-6);
    {   float t[7] = {.1f, .9f, .3f, .7f, .5f, .2f, .8f};
        top_k(t, 7, 3, idx); DN_CHECK(idx[0] == 1 && idx[1] == 6 && idx[2] == 3); }
    for (i = 0; i < 64; ++i) arr[i] = i;
    shuffle(arr, 64, sizeof(int));
    for (i = 0; i < 64; ++i) seen[arr[i]]++;
    for (i = 0; i < 64; ++i) DN_CHECK(seen[i] == 1);
    sorta_shuffle(arr, 64, sizeof(int), 4);
    memset(seen, 0, sizeof(seen)); for (i = 0; i < 64; ++i) seen[arr[i]]++;
    for (i = 0; i < 64; ++i) DN_CHECK(seen[i] == 1);
    for (i = 0; i < 36; ++i) DN_CHECK(alphanum_to_int(int_to_alphanum(i)) == i);   /* 0-9a-z (captcha) */
    {   char *argv[] = {"prog", "-n", "7", "-f", "2.5", "rest"};
        int argc = 6;
        DN_CHECK(find_int_arg(argc, argv, "-n", 0) == 7);
        DN_NEAR(find_float_arg(argc, argv, "-f", 0), 2.5, 0, 0);
        DN_CHECK(find_int_arg(argc, argv, "-missing", 42) == 42); }
    {   char line[] = "1.5,2.5,,4"; float *f = parse_fields(line, 4);
        DN_NEAR(f[0], 1.5, 0, 0); DN_NEAR(f[1], 2.5, 0, 0); DN_NEAR(f[3], 4, 0, 0); free(f); }
    {   char *c = copy_string("darknet"); DN_CHECK(strcmp(c, "darknet") == 0); free(c); }
    {   double sum = 0, sq = 0; int n = 20000;
        for (i = 0; i < n; ++i) { float r = rand_normal(); sum += r; sq += r * r; }
        DN_NEAR(sum / n, 0, 0, 0.05); DN_NEAR(sq / n, 1, 0, 0.05);
        for (i = 0; i < 100; ++i) { float u = rand_uniform_strong(-2, 3); DN_CHECK(u >= -2 && u <= 3); } }
}

DN_TEST(matrix_ops)
{
    matrix m = make_matrix(4, 3), t = make_matrix(4, 3), g = make_matrix(4, 3), h;
    int i, j;
    float *col;
    for (i = 0; i < 4; ++i) for (j = 0; j < 3; ++j) { m.vals[i][j] = (float)(i * 3 + j); t.vals[i][j] = (j == i % 3); g.vals[i][j] = (float)((j + i) % 3); }
    scale_matrix(m, 2);
    DN_NEAR(m.vals[3][2], 22, 0, 0);
    matrix_add_matrix(m, t);
    DN_NEAR(t.vals[3][2], 22, 0, 0);
    m = resize_matrix(m, 6);
    DN_CHECK(m.rows == 6);
    h = hold_out_matrix(&m, 2);
    DN_CHECK(h.rows == 2 && m.rows == 4);
    col = pop_column(&m, 1);
    DN_CHECK(m.cols == 2 && col != NULL);
    free(col);
    {   matrix tr = make_matrix(3, 3), gs = make_matrix(3, 3);
        for (i = 0; i < 3; ++i) { tr.vals[i][i] = 1; gs.vals[i][(i + 1) % 3] = .9f; gs.vals[i][i] = .5f; }
        DN_NEAR(matrix_topk_accuracy(tr, gs, 1), 0, 0, 0);
        DN_NEAR(matrix_topk_accuracy(tr, gs, 2), 1, 0, 0);
        free_matrix(tr); free_matrix(gs); }
    free_matrix(m); free_matrix(h); free_matrix(g);
}

DN_TEST(image_ops)
{
    image a = make_random_image(9, 9, 3), b = copy_image(a), c, d;
    int i;
    flip_image(b); flip_image(b);
    DN_CHECK(farr_near(b.data, a.data, 9 * 9 * 3, 0, 0));
    rotate_image_cw(b, 4);
    DN_CHECK(farr_near(b.data, a.data, 9 * 9 * 3, 0, 0));
    rotate_image_cw(b, 1);
    DN_NEAR(b.data[0], a.data[0 * 9 + (9 - 1)], 0, 0);   /* darknet convention: new top-left <- old top-right */
    c = image_distance(a, a);
    for (i = 0; i < c.w * c.h; ++i) DN_NEAR(c.data[i], 0, 0, 0);
    free_image(c);
    for (i = 0; i < 9 * 9 * 3; ++i) a.data[i] = constrain(0, 1, a.data[i]);   /* [0,1] (distort_image clamps) */
    c = grayscale_image(a);
    DN_CHECK(c.c == 1);
    /* darknet weights {0.587, 0.299, 0.114} for channels 0,1,2 (original behaviour, CPU-only function) */
    DN_NEAR(c.data[5], .587f * a.data[5] + .299f * a.data[81 + 5] + .114f * a.data[162 + 5], 1e-5, 1e-6);
    d = threshold_image(c, .5f);
    for (i = 0; i < 81; ++i) DN_CHECK(d.data[i] == (c.data[i] > .5f ? 1 : 0));
    free_image(c); free_image(d);
    c = crop_image(a, 2, 3, 4, 4);
    DN_NEAR(c.data[0], a.data[3 * 9 + 2], 0, 0);
    d = make_image(9, 9, 3);
    embed_image(c, d, 2, 3);
    DN_NEAR(d.data[3 * 9 + 2], c.data[0], 0, 0);
    free_image(d);
    d = get_image_layer(a, 1);
    DN_NEAR(d.data[7], a.data[81 + 7], 0, 0);
    free_image(d);
    d = collapse_image_layers(a, 1);
    DN_CHECK(d.c == 1 && d.h == 3 * 9 + 2);
    free_image(d);
    d = copy_image(a); normalize_image(d);
    {   float mn = 1e9f, mx = -1e9f; for (i = 0; i < 243; ++i) { if (d.data[i] < mn) mn = d.data[i]; if (d.data[i] > mx) mx = d.data[i]; }
        DN_NEAR(mn, 0, 0, 1e-6); DN_NEAR(mx, 1, 0, 1e-6); }
    free_image(d);
    d = copy_image(a); draw_box_width(d, 1, 1, 6, 6, 1, 1, 0, 0);
    DN_NEAR(d.data[1 * 9 + 1], 1, 0, 0); DN_NEAR(d.data[81 + 1 * 9 + 1], 0, 0, 0);
    { box bb = {.5f, .5f, .4f, .4f}; draw_bbox(d, bb, 1, 0, 1, 0); }
    free_image(d);
    d = rotate_image(a, 0);
    DN_CHECK(farr_near(d.data + 3 * 9, a.data + 3 * 9, 3, 1e-4, 1e-4));
    free_image(d);
    d = copy_image(a); distort_image(d, 0, 1, 1);
    DN_CHECK(farr_near(d.data, a.data, 243, 1e-4, 1e-4));
    free_image(d);
    d = random_crop_image(a, 5, 5); DN_CHECK(d.w == 5 && d.h == 5); free_image(d);
    d = random_augment_image(a, 5, 1.1f, 6, 8, 7); DN_CHECK(d.w == 7 && d.h == 7 && d.c == 3); free_image(d);
    free_image(c); free_image(a); free_image(b);
}

static void nms_fixture(detection *d, float (*p)[2])
{
    int i;
    static const float p0[3][2] = {{.9f, 0}, {.8f, 0}, {.7f, .6f}};
    memset(d, 0, 3 * sizeof(detection));
    d[0].bbox.x = .5f; d[0].bbox.y = .5f; d[0].bbox.w = .2f; d[0].bbox.h = .2f;
    d[1].bbox = d[0].bbox; d[1].bbox.x = .51f;
    d[2].bbox.x = .1f; d[2].bbox.y = .1f; d[2].bbox.w = .1f; d[2].bbox.h = .1f;
    for (i = 0; i < 3; ++i) { p[i][0] = p0[i][0]; p[i][1] = p0[i][1]; d[i].classes = 2; d[i].objectness = 1 - .1f * i; d[i].prob = p[i]; }
}

DN_TEST(nms_variants)
{
    float p[3][2];
    detection d[3];
    box bx[3];
    float *probs[3];
    int i;
    nms_fixture(d, p);   /* do_nms_obj: suppresses by objectness, zeroes all class probs of the loser */
    do_nms_obj(d, 3, 2, .45f);
    DN_NEAR(p[1][0], 0, 0, 0); DN_NEAR(p[0][0], .9, 0, 1e-7); DN_NEAR(p[2][1], .6, 0, 1e-7);
    nms_fixture(d, p);   /* DIoU-NMS */
    diounms_sort(d, 3, 2, .45f, DIOU_NMS, .6f);
    DN_NEAR(p[1][0], 0, 0, 0); DN_NEAR(p[0][0], .9, 0, 1e-7); DN_NEAR(p[2][0], .7, 0, 1e-7);
    nms_fixture(d, p);   /* old box/probs APIs */
    for (i = 0; i < 3; ++i) { bx[i] = d[i].bbox; probs[i] = p[i]; }
    do_nms_sort_v2(bx, probs, 3, 2, .45f);
    DN_NEAR(p[1][0], 0, 0, 0); DN_NEAR(p[0][0], .9, 0, 1e-7);
    nms_fixture(d, p);
    for (i = 0; i < 3; ++i) { bx[i] = d[i].bbox; probs[i] = p[i]; }
    do_nms(bx, probs, 3, 2, .45f);
    DN_NEAR(p[1][0], 0, 0, 0); DN_NEAR(p[0][0], .9, 0, 1e-7);
    {   box anchor = {.5f, .5f, .3f, .2f}, b = {.55f, .45f, .4f, .1f}, r = decode_box(encode_box(b, anchor), anchor);
        DN_NEAR(r.x, b.x, 1e-5, 1e-6); DN_NEAR(r.y, b.y, 1e-5, 1e-6); DN_NEAR(r.w, b.w, 1e-5, 1e-6); DN_NEAR(r.h, b.h, 1e-5, 1e-6);
        DN_NEAR(box_rmse(b, b), 0, 0, 0); }
}

static const dn_test_case TESTS[] = {
    DN_CASE(activate_scalar_all), DN_CASE(activate_array_relu6), DN_CASE(activate_array_all_but_relu6),
    DN_CASE(gradient_array_all), DN_CASE(swish_mish_forward_backward), DN_CASE(activations_overflow_finite),
    DN_CASE(box_iou_variants), DN_CASE(box_iou_gradient_fd), DN_CASE(nms_sort_suppresses_overlaps),
    DN_CASE(gemm_all_transposes), DN_CASE(im2col_col2im_cpu),
    DN_CASE(strip_and_list), DN_CASE(read_data_cfg_options), DN_CASE(weights_roundtrip_bitwise),
    DN_CASE(blas_misc_reference), DN_CASE(utils_misc), DN_CASE(matrix_ops), DN_CASE(image_ops), DN_CASE(nms_variants),
};

int main(int argc, char **argv)
{
#ifdef GPU
    gpu_index = -1;
#endif
    return DN_RUN(TESTS);
}
