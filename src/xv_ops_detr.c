/* the DETR operations of XV_OP (src/xv_ops_layer.h): parsing, shapes, CPU forward, weights, detections.
   Dispatched from src/xv_ops_layer.c; GPU forward in src/xv_ops_kernels.cu. */
#include <math.h>
#include <float.h>
#include <string.h>
#include <stdlib.h>
#include "xv_ops_layer.h"
#include "option_list.h"
#include "utils.h"
#include "box.h"
#include "yolo_layer.h"
#include "dark_cuda.h"

static int rel(int s, int index) { return s < 0 ? index + s : s; }

static int parse_ints(char *s, int *v, int cap)
{
    int n = 0;
    while (s && *s && n < cap) { v[n++] = atoi(s); s = strchr(s, ','); if (s) ++s; }
    return n;
}

/* returns 1 when `type` is a DETR op (o filled; the sources set) */
int xv_op_parse_detr(list *options, const char *type, xv_op *o, int index, network *net)
{
    if (!strcmp(type, "[xv_const]")) {
        o->kind = XV_K_CONST; o->nsrc = 0;
        o->M = option_find_int(options, "c", 1); o->N = option_find_int(options, "h", 1); o->K = option_find_int(options, "w", 1);
        return 1;
    }
    if (!strcmp(type, "[xv_pad]")) {
        o->kind = XV_K_PAD; o->nsrc = 1;
        o->src[0] = rel(option_find_int_quiet(options, "from", -1), index);
        o->pad[0] = option_find_int_quiet(options, "left", 0); o->pad[1] = option_find_int_quiet(options, "right", 0);
        o->pad[2] = option_find_int_quiet(options, "top", 0); o->pad[3] = option_find_int_quiet(options, "bottom", 0);
        return 1;
    }
    if (!strcmp(type, "[xv_eltwise]")) {
        o->kind = XV_K_ELTWISE;
        char *op = option_find_str(options, "op", "sigmoid");
        o->eop = !strcmp(op, "sigmoid") ? XV_E_SIGMOID : !strcmp(op, "inv_sigmoid") ? XV_E_INV_SIGMOID : !strcmp(op, "exp") ? XV_E_EXP :
                 !strcmp(op, "clamp") ? XV_E_CLAMP : !strcmp(op, "add") ? XV_E_ADD : !strcmp(op, "sub") ? XV_E_SUB : !strcmp(op, "mul") ? XV_E_MUL :
                 !strcmp(op, "sin") ? XV_E_SIN : 0;
        if (!o->eop) error("[xv_eltwise] op: sigmoid, inv_sigmoid, exp, clamp, add, sub, mul", DARKNET_LOC);
        o->src[0] = rel(option_find_int_quiet(options, "a", -1), index);
        o->nsrc = 1;
        if (o->eop >= XV_E_ADD && o->eop <= XV_E_MUL) { o->src[1] = rel(option_find_int(options, "b", -2), index); o->nsrc = 2; }
        o->emin = option_find_float_quiet(options, "min", o->eop == XV_E_INV_SIGMOID ? 1e-5f : -FLT_MAX);
        o->emax = option_find_float_quiet(options, "max", FLT_MAX);
        return 1;
    }
    if (!strcmp(type, "[xv_flatcat]")) {
        o->kind = XV_K_FLATCAT;
        int v[XV_OP_MAXSRC], n = parse_ints(option_find_str(options, "layers", ""), v, XV_OP_MAXSRC), i;
        for (i = 0; i < n; ++i) o->src[i] = rel(v[i], index);
        o->nsrc = n;
        return 1;
    }
    if (!strcmp(type, "[xv_topk]")) {
        o->kind = XV_K_TOPK; o->nsrc = 1;
        o->src[0] = rel(option_find_int_quiet(options, "from", -1), index);
        o->k = option_find_int(options, "k", 300);
        return 1;
    }
    if (!strcmp(type, "[xv_gather]")) {
        o->kind = XV_K_GATHER; o->nsrc = 2;
        o->src[0] = rel(option_find_int_quiet(options, "from", -1), index);
        o->src[1] = rel(option_find_int(options, "idx", -1), index);
        o->k = net->layers[o->src[1]].out_w;
        return 1;
    }
    if (!strcmp(type, "[xv_msda]")) {
        o->kind = XV_K_MSDA;
        o->src[0] = rel(option_find_int(options, "value", -1), index);
        o->src[1] = rel(option_find_int(options, "offsets", -1), index);
        o->src[2] = rel(option_find_int(options, "attn", -1), index);
        o->src[3] = rel(option_find_int(options, "ref", -1), index);
        o->nsrc = 4;
        int lv[8], i;
        o->nlev = parse_ints(option_find_str(options, "levels", ""), lv, 8);
        if (parse_ints(option_find_str(options, "points", ""), o->npts, 8) != o->nlev) error("[xv_msda]: points per level", DARKNET_LOC);
        for (i = 0; i < o->nlev; ++i) { const layer *s = &net->layers[rel(lv[i], index)]; o->lev_h[i] = s->out_h; o->lev_w[i] = s->out_w; }
        o->heads = option_find_int(options, "heads", 8);
        o->ref_dims = option_find_int_quiet(options, "ref_dims", 4);
        o->off_scale = option_find_float_quiet(options, "offset_scale", 0.5f);
        char *m = option_find_str_quiet(options, "method", "bilinear");
        o->discrete = !strcmp(m, "discrete");
        return 1;
    }
    if (!strcmp(type, "[xv_slice]")) {
        o->kind = XV_K_SLICE; o->nsrc = 1;
        o->src[0] = rel(option_find_int_quiet(options, "from", -1), index);
        o->k = option_find_int(options, "start", 0);
        o->N = option_find_int(options, "h", 1); o->K = option_find_int(options, "w", 1);
        const layer *s = &net->layers[o->src[0]];
        if (o->k < 0 || o->k + o->N * o->K > s->out_w * s->out_h) error("[xv_slice]: range outside the source map", DARKNET_LOC);
        return 1;
    }
    if (!strcmp(type, "[xv_resize]")) {
        o->kind = XV_K_RESIZE; o->nsrc = 1;
        o->src[0] = rel(option_find_int_quiet(options, "from", -1), index);
        const int like = option_find_int_quiet(options, "like", -1000000);
        if (like != -1000000) { const layer *L = &net->layers[rel(like, index)]; o->N = L->out_h; o->K = L->out_w; }
        else { o->N = option_find_int(options, "h", 1); o->K = option_find_int(options, "w", 1); }
        return 1;
    }
    if (!strcmp(type, "[xv_detr]")) {
        o->kind = XV_K_DETR; o->nsrc = 2;
        o->src[0] = rel(option_find_int(options, "logits", -1), index);
        o->src[1] = rel(option_find_int(options, "boxes", -1), index);
        o->k = option_find_int_quiet(options, "topk", 300);
        return 1;
    }
    return 0;
}

/* shape of a DETR op; returns 1 when handled */
int xv_op_shape_detr(layer *l, network *net)
{
    xv_op *o = (xv_op *)l->xv_ext;
    const layer *L = net->layers;
    int i;
    switch (o->kind) {
    case XV_K_CONST: l->out_c = o->M; l->out_h = o->N; l->out_w = o->K; break;
    case XV_K_PAD: { const layer *s = &L[o->src[0]];
        l->out_c = s->out_c; l->out_w = s->out_w + o->pad[0] + o->pad[1]; l->out_h = s->out_h + o->pad[2] + o->pad[3]; break; }
    case XV_K_ELTWISE: { const layer *s = &L[o->src[0]];
        l->out_c = s->out_c; l->out_w = s->out_w; l->out_h = s->out_h;
        if (o->nsrc == 2) {
            const layer *b = &L[o->src[1]];
            const int okb = b->outputs == s->outputs || (b->out_c == s->out_c && b->out_w * b->out_h == 1) ||
                            (b->out_c == 1 && b->out_w * b->out_h == s->out_w * s->out_h);
            if (!okb) error("[xv_eltwise]: b must match a, or broadcast (1 position / 1 channel)", DARKNET_LOC);
        }
        break; }
    case XV_K_FLATCAT: { int n = 0;
        for (i = 0; i < o->nsrc; ++i) { n += L[o->src[i]].out_w * L[o->src[i]].out_h;
            if (L[o->src[i]].out_c != L[o->src[0]].out_c) error("[xv_flatcat]: channels differ", DARKNET_LOC); }
        l->out_c = L[o->src[0]].out_c; l->out_h = 1; l->out_w = n; break; }
    case XV_K_TOPK: l->out_c = 1; l->out_h = 1; l->out_w = o->k; break;
    case XV_K_RESIZE: case XV_K_SLICE: l->out_c = L[o->src[0]].out_c; l->out_h = o->N; l->out_w = o->K; break;
    case XV_K_GATHER: l->out_c = L[o->src[0]].out_c; l->out_h = 1; l->out_w = o->k; break;
    case XV_K_MSDA: { const layer *q = &L[o->src[1]];
        l->out_c = L[o->src[0]].out_c; l->out_w = q->out_w; l->out_h = q->out_h;
        int P = 0, n = 0;
        for (i = 0; i < o->nlev; ++i) { P += o->npts[i]; n += o->lev_h[i] * o->lev_w[i]; }
        if (L[o->src[0]].out_w * L[o->src[0]].out_h != n) error("[xv_msda]: value length != sum of the level sizes", DARKNET_LOC);
        if (q->out_c != o->heads * P * 2 || L[o->src[2]].out_c != o->heads * P) error("[xv_msda]: offsets / attn channels", DARKNET_LOC);
        if (L[o->src[0]].out_c % o->heads) error("[xv_msda]: value channels not divisible by heads", DARKNET_LOC);
        break; }
    case XV_K_DETR: { const layer *g = &L[o->src[0]], *b = &L[o->src[1]];
        if (b->out_c != 4 || b->out_w * b->out_h != g->out_w * g->out_h) error("[xv_detr]: boxes 4 x Q", DARKNET_LOC);
        l->classes = g->out_c; l->out_c = 4 + g->out_c; l->out_h = 1; l->out_w = g->out_w * g->out_h; l->xv_topk = o->k; break; }
    default: return 0;
    }
    return 1;
}

static inline float inv_sig(float x, float eps)
{
    x = fminf(fmaxf(x, 0.f), 1.f);
    return logf(fmaxf(x, eps) / fmaxf(1.f - x, eps));
}

/* bilinear grid_sample (zeros, align_corners=False) of one value channel plane (H x W) at normalised (x, y) */
static inline float xv_bilinear(const float *v, int H, int W, float x, float y)
{
    const float px = x * W - 0.5f, py = y * H - 0.5f;
    const int x0 = (int)floorf(px), y0 = (int)floorf(py);
    const float ax = px - x0, ay = py - y0;
    float s = 0;
    if (y0 >= 0 && y0 < H) { if (x0 >= 0 && x0 < W) s += (1 - ax) * (1 - ay) * v[y0 * W + x0]; if (x0 + 1 >= 0 && x0 + 1 < W) s += ax * (1 - ay) * v[y0 * W + x0 + 1]; }
    if (y0 + 1 >= 0 && y0 + 1 < H) { if (x0 >= 0 && x0 < W) s += (1 - ax) * ay * v[(y0 + 1) * W + x0]; if (x0 + 1 >= 0 && x0 + 1 < W) s += ax * ay * v[(y0 + 1) * W + x0 + 1]; }
    return s;
}

/* RT-DETRv2 discrete sampling: index = (int64)(loc * size + 0.5), clamped (to [0, H - 1] for both axes, as the
   official code; equal for the square maps of the released models) */
static inline float xv_discrete(const float *v, int H, int W, float x, float y)
{
    int ix = (int)(x * W + 0.5f), iy = (int)(y * H + 0.5f);
    ix = ix < 0 ? 0 : ix > H - 1 ? H - 1 : ix;
    iy = iy < 0 ? 0 : iy > H - 1 ? H - 1 : iy;
    if (ix > W - 1) ix = W - 1;
    return v[iy * W + ix];
}

void xv_msda_cpu(const xv_op *o, const float *val, int C, int L, const float *off, const float *att, const float *ref, int Q, float *out)
{
    const int hd = C / o->heads;
    int P = 0, i;
    for (i = 0; i < o->nlev; ++i) P += o->npts[i];
    int q;
    #pragma omp parallel for
    for (q = 0; q < Q; ++q) {
        int h, lv, p, d;
        float w[64];
        for (h = 0; h < o->heads; ++h) {
            float m = -FLT_MAX, s = 0;
            for (p = 0; p < P; ++p) { w[p] = att[(size_t)(h * P + p) * Q + q]; if (w[p] > m) m = w[p]; }
            for (p = 0; p < P; ++p) { w[p] = expf(w[p] - m); s += w[p]; }
            for (p = 0; p < P; ++p) w[p] /= s;
            for (d = 0; d < hd; ++d) out[(size_t)(h * hd + d) * Q + q] = 0;
            int pi = 0, start = 0;
            for (lv = 0; lv < o->nlev; ++lv) {
                const int Hl = o->lev_h[lv], Wl = o->lev_w[lv];
                for (p = 0; p < o->npts[lv]; ++p, ++pi) {
                    const float ox = off[(size_t)((h * P + pi) * 2 + 0) * Q + q], oy = off[(size_t)((h * P + pi) * 2 + 1) * Q + q];
                    float lx, ly;
                    if (o->ref_dims == 4) {
                        const float sc = o->off_scale / o->npts[lv];
                        lx = ref[q] + ox * sc * ref[2 * Q + q]; ly = ref[Q + q] + oy * sc * ref[3 * Q + q];
                    } else { lx = ref[q] + ox / Wl; ly = ref[Q + q] + oy / Hl; }
                    for (d = 0; d < hd; ++d) {
                        const float *v = val + (size_t)(h * hd + d) * L + start;
                        out[(size_t)(h * hd + d) * Q + q] += w[pi] * (o->discrete ? xv_discrete(v, Hl, Wl, lx, ly) : xv_bilinear(v, Hl, Wl, lx, ly));
                    }
                }
                start += Hl * Wl;
            }
        }
    }
}

static int topk_cmp_val;   /* qsort context-free: sort indices by a global score array */
static const float *topk_scores;
static int topk_cmp(const void *a, const void *b)
{
    const int i = *(const int *)a, j = *(const int *)b;
    if (topk_scores[i] != topk_scores[j]) return topk_scores[i] < topk_scores[j] ? 1 : -1;
    return i - j;
}

/* the k highest of n (descending, ties: lower index), indices as floats */
void xv_topk_host(const float *score, int n, int k, float *out)
{
    int *ix = (int *)xcalloc(n, sizeof(int)), i;
    for (i = 0; i < n; ++i) ix[i] = i;
    #pragma omp critical(xv_topk)
    {
        topk_scores = score; (void)topk_cmp_val;
        qsort(ix, n, sizeof(int), topk_cmp);
    }
    for (i = 0; i < k; ++i) out[i] = (float)ix[i < n ? i : n - 1];
    free(ix);
}

/* CPU forward of a DETR op for image b; returns 1 when handled */
int xv_op_forward_detr_cpu(const layer *l, network_state state, int b)
{
    const xv_op *o = (const xv_op *)l->xv_ext;
    const layer *L = state.net.layers;
    float *out = l->output + (size_t)b * l->outputs;
    int i, c;
    switch (o->kind) {
    case XV_K_CONST: return 1;
    case XV_K_PAD: { const layer *s = &L[o->src[0]]; const float *x = s->output + (size_t)b * s->outputs;
        memset(out, 0, (size_t)l->outputs * sizeof(float));
        for (c = 0; c < s->out_c; ++c) for (i = 0; i < s->out_h; ++i)
            memcpy(out + ((size_t)c * l->out_h + i + o->pad[2]) * l->out_w + o->pad[0], x + ((size_t)c * s->out_h + i) * s->out_w, s->out_w * sizeof(float));
        return 1; }
    case XV_K_ELTWISE: { const layer *s = &L[o->src[0]]; const float *x = s->output + (size_t)b * s->outputs;
        const layer *B = o->nsrc == 2 ? &L[o->src[1]] : NULL; const float *y = B ? B->output + (size_t)b * B->outputs : NULL;
        const int S = s->out_w * s->out_h, n = l->outputs;
        for (i = 0; i < n; ++i) {
            const float a = x[i];
            float r = a;
            if (B) {
                const float bv = B->outputs == s->outputs ? y[i] : (B->out_c == 1 ? y[i % S] : y[i / S]);
                r = o->eop == XV_E_ADD ? a + bv : o->eop == XV_E_SUB ? a - bv : a * bv;
            } else if (o->eop == XV_E_SIGMOID) r = 1.f / (1.f + expf(-a));
            else if (o->eop == XV_E_INV_SIGMOID) r = inv_sig(a, o->emin);
            else if (o->eop == XV_E_EXP) r = expf(a);
            else if (o->eop == XV_E_SIN) r = sinf(a);
            else r = fminf(fmaxf(a, o->emin), o->emax);
            out[i] = r;
        }
        return 1; }
    case XV_K_SLICE: { const layer *s = &L[o->src[0]]; const float *x = s->output + (size_t)b * s->outputs;
        const int HW = s->out_h * s->out_w, n = l->out_h * l->out_w;
        for (c = 0; c < l->out_c; ++c) memcpy(out + (size_t)c * n, x + (size_t)c * HW + o->k, n * sizeof(float));
        return 1; }
    case XV_K_RESIZE: { const layer *s = &L[o->src[0]]; const float *x = s->output + (size_t)b * s->outputs;
        const int H = s->out_h, W = s->out_w, OH = l->out_h, OW = l->out_w;
        const float sy = (float)H / OH, sx = (float)W / OW;
        for (c = 0; c < l->out_c; ++c) for (i = 0; i < OH * OW; ++i) {
            const int oy = i / OW, ox = i % OW;
            float fy = (oy + 0.5f) * sy - 0.5f, fx = (ox + 0.5f) * sx - 0.5f;
            if (fy < 0) fy = 0;
            if (fx < 0) fx = 0;
            const int y0 = (int)fy, x0 = (int)fx, y1 = y0 + (y0 < H - 1), x1 = x0 + (x0 < W - 1);
            const float ly = fy - y0, lx = fx - x0;
            const float *p = x + (size_t)c * H * W;
            out[(size_t)c * OH * OW + i] = (1 - ly) * ((1 - lx) * p[y0 * W + x0] + lx * p[y0 * W + x1]) + ly * ((1 - lx) * p[y1 * W + x0] + lx * p[y1 * W + x1]);
        }
        return 1; }
    case XV_K_FLATCAT: { size_t at = 0; const int C = l->out_c, W = l->out_w;
        for (i = 0; i < o->nsrc; ++i) { const layer *s = &L[o->src[i]]; const int S = s->out_w * s->out_h;
            const float *x = s->output + (size_t)b * s->outputs;
            for (c = 0; c < C; ++c) memcpy(out + (size_t)c * W + at, x + (size_t)c * S, S * sizeof(float));
            at += S; }
        return 1; }
    case XV_K_TOPK: { const layer *s = &L[o->src[0]]; const float *x = s->output + (size_t)b * s->outputs; const int S = s->out_w * s->out_h;
        float *mx = (float *)xcalloc(S, sizeof(float));
        for (i = 0; i < S; ++i) { float m = -FLT_MAX; for (c = 0; c < s->out_c; ++c) m = fmaxf(m, x[(size_t)c * S + i]); mx[i] = m; }
        xv_topk_host(mx, S, o->k, out);
        free(mx);
        return 1; }
    case XV_K_GATHER: { const layer *s = &L[o->src[0]], *ix = &L[o->src[1]]; const float *x = s->output + (size_t)b * s->outputs;
        const float *id = ix->output + (size_t)b * ix->outputs; const int S = s->out_w * s->out_h;
        for (c = 0; c < s->out_c; ++c) for (i = 0; i < o->k; ++i) out[(size_t)c * o->k + i] = x[(size_t)c * S + (int)id[i]];
        return 1; }
    case XV_K_MSDA: { const layer *v = &L[o->src[0]], *of = &L[o->src[1]], *at = &L[o->src[2]], *rf = &L[o->src[3]];
        xv_msda_cpu(o, v->output + (size_t)b * v->outputs, v->out_c, v->out_w * v->out_h, of->output + (size_t)b * of->outputs,
                    at->output + (size_t)b * at->outputs, rf->output + (size_t)b * rf->outputs, of->out_w * of->out_h, out);
        return 1; }
    case XV_K_DETR: { const layer *g = &L[o->src[0]], *bx = &L[o->src[1]]; const int Q = l->out_w;
        memcpy(out, bx->output + (size_t)b * bx->outputs, (size_t)4 * Q * sizeof(float));
        memcpy(out + 4 * Q, g->output + (size_t)b * g->outputs, (size_t)g->out_c * Q * sizeof(float));
        return 1; }
    }
    return 0;
}

void xv_op_load_weights(layer *l, FILE *fp)
{
    xv_op *o = (xv_op *)l->xv_ext;
    if (o->kind != XV_K_CONST) return;
    if (fread(l->output, sizeof(float), l->outputs, fp) != (size_t)l->outputs) error("[xv_const]: weights file too short", DARKNET_LOC);
    int b;
    for (b = 1; b < l->batch; ++b) memcpy(l->output + (size_t)b * l->outputs, l->output, (size_t)l->outputs * sizeof(float));
#ifdef GPU
    if (l->output_gpu) cuda_push_array(l->output_gpu, l->output, (size_t)l->batch * l->outputs);
#endif
}

int xv_op_is_detr(const layer *l)
{
    return l->type == XV_OP && ((const xv_op *)l->xv_ext)->kind == XV_K_DETR;
}

static inline float sig(float x) { return 1.f / (1.f + expf(-x)); }

int xv_detr_num_detections(layer l, float thresh, int batch)
{
    const int Q = l.out_w, nc = l.classes;
    const float *o = l.output + (size_t)batch * l.outputs + 4 * Q, lt = logf(thresh / (1 - thresh));
    int q, c, n = 0;
    for (q = 0; q < Q; ++q) for (c = 0; c < nc; ++c) if (o[(size_t)c * Q + q] > lt) { ++n; break; }
    return n;
}

/* boxes cx cy w h in [0, 1] of the network input; scores sigmoid(logit) > thresh (the same logit test as the count) */
int xv_detr_get_detections(layer l, int w, int h, int netw, int neth, float thresh, int relative, detection *dets, int letter, int batch)
{
    const int Q = l.out_w, nc = l.classes;
    const float *bx = l.output + (size_t)batch * l.outputs, *g = bx + 4 * Q, lt = logf(thresh / (1 - thresh));
    int q, c, n = 0;
    for (q = 0; q < Q; ++q) {
        int any = 0;
        float best = 0;
        for (c = 0; c < nc; ++c) { const float z = g[(size_t)c * Q + q]; if (z > lt) { any = 1; const float p = sig(z); if (p > best) best = p; } }
        if (!any) continue;
        dets[n].bbox.x = bx[q]; dets[n].bbox.y = bx[Q + q]; dets[n].bbox.w = bx[2 * Q + q]; dets[n].bbox.h = bx[3 * Q + q];
        dets[n].objectness = best;
        dets[n].classes = nc;
        for (c = 0; c < nc; ++c) { const float z = g[(size_t)c * Q + q]; dets[n].prob[c] = z > lt ? sig(z) : 0; }
        ++n;
    }
    correct_yolo_boxes(dets, n, w, h, netw, neth, relative, letter);
    return n;
}
