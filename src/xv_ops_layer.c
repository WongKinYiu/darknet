/* general tensor operations (src/xv_ops_layer.h): parsing, shapes, CPU forward. GPU: src/xv_ops_kernels.cu */
#include <math.h>
#include <float.h>
#include <string.h>
#include <stdlib.h>
#include "xv_ops_layer.h"
#include "option_list.h"
#include "utils.h"
#include "gemm.h"
#include "dark_cuda.h"

static int rel(int s, int index) { return s < 0 ? index + s : s; }

static void parse_list(char *s, int *v, int *n, int index)
{
    *n = 0;
    while (s && *s && *n < XV_OP_MAXSRC) {
        v[(*n)++] = rel(atoi(s), index);
        s = strchr(s, ',');
        if (s) ++s;
    }
}

/* output shape from the current sources (parse and resize) */
int xv_op_parse_detr(list *options, const char *type, xv_op *o, int index, network *net);
int xv_op_shape_detr(layer *l, network *net);
int xv_op_forward_detr_cpu(const layer *l, network_state state, int b);

static void xv_op_shape(layer *l, network *net)
{
    xv_op *o = (xv_op *)l->xv_ext;
    if (xv_op_shape_detr(l, net)) {      /* DETR ops (src/xv_ops_detr.c) */
        const layer *s = o->nsrc ? &net->layers[o->src[0]] : NULL;
        l->c = s ? s->out_c : l->out_c; l->w = s ? s->out_w : l->out_w; l->h = s ? s->out_h : l->out_h;
        l->outputs = l->out_c * l->out_w * l->out_h;
        l->inputs = s ? s->outputs : l->outputs;
        return;
    }
    const layer *s0 = &net->layers[o->src[0]];
    switch (o->kind) {
    case XV_K_MATMUL: {
        const layer *A = &net->layers[o->src[0]], *B = &net->layers[o->src[1]];
        const int an = A->out_c * A->out_w * A->out_h, bn = B->out_c * B->out_w * B->out_h;
        const int ar = o->a_rows ? o->a_rows : A->out_c, ac = an / ar, br = o->b_rows ? o->b_rows : B->out_c, bc = bn / br;
        if (ar * ac != an || br * bc != bn) error("[xv_matmul]: a_rows / b_rows do not divide the input sizes", DARKNET_LOC);
        o->M = o->ta ? ac : ar;
        o->K = o->ta ? ar : ac;
        o->N = o->tb ? br : bc;
        if ((o->tb ? bc : br) != o->K) {
            fprintf(stderr, "[xv_matmul]: A %d x %d%s, B %d x %d%s: inner sizes differ\n", ar, ac, o->ta ? "^T" : "", br, bc, o->tb ? "^T" : "");
            error("[xv_matmul]: shapes", DARKNET_LOC);
        }
        l->out_c = o->M;
        const layer *sf = o->shape_from >= 0 ? &net->layers[o->shape_from] : NULL;
        if (sf && sf->out_w * sf->out_h == o->N) { l->out_w = sf->out_w; l->out_h = sf->out_h; }
        else { l->out_w = o->N; l->out_h = 1; }
        break;
    }
    case XV_K_REDUCE:
        l->out_c = s0->out_c; l->out_w = l->out_h = 1;
        break;
    case XV_K_CTOPK:
        if (s0->out_c % o->groups || o->k > s0->out_c / o->groups) error("[xv_ctopk]: groups / k", DARKNET_LOC);
        l->out_c = o->groups * o->k; l->out_w = s0->out_w; l->out_h = s0->out_h;
        break;
    case XV_K_MOE: {
        const layer *e = &net->layers[o->src[1]];
        int i;
        for (i = 2; i < o->nsrc; ++i)
            if (net->layers[o->src[i]].outputs != e->outputs) error("[xv_moe]: experts differ in size", DARKNET_LOC);
        l->out_c = e->out_c; l->out_w = e->out_w; l->out_h = e->out_h;
        break;
    }
    default:
        l->out_c = s0->out_c; l->out_w = s0->out_w; l->out_h = s0->out_h;
    }
    l->c = s0->out_c; l->w = s0->out_w; l->h = s0->out_h;
    l->outputs = l->out_c * l->out_w * l->out_h;
    l->inputs = s0->outputs;
}

layer parse_xv_op(list *options, const char *type, int batch, int index, network *net)
{
    layer l = { (LAYER_TYPE)0 };
    l.type = XV_OP;
    xv_op *o = (xv_op *)xcalloc(1, sizeof(xv_op));
    l.xv_ext = o;
    l.batch = batch;
    o->shape_from = -1;
    if (!strcmp(type, "[xv_matmul]")) {
        o->kind = XV_K_MATMUL; o->nsrc = 2;
        o->src[0] = rel(option_find_int(options, "a", -1), index);
        o->src[1] = rel(option_find_int(options, "b", -1), index);
        o->a_rows = option_find_int_quiet(options, "a_rows", 0);
        o->b_rows = option_find_int_quiet(options, "b_rows", 0);
        o->ta = option_find_int_quiet(options, "trans_a", 0);
        o->tb = option_find_int_quiet(options, "trans_b", 0);
        o->alpha = option_find_float_quiet(options, "alpha", 1);
        const int sf = option_find_int_quiet(options, "shape_from", -1000000);
        o->shape_from = sf == -1000000 ? -1 : rel(sf, index);
    } else if (!strcmp(type, "[xv_softmax]")) {
        o->kind = XV_K_SOFTMAX; o->nsrc = 1;
        o->src[0] = rel(option_find_int_quiet(options, "from", -1), index);
        char *ax = option_find_str_quiet(options, "axis", "channel");
        o->axis = !strcmp(ax, "spatial");
        if (!o->axis && strcmp(ax, "channel")) error("[xv_softmax] axis: channel or spatial", DARKNET_LOC);
        o->clamp = option_find_float_quiet(options, "clamp", 0);
        o->groups = option_find_int_quiet(options, "groups", 1);
        if (o->axis && o->groups != 1) error("[xv_softmax]: groups with axis=channel only", DARKNET_LOC);
    } else if (!strcmp(type, "[xv_reduce]")) {
        o->kind = XV_K_REDUCE; o->nsrc = 1;
        o->src[0] = rel(option_find_int_quiet(options, "from", -1), index);
        char *op = option_find_str_quiet(options, "op", "mean");
        o->op = !strcmp(op, "max");
        if (!o->op && strcmp(op, "mean")) error("[xv_reduce] op: mean or max", DARKNET_LOC);
    } else if (!strcmp(type, "[xv_norm]")) {
        o->kind = XV_K_NORM; o->nsrc = 1;
        o->src[0] = rel(option_find_int_quiet(options, "from", -1), index);
        char *t = option_find_str_quiet(options, "type", "layer");
        o->norm = !strcmp(t, "rms") ? 1 : !strcmp(t, "group") ? 2 : 0;
        if (o->norm == 0 && strcmp(t, "layer")) error("[xv_norm] type: layer, rms or group", DARKNET_LOC);
        o->groups = option_find_int_quiet(options, "groups", 1);
        o->eps = option_find_float_quiet(options, "eps", 1e-5f);
    } else if (!strcmp(type, "[xv_moe]")) {
        o->kind = XV_K_MOE;
        o->src[0] = rel(option_find_int(options, "router", -1), index);
        int ex[XV_OP_MAXSRC], ne = 0, i;
        parse_list(option_find_str(options, "experts", ""), ex, &ne, index);
        if (ne < 2 || ne >= XV_OP_MAXSRC) error("[xv_moe]: 2..32 experts", DARKNET_LOC);
        for (i = 0; i < ne; ++i) o->src[1 + i] = ex[i];
        o->nsrc = 1 + ne;
        o->topk = option_find_int_quiet(options, "topk", 2);
        o->threshold = option_find_float_quiet(options, "threshold", 0);
        o->clamp = option_find_float_quiet(options, "clamp", 0);
        if (net->layers[o->src[0]].out_c != ne) error("[xv_moe]: router channels != experts", DARKNET_LOC);
        o->w = (float *)xcalloc((size_t)batch * ne, sizeof(float));
#ifdef GPU
        o->w_gpu = cuda_make_array(o->w, (size_t)batch * ne);
#endif
    } else if (!strcmp(type, "[xv_ctopk]")) {
        o->kind = XV_K_CTOPK; o->nsrc = 1;
        o->src[0] = rel(option_find_int_quiet(options, "from", -1), index);
        o->groups = option_find_int(options, "groups", 1);
        o->k = option_find_int(options, "k", 4);
    } else if (!xv_op_parse_detr(options, type, o, index, net)) error("xv op: unknown section", DARKNET_LOC);
    int i;
    for (i = 0; i < o->nsrc; ++i) if (o->src[i] < 0 || o->src[i] >= index) error("xv op: sources must be earlier layers", DARKNET_LOC);
    xv_op_shape(&l, net);
    l.output = (float *)xcalloc((size_t)batch * l.outputs, sizeof(float));
    l.forward = forward_xv_op_layer;
#ifdef GPU
    l.forward_gpu = forward_xv_op_layer_gpu;
    l.output_gpu = cuda_make_array(l.output, (size_t)batch * l.outputs);
#endif
    fprintf(stderr, "%-16s L%d%s -> %4d x%4d x%4d\n", type, o->nsrc ? o->src[0] : -1, o->kind == XV_K_MATMUL ? " @ B" : "", l.out_w, l.out_h, l.out_c);
    return l;
}

void resize_xv_op_layer(layer *l, network *net)
{
    xv_op *o = (xv_op *)l->xv_ext;
    xv_op_shape(l, net);
    l->output = (float *)xrealloc(l->output, (size_t)l->batch * l->outputs * sizeof(float));
    int b;
    if (o->kind == XV_K_CONST)      /* the batch may have changed (set_batch_network): every image gets the constant */
        for (b = 1; b < l->batch; ++b) memcpy(l->output + (size_t)b * l->outputs, l->output, (size_t)l->outputs * sizeof(float));
    if (o->kind == XV_K_MOE) {
        const int E = o->nsrc - 1;
        o->w = (float *)xrealloc(o->w, (size_t)l->batch * E * sizeof(float));
#ifdef GPU
        cuda_free(o->w_gpu);
        o->w_gpu = cuda_make_array(o->w, (size_t)l->batch * E);
#endif
    }
#ifdef GPU
    cuda_free(l->output_gpu);
    l->output_gpu = cuda_make_array(l->output, (size_t)l->batch * l->outputs);
#endif
}

/* router weights of one image (moe): logits[E] -> w[E] */
void xv_moe_weights(const float *logits, int E, float clamp, int topk, float thr, float *w)
{
    float p[XV_OP_MAXSRC], m = -FLT_MAX, s = 0;
    int idx[XV_OP_MAXSRC], keep[XV_OP_MAXSRC] = { 0 }, i, j;
    for (i = 0; i < E; ++i) { p[i] = clamp > 0 ? fminf(fmaxf(logits[i], -clamp), clamp) : logits[i]; if (p[i] > m) m = p[i]; }
    for (i = 0; i < E; ++i) { p[i] = expf(p[i] - m); s += p[i]; }
    for (i = 0; i < E; ++i) { p[i] /= s; idx[i] = i; }
    for (i = 0; i < E; ++i) for (j = i + 1; j < E; ++j)   /* descending, ties: lower index first (torch.topk) */
        if (p[idx[j]] > p[idx[i]]) { const int t = idx[i]; idx[i] = idx[j]; idx[j] = t; }
    if (topk > E) topk = E;
    s = 0;
    for (i = 0; i < topk; ++i) s += p[idx[i]];
    for (i = 0; i < E; ++i) w[i] = 0;
    for (i = 0; i < topk; ++i) w[idx[i]] = p[idx[i]] / s;      /* top-k renormalised */
    if (thr > 0) {
        s = 0;
        for (i = 0; i < topk; ++i) { keep[i] = i == 0 || w[idx[i]] >= thr; if (keep[i]) s += w[idx[i]]; }
        for (i = 0; i < topk; ++i) w[idx[i]] = keep[i] ? w[idx[i]] / (s > 1.1920929e-07f ? s : 1.1920929e-07f) : 0;
    }
}

void forward_xv_op_layer(const layer l, network_state state)
{
    const xv_op *o = (const xv_op *)l.xv_ext;
    const layer *L = state.net.layers, *s0 = &L[o->nsrc ? o->src[0] : 0];
    int b;
    for (b = 0; b < l.batch; ++b) {
        if (xv_op_forward_detr_cpu(&l, state, b)) continue;
        float *out = l.output + (size_t)b * l.outputs;
        const float *x = s0->output + (size_t)b * s0->outputs;
        const int C = s0->out_c, S = s0->out_w * s0->out_h;
        int c, i, j;
        switch (o->kind) {
        case XV_K_MATMUL: {
            const layer *B = &L[o->src[1]];
            const float *bm = B->output + (size_t)b * B->outputs;
            const int lda = o->ta ? o->M : o->K, ldb = o->tb ? o->K : o->N;
            memset(out, 0, (size_t)l.outputs * sizeof(float));
            gemm(o->ta, o->tb, o->M, o->N, o->K, o->alpha, (float *)x, lda, (float *)bm, ldb, 0, out, o->N);
            break;
        }
        case XV_K_SOFTMAX:
            if (o->axis) {
                for (c = 0; c < C; ++c) {
                    const float *r = x + (size_t)c * S; float *w = out + (size_t)c * S, m = -FLT_MAX, s = 0;
                    for (i = 0; i < S; ++i) { const float v = o->clamp > 0 ? fminf(fmaxf(r[i], -o->clamp), o->clamp) : r[i]; w[i] = v; if (v > m) m = v; }
                    for (i = 0; i < S; ++i) { w[i] = expf(w[i] - m); s += w[i]; }
                    for (i = 0; i < S; ++i) w[i] /= s;
                }
            } else {
                const int G = o->groups > 0 ? o->groups : 1, cg = C / G;
                int g;
                for (i = 0; i < S; ++i) for (g = 0; g < G; ++g) {
                    float m = -FLT_MAX, s = 0;
                    for (c = g * cg; c < (g + 1) * cg; ++c) { float v = x[(size_t)c * S + i]; if (o->clamp > 0) v = fminf(fmaxf(v, -o->clamp), o->clamp); out[(size_t)c * S + i] = v; if (v > m) m = v; }
                    for (c = g * cg; c < (g + 1) * cg; ++c) { float *v = &out[(size_t)c * S + i]; *v = expf(*v - m); s += *v; }
                    for (c = g * cg; c < (g + 1) * cg; ++c) out[(size_t)c * S + i] /= s;
                }
            }
            break;
        case XV_K_CTOPK: {
            const int G = o->groups, cg = C / G, K = o->k;
            int g, t;
            float v[64];
            for (i = 0; i < S; ++i) for (g = 0; g < G; ++g) {
                int nv = 0;
                for (c = 0; c < cg; ++c) {          /* insertion into a descending list of the K largest */
                    const float z = x[(size_t)(g * cg + c) * S + i];
                    if (nv < K) v[nv++] = z; else if (z <= v[K - 1]) continue; else v[K - 1] = z;
                    for (t = nv - 1; t > 0 && v[t] > v[t - 1]; --t) { const float q = v[t]; v[t] = v[t - 1]; v[t - 1] = q; }
                }
                for (t = 0; t < K; ++t) out[(size_t)(g * K + t) * S + i] = v[t];
            }
            break;
        }
        case XV_K_REDUCE:
            for (c = 0; c < C; ++c) {
                const float *r = x + (size_t)c * S;
                double acc = o->op ? -FLT_MAX : 0;
                for (i = 0; i < S; ++i) acc = o->op ? (r[i] > acc ? r[i] : acc) : acc + r[i];
                out[c] = (float)(o->op ? acc : acc / S);
            }
            break;
        case XV_K_NORM:
            if (o->norm == 2) {
                const int G = o->groups, cg = C / G;
                int g;
                for (g = 0; g < G; ++g) {
                    const size_t n = (size_t)cg * S, off = (size_t)g * n;
                    double m = 0, v = 0;
                    for (i = 0; i < (int)n; ++i) m += x[off + i];
                    m /= n;
                    for (i = 0; i < (int)n; ++i) { const double d = x[off + i] - m; v += d * d; }
                    const float is = 1.f / sqrtf((float)(v / n) + o->eps);
                    for (i = 0; i < (int)n; ++i) out[off + i] = (float)(x[off + i] - m) * is;
                }
            } else {
                for (i = 0; i < S; ++i) {
                    double m = 0, v = 0;
                    if (o->norm == 0) { for (c = 0; c < C; ++c) m += x[(size_t)c * S + i]; m /= C; }
                    for (c = 0; c < C; ++c) { const double d = x[(size_t)c * S + i] - m; v += d * d; }
                    const float is = 1.f / sqrtf((float)(v / C) + o->eps);
                    for (c = 0; c < C; ++c) out[(size_t)c * S + i] = (float)(x[(size_t)c * S + i] - m) * is;
                }
            }
            break;
        case XV_K_MOE: {
            const int E = o->nsrc - 1;
            float lg[XV_OP_MAXSRC];
            for (c = 0; c < E; ++c) { double a = 0; for (i = 0; i < S; ++i) a += x[(size_t)c * S + i]; lg[c] = (float)(a / S); }
            float *w = o->w + (size_t)b * E;
            xv_moe_weights(lg, E, o->clamp, o->topk, o->threshold, w);
            memset(out, 0, (size_t)l.outputs * sizeof(float));
            for (j = 0; j < E; ++j) if (w[j] != 0) {
                const layer *e = &L[o->src[1 + j]];
                const float *y = e->output + (size_t)b * e->outputs;
                for (i = 0; i < l.outputs; ++i) out[i] += w[j] * y[i];
            }
            break;
        }
        }
    }
}
