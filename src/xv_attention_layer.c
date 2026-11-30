/* [attention] layer (src/xv_attention_layer.h): parsing, CPU reference forward. */
#include <math.h>
#include <float.h>
#include <string.h>
#include <stdlib.h>
#include "xv_attention_layer.h"
#include "option_list.h"
#include "utils.h"
#include "dark_cuda.h"

const char *xv_attn_backend_name(int b)
{
    switch (b) {
    case XV_ATTN_CPU: return "cpu";
    case XV_ATTN_GENERIC: return "generic";
    case XV_ATTN_FA2: return "fa2";
    case XV_ATTN_CUDNN: return "cudnn";
    }
    return "?";
}

static int parse_backend(const char *s)
{
    if (!s || !*s || !strcmp(s, "auto")) return -1;
    if (!strcmp(s, "generic")) return XV_ATTN_GENERIC;
    if (!strcmp(s, "fa2")) return XV_ATTN_FA2;
    if (!strcmp(s, "cudnn")) return XV_ATTN_CUDNN;
    error("[attention] backend: auto, generic, fa2 or cudnn", DARKNET_LOC);
    return -1;
}

layer parse_xv_attention(list *options, int batch, int index, network *net)
{
    layer l = { (LAYER_TYPE)0 };
    l.type = XV_ATTENTION;
    xv_attn *a = (xv_attn *)xcalloc(1, sizeof(xv_attn));
    a->heads = option_find_int(options, "heads", 1);
    a->head_dim = option_find_int(options, "head_dim", 64);
    a->v_dim = option_find_int_quiet(options, "v_dim", a->head_dim);
    a->area = option_find_int_quiet(options, "area", 1);
    a->scale = option_find_float_quiet(options, "scale", 0);
    if (a->scale == 0) a->scale = 1.f / sqrtf((float)a->head_dim);
    char *names[3] = { "q", "k", "v" };
    char key[32];
    int i, w = -1, h = -1;
    for (i = 0; i < 3; ++i) {
        int s = option_find_int_quiet(options, names[i], -1);
        if (s < 0) s = index + s;
        if (s < 0 || s >= index) error("[attention] q / k / v: an earlier layer", DARKNET_LOC);
        a->src[i] = s;
        snprintf(key, sizeof(key), "%s_offset", names[i]); a->off[i] = option_find_int_quiet(options, key, 0);
        snprintf(key, sizeof(key), "%s_stride", names[i]); a->hs[i] = option_find_int_quiet(options, key, i == 2 ? a->v_dim : a->head_dim);
        const layer *src = &net->layers[s];
        const int dim = i == 2 ? a->v_dim : a->head_dim;
        if (a->off[i] + (a->heads - 1) * a->hs[i] + dim > src->out_c) {
            fprintf(stderr, "[attention] %s: offset %d + (%d heads - 1) x stride %d + %d > %d channels of layer %d\n",
                    names[i], a->off[i], a->heads, a->hs[i], dim, src->out_c, s);
            error("[attention]: channel range", DARKNET_LOC);
        }
        if (i == 0) { w = src->out_w; h = src->out_h; }
        else if (src->out_w != w || src->out_h != h) error("[attention]: q, k, v sources differ in spatial size", DARKNET_LOC);
    }
    if ((w * h) % a->area) error("[attention]: tokens not divisible by area", DARKNET_LOC);
    a->force = parse_backend(option_find_str_quiet(options, "backend", "auto"));
    const char *env = getenv("DARKNET_ATTN_BACKEND");
    if (env) a->force = parse_backend(env);
    a->backend = -1;
    l.xv_ext = a;
    l.batch = batch;
    l.w = l.out_w = w; l.h = l.out_h = h;
    l.c = net->layers[a->src[0]].out_c;
    l.out_c = a->heads * a->v_dim;
    l.outputs = l.out_c * w * h;
    l.inputs = l.outputs;
    l.output = (float *)xcalloc((size_t)l.batch * l.outputs, sizeof(float));
    l.forward = forward_xv_attention_layer;
#ifdef GPU
    l.forward_gpu = forward_xv_attention_layer_gpu;
    l.output_gpu = cuda_make_array(l.output, (size_t)l.batch * l.outputs);
#endif
    fprintf(stderr, "attention        %2d heads x (%d qk, %d v)%s  q L%d+%d k L%d+%d v L%d+%d  -> %4d x%4d x%4d\n",
            a->heads, a->head_dim, a->v_dim, a->area > 1 ? " area" : "", a->src[0], a->off[0], a->src[1], a->off[1],
            a->src[2], a->off[2], w, h, l.out_c);
    return l;
}

void resize_xv_attention_layer(layer *l, network *net)
{
    xv_attn *a = (xv_attn *)l->xv_ext;
    const layer *s = &net->layers[a->src[0]];
    l->w = l->out_w = s->out_w; l->h = l->out_h = s->out_h;
    l->outputs = l->inputs = l->out_c * l->w * l->h;
    l->output = (float *)xrealloc(l->output, (size_t)l->batch * l->outputs * sizeof(float));
#ifdef GPU
    cuda_free(l->output_gpu);
    l->output_gpu = cuda_make_array(l->output, (size_t)l->batch * l->outputs);
#endif
}

/* reference: one image. q / k / v point at the image's source layers; src_c = their channel counts */
void xv_attention_cpu(const float *q, const float *k, const float *v, float *out, int n_tok, int src_c[3], const xv_attn *a)
{
    (void)src_c;
    const int na = n_tok / a->area, D = a->head_dim, Dv = a->v_dim;
    int ar, h;
    #pragma omp parallel for collapse(2)
    for (ar = 0; ar < a->area; ++ar) for (h = 0; h < a->heads; ++h) {
        const float *qh = q + (size_t)(a->off[0] + h * a->hs[0]) * n_tok;
        const float *kh = k + (size_t)(a->off[1] + h * a->hs[1]) * n_tok;
        const float *vh = v + (size_t)(a->off[2] + h * a->hs[2]) * n_tok;
        float *oh = out + (size_t)h * Dv * n_tok;
        float *s = (float *)xcalloc(na, sizeof(float));
        int i, j, d;
        for (i = ar * na; i < (ar + 1) * na; ++i) {
            float m = -FLT_MAX;
            for (j = 0; j < na; ++j) {
                const int tj = ar * na + j;
                double acc = 0;
                for (d = 0; d < D; ++d) acc += (double)qh[(size_t)d * n_tok + i] * kh[(size_t)d * n_tok + tj];
                s[j] = (float)acc * a->scale;
                if (s[j] > m) m = s[j];
            }
            double sum = 0;
            for (j = 0; j < na; ++j) { s[j] = expf(s[j] - m); sum += s[j]; }
            for (d = 0; d < Dv; ++d) {
                double acc = 0;
                for (j = 0; j < na; ++j) acc += (double)s[j] * vh[(size_t)d * n_tok + ar * na + j];
                oh[(size_t)d * n_tok + i] = (float)(acc / sum);
            }
        }
        free(s);
    }
}

void forward_xv_attention_layer(const layer l, network_state state)
{
    const xv_attn *a = (const xv_attn *)l.xv_ext;
    const layer *L = state.net.layers;
    int b, src_c[3] = { L[a->src[0]].out_c, L[a->src[1]].out_c, L[a->src[2]].out_c };
    const int n_tok = l.w * l.h;
    for (b = 0; b < l.batch; ++b)
        xv_attention_cpu(L[a->src[0]].output + (size_t)b * L[a->src[0]].outputs, L[a->src[1]].output + (size_t)b * L[a->src[1]].outputs,
                         L[a->src[2]].output + (size_t)b * L[a->src[2]].outputs, l.output + (size_t)b * l.outputs, n_tok, src_c, a);
}
