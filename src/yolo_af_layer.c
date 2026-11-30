/* [yolo_af] layer, see yolo_af_layer.h */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "yolo_af_layer.h"
#include "blas.h"
#include "dark_cuda.h"
#include "utils.h"

void correct_yolo_boxes(detection *dets, int n, int w, int h, int netw, int neth, int relative, int letter);

static void af_alloc(layer *l)
{
    const size_t n = (size_t)l->batch * l->outputs;
#ifdef GPU
    if (gpu_index >= 0) {   /* pinned host buffers (async pulls / pushes of the whole level) */
        if (cudaSuccess == cudaHostAlloc((void **)&l->output, n * sizeof(float), cudaHostRegisterMapped)) l->output_pinned = 1;
        else { cudaGetLastError(); l->output = (float *)xcalloc(n, sizeof(float)); }
        if (cudaSuccess == cudaHostAlloc((void **)&l->delta, n * sizeof(float), cudaHostRegisterMapped)) l->delta_pinned = 1;
        else { cudaGetLastError(); l->delta = (float *)xcalloc(n, sizeof(float)); }
        memset(l->output, 0, n * sizeof(float)); memset(l->delta, 0, n * sizeof(float));
        l->pinned_n = n;
        l->output_gpu = cuda_make_array(NULL, n);
        l->delta_gpu = cuda_make_array(NULL, n);
        return;
    }
#endif
    l->output = (float *)xcalloc(n, sizeof(float));
    l->delta = (float *)xcalloc(n, sizeof(float));
}

layer make_yolo_af_layer(int batch, int w, int h, int classes, int reg_max, int max_boxes)
{
    layer l = { (LAYER_TYPE)0 };
    l.type = YOLO_AF;
    l.batch = batch;
    l.w = l.out_w = w; l.h = l.out_h = h;
    l.classes = classes;
    l.reg_max = reg_max;
    l.c = l.out_c = 4 * reg_max + classes;
    l.n = 1;
    l.outputs = l.inputs = w * h * l.c;
    l.max_boxes = max_boxes;
    l.truth_size = 4 + 2;
    l.truths = l.max_boxes * l.truth_size;
    l.cost = (float *)xcalloc(1, sizeof(float));
    l.forward = forward_yolo_af_layer;
    l.backward = backward_yolo_af_layer;
#ifdef GPU
    l.forward_gpu = forward_yolo_af_layer_gpu;
    l.backward_gpu = backward_yolo_af_layer_gpu;
#endif
    af_alloc(&l);
    fprintf(stderr, "yolo_af (anchor-free, DFL %d bins, %d classes)\n", reg_max, classes);
    return l;
}

void resize_yolo_af_layer(layer *l, int w, int h)
{
    l->w = l->out_w = w; l->h = l->out_h = h;
    l->outputs = l->inputs = w * h * l->c;
    const size_t n = (size_t)l->batch * l->outputs;
#ifdef GPU
    if (l->output_gpu) {
        if (n > l->pinned_n) {   /* grow only: pinned allocations of a few hundred MB are slow */
            if (l->output_pinned) { CHECK_CUDA(cudaFreeHost(l->output)); } else { free(l->output); }
            if (l->delta_pinned) { CHECK_CUDA(cudaFreeHost(l->delta)); } else { free(l->delta); }
            cuda_free(l->output_gpu); cuda_free(l->delta_gpu);
            l->output_pinned = l->delta_pinned = 0;
            af_alloc(l);
        }
        return;
    }
#endif
    l->output = (float *)xrealloc(l->output, n * sizeof(float));
    l->delta = (float *)xrealloc(l->delta, n * sizeof(float));
}

/* DFL expectation of the 4 sides of cell i (grid units) and the box in network-input pixels (xyxy) */
void yolo_af_decode(const float *out, int hw, int i, int reg_max, float stride, int lw, float *xyxy, float *dist_grid)
{
    float d[4];
    int s, k;
    for (s = 0; s < 4; ++s) {
        const float *z = out + (size_t)(s * reg_max) * hw + i;
        if (reg_max == 1) { d[s] = z[0]; continue; }   /* no DFL (YOLO26, YOLOv6-N/S): the distance itself */
        float m = z[0], sum = 0, ev = 0;
        for (k = 1; k < reg_max; ++k) if (z[(size_t)k * hw] > m) m = z[(size_t)k * hw];
        for (k = 0; k < reg_max; ++k) { const float e = expf(z[(size_t)k * hw] - m); sum += e; ev += e * k; }
        d[s] = ev / sum;
    }
    const float ax = (i % lw) + 0.5f, ay = (i / lw) + 0.5f;
    if (dist_grid) memcpy(dist_grid, d, sizeof(d));
    xyxy[0] = (ax - d[0]) * stride; xyxy[1] = (ay - d[1]) * stride;
    xyxy[2] = (ax + d[2]) * stride; xyxy[3] = (ay + d[3]) * stride;
}

static inline float af_sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

int is_last_yolo_af_layer(const network *net, int index)
{
    int i;
    for (i = index + 1; i < net->n; ++i) if (net->layers[i].type == YOLO_AF && net->layers[i].tal) return 0;
    return 1;
}

void forward_yolo_af_layer(const layer l, network_state state)
{
    memcpy(l.output, state.input, (size_t)l.batch * l.outputs * sizeof(float));
    if (!state.train || !l.tal) return;
    memset(l.delta, 0, (size_t)l.batch * l.outputs * sizeof(float));
    if (is_last_yolo_af_layer(&state.net, state.index)) forward_yolo_tal_network(state.net, state.index, state.truth, 0);
}

void backward_yolo_af_layer(const layer l, network_state state)
{
    axpy_cpu(l.batch * l.inputs, state.net.loss_scale, l.delta, 1, state.delta, 1);
}

int yolo_af_num_detections_batch(layer l, float thresh, int batch)
{
    if (l.yolo_aux) return 0;
    const int hw = l.w * l.h, cls0 = 4 * l.reg_max;
    const float *o = l.output + (size_t)batch * l.outputs;
    const float lt = logf(thresh / (1 - thresh));   /* sigmoid(z) > thresh  <=>  z > logit(thresh) */
    int i, j, count = 0;
    for (i = 0; i < hw; ++i)
        for (j = 0; j < l.classes; ++j) if (o[(size_t)(cls0 + j) * hw + i] > lt) { ++count; break; }
    return count;
}

int get_yolo_af_detections_batch(layer l, int w, int h, int netw, int neth, float thresh, int *map, int relative, detection *dets,
                                 int letter, int batch)
{
    if (l.yolo_aux) return 0;
    const int hw = l.w * l.h, cls0 = 4 * l.reg_max;
    const float *o = l.output + (size_t)batch * l.outputs;
    const float stride = (float)netw / l.w;
    int i, j, count = 0;
    (void)map;
    /* the same test as yolo_af_num_detections_batch (logit > logit(thresh)): with sigmoid(z) > thresh the two
       can disagree at the threshold (float / fast-math expf) and more boxes than counted overrun the dets array */
    const float lt = logf(thresh / (1 - thresh));
    for (i = 0; i < hw; ++i) {
        float best = 0;
        int any = 0;
        for (j = 0; j < l.classes; ++j) {
            const float z = o[(size_t)(cls0 + j) * hw + i];
            if (z > lt) { any = 1; const float p = af_sigmoid(z); if (p > best) best = p; }
        }
        if (!any) continue;
        float b[4];
        yolo_af_decode(o, hw, i, l.reg_max, stride, l.w, b, NULL);
        dets[count].bbox.x = (b[0] + b[2]) * 0.5f / netw;   /* relative to the network input, as get_yolo_box */
        dets[count].bbox.y = (b[1] + b[3]) * 0.5f / neth;
        dets[count].bbox.w = (b[2] - b[0]) / netw;
        dets[count].bbox.h = (b[3] - b[1]) / neth;
        dets[count].objectness = best;
        dets[count].classes = l.classes;
        for (j = 0; j < l.classes; ++j) {
            const float z = o[(size_t)(cls0 + j) * hw + i];
            dets[count].prob[j] = (z > lt) ? af_sigmoid(z) : 0;
        }
        ++count;
    }
    correct_yolo_boxes(dets, count, w, h, netw, neth, relative, letter);
    return count;
}

#ifdef GPU
void forward_yolo_af_layer_gpu(const layer l, network_state state)
{
    const size_t n = (size_t)l.batch * l.outputs;
    simple_copy_ongpu((int)n, state.input, l.output_gpu);
    if (!state.train || !l.tal) {
        cuda_pull_array_async(l.output_gpu, l.output, n);
        CHECK_CUDA(cudaPeekAtLastError());
        return;
    }
    if (!is_last_yolo_af_layer(&state.net, state.index)) return;
    /* the loss of all [yolo_af] layers on the CPU: pull every level, compute deltas, push them back */
    int i;
    for (i = 0; i <= state.index; ++i) {
        layer *li = &state.net.layers[i];
        if (li->type != YOLO_AF || !li->tal) continue;
        cuda_pull_array_async(li->output_gpu, li->output, (size_t)li->batch * li->outputs);
    }
    float *truth_cpu = (float *)xcalloc((size_t)l.batch * l.truths, sizeof(float));
    cuda_pull_array(state.truth, truth_cpu, l.batch * l.truths);   /* synchronises the stream */
    for (i = 0; i <= state.index; ++i) {
        layer *li = &state.net.layers[i];
        if (li->type == YOLO_AF && li->tal) memset(li->delta, 0, (size_t)li->batch * li->outputs * sizeof(float));
    }
    forward_yolo_tal_network(state.net, state.index, truth_cpu, 1);
    free(truth_cpu);
    for (i = 0; i <= state.index; ++i) {
        layer *li = &state.net.layers[i];
        if (li->type != YOLO_AF || !li->tal) continue;
        cuda_push_array(li->delta_gpu, li->delta, (size_t)li->batch * li->outputs);
    }
}

void backward_yolo_af_layer_gpu(const layer l, network_state state)
{
    axpy_ongpu(l.batch * l.inputs, state.net.loss_scale, l.delta_gpu, 1, state.delta, 1);
}
#endif
