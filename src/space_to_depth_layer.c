#include "space_to_depth_layer.h"
#include "dark_cuda.h"
#include "blas.h"
#include "utils.h"
#include <stdio.h>
#include <string.h>

/* forward: out[b][g*c+k][y][x] = in[b][k][2y+dy][2x+dx]; backward (backward=1): in_delta += out_delta (same map) */
void space_to_depth_cpu(const float *in, float *out, int w, int h, int c, int batch, int backward)
{
    static const int DY[4] = { 0, 1, 0, 1 }, DX[4] = { 0, 0, 1, 1 };
    const int ow = w / 2, oh = h / 2;
    int b;
    #pragma omp parallel for
    for (b = 0; b < batch; ++b) {
        int g, k, y, x;
        for (g = 0; g < 4; ++g) for (k = 0; k < c; ++k) for (y = 0; y < oh; ++y) for (x = 0; x < ow; ++x) {
            const size_t o = (((size_t)b * 4 * c + g * c + k) * oh + y) * ow + x;
            const size_t i = (((size_t)b * c + k) * h + 2 * y + DY[g]) * w + 2 * x + DX[g];
            if (backward) out[i] += in[o];     /* here: in = output delta, out = input delta */
            else out[o] = in[i];
        }
    }
}

/* reverse=1 - depth to space, the exact inverse map (out[b][k][2y+dy][2x+dx] = in[b][g*c'+k][y][x], c' = c / 4):
   with a 1x1 conv in front it is a ConvTranspose2d(k=2, s=2) (YOLOv6 Transpose). Inference only. */
layer make_space_to_depth_layer(int batch, int w, int h, int c, int reverse)
{
    layer l = { (LAYER_TYPE)0 };
    l.type = SPACE_TO_DEPTH;
    l.batch = batch;
    l.stride = 2;
    l.reverse = reverse;
    l.w = w; l.h = h; l.c = c;
    if (reverse) {
        if (c % 4) error("space_to_depth reverse=1: input channels must be a multiple of 4", DARKNET_LOC);
        l.out_w = 2 * w; l.out_h = 2 * h; l.out_c = c / 4;
    } else {
        if (w % 2 || h % 2) error("space_to_depth: input width and height must be even", DARKNET_LOC);
        l.out_w = w / 2; l.out_h = h / 2; l.out_c = 4 * c;
    }
    l.inputs = w * h * c;
    l.outputs = l.out_w * l.out_h * l.out_c;
    l.output = (float*)xcalloc((size_t)l.outputs * batch, sizeof(float));
    l.delta = (float*)xcalloc((size_t)l.outputs * batch, sizeof(float));
    l.forward = forward_space_to_depth_layer;
    l.backward = backward_space_to_depth_layer;
#ifdef GPU
    l.forward_gpu = forward_space_to_depth_layer_gpu;
    l.backward_gpu = backward_space_to_depth_layer_gpu;
    l.output_gpu = cuda_make_array(l.output, (size_t)l.outputs * batch);
    l.delta_gpu = cuda_make_array(l.delta, (size_t)l.outputs * batch);
#endif
    fprintf(stderr, "%s %4d x%4d x%4d -> %4d x%4d x%4d\n", reverse ? "depth_to_space 2 " : "space_to_depth 2 ", w, h, c, l.out_w, l.out_h, l.out_c);
    return l;
}

void resize_space_to_depth_layer(layer *l, int w, int h)
{
    l->w = w; l->h = h;
    if (l->reverse) { l->out_w = 2 * w; l->out_h = 2 * h; }
    else { l->out_w = w / 2; l->out_h = h / 2; }
    l->inputs = w * h * l->c;
    l->outputs = l->out_w * l->out_h * l->out_c;
    l->output = (float*)xrealloc(l->output, (size_t)l->outputs * l->batch * sizeof(float));
    l->delta = (float*)xrealloc(l->delta, (size_t)l->outputs * l->batch * sizeof(float));
#ifdef GPU
    cuda_free(l->output_gpu);
    cuda_free(l->delta_gpu);
    l->output_gpu = cuda_make_array(NULL, (size_t)l->outputs * l->batch);   /* contents are recomputed - no host push */
    l->delta_gpu = cuda_make_array(NULL, (size_t)l->outputs * l->batch);   /* contents are recomputed - no host push */
#endif
}

void forward_space_to_depth_layer(const layer l, network_state state)
{
    if (l.reverse) {   /* depth to space: the backward map (+=) into a cleared output */
        memset(l.output, 0, (size_t)l.outputs * l.batch * sizeof(float));
        space_to_depth_cpu(state.input, l.output, l.out_w, l.out_h, l.out_c, l.batch, 1);
        return;
    }
    space_to_depth_cpu(state.input, l.output, l.w, l.h, l.c, l.batch, 0);
}

void backward_space_to_depth_layer(const layer l, network_state state)
{
    if (state.delta) space_to_depth_cpu(l.delta, state.delta, l.w, l.h, l.c, l.batch, 1);
}

#ifdef GPU
void forward_space_to_depth_layer_gpu(layer l, network_state state)
{
    if (l.reverse) {
        fill_ongpu(l.outputs * l.batch, 0, l.output_gpu, 1);
        space_to_depth_gpu(state.input, l.output_gpu, l.out_w, l.out_h, l.out_c, l.batch, 1);
        return;
    }
    space_to_depth_gpu(state.input, l.output_gpu, l.w, l.h, l.c, l.batch, 0);
}

void backward_space_to_depth_layer_gpu(layer l, network_state state)
{
    if (state.delta) space_to_depth_gpu(l.delta_gpu, state.delta, l.w, l.h, l.c, l.batch, 1);
}
#endif
