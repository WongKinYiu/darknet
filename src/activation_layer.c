#include "activation_layer.h"
#include "utils.h"
#include "dark_cuda.h"
#include "blas.h"
#include "gemm.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* SWISH / MISH / HARD_MISH keep their per-element input (activation_input) for the backward pass, as the
   conv / shortcut layers do (the generic gradient from the output alone is wrong for them); resize support. */
static int act_needs_input(ACTIVATION a) { return a == SWISH || a == MISH || a == HARD_MISH; }

layer make_activation_layer(int batch, int inputs, ACTIVATION activation)
{
    layer l = { (LAYER_TYPE)0 };
    l.type = ACTIVE;

    l.inputs = inputs;
    l.outputs = inputs;
    l.batch=batch;

    l.output = (float*)xcalloc(batch * inputs, sizeof(float));
    l.delta = (float*)xcalloc(batch * inputs, sizeof(float));
    if (act_needs_input(activation)) l.activation_input = (float*)xcalloc(batch * inputs, sizeof(float));

    l.forward = forward_activation_layer;
    l.backward = backward_activation_layer;
#ifdef GPU
    l.forward_gpu = forward_activation_layer_gpu;
    l.backward_gpu = backward_activation_layer_gpu;

    l.output_gpu = cuda_make_array(l.output, inputs*batch);
    l.delta_gpu = cuda_make_array(l.delta, inputs*batch);
    if (act_needs_input(activation)) l.activation_input_gpu = cuda_make_array(NULL, inputs*batch);
#endif
    l.activation = activation;
    fprintf(stderr, "Activation Layer: %d inputs\n", inputs);
    return l;
}

void resize_activation_layer(layer *l, int w, int h)
{
    l->w = l->out_w = w;
    l->h = l->out_h = h;
    l->inputs = l->outputs = w * h * l->c;
    const size_t n = (size_t)l->batch * l->outputs;
    l->output = (float*)xrealloc(l->output, n * sizeof(float));
    l->delta = (float*)xrealloc(l->delta, n * sizeof(float));
    if (act_needs_input(l->activation)) l->activation_input = (float*)xrealloc(l->activation_input, n * sizeof(float));
#ifdef GPU
    cuda_free(l->output_gpu);
    cuda_free(l->delta_gpu);
    l->output_gpu = cuda_make_array(NULL, n);
    l->delta_gpu = cuda_make_array(NULL, n);
    if (act_needs_input(l->activation)) {
        cuda_free(l->activation_input_gpu);
        l->activation_input_gpu = cuda_make_array(NULL, n);
    }
#endif
}

void forward_activation_layer(layer l, network_state state)
{
    const int n = l.outputs*l.batch;
    copy_cpu(n, state.input, 1, l.output, 1);
    if (l.activation == SWISH) activate_array_swish(l.output, n, l.activation_input, l.output);
    else if (l.activation == MISH) activate_array_mish(l.output, n, l.activation_input, l.output);
    else if (l.activation == HARD_MISH) activate_array_hard_mish(l.output, n, l.activation_input, l.output);
    else activate_array(l.output, n, l.activation);
}

void backward_activation_layer(layer l, network_state state)
{
    const int n = l.outputs*l.batch;
    if (l.activation == SWISH) gradient_array_swish(l.output, n, l.activation_input, l.delta);
    else if (l.activation == MISH) gradient_array_mish(n, l.activation_input, l.delta);
    else if (l.activation == HARD_MISH) gradient_array_hard_mish(n, l.activation_input, l.delta);
    else gradient_array(l.output, n, l.activation, l.delta);
    axpy_cpu(n, 1, l.delta, 1, state.delta, 1);    /* accumulate into the previous layer's delta (as shortcut / route) */
}

#ifdef GPU

void forward_activation_layer_gpu(layer l, network_state state)
{
    const int n = l.outputs*l.batch;
    copy_ongpu(n, state.input, 1, l.output_gpu, 1);
    if (l.activation == SWISH) activate_array_swish_ongpu(l.output_gpu, n, l.activation_input_gpu, l.output_gpu);
    else if (l.activation == MISH) activate_array_mish_ongpu(l.output_gpu, n, l.activation_input_gpu, l.output_gpu);
    else if (l.activation == HARD_MISH) activate_array_hard_mish_ongpu(l.output_gpu, n, l.activation_input_gpu, l.output_gpu);
    else activate_array_ongpu(l.output_gpu, n, l.activation);
}

void backward_activation_layer_gpu(layer l, network_state state)
{
    const int n = l.outputs*l.batch;
    if (l.activation == SWISH) gradient_array_swish_ongpu(l.output_gpu, n, l.activation_input_gpu, l.delta_gpu);
    else if (l.activation == MISH) gradient_array_mish_ongpu(n, l.activation_input_gpu, l.delta_gpu);
    else if (l.activation == HARD_MISH) gradient_array_hard_mish_ongpu(n, l.activation_input_gpu, l.delta_gpu);
    else gradient_array_ongpu(l.output_gpu, n, l.activation, l.delta_gpu);
    axpy_ongpu(n, 1, l.delta_gpu, 1, state.delta, 1);   /* accumulate (see the CPU version) */
}
#endif
