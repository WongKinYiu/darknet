/* small C API of libdarknet for the conversion check tools (the tools_xver Python scripts, via ctypes):
   load a network, run one forward pass on a given NCHW float input, read any layer's output. */
#include "darknet.h"
#include "network.h"
#include "parser.h"
#include "dark_cuda.h"
#include "utils.h"
#include "xv_trt.h"
#include "xv_ops_layer.h"

network *xv_load(const char *cfg, const char *weights, int batch, int gpu)
{
#ifdef GPU
    if (gpu >= 0) cuda_set_device(gpu);
    else gpu_index = -1;
#else
    (void)gpu;
#endif
    network *net = load_network_custom((char *)cfg, weights && *weights ? (char *)weights : 0, 1, batch);
    fuse_conv_batchnorm(*net);
    return net;
}

int xv_num_layers(network *net) { return net->n; }

/* w, h, c of layer i's output and its type name; returns outputs per image */
int xv_layer_info(network *net, int i, int *w, int *h, int *c, char *type, int type_cap)
{
    if (i < 0 || i >= net->n) return -1;
    layer *l = &net->layers[i];
    *w = l->out_w; *h = l->out_h; *c = l->out_c;
    if (type && type_cap > 0) { strncpy(type, get_layer_string(l->type), type_cap - 1); type[type_cap - 1] = 0; }
    return l->outputs;
}

/* input: batch x 3 x H x W; a different H / W resizes the network first */
int xv_forward(network *net, float *input, int w, int h)
{
    if (w != net->w || h != net->h) resize_network(net, w, h);
    network_predict(*net, input);
    return 0;
}

/* copies batch x outputs floats of layer i (pulled from the GPU) into dst (capacity cap); returns the count */
int xv_layer_output(network *net, int i, float *dst, int cap)
{
    if (i < 0 || i >= net->n) return -1;
    layer *l = &net->layers[i];
    const int n = l->outputs * l->batch;
    if (n > cap) return -n;
#ifdef GPU
    if (gpu_index >= 0 && l->output_gpu) { cuda_pull_array(l->output_gpu, dst, n); return n; }
#endif
    memcpy(dst, l->output, (size_t)n * sizeof(float));
    return n;
}

void xv_free(network *net) { free_network(*net); free(net); }
/* attach a TensorRT engine (darknet trt build): xv_forward then runs the engine + the detection layers; returns 0, or
   -1 when libdarknet was built without TensorRT */
int xv_attach_trt(network *net, const char *engine)
{
#ifdef XV_TRT
    return xv_trt_load(net, engine) ? 0 : -1;
#else
    (void)net; (void)engine;
    return -1;
#endif
}
/* the darknet layer indices whose outputs feed the detection layers (= the engine outputs); returns their count */
int xv_det_sources(network *net, int *idx, int cap)
{
    int n = 0, i;
    for (i = 0; i < net->n; ++i) {
        const layer *l = &net->layers[i];
        if ((l->type == YOLO || l->type == YOLO_AF) && n < cap) idx[n++] = i - 1;
        else if (l->type == XV_OP && xv_op_is_detr(l)) {
            const int *src = ((const xv_op *)l->xv_ext)->src;
            if (n + 1 < cap) { idx[n++] = src[0]; idx[n++] = src[1]; }
        }
    }
    return n;
}
