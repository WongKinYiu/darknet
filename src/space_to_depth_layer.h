#ifndef SPACE_TO_DEPTH_LAYER_H
#define SPACE_TO_DEPTH_LAYER_H
/* [space_to_depth] - YOLOv7 / YOLOR "ReOrg" (stride 2):
   out channel g*C + c, g = 0..3 takes input pixel (2y+dy, 2x+dx) with (dy,dx) = (0,0),(1,0),(0,1),(1,1)
   (torch.cat([x[..., ::2, ::2], x[..., 1::2, ::2], x[..., ::2, 1::2], x[..., 1::2, 1::2]], 1)). */
#include "layer.h"
#include "network.h"

#ifdef __cplusplus
extern "C" {
#endif
layer make_space_to_depth_layer(int batch, int w, int h, int c, int reverse);
void resize_space_to_depth_layer(layer *l, int w, int h);
void forward_space_to_depth_layer(const layer l, network_state state);
void backward_space_to_depth_layer(const layer l, network_state state);
void space_to_depth_cpu(const float *in, float *out, int w, int h, int c, int batch, int backward);
#ifdef GPU
void forward_space_to_depth_layer_gpu(layer l, network_state state);
void backward_space_to_depth_layer_gpu(layer l, network_state state);
void space_to_depth_gpu(const float *in, float *out, int w, int h, int c, int batch, int backward);
#endif
#ifdef __cplusplus
}
#endif
#endif
