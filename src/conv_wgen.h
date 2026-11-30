/* re-parameterised convolution kernels for [convolutional] layers (see conv_wgen.c) */
#ifndef CONV_WGEN_H
#define CONV_WGEN_H
#include <stdio.h>
#include "darknet.h"

#define DN_WGEN_OREPA 1     /* YOLOv7 OREPA_3x3_RepConv (Hu et al., CVPR 2022): online re-parameterisation */
#define DN_WGEN_REFCONV 2   /* RefConv (Cai et al., ICLR 2024): W = Wb + Wb (*) Wr, Wb frozen */

#ifdef __cplusplus
extern "C" {
#endif
int conv_wgen_type(const char *s);              /* "orepa" / "refconv" -> type, "" / "0" -> 0 */
void conv_wgen_setup(layer *l, int type);       /* allocate the tensors (host + GPU) after make_convolutional_layer */
void conv_wgen_free(layer *l);
int conv_wgen_group(const layer *l, int k);     /* optimizer group of tensor k (YOLOv7 train.py), -2: frozen */
void conv_wgen_invalidate(layer *l);
void conv_wgen_generate(layer *l);              /* CPU: l->weights from the tensors (if not valid) */
void conv_wgen_map_grads(layer *l);             /* CPU: l->weight_updates -> tensor gradients (+=), zeroes them */
void conv_wgen_save(layer *l, FILE *fp);        /* host tensors (pulled from the GPU first) */
void conv_wgen_load(layer *l, FILE *fp);
void conv_kmask_apply(float *w, size_t n, int k2, int mask);
#ifdef GPU
void conv_wgen_generate_gpu(layer *l, int force);
void conv_wgen_map_grads_gpu(layer *l);
void conv_wgen_push(layer *l);
void conv_wgen_pull(layer *l);
void conv_kmask_apply_gpu(float *w, size_t n, int k2, int mask);
#endif
#ifdef __cplusplus
}
#endif
#endif
