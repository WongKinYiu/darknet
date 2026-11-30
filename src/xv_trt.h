#ifndef XV_TRT_H
#define XV_TRT_H
/* C++ TensorRT export (src/xv_trt.cpp, built with make TRT=10|11); without TRT the stubs report an error */
#include "darknet.h"
#ifdef __cplusplus
extern "C" {
#endif
int xv_trt_build(const char *cfg, const char *weights, const char *engine_path, const char *precision, int max_batch,
                 const char *calib, int verbose);
void *xv_trt_load(network *net, const char *engine_path);
int xv_trt_max_batch(network *net);
void xv_trt_forward(network *net, float *input_gpu);
int xv_trt_calib(const char *cfg, const char *weights, const char *list, const char *out, int nimg);
#ifdef __cplusplus
}
#endif
#endif
