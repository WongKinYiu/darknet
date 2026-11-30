/* the cuDNN SDPA attention backend (src/xv_attn_cudnn.cpp) for GPU builds without cuDNN: never supported */
#include "xv_attention_layer.h"
#if defined(GPU) && !defined(CUDNN)   /* without cuDNN: no SDPA backend */
#include <cuda_runtime.h>
int xv_attn_cudnn_supported(const xv_attn *a, int sm) { (void)a; (void)sm; return 0; }
int xv_attn_cudnn_run(const xv_attn *a, const float *q, const float *k, const float *v, float *out, int batch, int n_tok,
                      long qsb, long ksb, long vsb, long osb, cudaStream_t st)
{ (void)a; (void)q; (void)k; (void)v; (void)out; (void)batch; (void)n_tok; (void)qsb; (void)ksb; (void)vsb; (void)osb; (void)st; return 0; }
#endif
