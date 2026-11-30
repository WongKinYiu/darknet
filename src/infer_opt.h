/* inference speed options (src/infer_kernels.cu, src/detector.c) */
#ifndef INFER_OPT_H
#define INFER_OPT_H
#include "darknet.h"

#ifndef DN_CUDA_GRAPH_DEFAULT
#define DN_CUDA_GRAPH_DEFAULT -1   /* auto: inference batch <= 2 and every layer capturable */
#endif
#ifndef DN_FP16_SHARE_DEFAULT
#define DN_FP16_SHARE_DEFAULT 0
#endif
#ifndef DN_FUSED_EPILOGUE_DEFAULT
#define DN_FUSED_EPILOGUE_DEFAULT 1   /* bit-identical outputs */
#endif

#ifdef __cplusplus
extern "C" {
#endif
extern int dn_net_generation;   /* bumped by resize_network / set_batch_network (network.c) */
#ifdef GPU
int dn_cuda_graph_enabled(void);
int dn_infer_fp16_all(void);
int dn_infer_fused_epilogue(void);
int dn_fused_act_supported(ACTIVATION a);
void dn_fused_bias_act_gpu(const void *in, int in_half, const float *bias, float *out, int batch, int n, int size, ACTIVATION a,
                           void *out16);
int dn_infer_fp16_share(void);
extern int dn_fwd_pass;     /* inference forward passes (forward_network_gpu) */
void *dn_fp16_shared_input(network_state *state, const float *input, size_t n);
#endif
#ifdef __cplusplus
}
#endif
#endif
