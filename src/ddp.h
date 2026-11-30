#ifndef DN_DDP_H
#define DN_DDP_H
#include <stddef.h>
#include "darknet.h"
#ifdef __cplusplus
extern "C" {
#endif
/* single-process multi-GPU data parallel training (one host thread per GPU), see src/ddp.c */
int dn_ddp_init(network *nets, int n, const int *gpus);   /* returns 1 if NCCL is used, 0 for the fallback */
int dn_ddp_world(const network *net);
int dn_ddp_rank(const network *net);
/* collectives on the current device's darknet stream; every rank must call them in the same order */
void dn_ddp_allreduce_f32(const network *net, float *buf_dev, size_t n);
void dn_ddp_allreduce_f64(const network *net, double *buf_dev, size_t n);
void dn_ddp_allreduce_small_f64(const network *net, double *buf_dev, size_t n);   /* no host stream sync (SyncBN) */
void dn_ddp_broadcast_f32(const network *net, float *buf_dev, size_t n);
int dn_ddp_allreduce_int(const network *net, int v);          /* host value, summed over ranks */
void dn_ddp_group_start(const network *net);
void dn_ddp_group_end(const network *net);
#ifdef GPU
/* SyncBN (src/syncbn_kernels.cu): x in l->x_gpu, output / delta in place */
void syncbn_forward_gpu(layer *l, const network *net, const void *src, int src_half);
void syncbn_backward_gpu(layer *l, const network *net, int x_half, void *dx_half);
size_t syncbn_scratch_doubles(int C);
void dn_ddp_alloc_syncbn(network *net);   /* per-layer scratch on the current device */
#endif
#ifdef __cplusplus
}
#endif
#endif
