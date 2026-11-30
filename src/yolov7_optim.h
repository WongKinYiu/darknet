#ifndef YOLOV7_OPTIM_H
#define YOLOV7_OPTIM_H
#include <stdio.h>
#include "darknet.h"
#ifdef __cplusplus
extern "C" {
#endif
/* official YOLOv7 optimiser / schedule / EMA ([net] v7_optimizer=1), see src/yolov7_optim.c */
void v7opt_init(network *net, const char *weightfile);
void v7opt_minibatch(network *net);
float v7opt_current_lr(const network *net);
int v7opt_minibatches_per_epoch(const network *net);
void v7opt_save_ema_weights(network *net, const char *filename);
void v7opt_save_state(network *net, const char *weightfile);
void v7opt_load_state(network *net, FILE *f);
void v7opt_swap_ema(network *net);
void v7opt_broadcast_buffers(network *net);   /* DDP without SyncBN */   /* model <-> EMA (call twice to restore) */
void v7opt_status(const network *net, char *buf, size_t sz);
#ifdef __cplusplus
}
#endif
#endif
