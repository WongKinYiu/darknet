#ifndef YOLO_AF_LAYER_H
#define YOLO_AF_LAYER_H
/* [yolo_af] - one level of the YOLOv9 anchor-free head (DDetect / DualDDetect).
 * Input = concat(box branch: 4 x reg_max DFL logits, class branch: classes logits), CHW per image.
 * Inference: box side d = sum_k k softmax_k (DFL), anchor point = cell centre, box = (a - (l, t), a + (r, b)) x stride,
 * class score = sigmoid (no objectness). Training (loss=tal): the last [yolo_af] layer computes the TaskAlignedAssigner
 * loss of every [yolo_af] layer of the network (src/yolo_tal.c); aux=1 marks the PGI auxiliary set (DualDDetect). */
#include "darknet.h"
#include "layer.h"
#include "network.h"
#ifdef __cplusplus
extern "C" {
#endif
layer make_yolo_af_layer(int batch, int w, int h, int classes, int reg_max, int max_boxes);
void resize_yolo_af_layer(layer *l, int w, int h);
void forward_yolo_af_layer(const layer l, network_state state);
void backward_yolo_af_layer(const layer l, network_state state);
int yolo_af_num_detections_batch(layer l, float thresh, int batch);
int get_yolo_af_detections_batch(layer l, int w, int h, int netw, int neth, float thresh, int *map, int relative, detection *dets,
                                 int letter, int batch);
/* decoded box of cell i (network-input pixels, xyxy) - shared with the loss */
void yolo_af_decode(const float *out, int hw, int i, int reg_max, float stride, int lw, float *xyxy, float *dist_grid);
int is_last_yolo_af_layer(const network *net, int index);
void forward_yolo_tal_network(network net, int last_index, const float *truth, int gpu);
#ifdef GPU
void forward_yolo_af_layer_gpu(const layer l, network_state state);
void backward_yolo_af_layer_gpu(const layer l, network_state state);
#endif
#ifdef __cplusplus
}
#endif
#endif
