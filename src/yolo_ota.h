#ifndef YOLO_OTA_H
#define YOLO_OTA_H
#include "darknet.h"
#ifdef __cplusplus
extern "C" {
#endif
/* YOLOv7 OTA / AuxOTA loss over all [yolo] loss=ota layers up to last_index (CPU; outputs in l.output) */
/* gpu = 1: outputs / deltas on the GPU (only candidate cells are copied to the host) */
void forward_yolo_ota_network(network net, int last_index, const float *truth, int gpu);
#ifdef __cplusplus
}
#endif
#endif
