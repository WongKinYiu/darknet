#ifndef YOLOV7_TEST_H
#define YOLOV7_TEST_H
/* official YOLOv7 test.py metrics (the per-epoch test of train.py): per-image matching at IoU 0.5:0.95 and
   utils/metrics.py ap_per_class (P, R at the max mean-F1 confidence, AP 101-point interpolation) */
#include "darknet.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct v7test_ctx v7test_ctx;
typedef struct { double p, r, map50, map, fitness; int images, labels; } v7test_result;

/* paths: the evaluation images (must stay valid); labels are read once (polygon files -> extents, as the official loader) */
v7test_ctx *v7test_create(char **paths, int m);
void v7test_set_v9(v7test_ctx *c, int v9);   /* 1: YOLOv9 val.py matching / AP / P-R (see yolov7_test.c) */
void v7test_reset(v7test_ctx *c);
/* one image (index into paths): detections in original-image pixels (bbox center / size), prob[] > 0 entries count;
   thread-safe for distinct indices */
void v7test_add(v7test_ctx *c, int idx, detection *dets, int nboxes, int classes, int w0, int h0);
v7test_result v7test_compute(v7test_ctx *c);
void v7test_free(v7test_ctx *c);

/* label loader of src/yolov7_data.cpp: n rows of (cls, x, y, w, h) normalised, malloc'ed */
int v7_label_boxes(const char *img_path, float **rows);

#ifdef __cplusplus
}
#endif
#endif
