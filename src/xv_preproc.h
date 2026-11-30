#ifndef XV_PREPROC_H
#define XV_PREPROC_H
#include "darknet.h"
#ifdef __cplusplus
extern "C" {
#endif

/* network-input box -> original image: x0 = (x - pw) / gx, y0 = (y - ph) / gy */
typedef struct { float gx, gy, pw, ph; int w0, h0; } xv_xform;

/* load + preprocess one image for the network input out_w x out_h (letterbox: img_size = the cfg image size) */
image xv_load_image(const char *path, const xv_preproc *pp, int img_size, int out_w, int out_h, xv_xform *xf);
int xv_debug_pil_resize(const char *path, int ow, int oh, unsigned char *out);

#ifdef __cplusplus
}
#endif
#endif
