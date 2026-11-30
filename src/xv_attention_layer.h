#ifndef XV_ATTENTION_LAYER_H
#define XV_ATTENTION_LAYER_H
#include "darknet.h"
#include "list.h"
#ifdef __cplusplus
extern "C" {
#endif

/* [attention] scaled dot-product attention over the tokens of NCHW feature maps (token t = spatial position,
   its vector = the channels). q, k, v are channel ranges of (possibly different) earlier layers:
   element (head h, token t, dim d) of q is channel off_q + h * hs_q + d of layer src_q. Tokens are split into `area`
   contiguous groups that attend only within the group (YOLOv12 area attention; 1 = global). Output: heads x v_dim
   channels (head-major), the same spatial size. Backends: see src/xv_attention_kernels.cu (dispatch by GPU). */
typedef struct xv_attn {
    int src[3], off[3], hs[3];   /* q, k, v: source layer, channel offset, channels between heads */
    int heads, head_dim, v_dim, area;
    float scale;
    int backend, backend_tok;    /* chosen backend (XV_ATTN_*) and the token count it was chosen for (auto: re-chosen per size) */
    int force;                   /* -1 auto, else XV_ATTN_* forced ([attention] backend= or DARKNET_ATTN_BACKEND) */
} xv_attn;

enum { XV_ATTN_CPU = 0, XV_ATTN_GENERIC = 1, XV_ATTN_FA2 = 2, XV_ATTN_CUDNN = 3 };

layer parse_xv_attention(list *options, int batch, int index, network *net);
void forward_xv_attention_layer(const layer l, network_state state);
void resize_xv_attention_layer(layer *l, network *net);
void xv_attention_cpu(const float *q, const float *k, const float *v, float *out, int n_tok, int src_c[3], const xv_attn *a);
#ifdef GPU
void forward_xv_attention_layer_gpu(const layer l, network_state state);
#endif
const char *xv_attn_backend_name(int b);

#ifdef __cplusplus
}
#endif
#endif
